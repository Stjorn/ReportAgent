import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

try:
    from transformers import AutoTokenizer

    from experiments.finetune.training.dataset import AssistantOnlyDataset
except ImportError:
    AutoTokenizer = None
    AssistantOnlyDataset = None

from experiments.common import DEFAULT_MODEL_PATH, load_tools
from experiments.finetune.data.collect import build_messages
from experiments.finetune.data.prepare import split_by_source, split_records, validate_record


class PipelineTests(unittest.TestCase):
    def _trace_record(self, *, with_rules=False):
        actions = [
            (
                SimpleNamespace(
                    tool="retrieve_field_docs",
                    tool_input={"table_names": ["dbo.ST_PPTN_R"]},
                ),
                "field docs",
            ),
            (
                SimpleNamespace(
                    tool="execute_sql",
                    tool_input={"sql": "SELECT STCD FROM dbo.ST_PPTN_R"},
                ),
                "rows",
            ),
        ]
        if with_rules:
            actions.append((
                SimpleNamespace(tool="retrieve_rules_docs", tool_input={"query": "rain"}),
                "rule docs",
            ))
        messages, sql = build_messages("system", "question", actions, "answer")
        return {
            "id": "case",
            "conversation": messages,
            "tools": load_tools(),
        }, sql

    def test_trace_conversion_preserves_order_and_ids(self):
        record, sql = self._trace_record()
        roles = [message["role"] for message in record["conversation"]]
        self.assertEqual(
            roles,
            ["system", "system", "user", "assistant", "tool", "assistant", "tool", "assistant"],
        )
        first_call = record["conversation"][3]["tool_calls"][0]["id"]
        self.assertEqual(record["conversation"][4]["tool_call_id"], first_call)
        self.assertEqual(sql, "SELECT STCD FROM dbo.ST_PPTN_R")
        self.assertEqual(validate_record(record, 0), [])

    def test_split_creates_each_decision_and_weights_final(self):
        record, _ = self._trace_record()
        output = split_records([record], final_weight=3)
        # Three assistant turns: two tool decisions + final response.
        self.assertEqual(len(output), 5)
        self.assertTrue(output[-1]["metadata"]["is_final_assistant"])
        self.assertTrue(all(
            item["conversation"][-1]["role"] == "assistant" for item in output
        ))

    def test_train_eval_split_keeps_source_groups_isolated(self):
        records = []
        for source in ("a", "b", "c", "d"):
            for copy_index in range(2):
                records.append({"id": f"{source}-{copy_index}", "metadata": {"source_id": source}})
        train, validation = split_by_source(records, validation_ratio=0.25, seed=42)
        train_sources = {item["metadata"]["source_id"] for item in train}
        validation_sources = {item["metadata"]["source_id"] for item in validation}
        self.assertFalse(train_sources & validation_sources)

    def _prepare(self, folder, records, *extra):
        source = folder / "teacher.jsonl"
        source.write_text("".join(json.dumps(item) + "\n" for item in records), encoding="utf-8")
        return subprocess.run(
            [
                sys.executable, "-X", "utf8", "-m", "experiments.finetune.data.prepare",
                "--input", str(source), "--output-dir", str(folder),
                "--minimum-records", "2", *extra,
            ],
            cwd=Path(__file__).resolve().parents[2],
            capture_output=True,
            encoding="utf-8",
        )

    def test_prepare_cli_checks_before_writing_and_groups_all_decisions(self):
        record, _ = self._trace_record(with_rules=True)
        records = [dict(record, id=source) for source in ("rain", "river")]
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            checked = self._prepare(folder, records, "--check-only")
            self.assertEqual(checked.returncode, 0, checked.stderr)
            self.assertEqual({p.name for p in folder.iterdir()}, {"teacher.jsonl"})

            prepared = self._prepare(folder, records)
            self.assertEqual(prepared.returncode, 0, prepared.stderr)
            groups = []
            for name in ("train.jsonl", "validation.jsonl"):
                lines = (folder / name).read_text(encoding="utf-8").splitlines()
                rows = [json.loads(line) for line in lines]
                # Three tool decisions plus the final answer repeated three times.
                self.assertEqual(len(rows), 6)
                groups.append({item["metadata"]["source_id"] for item in rows})
            self.assertCountEqual(groups, [{"rain"}, {"river"}])

    def test_prepare_cli_rejects_incomplete_traces_without_overwriting_data(self):
        record, _ = self._trace_record()
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            train = folder / "train.jsonl"
            train.write_text("existing\n", encoding="utf-8")
            result = self._prepare(folder, [record, dict(record, id="other")])
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertIn("retrieve_rules_docs", result.stdout)
            self.assertEqual(train.read_text(encoding="utf-8"), "existing\n")
            self.assertFalse((folder / "validation.jsonl").exists())

    @unittest.skipIf(
        AutoTokenizer is None or AssistantOnlyDataset is None
        or not (DEFAULT_MODEL_PATH / "tokenizer_config.json").is_file(),
        "requires training dependencies and a local Qwen tokenizer",
    )
    def test_real_qwen_template_masks_only_last_assistant(self):
        record, _ = self._trace_record()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.jsonl"
            path.write_text(
                json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            tokenizer = AutoTokenizer.from_pretrained(
                DEFAULT_MODEL_PATH,
                trust_remote_code=True,
                local_files_only=True,
            )
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            dataset = AssistantOnlyDataset(
                str(path),
                tokenizer,
                4096,
                default_tools=load_tools(),
                only_last_assistant=True,
            )
            sample = dataset[0]
            decoded = tokenizer.decode(
                sample["input_ids"][sample["labels"].ne(-100)].tolist(),
                skip_special_tokens=False,
            )
            self.assertIn("answer", decoded)
            self.assertNotIn("field docs", decoded)


if __name__ == "__main__":
    unittest.main()
