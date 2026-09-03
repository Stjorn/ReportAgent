import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

try:
    from transformers import AutoTokenizer

    from NL2SQL.finetune.dataset import AssistantOnlyDataset
except ImportError:
    AutoTokenizer = None
    AssistantOnlyDataset = None

from NL2SQL.finetune.collect_teacher_traces import build_messages
from NL2SQL.finetune.common import DEFAULT_MODEL_PATH, load_tools
from NL2SQL.finetune.split_conversations import split_records
from NL2SQL.finetune.split_train_eval import split_by_source
from NL2SQL.finetune.validate_dataset import validate_record


class PipelineTests(unittest.TestCase):
    def _trace_record(self):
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

    @unittest.skipIf(
        AutoTokenizer is None or AssistantOnlyDataset is None,
        "training dependencies are not installed",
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
