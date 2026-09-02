from __future__ import annotations

import argparse
from pathlib import Path

from transformers import AutoTokenizer

from NL2SQL.finetune.common import DEFAULT_MODEL_PATH, DEFAULT_TOOLS_PATH, load_tools
from NL2SQL.finetune.dataset import AssistantOnlyDataset


def _spans(mask: list[bool]) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    start = None
    for index, enabled in enumerate(mask):
        if enabled and start is None:
            start = index
        elif not enabled and start is not None:
            spans.append((start, index))
            start = None
    if start is not None:
        spans.append((start, len(mask)))
    return spans


def main() -> None:
    parser = argparse.ArgumentParser(description="检查 assistant-only loss mask")
    parser.add_argument("--data", required=True)
    parser.add_argument("--model", default=str(DEFAULT_MODEL_PATH))
    parser.add_argument("--tools", default=str(DEFAULT_TOOLS_PATH))
    parser.add_argument("--max-seq-length", type=int, default=16384)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=3)
    parser.add_argument("--all-assistants", action="store_true")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(
        args.model, trust_remote_code=True, local_files_only=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    dataset = AssistantOnlyDataset(
        args.data,
        tokenizer,
        args.max_seq_length,
        default_tools=load_tools(args.tools),
        only_last_assistant=not args.all_assistants,
    )
    for index in range(args.start, min(len(dataset), args.start + args.count)):
        sample = dataset[index]
        mask = sample["labels"].ne(-100).tolist()
        print("=" * 80)
        print(
            f"sample={index} seq_len={len(mask)} "
            f"loss_tokens={sum(mask)} spans={_spans(mask)}"
        )
        for start, end in _spans(mask):
            decoded = tokenizer.decode(
                sample["input_ids"][start:end].tolist(),
                skip_special_tokens=False,
            )
            print(f"[{start}:{end}] {decoded!r}")


if __name__ == "__main__":
    main()
