from __future__ import annotations

import argparse
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from NL2SQL.finetune.common import DEFAULT_MODEL_PATH


def main() -> None:
    parser = argparse.ArgumentParser(description="合并 LoRA adapter 与 Qwen 基座")
    parser.add_argument("--base", default=str(DEFAULT_MODEL_PATH))
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--fp16", action="store_true")
    args = parser.parse_args()

    dtype = torch.float16 if args.fp16 else torch.bfloat16
    tokenizer = AutoTokenizer.from_pretrained(
        args.base, trust_remote_code=True, local_files_only=True
    )
    base = AutoModelForCausalLM.from_pretrained(
        args.base,
        trust_remote_code=True,
        local_files_only=True,
        torch_dtype=dtype,
        device_map="cpu",
    )
    merged = PeftModel.from_pretrained(base, args.adapter).merge_and_unload()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(output, safe_serialization=True)
    tokenizer.save_pretrained(output)
    print(f"merged model: {output.resolve()}")


if __name__ == "__main__":
    main()
