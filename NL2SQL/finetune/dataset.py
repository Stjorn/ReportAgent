from __future__ import annotations

from typing import Any

import torch
from torch.nn.utils.rnn import pad_sequence

from NL2SQL.finetune.common import read_json_or_jsonl


class AssistantOnlyDataset:
    """Qwen chat-template dataset with prefix-difference assistant loss masks."""

    def __init__(
        self,
        path: str,
        tokenizer: Any,
        max_seq_length: int,
        *,
        default_tools: list[dict[str, Any]] | None = None,
        only_last_assistant: bool = True,
    ):
        self.records = read_json_or_jsonl(path)
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length
        self.default_tools = default_tools
        self.only_last_assistant = only_last_assistant

    def __len__(self) -> int:
        return len(self.records)

    def _messages_and_tools(
        self, record: dict[str, Any]
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None]:
        messages = record.get("messages") or record.get("conversation")
        if not isinstance(messages, list):
            raise ValueError("样本缺少 messages/conversation")
        tools = record.get("tools")
        return messages, tools if isinstance(tools, list) else self.default_tools

    def _template(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None
    ) -> list[int]:
        kwargs: dict[str, Any] = {
            "tokenize": True,
            "add_generation_prompt": False,
        }
        if tools:
            kwargs["tools"] = tools
        result = self.tokenizer.apply_chat_template(messages, **kwargs)
        if isinstance(result, torch.Tensor):
            result = result.squeeze(0).tolist()
        return list(result)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        messages, tools = self._messages_and_tools(self.records[index])
        full_ids = self._template(messages, tools)
        spans: list[tuple[int, int]] = []
        if self.only_last_assistant:
            if not messages or messages[-1].get("role") != "assistant":
                raise ValueError(f"样本 {index} 必须以 assistant 消息结束")
            prefix_ids = self._template(messages[:-1], tools)
            # Qwen's template can slightly rewrite the previous tail depending on
            # whether it is the final message. Use the actual common prefix rather
            # than assuming len(prefix_ids) is an exact boundary.
            common = 0
            for prefix_token, full_token in zip(prefix_ids, full_ids, strict=False):
                if prefix_token != full_token:
                    break
                common += 1
            spans.append((common, len(full_ids)))
        else:
            previous_length = 0
            for message_index, message in enumerate(messages):
                current_length = len(
                    self._template(messages[:message_index + 1], tools)
                )
                if message.get("role") == "assistant" and current_length > previous_length:
                    spans.append((previous_length, current_length))
                previous_length = current_length

        mask = torch.zeros(len(full_ids), dtype=torch.bool)
        for start, end in spans:
            mask[start:end] = True

        if len(full_ids) > self.max_seq_length:
            raise ValueError(
                f"样本 {index} 长度 {len(full_ids)} 超过 max_seq_length={self.max_seq_length}；"
                "拒绝破坏 system/schema/user 上下文，请压缩 schema 或增大长度"
            )

        input_ids = torch.tensor(full_ids, dtype=torch.long)
        labels = input_ids.clone()
        labels[~mask] = -100
        if not labels.ne(-100).any():
            raise ValueError(
                f"样本 {index} 截断后没有 assistant loss token；请增大 max_seq_length"
            )
        return {
            "input_ids": input_ids,
            "attention_mask": torch.ones_like(input_ids),
            "labels": labels,
        }


class CausalDataCollator:
    def __init__(self, tokenizer: Any, pad_to_multiple_of: int | None = 8):
        self.tokenizer = tokenizer
        self.pad_to_multiple_of = pad_to_multiple_of

    @staticmethod
    def _right_pad(tensor: torch.Tensor, target: int, value: int) -> torch.Tensor:
        if tensor.size(1) >= target:
            return tensor
        padding = torch.full(
            (tensor.size(0), target - tensor.size(1)),
            value,
            dtype=tensor.dtype,
            device=tensor.device,
        )
        return torch.cat((tensor, padding), dim=1)

    def __call__(self, features: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        input_ids = pad_sequence(
            [item["input_ids"] for item in features],
            batch_first=True,
            padding_value=self.tokenizer.pad_token_id,
        )
        attention_mask = pad_sequence(
            [item["attention_mask"] for item in features],
            batch_first=True,
            padding_value=0,
        )
        labels = pad_sequence(
            [item["labels"] for item in features],
            batch_first=True,
            padding_value=-100,
        )
        if self.pad_to_multiple_of:
            length = input_ids.size(1)
            target = (
                (length + self.pad_to_multiple_of - 1) // self.pad_to_multiple_of
            ) * self.pad_to_multiple_of
            input_ids = self._right_pad(input_ids, target, self.tokenizer.pad_token_id)
            attention_mask = self._right_pad(attention_mask, target, 0)
            labels = self._right_pad(labels, target, -100)
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }
