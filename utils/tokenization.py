"""Right-padded tokenization with explicit attention masks."""

from __future__ import annotations

from pathlib import Path

import torch
from transformers import AutoTokenizer

LLAMA_PAD = "<|finetune_right_pad_id|>"  # Llama 3.2 has no pad token by default but reserves this one


class ByteTokenizer:
    """Stand-in so that architecture validation runs without any download. Never used in pretrained mode."""

    bos_id, eos_id, pad_id = 1, 2, 0

    def encode(self, text: str) -> list[int]:
        return [self.bos_id] + [b + 3 for b in text.encode()]

    def decode(self, ids: list[int]) -> str:
        return bytes(i - 3 for i in ids if 3 <= i < 259).decode(errors="replace")


class _HFTokenizer:
    def __init__(self, path: Path):
        self._tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        if self._tok.pad_token_id is None:
            self._tok.pad_token = LLAMA_PAD
        self.pad_id = self._tok.pad_token_id
        self.eos_id = self._tok.eos_token_id

    def encode(self, text: str) -> list[int]:
        return self._tok(text)["input_ids"]  # adds the model's own special tokens

    def decode(self, ids: list[int]) -> str:
        return self._tok.decode(ids, skip_special_tokens=True)


class Tokenizer:
    def __init__(self, path: Path | None, max_length: int):
        self.max_length = max_length
        self.is_stub = path is None
        self._tok = ByteTokenizer() if path is None else _HFTokenizer(path)
        self.pad_id, self.eos_id = self._tok.pad_id, self._tok.eos_id
        self.decode = self._tok.decode

    def __call__(self, texts: list[str], pad_to_max: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (ids, mask), both (B, L); mask is True on real tokens. Truncates at max_length."""
        rows = [self._tok.encode(t)[: self.max_length] for t in texts]
        length = self.max_length if pad_to_max else max(map(len, rows))
        ids = torch.full((len(rows), length), self.pad_id, dtype=torch.long)
        mask = torch.zeros(len(rows), length, dtype=torch.bool)
        for i, row in enumerate(rows):
            ids[i, : len(row)] = torch.tensor(row)
            mask[i, : len(row)] = True
        return ids, mask
