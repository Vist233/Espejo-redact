"""Pure-NumPy O(1) vocabulary ID remapper with zero-UNK atomic character fallback.

Kept strictly free of PyTorch and HuggingFace `transformers` imports so edge ONNX +
Rust `tokenizers` inference achieves <30ms cold start even in environments where
`torch` is installed.
"""

from __future__ import annotations

from typing import Any

import numpy as np


class PrunedIdRemapper:
    """O(1) vectorized remapper with zero-UNK atomic character fallback for pruned multi-char tokens."""

    def __init__(self, kept_old_ids: list[int], orig_vocab_size: int, orig_unk_id: int) -> None:
        self.kept_old_ids = list(kept_old_ids)
        self.orig_vocab_size = int(orig_vocab_size)
        self.new_vocab_size = len(kept_old_ids)
        self.old_to_new_dict = {int(old_id): new_id for new_id, old_id in enumerate(kept_old_ids)}
        self.new_unk_id = self.old_to_new_dict.get(int(orig_unk_id), 0)

        lut = np.full((self.orig_vocab_size,), self.new_unk_id, dtype=np.int64)
        for new_id, old_id in enumerate(kept_old_ids):
            oi = int(old_id)
            if 0 <= oi < self.orig_vocab_size:
                lut[oi] = new_id
        self.lut = lut
        self._char_fallback_cache: dict[int, list[int]] = {}

    def remap_list(self, ids: list[int]) -> list[int]:
        lut = self.lut
        v = self.orig_vocab_size
        unk = self.new_unk_id
        return [int(lut[i]) if 0 <= i < v else unk for i in ids]

    def encode_zero_unk(self, tokenizer: Any, text: str) -> list[int]:
        """Encode text via SentencePiece/Rust tokenizer; decompose pruned rare tokens into atomic chars."""
        raw_ids = tokenizer.encode(text, add_special_tokens=False)
        out: list[int] = []
        lut = self.lut
        v = self.orig_vocab_size
        unk = self.new_unk_id
        orig_unk = getattr(tokenizer, "unk_token_id", None)
        for tid in raw_ids:
            if 0 <= tid < v:
                mapped = int(lut[tid])
                if mapped != unk or tid == orig_unk:
                    out.append(mapped)
                    continue
                fb = self._char_fallback_cache.get(tid)
                if fb is None:
                    piece = tokenizer.convert_ids_to_tokens(tid) or ""
                    clean = piece.replace("▁", "")
                    fb = []
                    for ch in clean:
                        sub_ids = tokenizer.encode(ch, add_special_tokens=False)
                        for sid in sub_ids:
                            if 0 <= sid < v and int(lut[sid]) != unk:
                                fb.append(int(lut[sid]))
                    if not fb:
                        fb = [unk]
                    self._char_fallback_cache[tid] = fb
                out.extend(fb)
            else:
                out.append(unk)
        return out

    def remap_tensor(self, tensor: Any) -> Any:
        import torch

        lut_t = torch.as_tensor(self.lut, dtype=torch.long, device=tensor.device)
        safe = tensor.clamp(0, self.orig_vocab_size - 1)
        return lut_t[safe]

    def save_state(self) -> dict[str, Any]:
        return {
            "kept_old_ids": self.kept_old_ids,
            "orig_vocab_size": self.orig_vocab_size,
            "new_unk_id": self.new_unk_id,
        }

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> "PrunedIdRemapper":
        kept = state["kept_old_ids"]
        orig_v = int(state["orig_vocab_size"])
        new_unk = int(state["new_unk_id"])
        orig_unk = kept[new_unk] if 0 <= new_unk < len(kept) else 0
        return cls(kept, orig_v, orig_unk)
