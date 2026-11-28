"""Zero-Torch Edge Runtime for `JOSE-Redact`: pure Rust `tokenizers` + ONNX Runtime + Layer-1 rules.

Guaranteed NEVER to import `torch` or `transformers` (even on machines where they are installed),
keeping cold start <50 ms and resident RAM <100 MB.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.redact_rules import (
    DeterministicRedactVault,
    detect_layer1_rules,
    fuse_layer1_and_layer2_spans,
    merge_non_overlapping_spans,
    redact_json_payload,
)
from src.redact_schema import (
    RedactSpan,
    bioes_to_char_spans,
    bioes_viterbi_decode,
)
from src.vocab_remapper import PrunedIdRemapper


def format_mode_input(text: str, mode: str) -> tuple[str, int]:
    """Prepend canonical mode prefix (`[DOC] ` or `[CHAT] `) and return `(prefixed_text, char_shift)`."""
    if mode not in ("doc", "chat", "doc_redaction", "chat_redaction"):
        raise ValueError(f"Unsupported redaction mode `{mode}`; expected 'doc' or 'chat'")
    prefix = "[DOC] " if mode.startswith("doc") else "[CHAT] "
    return prefix + text, len(prefix)


def build_char_aligned_windows(
    token_ids: list[int],
    offsets: list[tuple[int, int]],
    max_content_tokens: int = 508,
    overlap_tokens: int = 64,
) -> list[tuple[list[int], list[tuple[int, int]]]]:
    """Split a long token sequence + char offsets into overlapping windows with 0% truncation."""
    n = len(token_ids)
    if n == 0:
        return []
    if n <= max_content_tokens:
        return [(token_ids, offsets)]
    stride = max(1, max_content_tokens - overlap_tokens)
    windows: list[tuple[list[int], list[tuple[int, int]]]] = []
    start = 0
    while start < n:
        end = min(n, start + max_content_tokens)
        windows.append((token_ids[start:end], offsets[start:end]))
        if end >= n:
            break
        start += stride
    return windows


def _load_rust_tokenizer_compat(tokenizer_json_path: str | Path):
    """Load `tokenizer.json` cleanly across both modern (`0.19+`) and legacy (`0.13.x`) Rust `tokenizers`."""
    from tokenizers import Tokenizer as RustTokenizer

    try:
        return RustTokenizer.from_file(str(tokenizer_json_path))
    except Exception:
        raw = json.loads(Path(tokenizer_json_path).read_text(encoding="utf-8"))

        def _downgrade_metaspace(obj):
            if isinstance(obj, dict):
                if obj.get("type") == "Metaspace" and "prepend_scheme" in obj:
                    obj["add_prefix_space"] = obj.pop("prepend_scheme") != "never"
                    obj.pop("split", None)
                for v in obj.values():
                    _downgrade_metaspace(v)
            elif isinstance(obj, list):
                for item in obj:
                    _downgrade_metaspace(item)

        _downgrade_metaspace(raw)
        return RustTokenizer.from_str(json.dumps(raw, ensure_ascii=False))


class JoseRedactOnnxEngine:
    """Self-contained edge redactor: Layer-1 rules + Layer-2 ONNX INT8 + Constrained Viterbi."""

    def __init__(
        self,
        onnx_path: str | Path,
        remapper_path: str | Path,
        tokenizer_json_path: str | Path,
        max_len: int = 512,
        overlap_tokens: int = 64,
        use_layer1_rules: bool = True,
        intra_op_threads: int = 4,
    ) -> None:
        import onnxruntime as ort

        self.remapper = PrunedIdRemapper.from_state(json.loads(Path(remapper_path).read_text(encoding="utf-8")))
        self.rust_tok = _load_rust_tokenizer_compat(tokenizer_json_path)
        self.max_len = max_len
        self.overlap_tokens = overlap_tokens
        self.use_layer1_rules = use_layer1_rules

        cls_raw = self.rust_tok.token_to_id("<s>")
        if cls_raw is None:
            cls_raw = self.rust_tok.token_to_id("[CLS]") or 0
        sep_raw = self.rust_tok.token_to_id("</s>")
        if sep_raw is None:
            sep_raw = self.rust_tok.token_to_id("[SEP]") or 2
        self.cls_id = self.remapper.old_to_new_dict.get(int(cls_raw), 0)
        self.sep_id = self.remapper.old_to_new_dict.get(int(sep_raw), 2)

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = intra_op_threads
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])

    def _remap_with_offsets(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        enc = self.rust_tok.encode(text, add_special_tokens=False)
        lut = self.remapper.lut
        v = self.remapper.orig_vocab_size
        unk = self.remapper.new_unk_id
        orig_unk = self.rust_tok.token_to_id("<unk>")
        if orig_unk is None:
            orig_unk = self.rust_tok.token_to_id("[UNK]") or 3

        out_ids: list[int] = []
        out_off: list[tuple[int, int]] = []
        for tid, (cs, ce) in zip(enc.ids, enc.offsets):
            if 0 <= tid < v:
                m = int(lut[tid])
                if m != unk or tid == orig_unk:
                    out_ids.append(m)
                    out_off.append((cs, ce))
                    continue
                sub_text = text[cs:ce]
                for ci, ch in enumerate(sub_text):
                    sub_enc = self.rust_tok.encode(ch, add_special_tokens=False)
                    kept_sub = [int(lut[sid]) for sid in sub_enc.ids if 0 <= sid < v and int(lut[sid]) != unk]
                    if kept_sub:
                        for k_id in kept_sub:
                            out_ids.append(k_id)
                            out_off.append((cs + ci, cs + ci + 1))
                    else:
                        out_ids.append(unk)
                        out_off.append((cs + ci, cs + ci + 1))
            else:
                out_ids.append(unk)
                out_off.append((cs, ce))
        return out_ids, out_off

    def detect_spans(self, text: str, mode: str = "doc") -> list[RedactSpan]:
        if not text:
            return []
        l1 = detect_layer1_rules(text) if self.use_layer1_rules else []
        prefixed, shift = format_mode_input(text, mode)
        tok_ids, tok_off = self._remap_with_offsets(prefixed)
        if not tok_ids:
            return l1

        prefix_ids, _ = self._remap_with_offsets(prefixed[:shift])
        prefix_len = len(prefix_ids)
        body_ids = tok_ids[prefix_len:]
        body_off = [(max(0, cs - shift), max(0, ce - shift)) for cs, ce in tok_off[prefix_len:]]

        budget = max(16, self.max_len - 2 - prefix_len)
        windows = build_char_aligned_windows(body_ids, body_off, max_content_tokens=budget, overlap_tokens=self.overlap_tokens)

        l2_spans: list[RedactSpan] = []
        for w_ids, w_off in windows:
            full_ids = [self.cls_id] + prefix_ids + w_ids + [self.sep_id]
            inp = np.asarray([full_ids], dtype=np.int64)
            msk = np.ones_like(inp, dtype=np.int64)
            (logits_batch,) = self.session.run(None, {"input_ids": inp, "attention_mask": msk})
            body_logits = logits_batch[0, 1 + prefix_len : 1 + prefix_len + len(w_ids)]
            path = bioes_viterbi_decode(body_logits)
            l2_spans.extend(bioes_to_char_spans(path, w_off, text))

        l2_clean = merge_non_overlapping_spans(l2_spans)
        return fuse_layer1_and_layer2_spans(l1, l2_clean)

    def redact_text(
        self,
        text: str,
        mode: str = "doc",
        vault: DeterministicRedactVault | None = None,
    ) -> tuple[str, list[RedactSpan], DeterministicRedactVault]:
        v = vault or DeterministicRedactVault()
        spans = self.detect_spans(text, mode=mode)
        return v.apply_spans(text, spans), spans, v

    def redact_json(
        self,
        json_text: str,
        mode: str = "chat",
        vault: DeterministicRedactVault | None = None,
    ) -> tuple[str, DeterministicRedactVault]:
        v = vault or DeterministicRedactVault()
        out = redact_json_payload(json_text, lambda s: self.detect_spans(s, mode=mode), v)
        return out, v
