"""Unified zero-Torch edge ONNX detector for JOSE v3 (supports optional Layer-1 fusion, O-bias, calibration & hygiene)."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from jose_v3.training.core import (
    BIOES_TAGS,
    COMMON_V2_MAP,
    TYPE_DANGER,
    decode_bioes_spans,
    merge_overlapping_spans,
    utf16_offset,
)
from jose_v3.training.evaluation import structured_output
from src.redact_rules import detect_layer1_rules
from src.redact_runtime import build_char_aligned_windows, format_mode_input, _load_rust_tokenizer_compat
from src.vocab_remapper import PrunedIdRemapper

_PLACEHOLDER_RE = re.compile(r"\{\{[A-Z0-9_]+_[0-9a-f]{8}~?\}\}")


def _filter_placeholders(text: str, spans: list[dict[str, Any]]) -> list[dict[str, Any]]:
    protected = [(m.start(), m.end()) for m in _PLACEHOLDER_RE.finditer(text)]
    if not protected:
        return spans
    return [sp for sp in spans if not any(a < sp["end"] and sp["start"] < b for a, b in protected)]


class V3OnnxDetector:
    """Zero-Torch ONNX detector sharing decoding & hygiene rules across Cloud Bench and Runtime."""

    def __init__(
        self,
        directory: str | Path,
        threads: int = 4,
        max_len: int = 512,
        overlap: int = 64,
        use_layer1_rules: bool = True,
        o_logit_bias: float | None = None,
        min_score: float | None = None,
        model_file: str = "model.int8.onnx",
    ) -> None:
        import onnxruntime as ort

        path = Path(directory)
        if not 0 < overlap < max_len - 16:
            raise ValueError("invalid sliding window overlap")
        self.max_len = max_len
        self.overlap = overlap
        self.use_layer1_rules = use_layer1_rules

        self.remapper = PrunedIdRemapper.from_state(json.loads((path / "remapper.json").read_text(encoding="utf-8")))
        self.tokenizer = _load_rust_tokenizer_compat(path / "tokenizer.json")
        self.orig_unk = self.tokenizer.token_to_id("<unk>") or self.tokenizer.token_to_id("[UNK]") or 3
        cls_raw = self.tokenizer.token_to_id("<s>") or self.tokenizer.token_to_id("[CLS]") or 0
        sep_raw = self.tokenizer.token_to_id("</s>") or self.tokenizer.token_to_id("[SEP]") or 2
        self.cls_id = self.remapper.old_to_new_dict.get(int(cls_raw), 0)
        self.sep_id = self.remapper.old_to_new_dict.get(int(sep_raw), 2)

        model_path = path / model_file
        self.model_sha256 = hashlib.sha256(model_path.read_bytes()).hexdigest()

        cfg_path = path / "runtime_config.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
        cfg_sha = cfg.get("model_sha256")
        if cfg_sha is not None and cfg_sha != self.model_sha256:
            raise ValueError(
                f"runtime_config.json is bound to model {str(cfg_sha)[:12]}..., but {model_file} is {self.model_sha256[:12]}..."
            )
        self.tags: tuple[str, ...] = tuple(cfg.get("tags", BIOES_TAGS))
        self.o_logit_bias = float(o_logit_bias if o_logit_bias is not None else cfg.get("o_logit_bias", 0.0))
        self.min_score = float(min_score if min_score is not None else cfg.get("min_score", 0.0))

        cal_path = path / "calibration.int8.json"
        self.calibration: dict[str, Any] | None = None
        if cal_path.exists():
            c = json.loads(cal_path.read_text(encoding="utf-8"))
            # Fail closed: an unbound or mismatched calibration is ignored (status: uncalibrated).
            if c.get("model_sha256") == self.model_sha256:
                self.calibration = c

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])
        n_out = self.session.get_outputs()[0].shape[-1]
        if isinstance(n_out, int) and n_out != len(self.tags):
            raise ValueError(f"model emits {n_out} tags but runtime config lists {len(self.tags)}")

    def _encode(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        enc = self.tokenizer.encode(text, add_special_tokens=False)
        lut = self.remapper.lut
        v = self.remapper.orig_vocab_size
        unk = self.remapper.new_unk_id
        out_ids: list[int] = []
        out_off: list[tuple[int, int]] = []
        for tid, (cs, ce) in zip(enc.ids, enc.offsets):
            if 0 <= tid < v:
                mapped = int(lut[tid])
                if mapped != unk or tid == self.orig_unk:
                    out_ids.append(mapped)
                    out_off.append((cs, ce))
                    continue
                for ci, ch in enumerate(text[cs:ce]):
                    sub_enc = self.tokenizer.encode(ch, add_special_tokens=False)
                    kept = [int(lut[sid]) for sid in sub_enc.ids if 0 <= sid < v and int(lut[sid]) != unk]
                    for kid in kept or [unk]:
                        out_ids.append(kid)
                        out_off.append((cs + ci, cs + ci + 1))
            else:
                out_ids.append(unk)
                out_off.append((cs, ce))
        return out_ids, out_off

    def detect_raw(self, text: str, mode: str = "doc") -> list[dict[str, Any]]:
        if not text:
            return []
        l1_spans: list[dict[str, Any]] = []
        if self.use_layer1_rules:
            for sp in detect_layer1_rules(text):
                # Map legacy v2 rule label to canonical v3 type accurately
                raw = sp.text.strip()
                compact = raw.replace("-", "").replace(" ", "")
                danger_floor = 0
                if sp.label == "SECRET_TECH":
                    if re.fullmatch(r"(?:\d{1,3}\.){3}\d{1,3}(?::\d{1,5})?", raw):
                        # v3 taxonomy files IPs under ID_DEVICE, but Layer-1 only matches private
                        # RFC-1918 addresses: keep their SECRET_TECH danger so policy is not downgraded.
                        v3_type = "ID_DEVICE"
                        danger_floor = TYPE_DANGER["SECRET_TECH"]
                    else:
                        v3_type = "SECRET_TECH"
                elif sp.label == "CONTACT":
                    v3_type = "CONTACT_EMAIL" if "@" in raw else "CONTACT_PHONE"
                elif sp.label == "ID_CREDENTIAL":
                    is_iban = len(compact) >= 15 and compact[:2].isalpha() and compact[2:4].isdigit()
                    is_card = compact.isdigit() and 13 <= len(compact) <= 19
                    v3_type = "ID_FINANCIAL" if (is_iban or is_card) else "ID_GOV"
                else:
                    v3_type = sp.label if sp.label in COMMON_V2_MAP else "ID_GOV"
                l1_spans.append(
                    {
                        "start": sp.start,
                        "end": sp.end,
                        "type": v3_type,
                        "text": sp.text,
                        "action": "REDACT",
                        "raw_score": 1.0,
                        "confidence": 1.0,
                        "source": "layer1",
                        "danger_floor": danger_floor,
                    }
                )

        prefixed, shift = format_mode_input(text, mode)
        tok_ids, tok_off = self._encode(prefixed)
        if not tok_ids:
            return _filter_placeholders(text, l1_spans)
        prefix_ids, _ = self._encode(prefixed[:shift])
        plen = len(prefix_ids)
        body_ids = tok_ids[plen:]
        body_off = [(max(0, a - shift), max(0, b - shift)) for a, b in tok_off[plen:]]
        budget = max(16, self.max_len - plen - 2)

        l2_spans: list[dict[str, Any]] = []
        for w_ids, w_off in build_char_aligned_windows(body_ids, body_off, max_content_tokens=budget, overlap_tokens=self.overlap):
            inp = np.array([[self.cls_id] + prefix_ids + w_ids + [self.sep_id]], dtype=np.int64)
            (logits_batch,) = self.session.run(None, {"input_ids": inp, "attention_mask": np.ones_like(inp)})
            body_logits = logits_batch[0, 1 + plen : 1 + plen + len(w_ids)]
            decoded = decode_bioes_spans(
                body_logits,
                w_off,
                text,
                tags=self.tags,
                o_logit_bias=self.o_logit_bias,
                min_score=self.min_score,
                calibration=self.calibration,
            )
            l2_spans.extend(decoded)

        # Union overlapping hits (cross-window fragments, L1 vs L2) instead of keeping just one, so
        # no character an overlapping detector flagged is released in plain text.
        combined = merge_overlapping_spans(_filter_placeholders(text, l1_spans + l2_spans), text)
        for sp in combined:
            sp["label_v2"] = COMMON_V2_MAP.get(sp["type"], "DOC_PROJECT_ID")
            sp["danger"] = max(TYPE_DANGER.get(sp["type"], 3), int(sp.pop("danger_floor", 0)))
        return combined

    def detect(self, text: str, mode: str = "doc", unit: str = "unicode_codepoint") -> dict[str, Any]:
        spans = self.detect_raw(text, mode=mode)
        out = structured_output(text, spans, self.calibration, unit=unit)
        out["model_sha256"] = self.model_sha256
        out["operating_point"] = {"o_logit_bias": self.o_logit_bias, "min_score": self.min_score}
        if unit == "utf16":
            for sp in out["spans"]:
                assert 0 <= sp["start"] < sp["end"] <= utf16_offset(text, len(text))
        return out
