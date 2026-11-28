"""Canonical text redaction protocol, BIOES + Constrained Viterbi decoder, and evaluator.

First-principles architecture for `JOSE-Redact`:
  1. Format-agnostic canonical input: external converters (PDF/Word/JSON/Markdown) extract
     plain UTF-8 text blocks and keep their own `char_offset -> bbox/node` mapping.
     The neural core ONLY consumes UTF-8 text and emits exact `(start, end, label)` spans.
  2. Two separate business scenarios & datasets:
       - `doc_redaction` (文件脱敏): classified/confidential docs, contracts, gov memos, tech specs.
         High-recall suppression of sensitive spans while preserving public laws/standards (`NO_MASK`).
       - `chat_redaction` (对话脱敏): intent-aware prompt sanitization.
         Separates Protected Private Space (`REDACT`) from Allowed Query Target Space
         (`KEEP_TARGET`, e.g., a public company the user asks to investigate) and code identifiers.
  3. Constrained Viterbi BIOES decoding (pure NumPy, zero PyTorch dependency):
     Mathematically guarantees 0% illegal tag transitions (`O -> I-X`, `O -> E-X`, `B-X -> I-Y`).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

# Canonical unified entity taxonomy shared across document & dialogue redaction
REDACT_ENTITY_TYPES: tuple[str, ...] = (
    "PERSON",           # Private individual names (contacts, employees, citizens, clients)
    "ORG_PRIVATE",      # Confidential/internal orgs, clients, parties, military/unit designators
    "CONTACT",          # Phone numbers, emails, personal handles/WeChat/QQ
    "ID_CREDENTIAL",    # National ID, passport, employee ID, bank card, license plate
    "LOCATION_EXACT",   # Street address, room/building, exact facility coordinates
    "DOC_PROJECT_ID",   # Classified doc serial numbers, security headers, contract IDs, project codenames
    "SECRET_TECH",      # API keys, passwords, tokens, private keys, internal IPs/hostnames/DSNs
    "FINANCIAL_SENS",   # Confidential pricing, bid floor, account balances, salary, unannounced financials
)

# BIOES tag inventory: O + 4 tags per entity type (B, I, E, S)
BIOES_TAGS: tuple[str, ...] = ("O",) + tuple(
    f"{prefix}-{etype}"
    for etype in REDACT_ENTITY_TYPES
    for prefix in ("B", "I", "E", "S")
)
TAG_TO_ID: dict[str, int] = {tag: idx for idx, tag in enumerate(BIOES_TAGS)}
ID_TO_TAG: dict[int, str] = {idx: tag for idx, tag in enumerate(BIOES_TAGS)}


@dataclass(frozen=True)
class RedactSpan:
    """Exact character-level span annotation on canonical UTF-8 text."""

    start: int
    end: int
    label: str
    text: str
    action: str = "REDACT"  # "REDACT" | "KEEP_TARGET" | "NO_MASK"


@dataclass
class RedactSample:
    """One canonical redaction example belonging to either `doc_redaction` or `chat_redaction`."""

    id: str
    dataset_kind: str  # "doc_redaction" | "chat_redaction"
    scenario: str      # e.g. "gov_classified_zh", "contract_zh", "chat_company_research", "chat_code_agent"
    language: str      # "zh" | "en" | "mixed"
    text: str
    spans: list[RedactSpan] = field(default_factory=list)
    notes: str = ""

    @property
    def redact_spans(self) -> list[RedactSpan]:
        return [s for s in self.spans if s.action == "REDACT"]

    @property
    def keep_target_spans(self) -> list[RedactSpan]:
        return [s for s in self.spans if s.action == "KEEP_TARGET"]

    @property
    def no_mask_spans(self) -> list[RedactSpan]:
        return [s for s in self.spans if s.action == "NO_MASK"]


def load_redact_dataset(path: str | Path) -> list[RedactSample]:
    """Load and strictly validate a canonical redaction JSONL dataset."""
    samples: list[RedactSample] = []
    seen_ids: set[str] = set()
    with Path(path).open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue
            obj = json.loads(line)
            sid = obj["id"]
            if sid in seen_ids:
                raise ValueError(f"Line {line_no}: duplicate sample id `{sid}`")
            seen_ids.add(sid)

            text = obj["text"]
            dkind = obj["dataset_kind"]
            if dkind not in ("doc_redaction", "chat_redaction"):
                raise ValueError(f"Line {line_no} ({sid}): invalid dataset_kind `{dkind}`")

            spans: list[RedactSpan] = []
            for sp in obj.get("spans", []):
                st, en = int(sp["start"]), int(sp["end"])
                if not (0 <= st < en <= len(text)):
                    raise ValueError(f"Line {line_no} ({sid}): invalid char span ({st}, {en}) for len={len(text)}")
                actual = text[st:en]
                if sp.get("text") != actual:
                    raise ValueError(
                        f"Line {line_no} ({sid}): span text mismatch at ({st},{en}): "
                        f"expected {sp.get('text')!r}, got {actual!r}"
                    )
                action = sp.get("action", "REDACT")
                if action not in ("REDACT", "KEEP_TARGET", "NO_MASK"):
                    raise ValueError(f"Line {line_no} ({sid}): invalid action `{action}`")
                label = sp["label"]
                if action == "REDACT" and label not in REDACT_ENTITY_TYPES:
                    raise ValueError(f"Line {line_no} ({sid}): unknown REDACT label `{label}`")
                spans.append(RedactSpan(start=st, end=en, label=label, text=actual, action=action))

            # Ensure REDACT spans do not overlap each other
            redact_sorted = sorted((s for s in spans if s.action == "REDACT"), key=lambda x: (x.start, x.end))
            for prev, curr in zip(redact_sorted, redact_sorted[1:]):
                if curr.start < prev.end:
                    raise ValueError(
                        f"Line {line_no} ({sid}): overlapping REDACT spans {prev} and {curr}"
                    )

            samples.append(
                RedactSample(
                    id=sid,
                    dataset_kind=dkind,
                    scenario=obj["scenario"],
                    language=obj["language"],
                    text=text,
                    spans=spans,
                    notes=obj.get("notes", ""),
                )
            )
    return samples


# ---------------------------------------------------------------------------
# BIOES Token Alignment & Constrained Viterbi Decoding (Pure NumPy)
# ---------------------------------------------------------------------------


def build_bioes_transition_mask(num_tags: int = len(BIOES_TAGS)) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(start_ok, trans_ok, end_ok)` boolean masks enforcing strict BIOES grammar.

    Forbidden transitions (assigned -inf in Viterbi):
      - Starting sequence with `I-*` or `E-*`
      - Transitioning `O -> I-*` or `O -> E-*`
      - Transitioning `B-X -> O`, `B-X -> B-*`, `B-X -> S-*`, `B-X -> I-Y` / `E-Y` (X != Y)
      - Transitioning `I-X -> O`, `I-X -> B-*`, `I-X -> S-*`, `I-X -> I-Y` / `E-Y` (X != Y)
      - Transitioning `E-X` / `S-X` -> `I-*` or `E-*`
      - Ending sequence on open `B-*` or `I-*`
    """
    start_ok = np.zeros(num_tags, dtype=bool)
    end_ok = np.zeros(num_tags, dtype=bool)
    trans_ok = np.zeros((num_tags, num_tags), dtype=bool)

    def _split(tag: str) -> tuple[str, str]:
        if tag == "O":
            return "O", ""
        p, t = tag.split("-", 1)
        return p, t

    for i in range(num_tags):
        pi, ti = _split(ID_TO_TAG[i])
        if pi in ("O", "B", "S"):
            start_ok[i] = True
        if pi in ("O", "E", "S"):
            end_ok[i] = True
        for j in range(num_tags):
            pj, tj = _split(ID_TO_TAG[j])
            if pi in ("O", "E", "S"):
                if pj in ("O", "B", "S"):
                    trans_ok[i, j] = True
            elif pi in ("B", "I"):
                if pj in ("I", "E") and ti == tj:
                    trans_ok[i, j] = True

    return start_ok, trans_ok, end_ok


_START_OK, _TRANS_OK, _END_OK = build_bioes_transition_mask()


def spans_to_bioes(
    offsets: list[tuple[int, int]],
    redact_spans: list[RedactSpan],
) -> list[int]:
    """Align exact char-level REDACT spans onto token `(char_start, char_end)` offsets as BIOES IDs."""
    n = len(offsets)
    tag_ids = [0] * n  # Default "O"
    for sp in redact_spans:
        if sp.action != "REDACT":
            continue
        matched = [
            idx
            for idx, (ts, te) in enumerate(offsets)
            if te > ts and ts < sp.end and te > sp.start
        ]
        if not matched:
            continue
        if len(matched) == 1:
            tag_ids[matched[0]] = TAG_TO_ID[f"S-{sp.label}"]
        else:
            tag_ids[matched[0]] = TAG_TO_ID[f"B-{sp.label}"]
            for mid in matched[1:-1]:
                tag_ids[mid] = TAG_TO_ID[f"I-{sp.label}"]
            tag_ids[matched[-1]] = TAG_TO_ID[f"E-{sp.label}"]
    return tag_ids


def bioes_viterbi_decode(logits: np.ndarray) -> list[int]:
    """Exact O(T * K^2) constrained Viterbi decoding over `(T, num_tags)` emissions."""
    if logits.ndim != 2 or logits.shape[1] != len(BIOES_TAGS):
        raise ValueError(f"Expected logits shape (T, {len(BIOES_TAGS)}), got {logits.shape}")
    t_len, k = logits.shape
    if t_len == 0:
        return []

    neg_inf = -1e9
    scores = np.where(_START_OK, logits[0].astype(np.float64), neg_inf)
    backptr = np.zeros((t_len, k), dtype=np.int32)
    trans_pen = np.where(_TRANS_OK, 0.0, neg_inf)

    for t in range(1, t_len):
        # cand[prev, curr] = scores[prev] + trans_pen[prev, curr]
        cand = scores[:, None] + trans_pen
        best_prev = np.argmax(cand, axis=0)
        backptr[t] = best_prev
        scores = cand[best_prev, np.arange(k)] + logits[t].astype(np.float64)

    end_scores = np.where(_END_OK, scores, neg_inf)
    best_last = int(np.argmax(end_scores))
    path = [0] * t_len
    path[-1] = best_last
    for t in range(t_len - 1, 0, -1):
        path[t - 1] = int(backptr[t, path[t]])
    return path


def bioes_to_char_spans(
    tag_ids: list[int],
    offsets: list[tuple[int, int]],
    text: str,
) -> list[RedactSpan]:
    """Convert valid BIOES tag IDs + token offsets back to exact character spans on `text`."""
    spans: list[RedactSpan] = []
    cur_label: str | None = None
    cur_start: int | None = None
    cur_end: int | None = None

    for tid, (ts, te) in zip(tag_ids, offsets):
        if te <= ts:
            continue
        tag = ID_TO_TAG[tid]
        if tag == "O":
            cur_label = cur_start = cur_end = None
            continue
        prefix, label = tag.split("-", 1)
        if prefix == "S":
            spans.append(RedactSpan(start=ts, end=te, label=label, text=text[ts:te], action="REDACT"))
            cur_label = cur_start = cur_end = None
        elif prefix == "B":
            cur_label, cur_start, cur_end = label, ts, te
        elif prefix == "I" and cur_label == label:
            cur_end = te
        elif prefix == "E" and cur_label == label and cur_start is not None:
            spans.append(RedactSpan(start=cur_start, end=te, label=label, text=text[cur_start:te], action="REDACT"))
            cur_label = cur_start = cur_end = None
        else:
            cur_label = cur_start = cur_end = None
    return spans


# ---------------------------------------------------------------------------
# Full-Scenario Redaction Evaluator (Recall, Leakage, KEEP_TARGET & Code FPR)
# ---------------------------------------------------------------------------


def _spans_overlap(a: RedactSpan, b: RedactSpan) -> bool:
    return a.start < b.end and b.start < a.end


def evaluate_redaction_predictions(
    samples: list[RedactSample],
    predictions: dict[str, list[RedactSpan]],
) -> dict[str, Any]:
    """Evaluate exact & overlap REDACT F1, leakage rate, KEEP_TARGET damage, and NO_MASK FPR."""
    exact_tp = exact_fp = exact_fn = 0
    overlap_tp = overlap_fn = 0
    keep_target_total = keep_target_damaged = 0
    no_mask_total = no_mask_false_hits = 0

    for s in samples:
        if s.id not in predictions:
            raise ValueError(f"Missing prediction for sample `{s.id}`")
        preds = predictions[s.id]
        golds = s.redact_spans

        # Exact char-span + label F1
        pred_set = {(p.start, p.end, p.label) for p in preds}
        gold_set = {(g.start, g.end, g.label) for g in golds}
        exact_tp += len(pred_set & gold_set)
        exact_fp += len(pred_set - gold_set)
        exact_fn += len(gold_set - pred_set)

        # Overlap recall (did the sensitive span get covered at all? -> leakage = 1 - overlap_recall)
        for g in golds:
            if any(_spans_overlap(g, p) for p in preds):
                overlap_tp += 1
            else:
                overlap_fn += 1

        # Utility damage: did predictor mistakenly redact a KEEP_TARGET (e.g., query company!)
        for kt in s.keep_target_spans:
            keep_target_total += 1
            if any(_spans_overlap(kt, p) for p in preds):
                keep_target_damaged += 1

        # Code/public-norm false-positive rate on NO_MASK hard negatives
        for nm in s.no_mask_spans:
            no_mask_total += 1
            if any(_spans_overlap(nm, p) for p in preds):
                no_mask_false_hits += 1

    prec = exact_tp / max(exact_tp + exact_fp, 1)
    rec = exact_tp / max(exact_tp + exact_fn, 1)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    ov_rec = overlap_tp / max(overlap_tp + overlap_fn, 1)

    return {
        "total_samples": len(samples),
        "exact_precision": round(prec, 4),
        "exact_recall": round(rec, 4),
        "exact_f1": round(f1, 4),
        "overlap_recall": round(ov_rec, 4),
        "leakage_rate": round(1.0 - ov_rec, 4),
        "keep_target_total": keep_target_total,
        "keep_target_damage_rate": round(keep_target_damaged / max(keep_target_total, 1), 4) if keep_target_total else 0.0,
        "no_mask_total": no_mask_total,
        "no_mask_fpr": round(no_mask_false_hits / max(no_mask_total, 1), 4) if no_mask_total else 0.0,
    }
