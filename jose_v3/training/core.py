"""JOSE v3 canonical data contract, 15-class (61-tag) BIOES decoder, and split hygiene."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from typing import Any

import numpy as np

# 15 orthogonal maskable PII/secret classes; non-sensitive lookalikes are supervised as O!
TYPES: tuple[str, ...] = (
    "PERSON",
    "ORG_PRIVATE",
    "CONTACT_PHONE",
    "CONTACT_EMAIL",
    "CONTACT_HANDLE",
    "ID_GOV",
    "ID_FINANCIAL",
    "ID_VEHICLE",
    "ID_DEVICE",
    "SECRET_TECH",
    "LOCATION_EXACT",
    "DOC_PROJECT_ID",
    "FINANCIAL_SENS",
    "MEDICAL",
    "DATE_BIRTH",
)

ACTIONS: tuple[str, ...] = ("REDACT", "KEEP_TARGET", "NO_MASK")

# Danger tiers consumed by runtime policy gates (critical=5, high=4, medium=3)
TYPE_DANGER: dict[str, int] = {
    "SECRET_TECH": 5,
    "ID_GOV": 5,
    "ID_FINANCIAL": 5,
    "MEDICAL": 5,
    "PERSON": 4,
    "ORG_PRIVATE": 4,
    "LOCATION_EXACT": 4,
    "CONTACT_PHONE": 4,
    "CONTACT_EMAIL": 4,
    "CONTACT_HANDLE": 4,
    "ID_VEHICLE": 4,
    "FINANCIAL_SENS": 4,
    "DOC_PROJECT_ID": 4,
    "ID_DEVICE": 3,
    "DATE_BIRTH": 3,
}

# Mapping from 15 v3 maskable types back onto legacy v2 8 broad classes
COMMON_V2_MAP: dict[str, str] = {
    "PERSON": "PERSON",
    "ORG_PRIVATE": "ORG_PRIVATE",
    "CONTACT_PHONE": "CONTACT",
    "CONTACT_EMAIL": "CONTACT",
    "CONTACT_HANDLE": "CONTACT",
    "ID_GOV": "ID_CREDENTIAL",
    "ID_FINANCIAL": "ID_CREDENTIAL",
    "ID_VEHICLE": "ID_CREDENTIAL",
    "DATE_BIRTH": "ID_CREDENTIAL",
    "ID_DEVICE": "SECRET_TECH",
    "SECRET_TECH": "SECRET_TECH",
    "LOCATION_EXACT": "LOCATION_EXACT",
    "DOC_PROJECT_ID": "DOC_PROJECT_ID",
    "FINANCIAL_SENS": "FINANCIAL_SENS",
    "MEDICAL": "DOC_PROJECT_ID",
}

BIOES_TAGS: tuple[str, ...] = ("O",) + tuple(
    f"{prefix}-{etype}" for etype in TYPES for prefix in ("B", "I", "E", "S")
)
TAG_TO_ID: dict[str, int] = {tag: idx for idx, tag in enumerate(BIOES_TAGS)}
ID_TO_TAG: dict[int, str] = {idx: tag for idx, tag in enumerate(BIOES_TAGS)}


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def utf16_offset(text: str, index: int) -> int:
    if not 0 <= index <= len(text):
        raise ValueError(f"offset {index} outside text bounds [0, {len(text)}]")
    return len(text[:index].encode("utf-16-le")) // 2


def validate(row: dict[str, Any]) -> dict[str, Any]:
    """Fail loudly on broken supervision instead of silently turning missed annotations into O."""
    for key in ("id", "source", "group_id", "mode", "text", "spans"):
        if key not in row:
            raise ValueError(f"missing {key}")
    if row["mode"] not in ("doc", "chat") or not str(row["text"]).strip():
        raise ValueError("invalid mode or empty document")

    text = row["text"]
    redact_cursor = 0
    for sp in sorted(row["spans"], key=lambda s: (s["start"], s["end"])):
        start, end = sp["start"], sp["end"]
        if not (isinstance(start, int) and isinstance(end, int) and 0 <= start < end <= len(text)):
            raise ValueError("invalid span offsets")
        action = sp.get("action", "REDACT")
        if action not in ACTIONS:
            raise ValueError(f"invalid action: {action}")
        if sp.get("text") != text[start:end]:
            raise ValueError("span text does not match Unicode codepoint offsets")
        if action == "REDACT":
            if start < redact_cursor:
                raise ValueError("overlapping REDACT spans")
            if sp["type"] not in TYPES:
                raise ValueError(f"unmapped REDACT type: {sp['type']}")
            redact_cursor = end
    return row


def load_rows(path) -> list[dict[str, Any]]:
    rows = [validate(json.loads(line)) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("empty dataset or duplicate IDs")
    return rows


def audit_splits(splits: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Verify strict group_id and exact text hash disjointness across splits."""
    seen_groups: dict[str, str] = {}
    seen_text: dict[str, str] = {}
    report: dict[str, Any] = {}
    for split, rows in splits.items():
        types: Counter[str] = Counter()
        actions: Counter[str] = Counter()
        sources: Counter[str] = Counter()
        languages: Counter[str] = Counter()
        neg_subtypes: Counter[str] = Counter()
        type_language: Counter[str] = Counter()
        for r in rows:
            validate(r)
            group = str(r["group_id"])
            digest = text_hash(r["text"].strip())
            for val, seen in ((group, seen_groups), (digest, seen_text)):
                if val in seen and seen[val] != split:
                    raise ValueError(f"cross-split overlap: {split} vs {seen[val]} ({val[:24]})")
                seen[val] = split
            sources[r["source"]] += 1
            lang = r.get("language", "unknown")
            languages[lang] += 1
            for sp in r["spans"]:
                act = sp.get("action", "REDACT")
                actions[act] += 1
                if act == "REDACT":
                    types[sp["type"]] += 1
                    type_language[f"{sp['type']}|{lang}"] += 1
                else:
                    neg_subtypes[f"{sp['type']}|{act}"] += 1
        report[split] = {
            "docs": len(rows),
            "redact_types": dict(types),
            "actions": dict(actions),
            "sources": dict(sources),
            "languages": dict(languages),
            "negative_subtypes": dict(neg_subtypes),
            "type_language": dict(type_language),
        }
    return report


def assert_formal_ready(report: dict[str, Any], split_report: dict[str, Any]) -> None:
    """Block formal training until multi-source public + hard-negative acceptance is complete."""
    if report.get("formal_training_ready") is not True:
        raise ValueError("dataset has not passed formal training acceptance")
    sources = split_report["train"]["sources"]
    if not any(sources.get(s, 0) > 0 for s in ("nemotron", "ai4privacy", "tab")):
        raise ValueError("formal run requires accepted public training sources")
    missing = [t for t in TYPES if split_report["train"]["redact_types"].get(t, 0) == 0]
    if missing:
        raise ValueError(f"missing training supervision for types: {missing}")
    if not report.get("source_manifest"):
        raise ValueError("formal dataset requires pinned source_manifest")


# ---------------------------------------------------------------------------
# Constrained BIOES Viterbi + Length-Invariant Span Confidence + Boundary Clean
# ---------------------------------------------------------------------------


def build_bioes_masks(tags: tuple[str, ...] = BIOES_TAGS) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    k = len(tags)
    start_ok = np.zeros(k, dtype=bool)
    end_ok = np.zeros(k, dtype=bool)
    trans_ok = np.zeros((k, k), dtype=bool)

    def _split(tag: str) -> tuple[str, str]:
        return ("O", "") if tag == "O" else tuple(tag.split("-", 1))  # type: ignore[return-value]

    for i, ti_tag in enumerate(tags):
        pi, ti = _split(ti_tag)
        if pi in ("O", "B", "S"):
            start_ok[i] = True
        if pi in ("O", "E", "S"):
            end_ok[i] = True
        for j, tj_tag in enumerate(tags):
            pj, tj = _split(tj_tag)
            if pi in ("O", "E", "S") and pj in ("O", "B", "S"):
                trans_ok[i, j] = True
            elif pi in ("B", "I") and pj in ("I", "E") and ti == tj:
                trans_ok[i, j] = True
    return start_ok, trans_ok, end_ok


_MASK_CACHE: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}


def get_bioes_masks(num_tags: int = len(BIOES_TAGS)) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if num_tags not in _MASK_CACHE:
        if num_tags != len(BIOES_TAGS):
            raise ValueError(f"unsupported tag count {num_tags}; expected {len(BIOES_TAGS)}")
        _MASK_CACHE[num_tags] = build_bioes_masks(BIOES_TAGS)
    return _MASK_CACHE[num_tags]


def spans_to_bioes_and_neg_mask(
    offsets: list[tuple[int, int]],
    spans: list[dict[str, Any]],
) -> tuple[list[int], list[int]]:
    """Map REDACT spans to 61-class BIOES IDs and NO_MASK/KEEP_TARGET tokens to hard_neg=1."""
    n = len(offsets)
    tag_ids = [0] * n
    hard_neg = [0] * n
    for sp in spans:
        st, en = int(sp["start"]), int(sp["end"])
        matched = [i for i, (ts, te) in enumerate(offsets) if te > ts and ts < en and te > st]
        if not matched:
            continue
        if sp.get("action", "REDACT") != "REDACT":
            for i in matched:
                if tag_ids[i] == 0:
                    hard_neg[i] = 1
            continue
        label = sp["type"]
        if len(matched) == 1:
            tag_ids[matched[0]] = TAG_TO_ID[f"S-{label}"]
        else:
            tag_ids[matched[0]] = TAG_TO_ID[f"B-{label}"]
            for mid in matched[1:-1]:
                tag_ids[mid] = TAG_TO_ID[f"I-{label}"]
            tag_ids[matched[-1]] = TAG_TO_ID[f"E-{label}"]
        for i in matched:
            hard_neg[i] = 0
    return tag_ids, hard_neg


def _clean_span_bounds(text: str, start: int, end: int, kind: str) -> tuple[int, int] | None:
    """Trim stray JSON/CSV delimiters (`"`, `:`, whitespace) and guard word boundaries."""
    strip_chars = " \t\r\n" if kind == "SECRET_TECH" else " \t\r\n\"',;:"
    while start < end and text[start] in strip_chars:
        start += 1
    while end > start and text[end - 1] in strip_chars:
        end -= 1
    if end <= start:
        return None
    # Prevent cutting strictly inside an ASCII snake/alphanumeric token unless surrounded by non-word chars.
    def _is_ascii_ident(ch: str) -> bool:
        return ch.isascii() and (ch.isalnum() or ch == "_")

    if kind not in ("SECRET_TECH", "ID_DEVICE", "DOC_PROJECT_ID"):
        if start > 0 and _is_ascii_ident(text[start - 1]) and _is_ascii_ident(text[start]):
            if end < len(text) and _is_ascii_ident(text[end - 1]) and _is_ascii_ident(text[end]):
                return None
    return start, end


def decode_bioes_spans(
    logits: np.ndarray,
    offsets: list[tuple[int, int]],
    text: str,
    tags: tuple[str, ...] = BIOES_TAGS,
    o_logit_bias: float = 0.0,
    min_score: float = 0.0,
    calibration: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Decode constrained BIOES spans with Viterbi O-bias, calibrated geometric score & trim hygiene."""
    x = np.asarray(logits, dtype=np.float64)
    t_len, k = x.shape
    if t_len == 0 or len(offsets) != t_len:
        return []
    if o_logit_bias != 0.0:
        x = x.copy()
        x[:, 0] += o_logit_bias

    start_ok, trans_ok, end_ok = build_bioes_masks(tags) if tags is not BIOES_TAGS else get_bioes_masks(k)
    neg_inf = -1e9
    scores = np.where(start_ok, x[0], neg_inf)
    trans_pen = np.where(trans_ok, 0.0, neg_inf)
    backptr = np.zeros((t_len, k), dtype=np.int32)
    for t in range(1, t_len):
        cand = scores[:, None] + trans_pen
        best_prev = np.argmax(cand, axis=0)
        backptr[t] = best_prev
        scores = cand[best_prev, np.arange(k)] + x[t]

    best_last = int(np.argmax(np.where(end_ok, scores, neg_inf)))
    path = [0] * t_len
    path[-1] = best_last
    for t in range(t_len - 1, 0, -1):
        path[t - 1] = int(backptr[t, path[t]])

    # Per-token probabilities on original un-biased logits (or biased? Compute on true softmax of un-biased logits!)
    orig = np.asarray(logits, dtype=np.float64)
    shifted = orig - np.max(orig, axis=-1, keepdims=True)
    exp_logits = np.exp(shifted)
    probs = exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)

    spans: list[dict[str, Any]] = []
    cur_label: str | None = None
    cur_start: int | None = None
    tok_probs: list[float] = []

    def _emit(lbl: str, raw_st: int, raw_en: int, p_list: list[float]) -> None:
        cleaned = _clean_span_bounds(text, raw_st, raw_en, lbl)
        if cleaned is None:
            return
        st, en = cleaned
        # Length-invariant geometric mean probability along the Viterbi tag path
        log_mean = sum(math.log(max(1e-6, min(1.0, p))) for p in p_list) / max(1, len(p_list))
        raw_score = math.exp(log_mean)
        if calibration and "scale" in calibration and "bias" in calibration:
            clipped = max(1e-6, min(1.0 - 1e-6, raw_score))
            z = float(calibration["scale"]) * math.log(clipped / (1.0 - clipped)) + float(calibration["bias"])
            conf = 1.0 / (1.0 + math.exp(-max(-700.0, min(700.0, z))))
        else:
            conf = raw_score
        if conf < min_score:
            return
        spans.append(
            {
                "start": st,
                "end": en,
                "type": lbl,
                "text": text[st:en],
                "action": "REDACT",
                "raw_score": raw_score,
                "confidence": conf,
            }
        )

    for idx, (tid, (ts, te)) in enumerate(zip(path, offsets)):
        if te <= ts:
            continue
        tag = tags[tid]
        if tag == "O":
            cur_label = cur_start = None
            tok_probs = []
            continue
        prefix, label = tag.split("-", 1)
        tp = float(probs[idx, tid])
        if prefix == "S":
            _emit(label, ts, te, [tp])
            cur_label = cur_start = None
            tok_probs = []
        elif prefix == "B":
            cur_label, cur_start, tok_probs = label, ts, [tp]
        elif prefix == "I" and cur_label == label:
            tok_probs.append(tp)
        elif prefix == "E" and cur_label == label and cur_start is not None:
            tok_probs.append(tp)
            _emit(label, cur_start, te, tok_probs)
            cur_label = cur_start = None
            tok_probs = []
        else:
            cur_label = cur_start = None
            tok_probs = []
    return spans


def select_nonoverlapping_spans(spans: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deterministic span deduplication: keep higher confidence, then longer coverage, then earlier start."""
    ordered = sorted(
        spans,
        key=lambda s: (-float(s.get("confidence", 1.0)), -(s["end"] - s["start"]), s["start"], s["type"]),
    )
    kept: list[dict[str, Any]] = []
    for sp in ordered:
        if any(a["start"] < sp["end"] and sp["start"] < a["end"] for a in kept):
            continue
        kept.append(sp)
    kept.sort(key=lambda s: (s["start"], s["end"]))
    return kept


def merge_overlapping_spans(spans: list[dict[str, Any]], text: str) -> list[dict[str, Any]]:
    """Privacy-preserving dedup: union every cluster of overlapping spans.

    Unlike `select_nonoverlapping_spans` (kept for exact-match evaluation), no covered character is
    ever dropped, so a high-confidence partial span cannot shrink a full entity and an entity cut at a
    sliding-window boundary is stitched back together. The merged span takes its type and confidence
    from its primary member: Layer-1 hits first, then the longest span, then the most confident.
    `danger_floor` carries the highest danger of any absorbed member.
    """
    def _rank(sp: dict[str, Any]) -> tuple[Any, ...]:
        return (sp.get("source") == "layer1", sp["end"] - sp["start"], float(sp.get("confidence", 1.0)))

    def _danger(sp: dict[str, Any]) -> int:
        return max(TYPE_DANGER.get(sp["type"], 3), int(sp.get("danger_floor", 0)))

    clusters: list[list[dict[str, Any]]] = []
    end = -1
    for sp in sorted(spans, key=lambda s: (s["start"], -s["end"])):
        if clusters and sp["start"] < end:
            clusters[-1].append(sp)
            end = max(end, sp["end"])
        else:
            clusters.append([sp])
            end = sp["end"]

    out: list[dict[str, Any]] = []
    for members in clusters:
        if len(members) == 1:
            out.append(members[0])
            continue
        primary = max(members, key=_rank)
        st = min(m["start"] for m in members)
        en = max(m["end"] for m in members)
        merged = dict(primary)
        merged.update(start=st, end=en, text=text[st:en], danger_floor=max(_danger(m) for m in members))
        out.append(merged)
    return out


def exact_metrics(gold: list[tuple[Any, ...]], pred: list[tuple[Any, ...]]) -> dict[str, Any]:
    g, p = set(gold), set(pred)
    tp = len(g & p)
    fp = len(p - g)
    fn = len(g - p)
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = (2 * prec * rec / max(1e-12, prec + rec)) if (g or p) else None
    return {"tp": tp, "fp": fp, "fn": fn, "precision": prec, "recall": rec, "f1": f1}
