"""Dual-Bench evaluator: Bench 1 (Strict Interception/Leakage) & Bench 2 (Preservation/Low-FPR) + ECE."""

from __future__ import annotations

import math
from typing import Any

from jose_v3.training.core import utf16_offset


def _covered(start: int, end: int, intervals: list[tuple[int, int]]) -> bool:
    cursor = start
    for lo, hi in sorted(intervals):
        if hi <= cursor:
            continue
        if lo > cursor:
            break
        cursor = max(cursor, hi)
        if cursor >= end:
            return True
    return False


def _union(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for lo, hi in sorted(intervals):
        if out and lo <= out[-1][1]:
            out[-1] = (out[-1][0], max(hi, out[-1][1]))
        else:
            out.append((lo, hi))
    return out


def privacy_and_preservation_metrics(
    rows: list[dict[str, Any]],
    predictions: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """Evaluate BOTH interception (Bench 1) and non-damage preservation (Bench 2) cleanly.

    Any partial coverage of a REDACT entity counts as leakage; any overlap with NO_MASK/KEEP_TARGET
    or benign characters counts as damage / false positive.
    """
    sensitive = leaked = 0
    neg_entities = neg_damaged = 0
    keep_target_total = keep_target_damaged = 0
    no_mask_total = no_mask_damaged = 0
    outright_fp = predicted = clean_docs = clean_damaged = 0
    sens_chars = missed_chars = safe_chars = wrongly_masked_chars = 0
    ov_tp = ov_fp = ov_fn = 0

    for r in rows:
        text = r["text"]
        preds = [s for s in predictions[r["id"]] if s.get("action", "REDACT") == "REDACT"]
        intervals = [(int(s["start"]), int(s["end"])) for s in preds]
        predicted += len(preds)

        secrets = [s for s in r["spans"] if s.get("action", "REDACT") == "REDACT"]
        keeps = [s for s in r["spans"] if s.get("action") != "REDACT"]

        gold_u = _union([(int(s["start"]), int(s["end"])) for s in secrets])
        pred_u = _union(intervals)
        g_chars = sum(b - a for a, b in gold_u)
        m_chars = sum(b - a for a, b in pred_u)
        inter = sum(max(0, min(b, d) - max(a, c)) for a, b in gold_u for c, d in pred_u)
        sens_chars += g_chars
        missed_chars += g_chars - inter
        safe_chars += len(text) - g_chars
        wrongly_masked_chars += m_chars - inter

        for s in secrets:
            sensitive += 1
            if not _covered(int(s["start"]), int(s["end"]), intervals):
                leaked += 1

        # Untyped span-overlap precision / recall / F1 (fair cross-taxonomy comparison!)
        hit_gold = [False] * len(secrets)
        for lo, hi in intervals:
            matched_any = False
            for idx, gs in enumerate(secrets):
                if lo < gs["end"] and gs["start"] < hi:
                    hit_gold[idx] = True
                    matched_any = True
            if matched_any:
                ov_tp += 1
            else:
                ov_fp += 1
                outright_fp += 1
        ov_fn += sum(1 for h in hit_gold if not h)

        for sp in keeps:
            neg_entities += 1
            hit = any(lo < sp["end"] and sp["start"] < hi for lo, hi in intervals)
            if hit:
                neg_damaged += 1
            if sp.get("action") == "KEEP_TARGET":
                keep_target_total += 1
                if hit:
                    keep_target_damaged += 1
            else:
                no_mask_total += 1
                if hit:
                    no_mask_damaged += 1

        if not secrets:
            clean_docs += 1
            if preds:
                clean_damaged += 1

    ov_p = ov_tp / max(1, ov_tp + ov_fp)
    ov_r = ov_tp / max(1, ov_tp + ov_fn)
    ov_f1 = (2 * ov_p * ov_r / max(1e-12, ov_p + ov_r)) if (secrets_seen := sensitive > 0 or predicted > 0) else 1.0
    _ = secrets_seen
    return {
        "sensitive_entities": sensitive,
        "strict_entity_leakage_rate": round(leaked / max(1, sensitive), 4) if sensitive else 0.0,
        "untyped_overlap_precision": round(ov_p, 4),
        "untyped_overlap_recall": round(ov_r, 4),
        "untyped_overlap_f1": round(ov_f1, 4) if sensitive else None,
        "sensitive_char_leakage_rate": round(missed_chars / max(1, sens_chars), 4) if sens_chars else 0.0,
        "negative_entities_total": neg_entities,
        "negative_entity_damage_rate": round(neg_damaged / max(1, neg_entities), 4) if neg_entities else 0.0,
        "keep_target_total": keep_target_total,
        "keep_target_damage_rate": round(keep_target_damaged / max(1, keep_target_total), 4) if keep_target_total else 0.0,
        "no_mask_total": no_mask_total,
        "no_mask_fpr": round(no_mask_damaged / max(1, no_mask_total), 4) if no_mask_total else 0.0,
        "clean_documents": clean_docs,
        "clean_document_damage_rate": round(clean_damaged / max(1, clean_docs), 4) if clean_docs else 0.0,
        "outright_false_positive_spans": outright_fp,
        "redacted_predictions": predicted,
        "non_sensitive_chars": safe_chars,
        "wrongly_masked_chars": wrongly_masked_chars,
        "non_sensitive_char_damage_rate": round(wrongly_masked_chars / max(1, safe_chars), 6) if safe_chars else 0.0,
        "fp_per_1k_chars": round(wrongly_masked_chars * 1000.0 / max(1, safe_chars), 4) if safe_chars else 0.0,
    }


def calibration_metrics(probabilities: list[float], correct: list[int], bins: int = 10) -> dict[str, Any]:
    if len(probabilities) != len(correct) or not probabilities:
        raise ValueError("nonempty equal arrays required")
    if bins < 1:
        raise ValueError("positive bin count required")
    buckets: list[list[tuple[float, int]]] = [[] for _ in range(bins)]
    for p, y in zip(probabilities, correct):
        if not math.isfinite(p) or not (0.0 <= p <= 1.0):
            raise ValueError(f"invalid probability: {p}")
        buckets[min(bins - 1, int(p * bins))].append((p, int(y)))
    ece = 0.0
    n = len(correct)
    details = []
    for pair_list in buckets:
        if not pair_list:
            continue
        conf = sum(p for p, _ in pair_list) / len(pair_list)
        acc = sum(y for _, y in pair_list) / len(pair_list)
        ece += (len(pair_list) / n) * abs(conf - acc)
        details.append({"n": len(pair_list), "confidence": round(conf, 4), "accuracy": round(acc, 4)})
    brier = sum((p - y) ** 2 for p, y in zip(probabilities, correct)) / n
    return {"n": n, "ece": round(ece, 4), "brier": round(brier, 4), "bins": details}


def structured_output(
    text: str,
    spans: list[dict[str, Any]],
    calibration: dict[str, Any] | None = None,
    unit: str = "unicode_codepoint",
) -> dict[str, Any]:
    if unit not in ("unicode_codepoint", "utf16"):
        raise ValueError(f"unsupported unit: {unit}")
    out = []
    for sp in spans:
        st, en = int(sp["start"]), int(sp["end"])
        if not (0 <= st < en <= len(text)):
            raise ValueError("invalid span bounds")
        item = {
            "start": utf16_offset(text, st) if unit == "utf16" else st,
            "end": utf16_offset(text, en) if unit == "utf16" else en,
            "type": sp["type"],
            "disposition": "REDACT",
            "confidence": round(float(sp["confidence"]), 4) if calibration and "confidence" in sp else None,
        }
        out.append(item)
    return {
        "schema_version": 3,
        "unit": unit,
        "spans": out,
        "calibration": {"status": "calibrated" if calibration else "uncalibrated"},
    }
