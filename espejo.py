#!/usr/bin/env python3
"""Espejo CLI — detect PII spans with the zero-Torch ONNX runtime (CPU only).

    python espejo.py -t "联系人：沈文博，手机 13910284476"
    python espejo.py -f notes.md --redact
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def main() -> None:
    ap = argparse.ArgumentParser(description="Espejo PII detector (onnxruntime + tokenizers + numpy, no Torch)")
    ap.add_argument("-m", "--model-dir", default=str(ROOT / "models"), help="model bundle directory (default: ./models)")
    ap.add_argument("-t", "--text", help="inline text to scan")
    ap.add_argument("-f", "--file", help="read text from a file (utf-8)")
    ap.add_argument("--mode", default="doc", choices=["doc", "chat"], help="prompt prefix mode")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--redact", action="store_true", help="print masked text instead of JSON")
    args = ap.parse_args()

    if args.text is not None:
        text = args.text
    elif args.file:
        text = Path(args.file).read_text(encoding="utf-8")
    else:
        ap.error("provide -t TEXT or -f FILE")

    from jose_v3.runtime import V3OnnxDetector

    t0 = time.perf_counter()
    det = V3OnnxDetector(args.model_dir, threads=args.threads)
    load_ms = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    out = det.detect(text, mode=args.mode)
    infer_ms = (time.perf_counter() - t0) * 1000

    if args.redact:
        buf = text
        for sp in sorted(out["spans"], key=lambda s: -s["start"]):
            buf = buf[: sp["start"]] + f"[{sp['type']}]" + buf[sp["end"] :]
        print(buf)
        return

    out["model_sha256"] = det.model_sha256[:16]
    out["latency_ms"] = {"load": round(load_ms, 1), "infer": round(infer_ms, 1)}
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
