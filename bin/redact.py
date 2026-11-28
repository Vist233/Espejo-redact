#!/usr/bin/env python3
"""Zero-Torch CLI for JOSE-Redact v2 (39 MB ONNX INT8, local CPU).

Examples:
  # 1. Interactive playground (switch between /doc and /chat on the fly)
  python scripts/redact_cli.py

  # 2. One-shot text redaction (doc or chat mode)
  python scripts/redact_cli.py -m doc -t "甲方：北京星海科技，经办人沈文博，手机 139 1028 4476"
  python scripts/redact_cli.py -m chat -t "帮我调研华为的财务报告，结果发到 alice@corp.io，key是 sk-proj-abc12345678901234567890"

  # 3. Pipe from stdin
  echo "联系人张明，身份证 11010519900307231X" | python scripts/redact_cli.py -m doc

  # 4. File redaction + save reversible vault, then restore LLM output
  python scripts/redact_cli.py -m doc -i secret.txt -o redacted.txt --save-vault vault.json
  python scripts/redact_cli.py --restore-vault vault.json -i llm_reply.txt -o restored.txt

  # 5. JSON payload redaction (0% JSON syntax breakage)
  python scripts/redact_cli.py -m chat --json -t '{"user": "张三", "query": "调研NVIDIA", "email": "z@acme.cn"}'
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.redact_rules import DeterministicRedactVault
from src.redact_runtime import JoseRedactOnnxEngine

DEFAULT_MODEL_DIR = ROOT / "models"


def load_engine(
    model_dir: Path,
    use_rules: bool = True,
    threads: int = 4,
) -> JoseRedactOnnxEngine:
    onnx_path = model_dir / "jose_redact_v2_12L_int8.onnx"
    remapper_path = model_dir / "jose_redact_v2_12L_remapper.json"
    tok_path = model_dir / "tokenizer.json"
    for p in (onnx_path, remapper_path, tok_path):
        if not p.exists():
            raise FileNotFoundError(f"Missing model artifact: {p}")
    return JoseRedactOnnxEngine(
        onnx_path=onnx_path,
        remapper_path=remapper_path,
        tokenizer_json_path=tok_path,
        use_layer1_rules=use_rules,
        intra_op_threads=threads,
    )


def restore_from_vault_file(vault_path: Path, text: str) -> str:
    mapping: dict[str, str] = json.loads(vault_path.read_text(encoding="utf-8"))
    out = text
    for ph, raw in mapping.items():
        if ph in out:
            out = out.replace(ph, raw)
    return out


def save_vault_file(vault_path: Path, vault: DeterministicRedactVault) -> None:
    vault_path.write_text(
        json.dumps(vault._placeholder_to_raw, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def run_once(
    engine: JoseRedactOnnxEngine,
    text: str,
    mode: str,
    is_json: bool,
    vault: DeterministicRedactVault,
) -> tuple[str, list, float]:
    t0 = time.perf_counter()
    if is_json:
        redacted, _ = engine.redact_json(text, mode=mode, vault=vault)
        spans = []
    else:
        redacted, spans, _ = engine.redact_text(text, mode=mode, vault=vault)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return redacted, spans, dt_ms


def run_interactive(engine: JoseRedactOnnxEngine, init_mode: str) -> None:
    mode = init_mode
    vault = DeterministicRedactVault()
    print(f"JOSE-Redact v2 ready (mode={mode}). Commands: /doc, /chat, /json <str>, /restore <str>, /vault, /clear, /quit")
    while True:
        try:
            line = input(f"[{mode.upper()}]> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line in ("/quit", "/exit", "/q"):
            break
        if line == "/doc":
            mode = "doc"
            print("Switched to [DOC] mode (document redaction).")
            continue
        if line == "/chat":
            mode = "chat"
            print("Switched to [CHAT] mode (dialogue/agent intent-preserving redaction).")
            continue
        if line == "/clear":
            vault = DeterministicRedactVault()
            print("Session vault cleared.")
            continue
        if line == "/vault":
            print(json.dumps(vault._placeholder_to_raw, ensure_ascii=False, indent=2))
            continue
        if line.startswith("/restore "):
            print("Restored:", vault.restore(line[len("/restore "):]))
            continue
        if line.startswith("/json "):
            payload = line[len("/json "):]
            try:
                redacted, _, dt_ms = run_once(engine, payload, mode, is_json=True, vault=vault)
                print(f"Redacted ({dt_ms:.1f} ms): {redacted}")
            except json.JSONDecodeError as e:
                print(f"Invalid JSON: {e}")
            continue

        redacted, spans, dt_ms = run_once(engine, line, mode, is_json=False, vault=vault)
        print(f"Redacted ({dt_ms:.1f} ms): {redacted}")
        if spans:
            items = ", ".join(f"{sp.label}='{sp.text}'" for sp in spans)
            print(f"Spans ({len(spans)}): {items}")
        else:
            print("Spans (0): <none>")


def main() -> int:
    parser = argparse.ArgumentParser(description="JOSE-Redact v2 Zero-Torch Local CPU CLI")
    parser.add_argument("-m", "--mode", choices=["doc", "chat"], default="doc", help="Redaction mode: doc or chat")
    parser.add_argument("-t", "--text", type=str, default=None, help="Direct input text to redact")
    parser.add_argument("-i", "--input", type=Path, default=None, help="Input file path (UTF-8 text or JSON)")
    parser.add_argument("-o", "--output", type=Path, default=None, help="Output file path (default: stdout)")
    parser.add_argument("--json", action="store_true", help="Treat input as JSON and redact leaf strings only")
    parser.add_argument("--spans", action="store_true", help="Print detected spans and latency to stderr")
    parser.add_argument("--save-vault", type=Path, default=None, help="Save placeholder->raw mapping JSON for restoration")
    parser.add_argument("--restore-vault", type=Path, default=None, help="Restore placeholders using a saved vault JSON (skips model load)")
    parser.add_argument("--no-rules", action="store_true", help="Disable Layer-1 deterministic regex rules")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR, help="Directory with ONNX, remapper, tokenizer.json")
    parser.add_argument("--threads", type=int, default=4, help="ONNX Runtime CPU intra-op threads")
    parser.add_argument("--interactive", action="store_true", help="Start interactive REPL")
    args = parser.parse_args()

    # Fast path: restore only (no model needed)
    if args.restore_vault is not None:
        if args.text is not None:
            raw_in = args.text
        elif args.input is not None:
            raw_in = args.input.read_text(encoding="utf-8")
        else:
            raw_in = sys.stdin.read()
        restored = restore_from_vault_file(args.restore_vault, raw_in)
        if args.output is not None:
            args.output.write_text(restored, encoding="utf-8")
        else:
            sys.stdout.write(restored)
            if restored and not restored.endswith("\n"):
                sys.stdout.write("\n")
        return 0

    t_load = time.perf_counter()
    engine = load_engine(args.model_dir, use_rules=not args.no_rules, threads=args.threads)
    load_ms = (time.perf_counter() - t_load) * 1000.0

    if args.interactive or (args.text is None and args.input is None and sys.stdin.isatty()):
        print(f"Loaded JOSE-Redact v2 ONNX INT8 in {load_ms:.0f} ms (CPU, zero Torch).", file=sys.stderr)
        run_interactive(engine, args.mode)
        return 0

    if args.text is not None:
        text = args.text
    elif args.input is not None:
        text = args.input.read_text(encoding="utf-8")
    else:
        text = sys.stdin.read()

    vault = DeterministicRedactVault()
    redacted, spans, dt_ms = run_once(engine, text, args.mode, args.json, vault)

    if args.save_vault is not None:
        save_vault_file(args.save_vault, vault)

    if args.output is not None:
        args.output.write_text(redacted, encoding="utf-8")
    else:
        sys.stdout.write(redacted)
        if redacted and not redacted.endswith("\n"):
            sys.stdout.write("\n")

    if args.spans:
        print(f"[JOSE-Redact v2] mode={args.mode} load={load_ms:.0f}ms infer={dt_ms:.1f}ms spans={len(spans)}", file=sys.stderr)
        for sp in spans:
            print(f"  - {sp.label} [{sp.start}:{sp.end}] {sp.text!r} -> {vault.placeholder_for(sp.label, sp.text)}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
