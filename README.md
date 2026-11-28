<p align="center"><img src="assets/banner.png" alt="JOSE-Redact — 40.5 MB, 38.93M params, 0.880 macro-F1, 3.1 ms" width="100%"></p>

<h1 align="center">JOSE-Redact</h1>

<p align="center"><b>One 40 MB file that strips PII out of Chinese, English and source code — on CPU, offline, no PyTorch.</b></p>

<p align="center">
  <a href="https://huggingface.co/zhangyvjing/jose-redact-v2-12l-int8"><img alt="Model on Hugging Face" src="https://img.shields.io/badge/%F0%9F%A4%97%20model-jose--redact--v2--12l--int8-ffce1f"></a>
  <img alt="Parameters" src="https://img.shields.io/badge/parameters-38.93M-blue">
  <img alt="File size" src="https://img.shields.io/badge/ONNX%20INT8-40.5%20MB-success">
  <img alt="Macro F1" src="https://img.shields.io/badge/macro%20F1-0.880%20(9%20suites)-brightgreen">
  <img alt="Latency" src="https://img.shields.io/badge/CPU%20latency-3.1%20ms-orange">
  <img alt="Python" src="https://img.shields.io/badge/python-3.9%2B-informational">
  <img alt="License" src="https://img.shields.io/badge/license-TBD-lightgrey">
</p>

**`JOSE-Redact v2` is a 38.93M-parameter (40.5 MB ONNX INT8) token-classification model that finds and masks personally identifiable information in Chinese, English and source code.** It runs on CPU with `onnxruntime` + `tokenizers` + `numpy` — no PyTorch, no Transformers, no GPU, no Docker.

👉 **Weights & full model card: [huggingface.co/zhangyvjing/jose-redact-v2-12l-int8](https://huggingface.co/zhangyvjing/jose-redact-v2-12l-int8)** · 中文说明: [README.zh.md](README.zh.md)

## Benchmarks

Nine external suites, 2,454 real samples, six models, no blank cells. Metric: label-agnostic span-overlap F1 (higher is better); macro averages the nine suites, scoring `clean_oss_code` as `1 − corrupted_rate`.

| Model (params) | **Macro** | `pii_bench_zh` | `nemotron_pii` | `ai4privacy` | `redaction_bench` | `tab_echr` | Corrupted code |
|---|---:|---:|---:|---:|---:|---:|---:|
| **JOSE-Redact v2 (38.9M)** | **0.880** | 0.979 | **0.955** | 0.803 | 0.633 | **0.864** | **0.0%** |
| `Horizon-Labs/pii-redactor-small` (141M) | 0.847 | 0.992 | 0.915 | 0.832 | 0.656 | 0.672 | 3.3% |
| `CheezOne/pii-detector-cjk-small` (141M) | 0.814 | **0.991** | 0.776 | 0.802 | **0.670** | 0.768 | 6.0% |
| `iiiorg/piiranha-v1` mDeBERTa (278M) | 0.653 | 0.686 | 0.613 | **0.980** | 0.545 | 0.372 | 4.3% |
| Regex-only baseline (Magpie/Sakura style) | 0.395 | 0.571 | 0.160 | 0.184 | 0.185 | 0.000 | 0.0% |

Five first places, one second, three thirds — the only model that does not collapse on any suite. Rivals win where they were trained on the same distribution (`piiranha` on `ai4privacy`: 0.980).

| File size | Parameters | Benchmark | Latency (Apple M3, CPU) |
|---|---|---|---|
| **40.5 MB** single ONNX INT8 file<br>(base model in FP32 is 471 MB) | **38.93M**<br>(rivals: 140M / 278M / 1.5B MoE) | **0.880 macro-F1** on 9 suites / 2,454 samples | **3.1 ms** short Chinese text<br>**132 ms** 2.9k-character document |

## Quick start

```bash
git clone https://github.com/Vist233/jose-redact && cd jose-redact
./install.sh                      # downloads the 40.5 MB model from Hugging Face into models/
pip install onnxruntime tokenizers numpy

./jose-redact -m doc -t "甲方：北京星海科技有限公司，经办人沈文博，手机 13910284476。"
# 甲方：{{ORG_PRIVATE_c6c5d9e3}}，经办人{{PERSON_ebd7a05a}}，手机 {{CONTACT_6217adbd}}。
```

```bash
./jose-redact -m doc -t "Contract XH-2026-0815, signed by Wenbo Shen, phone 13910284476"
./jose-redact -m chat --json -t '{"user":"张三","api_key_env":"OPENAI_KEY"}'   # JSON leaf-only
./jose-redact -m doc -i secret.txt -o out.txt --save-vault vault.json          # keep the mapping
./jose-redact --restore-vault vault.json -i llm_reply.txt -o restored.txt      # put it back
./jose-redact-web --port 8791                                                  # browser UI + REST API
```

As a library:

```python
from src.redact_runtime import JoseRedactOnnxEngine
from src.redact_rules import DeterministicRedactVault

engine = JoseRedactOnnxEngine(
    "models/jose_redact_v2_12L_int8.onnx",
    "models/jose_redact_v2_12L_remapper.json",
    "models/tokenizer.json",
    use_layer1_rules=True, intra_op_threads=4,
)
vault = DeterministicRedactVault()
redacted, spans, _ = engine.redact_text("合同编号 XH-2026-0815，经办人沈文博。", mode="doc", vault=vault)
restored = vault.restore(redacted)
```

## What it detects

33 BIOES tags = `O` + 8 entity types × `B/I/E/S`, decoded with a constrained Viterbi that forbids illegal transitions.

| Label | Covers |
|---|---|
| `PERSON` | Chinese and English personal names |
| `ORG_PRIVATE` | Non-public companies, clients, counterparties, internal teams |
| `CONTACT` | Phone numbers (incl. `139 1028 4476` spacing), emails, IM handles |
| `ID_CREDENTIAL` | National ID, passport, license plate, employee/customer IDs |
| `LOCATION_EXACT` | Street-level / room-level addresses |
| `DOC_PROJECT_ID` | Contract numbers, case numbers, project codenames |
| `SECRET_TECH` | API keys, tokens, passwords, DSNs, private-network IPs |
| `FINANCIAL_SENS` | Unpublished quotes, cost, salaries, balances |

Two modes: **`doc`** (contracts, logs — aggressive recall) and **`chat`** (LLM/agent payloads — keeps the user's *research target* unmasked, e.g. `"research Huawei's filings"` leaves `Huawei` intact, while masking the user's own client, price and secrets).

Placeholders are deterministic HMAC values `{{KIND_8hex}}`: the same entity always maps to the same token (prompt caches stay warm) and `vault.restore()` is lossless.

## Latency

Apple M3, 4 threads, per sample, including layer-1 rules, sliding windows, Viterbi and placeholder substitution:

| Input | Time |
|---|---:|
| Chinese short text, 40–60 chars (mean of 600) | **3.1 ms** |
| Chinese paragraph, ~100 chars | 5–8 ms |
| Clean Python function (mean of 300) | 18.8 ms |
| Enterprise document (mean of 500) | 23.6 ms |
| Messy real-world forms/logs (mean of 74) | 92.3 ms |
| Legal text, ~2.9k chars (mean of 120) | 132.2 ms |

Pure forward pass: `seq=128` 9.8 ms · `seq=256` 22.9 ms · `seq=512` 70.4 ms. Cold start 0.3–0.8 s, resident memory < 100 MB.

## Why not just use…

| Alternative | Why this model exists |
|---|---|
| **Microsoft Presidio** | Needs spaCy (560 MB+) and often Docker; here it is one 40.5 MB file plus three pip packages, and code identifiers are trained as negatives |
| **A 140M–280M PII model** | 60–75% of their parameters are a 250k multilingual vocabulary trained on prose: they corrupt `3.3%–6.0%` of clean GitHub functions and still miss Chinese names. This prunes the vocabulary losslessly to 45k, is ¼ the size, scores higher overall, and corrupts `0/300` |
| **Regex only** | Recall 0.571 on Chinese PII, 0.000 on legal text |

## Files

| Path | What it is |
|---|---|
| `install.sh` | Downloads the model + remapper + tokenizer from Hugging Face into `models/` |
| `jose-redact`, `jose-redact-web` | CLI and web UI wrappers |
| `bin/redact.py`, `bin/redact_web.py` | Their implementations |
| `src/redact_runtime.py` | ONNX session, sliding windows, constrained Viterbi, layer fusion (zero `torch`) |
| `src/redact_rules.py` | Layer-1 deterministic rules, JSON leaf-only walker, HMAC vault |
| `src/redact_schema.py` | BIOES tag set, char-span mapping, evaluator |
| `examples/` | A document and a JSON agent payload with entities that must **not** be masked |
| `USAGE.zh.md` | Detailed usage manual (Chinese) |

Model weights are **not** in this repo — they live on the Hub: [`zhangyvjing/jose-redact-v2-12l-int8`](https://huggingface.co/zhangyvjing/jose-redact-v2-12l-int8).

## Limitations

- **Layer 2, not a standalone solution.** Structured secrets and checksum-validated IDs are handled by the deterministic layer-1 rules that ship with it.
- **Weakest suite `redaction_bench` (0.633, 3rd)**: the messiest real-world non-synthetic forms.
- **Conservative on legal text** (`no_mask_fpr` 0.357): public court names and statute titles can be masked.
- **`chat` mode over-masks the research target** in ~16% of cases.
- **Weak on money**: unpublished prices such as `¥1,960,000` are recalled worse than person names.
- **Adjacent long tokens can hide IDs**: `手机 13910284476，合同编号 XH-2026-0815` drops the contract number (alone it is captured).
- **Latency is a laptop CPU**; on a shared Colab vCPU the same graph is 3–10× slower.

## Citation

```bibtex
@misc{jose-redact-v2,
  title  = {JOSE-Redact v2: Lossless-Vocabulary-Surgery Edge PII Redactor (ZH/EN/Code)},
  author = {zhangyvjing},
  year   = {2026},
  note   = {40.5 MB ONNX INT8, BIOES + constrained Viterbi, 9-suite macro 0.880},
  url    = {https://huggingface.co/zhangyvjing/jose-redact-v2-12l-int8}
}
```

## Links

- 🤗 Model weights & full model card — [zhangyvjing/jose-redact-v2-12l-int8](https://huggingface.co/zhangyvjing/jose-redact-v2-12l-int8)
- 📖 中文模型卡 — [README.zh.md](README.zh.md) · 中文使用手册 — [USAGE.zh.md](USAGE.zh.md)
- 🐛 Issues / feature requests — [GitHub Issues](../../issues)

Built on [`intfloat/multilingual-e5-small`](https://huggingface.co/intfloat/multilingual-e5-small) with a lossless 250k → 45k vocabulary surgery, W8/E8 QAT and ONNX INT8 export.
