<p align="center"><img src="assets/banner.png" alt="Espejo — 37.8 MB ONNX INT8, 38.94M params, macro-F1 0.920, leakage 4.7%" width="100%"></p>

<h1 align="center">Espejo</h1>

<p align="center"><b>Recall-first PII redaction for Chinese, English and source code — one 38 MB file, CPU, offline, no PyTorch.</b></p>

<p align="center">
  <a href="https://huggingface.co/zhangyvjing/espejo-redact-v3-12l-int8"><img alt="Model on Hugging Face" src="https://img.shields.io/badge/%F0%9F%A4%97%20model-espejo--redact--v3--12l--int8-ffce1f"></a>
  <img alt="Parameters" src="https://img.shields.io/badge/parameters-38.94M-blue">
  <img alt="File size" src="https://img.shields.io/badge/ONNX%20INT8-37.8%20MB-success">
  <img alt="Macro F1" src="https://img.shields.io/badge/macro%20F1-0.920%20(10%20suites)-brightgreen">
  <img alt="Leakage" src="https://img.shields.io/badge/strict--entity%20leakage-4.7%25%20(%231)-red">
  <img alt="Latency" src="https://img.shields.io/badge/CPU%20latency-%7E6%20ms-orange">
  <img alt="Python" src="https://img.shields.io/badge/python-3.9%2B-informational">
  <img alt="License" src="https://img.shields.io/badge/license-TBD-lightgrey">
</p>

**`Espejo`** (successor to JOSE-Redact v2) is a 38.94M-parameter token-classification model — `multilingual-e5-small` with a lossless `45k × 384` vocabulary, exported as a single 37.8 MB INT8 ONNX file — that finds and masks personally identifiable information in **Chinese, English and source code**. It runs on CPU with `onnxruntime` + `tokenizers` + `numpy` only.

It ships at a **recall-first operating point** (`o_logit_bias = −0.2`, `min_score = 0.12`, Platt-calibrated, ECE 0.0625): when in doubt, flag the span for review rather than let a name, phone number or credential leave the machine.

👉 **Weights & full model card: [huggingface.co/zhangyvjing/espejo-redact-v3-12l-int8](https://huggingface.co/zhangyvjing/espejo-redact-v3-12l-int8)** · **Plugin & paper benchmarks: [Vist233/espejo](https://github.com/Vist233/espejo)** · 中文说明: [README.zh.md](README.zh.md) · 使用手册: [USAGE.zh.md](USAGE.zh.md)

## Benchmarks (16 suites · 7 systems · artifact-verified)

Headline:

| | **Espejo (38.9M)** | Best rival |
|---|---:|---:|
| Macro F1, 10 sensitive suites | **0.920** | 0.884 |
| Macro strict-entity **leakage** ↓ | **4.7%** | 7.4% (JOSE v2) / 39.5% (best non-JOSE) |
| Macro false positives per 1k chars, 6 clean suites | **4.4** | 21.7 (Piiranha 280M) |

Strict-entity leakage = share of ground-truth sensitive entities left fully unmasked:

| Suite | **Espejo** | JOSE v2 | Horizon 141M | CheezOne 140M | Piiranha 280M | AstrLink 37M | Regex |
|---|---:|---:|---:|---:|---:|---:|---:|
| `pii_bench_zh` | **1.7%** | 2.1% | 9.7% | 9.8% | 58.5% | 22.6% | 58.0% |
| `nemotron_pii` | 6.2% | **5.5%** | 14.7% | 50.8% | 60.2% | 47.7% | 91.6% |
| `ai4privacy_400k` | **3.2%** | 2.3% | 8.8% | 9.0% | 3.3% | 38.5% | 90.3% |
| `redaction_bench` | 12.9% | **9.5%** | 24.1% | 36.4% | 59.6% | 39.0% | 83.1% |
| `real_user_chaos` | **2.2%** | 6.5% | 42.6% | 47.8% | 81.8% | 48.9% | 61.1% |
| `redact_doc_v1` | **6.2%** | 8.5% | 54.8% | 59.1% | 78.9% | 49.8% | 74.8% |
| `redact_chat_v1` | 4.0% | **1.8%** | 40.9% | 60.0% | 76.4% | 46.7% | 64.4% |
| `positive_in_code` | **11.1%** | 12.2% | 49.2% | 86.7% | 87.6% | 18.8% | 44.4% |
| `structured_secrets_hard` | **0.0%** | 0.5% | 82.6% | 72.0% | 90.9% | 42.2% | 27.2% |
| `colloquial_mixed_pii` | **0.0%** | 25.1% | 67.6% | 72.4% | 86.4% | 46.4% | 92.3% |
| **Macro** | **4.7%** | 7.4% | 39.5% | 50.4% | 68.4% | 40.0% | 68.7% |

**Lowest or second-lowest leakage on every one of the 10 sensitive suites.** Full F1 / clean-suite tables: [model card on the Hub](https://huggingface.co/zhangyvjing/espejo-redact-v3-12l-int8) · methodology & per-run artifacts: [`docs/paper-benchmark-record.md`](https://github.com/Vist233/espejo/blob/main/docs/paper-benchmark-record.md).

## In-the-loop: guarding a real coding agent

Espejo's target deployment is a redaction shield in front of a coding-agent LLM. Real agent sessions (SakuraCode + DeepSeek V4.1 Flash, canary secrets planted in the workspace, outbound traffic recorded by a local proxy, 5 tasks × 3 runs; **R1 checkpoint**):

| Arm | Outbound leak rate | Task success |
|---|---:|---:|
| No protection | 75% | 100% |
| Agent's built-in redaction + review | 77% | 100% |
| **Espejo Shield (rules + model + command guard + reveal-on-review)** | **0%** | **100%** |
| Espejo Shield, rules layer only | 27% | 100% |

The stock agent redaction ≈ no protection; the model layer closes what rules cannot (pattern-less Chinese names, street addresses). Plugin source: **[Vist233/espejo](https://github.com/Vist233/espejo)**.

## Quick start

```bash
git clone https://github.com/Vist233/jose-redact espejo && cd espejo
./install.sh                                   # downloads the model from Hugging Face into models/ (sha256-verified)
pip install -r requirements.txt                # onnxruntime, tokenizers, numpy

python espejo.py -t "Contact: 沈文博, phone 13910284476, email shenwb@example-corp.com" --redact
# Contact: [PERSON], phone [CONTACT_PHONE], email [CONTACT_EMAIL]
```

```bash
python espejo.py -m chat -t "帮我查下这个用户: 周景行, id 110105199003071239" --redact
python espejo.py -f contract.txt                       # JSON spans with offsets + confidence
python espejo.py -t "..." --threads 8                  # more CPU threads
```

## What it detects

61 BIOES tags = `O` + 15 entity types × `B/I/E/S`, decoded with a constrained Viterbi that forbids illegal transitions. Layer-1 deterministic rules (regex + checksums + entropy) run first, the neural layer catches what rules cannot.

| Type | Covers |
|---|---|
| `PERSON` | Chinese and English personal names |
| `ORG_PRIVATE` | Non-public companies, clients, counterparties, internal teams |
| `CONTACT_PHONE` / `CONTACT_EMAIL` / `CONTACT_HANDLE` | Phones (incl. spaced forms), emails (mock example domains excluded in free prose), IM handles |
| `ID_GOV` / `ID_FINANCIAL` / `ID_DEVICE` / `ID_VEHICLE` | National IDs, cards (Luhn), IBAN, device ids, plates |
| `LOCATION_EXACT` | Street-level / room-level addresses |
| `DATE_BIRTH` | Birth dates |
| `MEDICAL` | Diagnoses, medications |
| `DOC_PROJECT_ID` | Contract / case / project identifiers |
| `SECRET_TECH` | API keys, tokens, passwords, DSNs, private-network IPs |
| `FINANCIAL_SENS` | Unpublished quotes, costs, salaries |

Two modes: **`doc`** (contracts, logs — aggressive recall) and **`chat`** (agent dialogue payloads).

## Espejo vs alternatives

| Alternative | Why Espejo exists anyway |
|---|---|
| **Microsoft Presidio** | Needs spaCy (560 MB+) and often Docker; Espejo is one 37.8 MB file plus three pip packages, trains code identifiers as negatives (0.12 FP per 1k chars of clean OSS code) and covers Chinese natively. |
| **A 140M–280M PII model** ([Horizon](https://huggingface.co/Horizon-Labs/pii-redactor-small), [CheezOne](https://huggingface.co/CheezOne/pii-detector-cjk-small), [Piiranha](https://huggingface.co/iiiorg/piiranha-v1-detect-personal-information)) | 60–75% of their parameters sit in a 250k multilingual vocabulary trained on prose; Espejo prunes it losslessly to 45k, is ¼–⅟₁₇ the size, macro-leaks 4.7% vs 39.5–68.4%, and over-masks clean text 8–25× less. |
| **Regex only (Presidio-lite / Magpie-style)** | Recall 0.571 F1 on Chinese PII, 0.000 on legal text — pattern-less names and addresses leak by construction. |

## FAQ

**Does it need PyTorch, Transformers, or a GPU?** No — `onnxruntime` + `tokenizers` + `numpy`, one 37.8 MB INT8 ONNX file, CPU only.

**Does it catch pattern-less values like Chinese names inside code or logs?** Yes; that is what the neural layer is for (`pii_bench_zh` F1 0.987, leakage 1.7%; regex-only: 0.571 F1).

**`doc` vs `chat` mode?** `doc` = aggressive recall for contracts/logs; `chat` = dialogue-tuned prompt prefix for agent/LLM payloads.

**Can I trade recall for precision without retraining?** Yes — `o_logit_bias` / `min_score` in `runtime_config.json` are runtime knobs (shipped at −0.2 / 0.12).

**License?** Not yet finalized; inference code provided as-is for evaluation.

## Honest limitations

- Per-suite F1 is rank 1–3, not sweep-first everywhere (CheezOne edges `pii_bench_zh`/`redaction_bench`; Piiranha dominates its own training distribution `ai4privacy`).
- `tab_echr_legal` false positives are high for every neural model (Espejo 25.8/1k chars; best rival 2.4).
- The recall-first point trades a little precision for leakage — raise `min_score` / lower `o_logit_bias` in `runtime_config.json` for fewer flags, no retraining needed.
- License not yet finalized; inference code provided as-is for evaluation.

## Files

| Path | What |
|---|---|
| `espejo.py` | CLI (detect / `--redact`) |
| `jose_v3/`, `src/` | Zero-Torch Python runtime — the exact code behind the benchmark numbers |
| `install.sh` | sha256-verified model download from the Hub |
| `models/` | (created by `install.sh`) ONNX INT8 + tokenizer + remapper + calibration + config |

## Links

- **Model & full cards (EN/中文): [huggingface.co/zhangyvjing/espejo-redact-v3-12l-int8](https://huggingface.co/zhangyvjing/espejo-redact-v3-12l-int8)**
- **Plugin, training pipeline, paper benchmark record: [github.com/Vist233/espejo](https://github.com/Vist233/espejo)**
- Predecessor: [JOSE-Redact v2](https://huggingface.co/zhangyvjing/jose-redact-v2-12l-int8) (kept online, superseded)
