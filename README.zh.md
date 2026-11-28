<p align="center"><img src="assets/banner.png" alt="JOSE-Redact — 40.5 MB / 38.93M 参数 / 宏均 0.880 / 3.1 ms" width="100%"></p>

<h1 align="center">JOSE-Redact</h1>

<p align="center"><b>一个 40 MB 的文件，把中文、英文和源代码里的 PII 全部抠掉 —— 纯 CPU、纯离线、不要 PyTorch。</b></p>

<p align="center">
  <a href="https://huggingface.co/zhangyvjing/jose-redact-v2-12l-int8"><img alt="Model on Hugging Face" src="https://img.shields.io/badge/%F0%9F%A4%97%20%E6%A8%A1%E5%9E%8B-jose--redact--v2--12l--int8-ffce1f"></a>
  <img alt="Parameters" src="https://img.shields.io/badge/%E5%8F%82%E6%95%B0%E9%87%8F-38.93M-blue">
  <img alt="File size" src="https://img.shields.io/badge/ONNX%20INT8-40.5%20MB-success">
  <img alt="Macro F1" src="https://img.shields.io/badge/%E5%AE%8F%E5%9D%87F1-0.880%20(9%E5%A5%97)-brightgreen">
  <img alt="Latency" src="https://img.shields.io/badge/CPU%E5%BB%B6%E8%BF%9F-3.1%20ms-orange">
  <img alt="License" src="https://img.shields.io/badge/%E8%AE%B8%E5%8F%AF-%E5%BE%85%E5%AE%9A-lightgrey">
</p>

**`JOSE-Redact v2` 是一个 38.93M 参数（ONNX INT8 单文件 40.5 MB）的序列标注模型，用于识别并脱敏中文、英文与源代码中的个人身份信息。** 纯 CPU 运行，只依赖 `onnxruntime` + `tokenizers` + `numpy` —— 不需要 PyTorch、Transformers、GPU 或 Docker。

👉 **模型权重与完整模型卡：[huggingface.co/zhangyvjing/jose-redact-v2-12l-int8](https://huggingface.co/zhangyvjing/jose-redact-v2-12l-int8)** · English: [README.md](README.md)

## 指标

9 个外部套件、2,454 个真实样本、6 个模型零空白格横评（span-overlap F1，越高越好；宏均把 `clean_oss_code` 记作 `1 − 被改坏率`）：

| 模型（参数量） | **宏均** | `pii_bench_zh` | `nemotron_pii` | `ai4privacy` | `redaction_bench` | `tab_echr` | 代码误伤 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **JOSE-Redact v2（38.9M）** | **0.880** | 0.979 | **0.955** | 0.803 | 0.633 | **0.864** | **0.0%** |
| `Horizon-Labs/pii-redactor-small`（141M） | 0.847 | 0.992 | 0.915 | 0.832 | 0.656 | 0.672 | 3.3% |
| `CheezOne/pii-detector-cjk-small`（141M） | 0.814 | **0.991** | 0.776 | 0.802 | **0.670** | 0.768 | 6.0% |
| `iiiorg/piiranha-v1`（278M） | 0.653 | 0.686 | 0.613 | **0.980** | 0.545 | 0.372 | 4.3% |
| 纯正则基线（Magpie/Sakura 风格） | 0.395 | 0.571 | 0.160 | 0.184 | 0.185 | 0.000 | 0.0% |

| 文件小 | 参数少 | 指标好 | 速度快（Apple M3 CPU） |
|---|---|---|---|
| **40.5 MB** 单文件 ONNX INT8<br>（底座 FP32 是 471 MB） | **38.93M**<br>（竞品 140M / 278M / 1.5B MoE） | 9 套件 2,454 样本宏均 **0.880** | 中文短文本 **3.1 ms**<br>2.9k 字长文 **132 ms** |

## 快速开始

```bash
git clone https://github.com/Vist233/jose-redact && cd jose-redact
./install.sh                      # 从 Hugging Face 拉取 40.5 MB 模型到 models/
pip install onnxruntime tokenizers numpy

./jose-redact -m doc -t "甲方：北京星海科技有限公司，经办人沈文博，手机 13910284476。"
# 甲方：{{ORG_PRIVATE_c6c5d9e3}}，经办人{{PERSON_ebd7a05a}}，手机 {{CONTACT_6217adbd}}。

./jose-redact-web --port 8791     # 浏览器 UI + REST API
```

## 检测的实体

33 个 BIOES 标签 = `O` + 8 类实体 × `B/I/E/S`，用受限 Viterbi 解码。

`PERSON` 人名 · `ORG_PRIVATE` 非公开公司/客户/甲方 · `CONTACT` 手机/邮箱/IM · `ID_CREDENTIAL` 证件/车牌/工号 · `LOCATION_EXACT` 精确地址 · `DOC_PROJECT_ID` 合同号/案号/项目代号 · `SECRET_TECH` 密钥/令牌/密码/内网 IP · `FINANCIAL_SENS` 未公开报价/成本/薪资。

两种模式：**`doc`**（公文、合同、日志，倾向多抓）与 **`chat`**（LLM/Agent 载荷，保留用户查询目标，如"调研**华为**财报"里 `华为` 不脱敏）。

占位符是确定性 HMAC `{{KIND_8hex}}`：同一实体永远同一占位符（保 Prompt Cache），`vault.restore()` 可无损还原。

## 延迟

Apple M3、4 线程、单样本，含 Layer-1 规则 + 滑窗 + Viterbi + 占位符替换：中文短文本 **3.1 ms** · 企业文档 23.6 ms · 法律长文 2.9k 字 132.2 ms。纯前向 `seq=128` 9.8 ms。冷启动 0.3–0.8 s，常驻内存 < 100 MB。

## 仓库文件

| 路径 | 说明 |
|---|---|
| `install.sh` | 从 Hugging Face 下载模型 + remapper + tokenizer 到 `models/` |
| `jose-redact`, `jose-redact-web` | CLI 与网页 UI |
| `bin/`, `src/` | 实现（`src/redact_runtime.py` 是 ONNX 会话/滑窗/Viterbi，零 torch） |
| `examples/` | 公文样例 + Agent JSON 载荷（含必须保留的硬负例） |
| `USAGE.zh.md` | 完整中文使用手册 |

权重**不在本仓库**，在 Hub：[`zhangyvjing/jose-redact-v2-12l-int8`](https://huggingface.co/zhangyvjing/jose-redact-v2-12l-int8)。

## 已知限制

- **定位是 Layer-2**，结构化密钥依赖内置 Layer-1 规则。
- 最弱套件 `redaction_bench` 0.633（#3）。
- 法律文本公开/非公开判别偏保守（`no_mask_fpr` 0.357）。
- `chat` 模式约 16% 查询目标被误遮。
- 金额类（`¥1,960,000`）召回弱于人名。
- `手机 13910284476，合同编号 XH-2026-0815` 里合同号会漏。
- 延迟是笔记本 CPU 口径。

## 引用

```bibtex
@misc{jose-redact-v2,
  title  = {JOSE-Redact v2: Lossless-Vocabulary-Surgery Edge PII Redactor (ZH/EN/Code)},
  author = {zhangyvjing},
  year   = {2026},
  note   = {40.5 MB ONNX INT8, BIOES + constrained Viterbi, 9-suite macro 0.880},
  url    = {https://huggingface.co/zhangyvjing/jose-redact-v2-12l-int8}
}
```

## 链接

- 🤗 模型权重与完整模型卡 — [zhangyvjing/jose-redact-v2-12l-int8](https://huggingface.co/zhangyvjing/jose-redact-v2-12l-int8)
- 📖 English README — [README.md](README.md) · 使用手册 — [USAGE.zh.md](USAGE.zh.md)
- 🐛 问题与需求 — [Issues](../../issues)

底座 [`intfloat/multilingual-e5-small`](https://huggingface.co/intfloat/multilingual-e5-small)，词表无损手术 250k → 45k，W8/E8 QAT 后导出 ONNX INT8。
