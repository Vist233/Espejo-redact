<p align="center"><img src="assets/banner.png" alt="Espejo — 37.8 MB ONNX INT8, 38.94M 参数, macro-F1 0.920, 泄漏 4.7%" width="100%"></p>

<h1 align="center">Espejo（中文）</h1>

<p align="center"><b>面向中文、英文与源代码的召回优先 PII 脱敏模型 —— 单个 38 MB 文件，CPU 离线，无 PyTorch。</b></p>

> 英文版: [README.md](README.md) · 详细使用手册: [USAGE.zh.md](USAGE.zh.md)

**`Espejo`**（前代 [JOSE-Redact v2](https://huggingface.co/zhangyvjing/jose-redact-v2-12l-int8)）是 38.94M 参数的序列标注模型：`multilingual-e5-small` 经无损词表手术（250k → 45k × 384），导出为单个 37.8 MB INT8 ONNX 文件，在**中文、英文与源代码**中定位并遮盖个人敏感信息。CPU 推理只依赖 `onnxruntime` + `tokenizers` + `numpy`。

默认**召回优先工作点**（`o_logit_bias = −0.2`、`min_score = 0.12`，Platt 校准 ECE 0.0625）：宁可多标记一处交给人审，也不放走一个人名、手机号或密钥。

## 核心数字（16 套件 · 7 系统 · 落盘产物核验）

| 指标 | **Espejo (38.9M)** | 最强竞品 |
|---|---:|---:|
| 10 个敏感套件宏平均 F1 | **0.920** | 0.884（JOSE v2） |
| 10 个敏感套件宏平均**泄漏率** ↓ | **4.7%** | 7.4%（JOSE v2）/ 39.5%（非 JOSE 最优） |
| 6 个干净套件每千字符误遮数 ↓ | **4.4** | 21.7（Piiranha 280M） |

**全部 10 个敏感套件上泄漏率均为第一或第二低**（6 个第一、4 个第二）。完整逐套件表格（泄漏 / F1 / 干净集误遮）见 [HF 模型卡](https://huggingface.co/zhangyvjing/espejo-redact-v3-12l-int8)；方法论与逐次运行产物见 [docs/paper-benchmark-record.md](https://github.com/Vist233/espejo/blob/main/docs/paper-benchmark-record.md)。

## 真实 Agent 场景（端到端对照）

真实编码 Agent（SakuraCode + DeepSeek V4.1 Flash），工作区种入金丝雀、本地代理录制全部出站流量（5 任务 × 3 次，R1 checkpoint 实测）：

| 臂 | 出站泄漏率 | 任务成功率 |
|---|---:|---:|
| 无保护 | 75% | 100% |
| Agent 自带脱敏 + 审核 | 77% | 100% |
| **Espejo Shield（规则 + 模型 + 命令守卫 + 审核回求）** | **0%** | **100%** |
| 仅规则层（消融） | 27% | 100% |

Agent 自带脱敏 ≈ 裸奔；模型层补上的正是规则够不着的无固定模式值（中文人名、街道地址）。插件源码与评测框架：**[Vist233/espejo](https://github.com/Vist233/espejo)**。

## 快速开始

```bash
git clone https://github.com/Vist233/jose-redact espejo && cd espejo
./install.sh                        # 从 Hugging Face 下载模型到 models/（sha256 校验）
pip install -r requirements.txt     # onnxruntime, tokenizers, numpy

python espejo.py -t "联系人：沈文博，手机 13910284476，邮箱 shenwb@example-corp.com" --redact
# 联系人：[PERSON]，手机 [CONTACT_PHONE]，邮箱 [CONTACT_EMAIL]
```

## 识别范围

61 个 BIOES 标签 = `O` + 15 类实体 × `B/I/E/S`，受限 Viterbi 解码禁止非法转移。Layer-1 确定性规则（正则 + 校验和 + 熵）先跑，神经层补规则抓不到的部分：`PERSON`（中英文人名）、`ORG_PRIVATE`（非公开公司/客户）、三类联系方式、四类证件/卡号/设备号、`LOCATION_EXACT`（街道级地址）、`DATE_BIRTH`、`MEDICAL`（诊断/用药）、`DOC_PROJECT_ID`（合同/项目编号）、`SECRET_TECH`（密钥/token/DSN/内网 IP）、`FINANCIAL_SENS`（未公开价格/工资）。

两种模式：**`doc`**（合同/日志，激进召回）与 **`chat`**（Agent 对话载荷）。

## 与替代方案对比

| 替代方案 | Espejo 的存在理由 |
|---|---|
| **Microsoft Presidio** | 需要 spaCy（560 MB+）且常要 Docker；Espejo 是一个 37.8 MB 文件加三个 pip 包，把代码标识符训练为负例（干净开源代码误遮 0.12/千字符），原生支持中文 |
| **140M–280M 竞品**（[Horizon](https://huggingface.co/Horizon-Labs/pii-redactor-small)、[CheezOne](https://huggingface.co/CheezOne/pii-detector-cjk-small)、[Piiranha](https://huggingface.co/iiiorg/piiranha-v1-detect-personal-information)） | 60–75% 参数在为散文训练的 250k 多语词表里；Espejo 无损剪枝到 45k，体积小 4–17 倍，宏泄漏 4.7% vs 39.5–68.4%，干净文本过遮少 8–25 倍 |
| **纯正则** | 中文 PII 召回只有 0.571 F1，法律文本 0.000 —— 无固定模式的人名地址天然漏 |

## 常见问题

**需要 PyTorch / GPU 吗？** 不需要，只有 `onnxruntime` + `tokenizers` + `numpy`，CPU 推理。

**代码/日志里的中文人名能抓吗？** 能，这正是神经层的价值（`pii_bench_zh` F1 0.987、泄漏 1.7%；纯正则只有 0.571）。

**`doc` 和 `chat` 模式？** `doc` 面向合同/日志的激进召回；`chat` 面向 Agent/LLM 载荷的对话调优前缀。

**不重训能调精度/召回平衡吗？** 能，`runtime_config.json` 里的 `o_logit_bias`/`min_score` 是运行时旋钮。

## 如实声明

- 逐套件 F1 排名 1–3，并非全榜第一（CheezOne 在 `pii_bench_zh`/`redaction_bench` 略优；`ai4privacy` 是 Piiranha 同分布训练集）。
- `tab_echr_legal`（法律表格）上所有神经模型误遮都高，Espejo 25.8/千字符。
- 召回优先工作点以少量精度换泄漏，`runtime_config.json` 里的两个阈值是运行时旋钮，无需重训。
- License 未定稿；推理代码按现状提供用于评估。

## 链接

- **模型与双语卡片：[huggingface.co/zhangyvjing/espejo-redact-v3-12l-int8](https://huggingface.co/zhangyvjing/espejo-redact-v3-12l-int8)**
- **插件 / 训练管线 / 论文基准记录：[github.com/Vist233/espejo](https://github.com/Vist233/espejo)**
- 前代 v2 仓库保留在线：[jose-redact-v2-12l-int8](https://huggingface.co/zhangyvjing/jose-redact-v2-12l-int8)
