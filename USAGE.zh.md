# JOSE-Redact 端侧脱敏模型（离线自包含包）

> 一套可以直接扔进任何机器、不依赖 PyTorch / transformers / Docker 的中英 PII 脱敏工具。
> 模型：`jose_redact_v2_12L_int8.onnx`（12 层 H=384，38.9M 参数，ONNX INT8 **40.5 MB**）
> 依赖只有 3 个：`numpy` / `onnxruntime` / `tokenizers`（纯 Rust 分词器）

---

## 1. 它是什么

**Layer-1 确定性规则** + **Layer-2 神经序列标注（BIOES + 受限 Viterbi）** 的两级脱敏：

| 层 | 处理对象 | 手段 | 速度 |
| --- | --- | --- | --- |
| Layer-1 | `sk-*`/JWT/PEM/AWS/GitHub token、中国身份证（GB 11643 校验位）、手机号、邮箱（排除 `example.com` 等占位域）、银行卡（Luhn）、IBAN、美国 SSN、RFC1918 内网 IP | 正则 + 校验和 + 信息熵 | `<0.2 ms` |
| Layer-2 | 中文姓名、公司/甲方名称、精确地址、合同编号、口语凭据、未公开报价等无语境的 PII | ONNX INT8 双向编码器逐 token 分类 | `~3–20 ms`（短载荷）|

输出统一是**确定性 HMAC 占位符** `{{KIND_8hex}}`：

- 同一个实体在任何位置都得到同一个占位符 → 多轮对话里上游 LLM 的 **Prompt Cache 不会被打穿**；
- 占位符可 100% 无损还原（`--save-vault` 存映射，`--restore-vault` 把 LLM 回复还原成人话）；
- JSON 只扫**字符串值**，绝不碰语法括号和键名 → **JSON 破坏率 0%**。

### 实测指标（`results/redact/v2/redact_v2_metrics.json`，脱敏基准 80+80 条）

| 基准 | exact F1 | span-overlap F1 | 泄漏率 ↓ | 无 PII 文本误报率 ↓ |
| --- | ---: | ---: | ---: | ---: |
| `redact_doc_v1`（公文/合同） | 0.823 | 0.938 | 3.5% | 3.2% |
| `redact_chat_v1`（Agent 对话） | 0.822 | — | 0.4% | 2.4% |

单样本端到端延迟（**Apple M3 / 4 线程 / 含 Layer-1 + 滑窗 + Viterbi + 占位符**）：短中文 40–60 字 **~3 ms**，中文小作文 ~100 字 **~5–8 ms**，企业长文档（~2.9k 字）**~130 ms**，最脏的 `redaction_bench` 表单 **~92 ms**。冷启动加载 0.3–0.8 s，常驻内存 < 100 MB。拆开看：ONNX 前向占 ~95%，Python 后处理合计只有 ~3.6 ms。

> ⚠️ **别引用 `mega_ood_eval.json` 里那一列延迟**：它是两次不同会话拼接的（`--models` 默认不含 v2，v2 是另一次运行合并进旧 JSON 的），比本机实测高 10–16 倍。正确数字见本页 §4 的延迟表，以及英文卡片的 Latency 一节（分数与本机全量重跑完全一致）。

---

## 2. 目录结构

```
jose-redact/
├── README.md                  本文件
├── requirements.txt           3 个依赖
├── setup.sh                   一键建 .venv 装依赖
├── jose-redact                CLI 启动器
├── jose-redact-web            网页版启动器
├── models/
│   ├── jose_redact_v2_12L_int8.onnx      40.5 MB 权重
│   ├── jose_redact_v2_12L_remapper.json  词表手术 id 重映射（45k 词表）
│   └── tokenizer.json                    纯 Rust 分词器（17 MB）
├── src/                       零 torch 推理内核
│   ├── redact_rules.py        Layer-1 规则 + JSON 叶子扫描 + HMAC 占位符
│   ├── redact_runtime.py      ONNX + 受限 Viterbi + 两层级联
│   ├── redact_schema.py       BIOES 标签、字符跨度还原、评测器
│   └── vocab_remapper.py      45k 词表 remap
├── bin/
│   ├── redact.py              CLI 实现
│   └── redact_web.py          本地网页 UI（内置 REST API）
└── examples/
    ├── sample_doc.txt         公文/合同样例
    └── sample_chat.json       Agent JSON 载荷样例（含必须不脱敏的硬负例）
```

---

## 3. 装（只做一次）

```bash
cd ~/Desktop/jose-redact
./setup.sh          # 建 .venv，装 numpy / onnxruntime / tokenizers
```

> **从 Hugging Face 下载的副本**（`hf download zhangyvjing/jose-redact-v2-12l-int8`）拿不到可执行位，先 `chmod +x setup.sh jose-redact jose-redact-web` 再用；不想 chmod 就统一加 `bash` 前缀（`bash setup.sh`、`bash jose-redact -m doc -t "..."`）。

不想建 venv、机器上的 python3 已装这 3 个包，就不用跑 setup：启动器会直接回落到 `python3`。

---

## 4. 用法

### 4.1 交互式（最快上手）

```bash
./jose-redact
[DOC]> 甲方：北京星海科技，经办人沈文博，手机 13910284476
```

交互内命令：`/doc` `/chat` 切模式 · `/json {...}` 按 JSON 处理 · `/restore <文本>` 还原 · `/vault` 看映射 · `/clear` 清空 · `/q` 退出。

### 4.2 单次文本

```bash
./jose-redact -m doc  -t "甲方：北京星海科技，经办人沈文博，手机 13910284476，邮箱 shen@xinghai.cn"
./jose-redact -m chat -t "调研华为财报，结果发 alice@corp.io，key 是 sk-proj-abc12345678901234567890"
echo "联系人张明，身份证 11010519900307231X" | ./jose-redact -m doc
```

`--spans` 会把每个实体、字符起止偏移、占位符打到 stderr，方便排查漏报/误杀。

### 4.3 doc vs chat 模式

- **doc**：文档/合同/邮件。倾向多抓（姓名、公司、地址、编号）。
- **chat**：Agent 对话/工具调用。保留用户的**查询目标**（如"华为""NVIDIA"）不动，只脱敏联系人信息，避免把研究对象也抹掉。实测 KEEP_TARGET 损伤率 16%。

### 4.4 文件 + 可逆保险库

```bash
# 脱敏，同时把 占位符→原文 存进 vault.json
./jose-redact -m doc -i examples/sample_doc.txt -o /tmp/redacted.txt --save-vault /tmp/vault.json

# 把 LLM 的回复按 vault 还原
./jose-redact --restore-vault /tmp/vault.json -t "结论文档已发送给 {{PERSON_ebd7a05a}}"
```

`--restore-vault` 不加载模型，纯字符串替换，毫秒级。**vault.json 含原文，别提交进仓库**。

### 4.5 JSON / SSE 载荷

```bash
./jose-redact -m chat --json -i examples/sample_chat.json
```

只处理字符串值，`Authorization` 这类键的值会被脱敏，但 `example_token`、`api_key_env`、`test@example.com`、`127.0.0.1`、`John Doe` 这类代码/文档占位符**必须保持原样**（这是本模型专门训练过的硬负例）。

### 4.6 网页版（左右对照，能看 span 高亮）

```bash
./jose-redact-web --port 8765      # 然后开 http://127.0.0.1:8765
```

附带 REST 接口，可直接接到自己的工具里：

```bash
curl -s -X POST http://127.0.0.1:8765/api/redact \
  -H 'Content-Type: application/json' \
  -d '{"text":"联系人张明，手机 13910284476","mode":"doc"}'
```

返回 `{"redacted": "...", "spans":[{start,end,label,text,placeholder}], "elapsed_ms": ..., "vault": {...}}`。
非本机监听时加 `--auth-pass 密码`（HTTP Basic）与 `--rate-limit`。

### 4.7 当作库调用

```python
import sys; sys.path.insert(0, "/path/to/jose-redact")
from src.redact_runtime import JoseRedactOnnxEngine
from src.redact_rules import DeterministicRedactVault

engine = JoseRedactOnnxEngine(
    onnx_path="models/jose_redact_v2_12L_int8.onnx",
    remapper_path="models/jose_redact_v2_12L_remapper.json",
    tokenizer_json_path="models/tokenizer.json",
    use_layer1_rules=True,
)
vault = DeterministicRedactVault()
redacted, spans, ms = engine.redact_text(text, mode="doc", vault=vault)
restored = vault.restore(redacted)
```

---

## 5. 实体类型（占位符的 KIND）

| KIND | 含义 |
| --- | --- |
| `PERSON` | 自然人姓名（联系人/员工/客户） |
| `ORG_PRIVATE` | 非公开组织：甲方、客户、涉密单位 |
| `CONTACT` | 电话、邮箱、微信/QQ 等个人联系方式 |
| `ID_CREDENTIAL` | 身份证、护照、工号、银行卡、车牌 |
| `LOCATION_EXACT` | 精确地址、楼栋房号、设施坐标 |
| `DOC_PROJECT_ID` | 合同号、密级编号、项目代号 |
| `SECRET_TECH` | API key、口令、token、私钥、内网 IP/主机名/DSN |
| `FINANCIAL_SENS` | 未公开报价、底价、账户余额、薪资 |

---

## 6. 已知限制（别踩）

1. **数字类金额偏保守**：`¥1,960,000` 这种未公开底价常漏抓（`FINANCIAL_SENS` 召回弱于人名词条）。要堵这类，前置一层自己的正则/关键词规则再交给模型。
2. **超长文本按 508 token 窗口重叠切分**，窗口边界上的实体偶有切裂，长文档建议按段落切好再送。
3. **chat 模式会保留 KEEP_TARGET**，若你把"研究目标公司"也当隐私，请用 doc 模式或用规则兜底。
4. 模型是**中英 + 代码**训练口径，其它语种（日/韩/俄）未验证。
5. 这是 Layer-2 神经层，**不替代**确定性正则层；关掉 `--no-rules` 只在调试时用。
6. **结构化编号会受邻近长串干扰**：`手机 13910284476，合同编号 XH-2026-0815` 里的合同号会漏（单独出现 `合同编号 XH-2026-0815` 能正确抓）。合同号/案号/工号建议前置一条自己的正则。

---

## 7. 训练与评测细节

完整训练配方（词表手术 / QAT / 数据配比 / 零泄漏审计）、9 套件 Bench 构造、6 模型 × 9 套件矩阵与已知短板，见作者本地包内的 `docs/TRAINING-AND-BENCH.md`（内部文档，未随本仓库发布）。

## 8. 溯源

- 源项目：`semantic-locator`（JOSE：Search + Redact 双模型，私有仓库）
- 技术简报：`local_notes/06-factual-brief-search-and-redact.md`（私有）
- 训练/评测记录：`results/redact/v2/redact_v2_metrics.json`（私有）
- 权重来源：`results/final_models/v2/`（另有两个旧版 `jose_redact_12L_int8.onnx`、`jose_redact_6L_pruned_int8.onnx`，本包未收录）
