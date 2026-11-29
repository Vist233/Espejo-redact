# Espejo 使用手册（中文）

> 离线自包含的端侧 PII 检测工具：不依赖 PyTorch / transformers / Docker。
> 模型：`models/model.int8.onnx`（12 层 H=384，38.94M 参数，INT8 ONNX **37.8 MB**）
> 依赖只有 3 个：`numpy` / `onnxruntime` / `tokenizers`
> 英文版卡片见 [README.md](README.md)。

---

## 1. 安装

```bash
./install.sh                      # 下载 7 个模型文件到 models/（带 sha256 校验）
pip install -r requirements.txt   # onnxruntime>=1.17  tokenizers>=0.20  numpy>=1.26
```

或直接从 Hugging Face 拉整个包（含运行时）：

```bash
hf download zhangyvjing/espejo-redact-v3-12l-int8 --local-dir espejo
cd espejo && python espejo.py -t "..."
```

冷启动约 0.8 s（含分词器与 ONNX 会话），短文本单次推理约 6–10 ms（Apple M3，4 线程）。

## 2. 它是什么

**Layer-1 确定性规则 + Layer-2 神经序列标注（BIOES + 受限 Viterbi）** 两级检测：

| 层 | 处理对象 | 手段 |
| --- | --- | --- |
| Layer-1 | API token、JWT、PEM、中国身份证、手机号、邮箱、银行卡（Luhn）、IBAN、美国 SSN、内网 IP 等 | 正则 + 校验和 |
| Layer-2 | 中文姓名、非公开机构名、街道地址、出生日期、医疗信息、口语化凭据等无固定模式的值 | ONNX INT8 逐 token 分类 |

- 输出 = 字符偏移 + 15 类实体类型 + 置信度（Platt 校准）；
- `--redact` 把 span 替换成 `[TYPE]` 占位文本；
- 出厂工作点**召回优先**：`o_logit_bias = -0.2`、`min_score = 0.12`（都在 `models/runtime_config.json`，可调，无需重训）。

## 3. CLI 用法

```bash
# 检测（输出 JSON：偏移 + 类型 + 置信度）
python espejo.py -t "Contact: 沈文博, phone 13910284476, email shenwb@example-corp.com"

# 直接输出遮盖后的文本
python espejo.py -t "联系人：沈文博，手机 13910284476" --redact
# 联系人：[PERSON]，手机 [CONTACT_PHONE]

# 对话模式（Agent 对话载荷）
python espejo.py -m chat -t "帮我查下这个用户: 周景行, id 110105199003071239" --redact

# 读文件 / 指定线程数 / 指定模型目录
python espejo.py -f contract.txt
python espejo.py -t "..." --threads 8
python espejo.py -m /path/to/model_bundle -t "..."
```

JSON 输出结构：

```json
{
  "schema_version": 3,
  "unit": "unicode_codepoint",
  "spans": [
    {"start": 9, "end": 12, "type": "PERSON", "disposition": "REDACT", "confidence": 0.9051},
    {"start": 20, "end": 31, "type": "CONTACT_PHONE", "disposition": "REDACT", "confidence": 1.0}
  ],
  "calibration": {"status": "calibrated"},
  "model_sha256": "4d75f91048a027f7",
  "operating_point": {"o_logit_bias": -0.2, "min_score": 0.12},
  "latency_ms": {"load": 714.5, "infer": 8.2}
}
```

`unit` 可在库调用时选 `utf16`（偏移直接对齐 JS/TS 字符串下标）。

## 4. 库用法

```python
from jose_v3.runtime import V3OnnxDetector

det = V3OnnxDetector("models", threads=4)          # 目录含 model.int8.onnx 等 7 文件
out = det.detect("合同编号 XH-2026-0815，经办人沈文博。", mode="doc")
for sp in out["spans"]:
    print(sp["start"], sp["end"], sp["type"], sp["confidence"])
# 0..8   DOC_PROJECT_ID
# 13..16 PERSON
```

运行时自动从 `runtime_config.json` 读工作点、从 `calibration.int8.json` 读校准（绑定模型 sha256，换权重不会误用旧校准）。

## 5. 调阈值

想少拦一点（干净文本上误遮更少）：调 `models/runtime_config.json`

- `min_score`：0.12 → 0.3（抬高神经层出 span 的门槛）
- `o_logit_bias`：-0.2 → 0.0（减弱"宁可错拦"偏置）

两个都是运行时参数，改完即生效，无需重训。

## 6. 与 Espejo Shield 插件的关系

本包是**检测器**（Python 侧，出 span / 遮盖文本）。完整产品形态是 TS 插件 `@jose/sakura-shield`（[Vist233/espejo](https://github.com/Vist233/espejo)）：在检测器之上加两层——

- **Tier-1/Tier-2 占位符保险库**：确定性 HMAC 占位、`shield_reveal` 审核回求、工具执行前本地还原；
- **4×4 命令守卫 + AutoReview**：拦截把密钥 `curl` 外传、base64 编码回读等绕过路径。

端到端实测（真 Agent + 真模型）：无保护出站泄漏 75%，装插件 0%，任务成功率不掉。

## 7. 已知限制（如实）

- `tab_echr_legal`（法律表格文本）误遮偏高（25.8/千字符，同场神经竞品 9–29）；
- 散句里的 7 位短号、Faker 式不合规格证件号等极端边角不保证全拦；
- License 未定稿，本包按现状提供用于评估。
