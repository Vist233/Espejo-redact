#!/usr/bin/env bash
# Download the JOSE-Redact v2 weights from Hugging Face into ./models (no Python deps needed).
#
#   ./install.sh            # -> ./models
#   ./install.sh /some/dir  # -> /some/dir
#
# Then:  pip install onnxruntime tokenizers numpy
#        ./jose-redact -m doc -t "经办人沈文博，手机 13910284476"
set -euo pipefail

REPO="${JOSE_REDACT_REPO:-zhangyvjing/jose-redact-v2-12l-int8}"
DEST="${1:-models}"
BASE="https://huggingface.co/${REPO}/resolve/main/models"

FILES=(
  "jose_redact_v2_12L_int8.onnx:40512010"
  "jose_redact_v2_12L_remapper.json:320442"
  "tokenizer.json:17082735"
)

mkdir -p "$DEST"

for entry in "${FILES[@]}"; do
  name="${entry%%:*}"
  want="${entry##*:}"
  out="$DEST/$name"
  if [[ -f "$out" ]]; then
    have=$(wc -c < "$out" | tr -d ' ')
    if [[ "$have" == "$want" ]]; then
      echo "  ✓ $name 已有 (${have} B)，跳过"
      continue
    fi
  fi
  echo "  ↓ $name"
  curl -fL --retry 3 --retry-delay 2 -C - -o "$out" "$BASE/$name"
  have=$(wc -c < "$out" | tr -d ' ')
  if [[ "$have" != "$want" ]]; then
    echo "错误: $name 大小 ${have} B，期望 ${want} B；请重试或检查网络" >&2
    exit 1
  fi
done

chmod +x jose-redact jose-redact-web setup.sh 2>/dev/null || true

cat <<'EOF'

模型已就位。下一步：

  pip install onnxruntime tokenizers numpy
  ./jose-redact -m doc -t "甲方：北京星海科技有限公司，经办人沈文博，手机 13910284476。"
  ./jose-redact-web --port 8791        # 浏览器 UI

模型卡：https://huggingface.co/zhangyvjing/jose-redact-v2-12l-int8
EOF
