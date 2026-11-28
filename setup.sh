#!/usr/bin/env bash
# 一次性安装：在 kit 目录内建 .venv 并装 3 个依赖（numpy / onnxruntime / tokenizers），不碰系统 Python。
# 可重复运行：已有可用的 .venv 会直接复用，坏掉的（例如从别的机器拷过来的）会自动重建。
set -euo pipefail
cd "$(dirname "$0")"

PY="${PYTHON_BIN:-python3}"
NEED="import numpy, onnxruntime, tokenizers"

if [ -x .venv/bin/python ] && .venv/bin/python -c "$NEED" 2>/dev/null; then
  echo "==> .venv 可用，直接复用"
else
  if [ -d .venv ]; then
    echo "==> .venv 不可用（可能是从别的机器拷来的），重建"
    rm -rf .venv
  fi
  echo "==> 创建 .venv（$($PY -V 2>&1)）"
  "$PY" -m venv .venv
  .venv/bin/python -m pip install --upgrade pip -q
  .venv/bin/python -m pip install -q -r requirements.txt
fi

echo "==> 自检"
.venv/bin/python - <<'EOF'
import numpy, onnxruntime, tokenizers
print("numpy       ", numpy.__version__)
print("onnxruntime ", onnxruntime.__version__)
print("tokenizers  ", tokenizers.__version__)
EOF
echo "==> 完成。试一下：./jose-redact -m doc -t \"甲方：北京星海科技，经办人沈文博\""
