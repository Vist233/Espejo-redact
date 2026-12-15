#!/usr/bin/env bash
# Download the Espejo v3 model bundle from Hugging Face into ./models (sha256-verified, no Python needed).
#
#   ./install.sh            # -> ./models
#   ./install.sh /some/dir  # -> /some/dir
#
# Then:  pip install -r requirements.txt
#        python espejo.py -t "联系人：沈文博，手机 13910284476" --redact
set -euo pipefail

REPO="${ESPEJO_REPO:-zhangyvjing/espejo-redact-v3-12l-int8}"
DEST="${1:-models}"
BASE="https://huggingface.co/${REPO}/resolve/main/models"

# file:sha256
FILES=(
  "model.int8.onnx:4d75f91048a027f7162c62d897cce8b430576d27281115c5a0d5ce53a669a2c8"
  "tokenizer.json:6040ba36e3e2f7b2fa6ae076b69d024a08666bea4c345105a32e542900fcc7e7"
  "remapper.json:816537b878528d9e6cb97676a2dfe4faa02902f7765a0b10a0bf3e60e9ad1bbb"
  "runtime_config.json:85678326f9c17acdc979a6cdca46b2e4e8b168b014d3d86a37a49ab4bffae714"
  "calibration.int8.json:633307a12015562b59301cd63d6caaf8f616673dc3bc0fe5a5a01fff97664de2"
  "backbone-config.json:870b490886210d198466d509f5332f3f3888cb4834ef0c20a7eae12dd2f86e8c"
  "metrics.json:4ff42242e49a263a8f2d7125c266f6ad9b069422da9a64c0265ef7e6266fbae1"
)

sha256sum_bin() { shasum -a 256 2>/dev/null || sha256sum; }

mkdir -p "$DEST"

for entry in "${FILES[@]}"; do
  name="${entry%%:*}"
  want="${entry##*:}"
  out="$DEST/$name"
  if [[ -f "$out" ]]; then
    have="$(sha256sum_bin < "$out" | awk '{print $1}')"
    if [[ "$have" == "$want" ]]; then
      echo "  ✓ $name 已存在且校验通过，跳过"
      continue
    fi
  fi
  echo "  ↓ $name"
  # Download to a temp file and only move it into place once the hash matches, so a corrupt or
  # stale file never blocks the next run (resuming onto a wrong file just preserves the error).
  tmp="$out.part"
  rm -f "$tmp"
  if ! curl -fL --retry 3 --retry-delay 2 -o "$tmp" "$BASE/$name"; then
    rm -f "$tmp"
    echo "错误: $name 下载失败；请重试或检查网络" >&2
    exit 1
  fi
  have="$(sha256sum_bin < "$tmp" | awk '{print $1}')"
  if [[ "$have" != "$want" ]]; then
    rm -f "$tmp"
    echo "错误: $name sha256 不匹配；请重试或检查网络" >&2
    exit 1
  fi
  mv -f "$tmp" "$out"
done

cat <<EOF

模型已就位（${DEST}/）。下一步：

  pip install -r requirements.txt
  python espejo.py -t "联系人：沈文博，手机 13910284476" --redact

模型卡：https://huggingface.co/${REPO}
EOF
