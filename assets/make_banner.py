#!/usr/bin/env python3
"""Regenerate the Espejo banner (1280x640), replacing the JOSE-Redact one."""
from PIL import Image, ImageDraw, ImageFilter

W, H = 1280, 640
bg = (16, 18, 27)
accent = (255, 206, 31)
fg = (235, 238, 245)
dim = (140, 146, 160)

img = Image.new("RGB", (W, H), bg)
d = ImageDraw.Draw(img)

# soft glow blobs
glow = Image.new("RGB", (W, H), bg)
g = ImageDraw.Draw(glow)
g.ellipse([W - 420, -180, W + 160, 380], fill=(38, 44, 66))
g.ellipse([-260, H - 320, 260, H + 220], fill=(44, 34, 24))
glow = glow.filter(ImageFilter.GaussianBlur(90))
img = Image.blend(img, glow, 0.8)
d = ImageDraw.Draw(img)

# mirrored "E" motif on the right (espejo = mirror)
for i, (x0, x1) in enumerate([(880, 980), (1010, 1110), (1140, 1240)]):
    d.rectangle([x0, 160, x1, 480], outline=accent, width=10)
    d.rectangle([x0 + 18, 160 + 18, x1 - 18, 480 - 18], outline=(120, 96, 20), width=4)
d.rectangle([880, 300, 1240, 340], fill=bg)
d.text((886, 306), "ESPEJO = MIRROR", fill=dim)

try:
    from PIL import ImageFont
    f_big = ImageFont.load_default(96)
    f_sub = ImageFont.load_default(28)
    f_small = ImageFont.load_default(20)
    d.text((86, 170), "Espejo", font=f_big, fill=fg)
    d.text((92, 300), "recall-first PII redaction for Chinese, English and code", font=f_sub, fill=accent)
    d.text((92, 360), "37.8 MB ONNX INT8 · 38.94M params · CPU only (onnxruntime + tokenizers + numpy)", font=f_small, fill=dim)
    d.text((92, 400), "macro-F1 0.920 · strict-entity leakage 4.7% · clean-set FP 4.4/1k", font=f_small, fill=dim)
except Exception:
    d.text((90, 200), "Espejo — recall-first PII redaction", fill=fg)

img.save("assets/banner.png")
print("banner.png regenerated")
