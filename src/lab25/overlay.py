"""Bước 6 — Visual overlay: Gold box (xanh lá) + Predicted box (đỏ)."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

GOLD_COLOR = (0, 200, 0)
PRED_COLOR = (230, 0, 0)


def norm1000_to_pixels(box, img_w: int, img_h: int) -> list[int]:
    """[xmin, ymin, xmax, ymax] 0–1000 -> pixel của ảnh kích thước (img_w, img_h)."""
    x1, y1, x2, y2 = box
    px1 = int(round(x1 / 1000 * img_w))
    py1 = int(round(y1 / 1000 * img_h))
    px2 = int(round(x2 / 1000 * img_w))
    py2 = int(round(y2 / 1000 * img_h))
    return [px1, py1, px2, py2]


def draw_overlay(image_path, gold_box, pred_box, out_path, caption: str = "") -> Path:
    """Vẽ gold (xanh lá) và pred (đỏ) lên ảnh gốc, lưu PNG vào out_path.

    - gold_box / pred_box: box 0–1000 hoặc None (bỏ qua box None).
    - Độ dày nét tỉ lệ với kích thước ảnh (≥ 3 px), có nhãn "GOLD"/"PRED".
    - caption (tuỳ chọn) in ở góc trên trái trên nền đen.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.open(image_path)
    img = ImageOps.exif_transpose(img) or img
    img = img.convert("RGB")
    draw = ImageDraw.Draw(img)
    w, h = img.size
    lw = max(3, min(w, h) // 150)

    def _draw_box(box, color, label):
        if box is None:
            return
        px = norm1000_to_pixels(box, w, h)
        draw.rectangle(px, outline=color, width=lw)
        try:
            font = ImageFont.truetype("arial.ttf", max(14, lw * 4))
        except (OSError, IOError):
            font = ImageFont.load_default()
        draw.text((px[0], max(0, px[1] - lw * 5)), label, fill=color, font=font)

    _draw_box(gold_box, GOLD_COLOR, "GOLD")
    _draw_box(pred_box, PRED_COLOR, "PRED")

    if caption:
        try:
            font = ImageFont.truetype("arial.ttf", max(14, lw * 4))
        except (OSError, IOError):
            font = ImageFont.load_default()
        draw.rectangle([0, 0, w, lw * 6], fill="black")
        draw.text((4, 2), caption, fill="white", font=font)

    img.save(str(out_path), "PNG")
    return out_path
