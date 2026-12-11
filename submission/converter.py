"""converter.py — quy đổi box thô của model về chuẩn DUY NHẤT của Lab 25:
[xmin, ymin, xmax, ymax] trong hệ 0–1000.

Điền 2 hằng số theo KẾT QUẢ convention_probe.json (đừng đoán!), rồi hoàn thiện to_standard_box.
Script chấm của TA import file này và kiểm tra nó khớp với convention_probe.json.
"""

INFERRED_SCALE = "norm1000"
INFERRED_ORDER = "xyxy"


def to_standard_box(raw_box, img_w, img_h):
    """raw_box (4 số theo quy ước của model) -> [xmin, ymin, xmax, ymax] 0–1000 (float).

    - Đổi thứ tự trục theo INFERRED_ORDER, đổi thang đo theo INFERRED_SCALE
      (absolute_pixels: chia cho img_w / img_h rồi × 1000).
    - Sắp xếp lại để xmin <= xmax, ymin <= ymax; clip vào [0, 1000].
    """
    if raw_box is None or len(raw_box) != 4:
        return None
    vals = [float(v) for v in raw_box]
    if INFERRED_ORDER == "yxyx":
        y1, x1, y2, x2 = vals
        vals = [x1, y1, x2, y2]
    x1, y1, x2, y2 = vals
    if INFERRED_SCALE == "relative01":
        x1, y1, x2, y2 = x1 * 1000, y1 * 1000, x2 * 1000, y2 * 1000
    elif INFERRED_SCALE == "absolute_pixels":
        x1 = x1 / img_w * 1000 if img_w else x1
        y1 = y1 / img_h * 1000 if img_h else y1
        x2 = x2 / img_w * 1000 if img_w else x2
        y2 = y2 / img_h * 1000 if img_h else y2
    xmin, xmax = min(x1, x2), max(x1, x2)
    ymin, ymax = min(y1, y2), max(y1, y2)
    xmin = max(0.0, min(1000.0, xmin))
    ymin = max(0.0, min(1000.0, ymin))
    xmax = max(0.0, min(1000.0, xmax))
    ymax = max(0.0, min(1000.0, ymax))
    return [round(xmin, 1), round(ymin, 1), round(xmax, 1), round(ymax, 1)]
