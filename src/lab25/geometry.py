"""Hình học box & thống kê. Hệ chuẩn duy nhất: [xmin, ymin, xmax, ymax] trong 0–1000."""
from __future__ import annotations

import math

from .constants import ABSTAIN_REASONS, BOX_AREA_MAX, BOX_AREA_MIN, DECISIONS


def iou(box_a, box_b) -> float:
    """IoU của 2 box [xmin, ymin, xmax, ymax] (cùng hệ toạ độ).

    - Trả 0.0 nếu một trong hai box là None / rỗng / suy biến (diện tích 0).
    - Kết quả nằm trong [0, 1].
    """
    if box_a is None or box_b is None:
        return 0.0
    try:
        if len(box_a) != 4 or len(box_b) != 4:
            return 0.0
    except TypeError:
        return 0.0
    ax1, ay1, ax2, ay2 = map(float, box_a)
    bx1, by1, bx2, by2 = map(float, box_b)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    if area_a <= 0 or area_b <= 0:
        return 0.0
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = area_a + area_b - inter
    if union <= 0:
        return 0.0
    return inter / union


def box_area_ratio(box) -> float:
    """Tỉ lệ diện tích box (0–1000) so với toàn ảnh."""
    x1, y1, x2, y2 = map(float, box)
    return max(0.0, x2 - x1) * max(0.0, y2 - y1) / 1_000_000.0


def box_errors(box) -> list[str]:
    """Danh sách lỗi của một box chuẩn 0–1000 (rỗng = hợp lệ).

    Quy tắc (theo đề, Bước 5 – quy tắc 2):
      * đúng 4 số (int/float, không phải bool, không NaN)
      * 0 <= xmin < xmax <= 1000 và 0 <= ymin < ymax <= 1000
      * BOX_AREA_MIN < area_ratio < BOX_AREA_MAX
    """
    errors = []
    if box is None:
        return ["box is None"]
    try:
        if len(box) != 4:
            return [f"box has {len(box)} elements, expected 4"]
    except TypeError:
        return ["box is not iterable"]
    for i, v in enumerate(box):
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            errors.append(f"box[{i}] is not a number")
        elif math.isnan(v):
            errors.append(f"box[{i}] is NaN")
    if errors:
        return errors
    x1, y1, x2, y2 = map(float, box)
    if not (0 <= x1 < x2 <= 1000):
        errors.append(f"x constraint violated: 0 <= {x1} < {x2} <= 1000")
    if not (0 <= y1 < y2 <= 1000):
        errors.append(f"y constraint violated: 0 <= {y1} < {y2} <= 1000")
    if not errors:
        ratio = (x2 - x1) * (y2 - y1) / 1_000_000.0
        if not (BOX_AREA_MIN < ratio < BOX_AREA_MAX):
            errors.append(f"area ratio {ratio:.6f} outside ({BOX_AREA_MIN}, {BOX_AREA_MAX})")
    return errors


def prediction_errors(pred: dict) -> list[str]:
    """Kiểm tra schema + nhất quán abstain/box của 1 dòng prediction (rỗng = hợp lệ).

    Quy tắc 1: abstain == True  -> decision == "ABSTAIN", abstain_reason ∈ ABSTAIN_REASONS,
                                   box_norm1000 là None hoặc [].
    Quy tắc 2: abstain == False -> decision ∈ {APPROVE, REJECT}, abstain_reason là None,
                                   box_norm1000 hợp lệ theo box_errors().
    Cũng yêu cầu: image_id (str), category (str), latency_ms > 0, model_name (str).
    """
    errors = []
    if not isinstance(pred.get("image_id"), str) or not pred["image_id"]:
        errors.append("missing or invalid image_id")
    if not isinstance(pred.get("category"), str) or not pred["category"]:
        errors.append("missing or invalid category")
    if not isinstance(pred.get("model_name"), str) or not pred["model_name"]:
        errors.append("missing or invalid model_name")
    lat = pred.get("latency_ms")
    if not isinstance(lat, (int, float)) or lat <= 0:
        errors.append("latency_ms must be > 0")
    abstain = pred.get("abstain")
    if abstain:
        if pred.get("decision") != "ABSTAIN":
            errors.append("abstain=True but decision is not ABSTAIN")
        if pred.get("abstain_reason") not in ABSTAIN_REASONS:
            errors.append(f"invalid abstain_reason: {pred.get('abstain_reason')}")
        box = pred.get("box_norm1000")
        if box is not None and box != []:
            errors.append("abstain=True but box_norm1000 is not None/[]")
    else:
        if pred.get("decision") not in ("APPROVE", "REJECT"):
            errors.append(f"invalid decision for non-abstain: {pred.get('decision')}")
        if pred.get("abstain_reason") is not None:
            errors.append("abstain=False but abstain_reason is not None")
        be = box_errors(pred.get("box_norm1000"))
        if be:
            errors.extend(be)
    return errors


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Khoảng tin cậy Wilson score cho tỉ lệ k/n. n == 0 -> (0.0, 1.0)."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1 + z * z / n
    centre = p + z * z / (2 * n)
    spread = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    lo = max(0.0, (centre - spread) / denom)
    hi = min(1.0, (centre + spread) / denom)
    return (lo, hi)
