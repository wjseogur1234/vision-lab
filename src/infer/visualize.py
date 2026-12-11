"""바운딩 박스 시각화 유틸리티.

COCO [x_min, y_min, w, h] 픽셀 좌표 기준으로 GT와 예측 상자를 그린다.
"""

from collections.abc import Sequence
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

GT_COLOR = (0, 200, 0)
PRED_COLOR = (230, 50, 50)
TP_COLOR = (0, 180, 255)
FP_COLOR = (255, 80, 0)
FN_COLOR = (255, 220, 0)


def _load_font(size: int = 12) -> ImageFont.ImageFont:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def draw_boxes(
    image: Image.Image,
    boxes: Sequence[dict],
    *,
    color: tuple[int, int, int] = PRED_COLOR,
    width: int = 2,
    label_key: str | None = None,
    score_key: str | None = "score",
) -> Image.Image:
    """COCO [x, y, w, h] 상자 목록을 이미지 복사본에 그린다."""
    canvas = image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    font = _load_font()
    for item in boxes:
        x, y, w, h = item["bbox"]
        box_color = tuple(item["color"]) if "color" in item else color
        x1, y1, x2, y2 = x, y, x + w, y + h
        draw.rectangle([x1, y1, x2, y2], outline=box_color, width=width)
        parts = []
        if label_key and item.get(label_key) is not None:
            parts.append(str(item[label_key]))
        if score_key and item.get(score_key) is not None:
            parts.append(f"{float(item[score_key]):.2f}")
        if parts:
            text = " ".join(parts)
            text_y = max(0.0, y1 - 13.0)
            draw.text((x1 + 2, text_y), text, fill=box_color, font=font)
    return canvas


def draw_gt_and_predictions(
    image: Image.Image,
    gt_boxes: Sequence[dict],
    pred_boxes: Sequence[dict],
    *,
    title: str | None = None,
) -> Image.Image:
    """GT 상자(초록)와 예측 상자(빨강 또는 항목별 색)를 한 이미지에 그린다."""
    canvas = draw_boxes(image, gt_boxes, color=GT_COLOR, width=2, label_key=None, score_key=None)
    canvas = draw_boxes(
        canvas, pred_boxes, color=PRED_COLOR, width=2, label_key="label", score_key="score"
    )
    if title:
        draw = ImageDraw.Draw(canvas)
        font = _load_font(14)
        draw.rectangle([0, 0, canvas.width, 20], fill=(0, 0, 0))
        draw.text((6, 3), title, fill=(255, 255, 255), font=font)
    return canvas


def make_side_by_side(
    left: Image.Image,
    right: Image.Image,
    *,
    gap: int = 8,
    bg_color: tuple[int, int, int] = (30, 30, 30),
) -> Image.Image:
    """두 이미지를 가로로 나란히 붙인다."""
    width = left.width + right.width + gap
    height = max(left.height, right.height)
    combined = Image.new("RGB", (width, height), bg_color)
    combined.paste(left.convert("RGB"), (0, 0))
    combined.paste(right.convert("RGB"), (left.width + gap, 0))
    return combined


def save_image(image: Image.Image, path: Path, quality: int = 92) -> Path:
    """이미지를 JPEG/PNG로 저장한다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower()
    if suffix in {".jpg", ".jpeg"}:
        image.convert("RGB").save(path, "JPEG", quality=quality)
    else:
        image.save(path)
    return path
