"""Read the six-digit friend-room number from the creation success dialog."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[2]
TEMPLATE_DIR = ROOT / "assets" / "templates" / "room_digits"
ROOM_NUMBER_ROI = (730, 300, 900, 370)
NORMALIZED_SIZE = (30, 34)


def normalize_digit(mask: np.ndarray) -> np.ndarray:
    """Center a binary glyph on a stable canvas while preserving aspect."""
    binary = (mask > 0).astype(np.uint8)
    ys, xs = np.where(binary)
    if len(xs) == 0:
        return np.zeros(NORMALIZED_SIZE[::-1], dtype=np.uint8)
    binary = binary[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    scale = min(26 / binary.shape[1], 30 / binary.shape[0])
    width = max(1, round(binary.shape[1] * scale))
    height = max(1, round(binary.shape[0] * scale))
    resized = cv2.resize(
        binary, (width, height), interpolation=cv2.INTER_NEAREST,
    )
    canvas = np.zeros(NORMALIZED_SIZE[::-1], dtype=np.uint8)
    x = (NORMALIZED_SIZE[0] - width) // 2
    y = (NORMALIZED_SIZE[1] - height) // 2
    canvas[y:y + height, x:x + width] = resized
    return canvas


def extract_room_number_glyphs(
    img: np.ndarray,
) -> list[tuple[tuple[int, int, int, int], np.ndarray]]:
    """Segment red room-number digits from their fixed dialog region."""
    x1, y1, x2, y2 = ROOM_NUMBER_ROI
    roi = img[y1:y2, x1:x2]
    if roi.size == 0:
        return []
    b, g, r = cv2.split(roi)
    mask = (
        (r > 180)
        & (r > g * 1.25)
        & (r > b * 1.50)
    ).astype(np.uint8)
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(mask)
    glyphs = []
    for label in range(1, count):
        x, y, width, height, area = (int(value) for value in stats[label])
        if height < 15 or area < 20 or width > 20:
            continue
        glyphs.append((
            (x + x1, y + y1, width, height),
            normalize_digit(labels == label),
        ))
    glyphs.sort(key=lambda item: item[0][0])
    return glyphs


@lru_cache(maxsize=1)
def load_room_digit_templates() -> dict[str, list[np.ndarray]]:
    templates: dict[str, list[np.ndarray]] = {}
    for path in sorted(TEMPLATE_DIR.glob("*.png")):
        digit = path.stem.split("-", 1)[0]
        if digit not in "0123456789" or len(digit) != 1:
            continue
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            continue
        templates.setdefault(digit, []).append((image > 127).astype(np.uint8))
    font_paths = (
        Path("C:/Windows/Fonts/arial.ttf"),
        Path("C:/Windows/Fonts/arialbd.ttf"),
        Path("C:/Windows/Fonts/msyh.ttc"),
        Path("C:/Windows/Fonts/msyhbd.ttc"),
        Path("C:/Windows/Fonts/simhei.ttf"),
        Path("C:/Windows/Fonts/segoeui.ttf"),
        Path("C:/Windows/Fonts/segoeuib.ttf"),
    )
    for font_path in font_paths:
        if not font_path.exists():
            continue
        for size in (24, 28, 32, 36):
            font = ImageFont.truetype(str(font_path), size)
            for digit in "0123456789":
                canvas = Image.new("L", (50, 50))
                draw = ImageDraw.Draw(canvas)
                box = draw.textbbox((0, 0), digit, font=font)
                x = (50 - (box[2] - box[0])) // 2 - box[0]
                y = (50 - (box[3] - box[1])) // 2 - box[1]
                draw.text((x, y), digit, font=font, fill=255)
                templates.setdefault(digit, []).append(
                    normalize_digit(np.asarray(canvas) > 127)
                )
    return templates


def _glyph_similarity(glyph: np.ndarray, template: np.ndarray) -> float:
    best = 0.0
    glyph_holes = _hole_count(glyph)
    template_holes = _hole_count(template)
    topology_weight = 1.0 if glyph_holes == template_holes else 0.60
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            shifted = np.roll(template, (dy, dx), axis=(0, 1))
            if dy < 0:
                shifted[dy:] = 0
            elif dy > 0:
                shifted[:dy] = 0
            if dx < 0:
                shifted[:, dx:] = 0
            elif dx > 0:
                shifted[:, :dx] = 0
            intersection = int(np.logical_and(glyph, shifted).sum())
            union = int(np.logical_or(glyph, shifted).sum())
            if union:
                best = max(best, intersection / union * topology_weight)
    return best


def _hole_count(glyph: np.ndarray) -> int:
    contours, hierarchy = cv2.findContours(
        (glyph > 0).astype(np.uint8),
        cv2.RETR_CCOMP,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    if not contours or hierarchy is None:
        return 0
    return sum(1 for item in hierarchy[0] if item[3] >= 0)


def read_room_number_image(
    img: np.ndarray,
    *,
    min_confidence: float = 0.50,
) -> dict[str, Any]:
    glyphs = extract_room_number_glyphs(img)
    templates = load_room_digit_templates()
    if len(glyphs) != 6 or len(templates) != 10:
        return {
            "code": None,
            "confidence": 0.0,
            "digit_confidences": [],
            "glyph_count": len(glyphs),
            "reason": "expected six glyphs and templates for digits 0-9",
        }

    code = []
    confidences = []
    margins = []
    for _bbox, glyph in glyphs:
        scores = sorted(
            (
                max(_glyph_similarity(glyph, template) for template in variants),
                digit,
            )
            for digit, variants in templates.items()
        )
        best_score, best_digit = scores[-1]
        second_score = scores[-2][0]
        code.append(best_digit)
        confidences.append(float(best_score))
        margins.append(float(best_score - second_score))

    confidence = min(confidences)
    accepted = confidence >= min_confidence
    return {
        "code": "".join(code) if accepted else None,
        "candidate": "".join(code),
        "confidence": round(confidence, 4),
        "digit_confidences": [round(value, 4) for value in confidences],
        "digit_margins": [round(value, 4) for value in margins],
        "glyph_count": len(glyphs),
        "bboxes": [list(bbox) for bbox, _glyph in glyphs],
        "reason": None if accepted else "one or more digits are below threshold",
    }


def read_room_number(path: str | Path) -> dict[str, Any]:
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Cannot read room creation frame: {path}")
    return read_room_number_image(image)
