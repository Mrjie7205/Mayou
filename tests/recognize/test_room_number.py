from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.recognize.room_number import (
    load_room_digit_templates,
    read_room_number_image,
)


ROOT = Path(__file__).resolve().parents[2]


def test_room_digit_templates_cover_all_digits():
    templates = load_room_digit_templates()

    assert set(templates) == set("0123456789")
    assert all(templates[digit] for digit in templates)


def test_six_red_glyphs_are_segmented_and_read_in_order():
    image = np.zeros((720, 1280, 3), dtype=np.uint8)
    x = 733
    for digit in "292512":
        source = next(
            (ROOT / "assets" / "templates" / "room_digits").glob(
                f"{digit}-create*.png"
            )
        )
        glyph = cv2.imread(str(source), cv2.IMREAD_GRAYSCALE)
        glyph = cv2.resize(glyph, (20, 25), interpolation=cv2.INTER_NEAREST)
        crop = image[320:345, x:x + 20]
        crop[glyph > 127] = (20, 60, 230)
        x += 27

    result = read_room_number_image(image)

    assert result["code"] == "292512"
    assert result["glyph_count"] == 6
    assert result["confidence"] >= 0.70
