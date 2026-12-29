"""按区域识别多张牌。

v1 recognize_strip:等距分 N 格(MVP,脆,保留兼容)。
v2 recognize_strip_v2:先去边距/缝隙切分(strip_segment),每格模板匹配,
   再用红色字号特征(2/7/10 为红)做交叉校验,识别错红/黑时标 suspect。
   matcher 可注入,便于单测。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

from src.engine.tiles import Tile
from src.recognize.template_loader import template_kind_to_tile
from src.recognize.template_match import MatchResult, match_one
from src.recognize import strip_segment as ss


@dataclass
class TileRecognition:
    tile: Optional[Tile]   # None = 背面 / 未识别
    confidence: float
    bbox: tuple[int, int, int, int]  # x, y, w, h
    suspect: bool = False  # 红/黑特征与识别结果不符等可疑情形


def recognize_strip(
    strip_image,
    templates: dict,
    expected_count: int,
) -> list[TileRecognition]:
    if strip_image is None or strip_image.size == 0:
        return []
    h, w = strip_image.shape[:2]
    if expected_count <= 0 or w <= 0:
        return []

    cell_w = w // expected_count
    out: list[TileRecognition] = []
    for i in range(expected_count):
        x_start = i * cell_w
        x_end = w if i == expected_count - 1 else (i + 1) * cell_w
        cell = strip_image[:, x_start:x_end]
        match = match_one(cell, templates)
        if match is None:
            out.append(TileRecognition(None, 0.0, (x_start, 0, x_end - x_start, h)))
        else:
            out.append(TileRecognition(
                template_kind_to_tile(match.kind), match.confidence,
                (x_start, 0, x_end - x_start, h),
            ))
    return out


def recognize_strip_v2(
    strip_image,
    templates: dict,
    expected_count: int,
    *,
    matcher: Callable[..., Optional[MatchResult]] = match_one,
    use_gaps: bool = True,
    red_cross_check: bool = True,
) -> list[TileRecognition]:
    """改进版:鲁棒切分 + 红色字号交叉校验。"""
    if strip_image is None or strip_image.size == 0 or expected_count <= 0:
        return []
    h = strip_image.shape[0]
    cells = (ss.segment_by_gaps(strip_image, expected_count)
             if use_gaps else ss.segment_even(strip_image, expected_count))
    out: list[TileRecognition] = []
    for (xs, xe) in cells:
        cell = strip_image[:, xs:xe]
        bbox = (xs, 0, xe - xs, h)
        match = matcher(cell, templates)
        if match is None:
            out.append(TileRecognition(None, 0.0, bbox, suspect=True))
            continue
        tile = template_kind_to_tile(match.kind)
        suspect = False
        if red_cross_check and tile is not None:
            if ss.cell_is_red(cell) != tile.is_red:
                suspect = True  # 颜色与字号红/黑属性不符 -> 可疑
        out.append(TileRecognition(tile, match.confidence, bbox, suspect=suspect))
    return out


def crop(image, bbox: tuple[int, int, int, int]):
    x, y, w, h = bbox
    return image[y:y + h, x:x + w]
