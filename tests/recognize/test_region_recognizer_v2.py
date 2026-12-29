"""recognize_strip_v2 单测:切分计数 + 红黑交叉校验 + 未匹配标 suspect。

用注入式 matcher 避免真模板/重 cv2 匹配。
"""
from __future__ import annotations

from src.recognize.region_recognizer import recognize_strip_v2
from src.recognize.template_match import MatchResult
from tests.recognize.test_strip_segment import make_strip


def make_matcher(kinds):
    seq = list(kinds)
    calls = {"i": 0}

    def matcher(cell, templates):
        i = calls["i"]
        calls["i"] += 1
        k = seq[i] if i < len(seq) else None
        return None if k is None else MatchResult(kind=k, confidence=0.9)

    return matcher


def test_count_and_no_suspect_when_colors_match():
    # 3 张:第1张红(idx1) -> 识别为 lower_2(红);其余黑 -> lower_3(黑)
    img, _ = make_strip(n=3, red_idx=(1,))
    res = recognize_strip_v2(
        img, templates={}, expected_count=3,
        matcher=make_matcher(["lower_3", "lower_2", "lower_3"]),
    )
    assert len(res) == 3
    assert [r.tile.code for r in res] == ["L3", "L2", "L3"]
    assert all(not r.suspect for r in res)


def test_suspect_when_red_black_mismatch():
    # 第0张其实是黑,却被识别成红牌 lower_2 -> 应标 suspect
    img, _ = make_strip(n=3, red_idx=())
    res = recognize_strip_v2(
        img, templates={}, expected_count=3,
        matcher=make_matcher(["lower_2", "lower_3", "lower_3"]),
    )
    assert res[0].suspect is True   # 黑格识别成红牌
    assert res[1].suspect is False
    assert res[2].suspect is False


def test_no_match_marks_suspect_and_none_tile():
    img, _ = make_strip(n=2, red_idx=())
    res = recognize_strip_v2(
        img, templates={}, expected_count=2,
        matcher=make_matcher([None, "lower_3"]),
    )
    assert res[0].tile is None and res[0].suspect is True
    assert res[1].tile.code == "L3" and res[1].suspect is False


def test_empty_safe():
    assert recognize_strip_v2(None, {}, 5) == []
