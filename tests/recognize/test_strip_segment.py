"""strip_segment 单测:用合成牌条图验证去边距/缝隙切分/红色判别。

不需要真实截图。合成图:暗背景 + N 张白牌(牌间暗缝)+ 左右暗边距,
红牌中心画红块、黑牌画黑块。
"""
from __future__ import annotations

import numpy as np

from src.recognize import strip_segment as ss


def make_strip(
    n: int = 7,
    tile_w: int = 40,
    tile_h: int = 56,
    gap: int = 6,
    margin: int = 30,
    red_idx: tuple[int, ...] = (),
):
    """造一条 N 牌的合成手牌图,返回 (img, true_gap_centers)。"""
    inner = n * tile_w + (n - 1) * gap
    w = inner + 2 * margin
    img = np.full((tile_h, w, 3), 20, dtype=np.uint8)  # 暗毡背景
    gap_centers = []
    for i in range(n):
        xs = margin + i * (tile_w + gap)
        xe = xs + tile_w
        img[:, xs:xe] = 235  # 白牌面
        # 中心画字块
        cy0, cy1 = tile_h // 4, tile_h * 3 // 4
        cx0, cx1 = xs + tile_w // 4, xe - tile_w // 4
        if i in red_idx:
            img[cy0:cy1, cx0:cx1] = (40, 40, 220)  # BGR 红
        else:
            img[cy0:cy1, cx0:cx1] = (30, 30, 30)   # 黑
        if i < n - 1:
            gap_centers.append(xe + gap // 2)
    return img, gap_centers


def test_trim_removes_margins():
    img, _ = make_strip(n=5, margin=40)
    left, right = ss.trim_horizontal(img)
    # 左右边界应落在边距内侧附近(容忍几像素)
    assert 35 <= left <= 45
    assert right <= img.shape[1]
    assert (right - left) > 0.6 * img.shape[1]


def test_segment_even_returns_expected_count():
    img, _ = make_strip(n=7)
    cells = ss.segment_even(img, 7)
    assert len(cells) == 7
    # 单调不重叠
    for a, b in zip(cells, cells[1:]):
        assert a[1] <= b[0] + 1
    # 去边距后第一格不应从 0 开始(有边距)
    assert cells[0][0] > 5


def test_segment_even_beats_naive_on_margin():
    """去边距等分:每格中心应接近真实牌中心,而裸等分会偏。"""
    n, tile_w, gap, margin = 6, 40, 6, 50
    img, _ = make_strip(n=n, tile_w=tile_w, gap=gap, margin=margin)
    cells = ss.segment_even(img, n)
    for i, (xs, xe) in enumerate(cells):
        center = (xs + xe) / 2
        true_center = margin + i * (tile_w + gap) + tile_w / 2
        assert abs(center - true_center) <= tile_w * 0.5, (i, center, true_center)


def test_segment_by_gaps_finds_boundaries():
    n = 7
    img, gap_centers = make_strip(n=n)
    cells = ss.segment_by_gaps(img, n)
    assert len(cells) == n
    # 内部边界应接近真实缝中心
    cut_points = [c[0] for c in cells[1:]]
    for cut, true in zip(cut_points, gap_centers):
        assert abs(cut - true) <= 8, (cut, true)


def test_segment_by_gaps_keeps_the_counting_trim_threshold():
    img, _ = make_strip(n=5, tile_w=40, gap=8, margin=20)
    # A weak trailing UI marker is visible at the default 0.25 column ratio,
    # but not at the 0.55 hand-card ratio used to count cards.
    marker_x = img.shape[1] - 8
    img[:18, marker_x:marker_x + 5] = 235

    cells = ss.segment_by_gaps(img, 5, min_col_ratio=0.55)

    assert len(cells) == 5
    assert cells[-1][1] < marker_x


def test_redness_detects_red_tiles():
    n = 5
    red_idx = (1, 3)
    img, _ = make_strip(n=n, red_idx=red_idx)
    cells = ss.segment_even(img, n)
    flags = [ss.cell_is_red(img[:, xs:xe]) for xs, xe in cells]
    assert [i for i, f in enumerate(flags) if f] == list(red_idx)


def test_redness_value_ordering():
    img, _ = make_strip(n=3, red_idx=(0,))
    cells = ss.segment_even(img, 3)
    reds = [ss.cell_redness(img[:, xs:xe]) for xs, xe in cells]
    assert reds[0] > 0.1
    assert reds[1] < 0.02 and reds[2] < 0.02


def test_empty_inputs_safe():
    assert ss.segment_even(None, 5) == []
    assert ss.segment_by_gaps(np.zeros((0, 0, 3), dtype=np.uint8), 5) == []
    assert ss.cell_redness(None) == 0.0
    assert ss.trim_horizontal(np.zeros((0, 0, 3), dtype=np.uint8)) == (0, 0)
