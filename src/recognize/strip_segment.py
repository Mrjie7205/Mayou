"""牌条切分与颜色特征(S2 "找牌边界" + 红色字号判别)。

四宫格里云手机牌面小,且原始 recognize_strip 用"等分切格"会把头像/空毡面
边距算进去、对牌不严格等距很脆。本模块提供:
1. 去边距:牌面(白)叠在暗毡上 -> 阈值出白掩膜,按列投影找牌条左右真实边界。
2. 缝隙检测:相邻牌之间有暗缝 -> 投影低谷连通段中心即牌界。
3. 红色字号特征:2/7/10 字是红色,cell_redness 给红字占比,可与 Tile.is_red 交叉校验。

纯 numpy + cv2,无 UI 依赖,可用合成图单测。
"""
from __future__ import annotations

import numpy as np

TILE_GRAY_THRESHOLD = 150


def tile_mask(strip_bgr, threshold: int = TILE_GRAY_THRESHOLD):
    """返回二值掩膜:牌面(亮)=255,背景(暗毡)=0。"""
    if strip_bgr is None or strip_bgr.size == 0:
        return np.zeros((0, 0), dtype=np.uint8)
    gray = strip_bgr.mean(axis=2) if strip_bgr.ndim == 3 else strip_bgr
    return ((gray >= threshold) * 255).astype(np.uint8)


def column_fill_ratio(mask):
    """每列白色像素占比(0..1)。"""
    if mask.size == 0:
        return np.zeros((0,), dtype=float)
    return mask.mean(axis=0) / 255.0


def trim_horizontal(strip_bgr, threshold: int = TILE_GRAY_THRESHOLD, min_col_ratio: float = 0.25):
    """找牌条左右边界(裁掉头像/空毡边距)。返回 (left, right),right 为开区间。"""
    mask = tile_mask(strip_bgr, threshold)
    if mask.size == 0:
        return 0, 0
    ratio = column_fill_ratio(mask)
    cols = np.where(ratio >= min_col_ratio)[0]
    if cols.size == 0:
        return 0, mask.shape[1]
    return int(cols[0]), int(cols[-1]) + 1


def segment_even(strip_bgr, expected_count: int, *, trim: bool = True, threshold: int = TILE_GRAY_THRESHOLD):
    """先去边距再等分,返回每格 (x_start, x_end)(相对原图坐标)。"""
    if strip_bgr is None or strip_bgr.size == 0 or expected_count <= 0:
        return []
    w = strip_bgr.shape[1]
    left, right = (trim_horizontal(strip_bgr, threshold) if trim else (0, w))
    if right <= left:
        left, right = 0, w
    span = right - left
    cell = span / expected_count
    out = []
    for i in range(expected_count):
        xs = left + int(round(i * cell))
        xe = right if i == expected_count - 1 else left + int(round((i + 1) * cell))
        out.append((xs, xe))
    return out


def segment_by_gaps(
    strip_bgr,
    expected_count: int,
    *,
    threshold: int = TILE_GRAY_THRESHOLD,
    valley_ratio: float = 0.5,
    min_col_ratio: float = 0.25,
):
    """用列投影的暗缝(连通低谷段)切分。缝多于所需时取最宽的 N-1 段。

    找不到足够缝时回退等分。
    """
    if strip_bgr is None or strip_bgr.size == 0 or expected_count <= 0:
        return []
    left, right = trim_horizontal(
        strip_bgr, threshold, min_col_ratio=min_col_ratio,
    )
    if right <= left:
        return segment_even(strip_bgr, expected_count, trim=False, threshold=threshold)
    ratio = column_fill_ratio(tile_mask(strip_bgr, threshold))[left:right]
    if expected_count == 1 or ratio.size < expected_count * 2:
        left, right = trim_horizontal(
            strip_bgr, threshold, min_col_ratio=min_col_ratio,
        )
        if right <= left:
            return segment_even(strip_bgr, expected_count, threshold=threshold)
        span = right - left
        cell = span / expected_count
        return [
            (
                left + int(round(i * cell)),
                right if i == expected_count - 1 else left + int(round((i + 1) * cell)),
            )
            for i in range(expected_count)
        ]

    thr = float(ratio.mean()) * valley_ratio
    low = ratio < thr

    runs = []
    i = 0
    n = low.size
    while i < n:
        if low[i]:
            j = i
            while j < n and low[j]:
                j += 1
            runs.append(((i + j - 1) / 2.0, j - i))  # (center, width)
            i = j
        else:
            i += 1

    if len(runs) < expected_count - 1:
        span = right - left
        cell = span / expected_count
        return [
            (
                left + int(round(i * cell)),
                right if i == expected_count - 1 else left + int(round((i + 1) * cell)),
            )
            for i in range(expected_count)
        ]

    widest = sorted(runs, key=lambda r: r[1], reverse=True)[: expected_count - 1]
    cut_idx = sorted(int(round(c)) for c, _ in widest)
    bounds = [left] + [left + c for c in cut_idx] + [right]
    return [(bounds[k], bounds[k + 1]) for k in range(expected_count)]


def cell_redness(cell_bgr, center_frac: float = 0.6) -> float:
    """格内红字像素占比(0..1)。只看中心区域。红字判据:R 明显大于 G、B。"""
    if cell_bgr is None or cell_bgr.size == 0 or cell_bgr.ndim != 3:
        return 0.0
    h, w = cell_bgr.shape[:2]
    my = int(h * (1 - center_frac) / 2)
    mx = int(w * (1 - center_frac) / 2)
    core = cell_bgr[my:h - my, mx:w - mx].astype(np.int16)
    if core.size == 0:
        core = cell_bgr.astype(np.int16)
    b, g, r = core[:, :, 0], core[:, :, 1], core[:, :, 2]
    red = (r - g > 60) & (r - b > 60) & (r > 100)
    return float(red.mean())


def cell_is_red(cell_bgr, min_ratio: float = 0.02) -> bool:
    """格内是否为红色字号(2/7/10)。"""
    return cell_redness(cell_bgr) >= min_ratio
