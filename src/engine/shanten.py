"""向听数：当前手牌距离胡牌的最少摸打步数。

字牌胡型 = 5 门子 + k=m + 15 张（见 win_check.py）。
shanten 是启发式估算，**通过限制"对子作完整门子"次数 ≤ 理论最大提数**
近似满足 k=m 约束（Gemini 评审 2026-05 建议）。

距离公式：
    distance = max(2 * (n_menzi - c - d) + d, 0)
其中：
    n_menzi          = 5 - len(melds)：还要凑的门子数
    c                = 暗手能拆出的完整门子数（对 / 坎 / 提 / 句话 / 绞牌）
    d                = 半门子数（差 1 张能升完整门子）
    max_pair_as_full = 暗手对子能作完整门子的上限 = 副露提数 + 暗手 4 张相同牌组数
    超过 max_pair_as_full 的对子只能走半门子（升坎 / 升绞牌）

若 shanten == 0 → 听牌或已胡。
"""
from __future__ import annotations

from collections import Counter
from functools import lru_cache

from src.engine.components import (
    possible_components_at,
    possible_partials_at,
    subtract,
)
from src.engine.hand import Hand, Meld
from src.engine.tiles import ALL_KINDS
from src.engine.win_check import standard_can_win, is_tenpai, upgrade_tiles


SHANTEN_CACHE_SIZE = 131072
DECOMPOSITION_CACHE_SIZE = 524288


def _shanten_key(hand: Hand) -> tuple[tuple[int, ...], tuple[tuple[str, int], ...]]:
    return (
        tuple(int(hand.closed.get(tile, 0)) for tile in ALL_KINDS),
        tuple(sorted((meld.type, meld.size) for meld in hand.melds)),
    )


@lru_cache(maxsize=SHANTEN_CACHE_SIZE)
def _cached_shanten(
    closed_counts: tuple[int, ...],
    meld_shapes: tuple[tuple[str, int], ...],
) -> int:
    closed = Counter({
        tile: count
        for tile, count in zip(ALL_KINDS, closed_counts)
        if count
    })
    melds = [
        Meld(meld_type, (), size)
        for meld_type, size in meld_shapes
    ]
    return _compute_shanten(Hand(closed=closed, melds=melds))


def shanten(hand: Hand) -> int:
    # The shape cache deliberately excludes meld identities. Only a known
    # upgrade can add a finishing draw not represented by that shape.
    if hand.total_size() == 14 and any(
        standard_can_win(hand, tile) for tile in upgrade_tiles(hand)
    ):
        return 0
    return _cached_shanten(*_shanten_key(hand))


def clear_shanten_cache() -> None:
    _cached_shanten.cache_clear()
    _cached_max_decomposition_counts.cache_clear()


def shanten_cache_info():
    return _cached_shanten.cache_info()


def decomposition_cache_info():
    return _cached_max_decomposition_counts.cache_info()


def _compute_shanten(hand: Hand) -> int:
    if standard_can_win(hand):
        return 0
    if is_tenpai(hand):
        return 0

    n_menzi_needed = 5 - len(hand.melds)
    if n_menzi_needed < 0:
        return 99

    counts = tuple(hand.closed[t] for t in ALL_KINDS)
    return decomposition_distance(
        counts, n_menzi_needed, sum(m.size == 4 for m in hand.melds),
    )


def decomposition_distance(
    counts: tuple[int, ...], n_menzi_needed: int, max_pair_as_full: int,
) -> int:
    """Shape estimate for non-winning draws, excluding locked groups."""
    if max(counts) >= 3:
        n_menzi_needed -= sum(c >= 3 for c in counts)
        max_pair_as_full += counts.count(4)
        counts = tuple(c if c < 3 else 0 for c in counts)
    if n_menzi_needed < 0:
        return 99
    c, d = _cached_max_decomposition_counts(
        counts, n_menzi_needed, max_pair_as_full, 0,
    )

    if c + d > n_menzi_needed:
        d = n_menzi_needed - c
    if d < 0:
        d = 0
    dist = 2 * (n_menzi_needed - c - d) + d
    return max(dist, 1)


def _decrement_counts(
    counts: tuple[int, ...],
    indices: tuple[int, ...],
) -> tuple[int, ...]:
    updated = list(counts)
    for index in indices:
        updated[index] -= 1
    return tuple(updated)


@lru_cache(maxsize=DECOMPOSITION_CACHE_SIZE)
def _cached_max_decomposition_counts(
    counts: tuple[int, ...],
    n_needed: int,
    max_pair_as_full: int,
    pair_used: int,
) -> tuple[int, int]:
    """Return the best decomposition for an immutable 20-kind count state."""
    if n_needed == 0 or not any(counts):
        return (0, 0)

    anchor = next(index for index, count in enumerate(counts) if count)
    rank_index = anchor % 10
    best = (0, 0)

    if counts[anchor] >= 2 and pair_used < max_pair_as_full:
        sub = _cached_max_decomposition_counts(
            _decrement_counts(counts, (anchor, anchor)),
            n_needed - 1,
            max_pair_as_full,
            pair_used + 1,
        )
        best = max(best, (sub[0] + 1, sub[1]))

    components: list[tuple[int, ...]] = []
    if counts[anchor] >= 3:
        components.append((anchor,) * 3)
    if counts[anchor] >= 4:
        components.append((anchor,) * 4)
    if (
        rank_index <= 7
        and counts[anchor + 1] >= 1
        and counts[anchor + 2] >= 1
    ):
        components.append((anchor, anchor + 1, anchor + 2))
    if (
        rank_index == 1
        and counts[anchor + 5] >= 1
        and counts[anchor + 8] >= 1
    ):
        components.append((anchor, anchor + 5, anchor + 8))
    if anchor < 10:
        partner = anchor + 10
        if counts[anchor] >= 2 and counts[partner] >= 1:
            components.append((anchor, anchor, partner))
        if counts[anchor] >= 1 and counts[partner] >= 2:
            components.append((anchor, partner, partner))
    for component in components:
        sub = _cached_max_decomposition_counts(
            _decrement_counts(counts, component),
            n_needed - 1,
            max_pair_as_full,
            pair_used,
        )
        best = max(best, (sub[0] + 1, sub[1]))

    partials: list[tuple[int, ...]] = []
    if counts[anchor] >= 2:
        partials.append((anchor, anchor))
    if rank_index <= 8 and counts[anchor + 1] >= 1:
        partials.append((anchor, anchor + 1))
    if rank_index <= 7 and counts[anchor + 2] >= 1:
        partials.append((anchor, anchor + 2))
    if rank_index == 1:
        if counts[anchor + 5] >= 1:
            partials.append((anchor, anchor + 5))
        if counts[anchor + 8] >= 1:
            partials.append((anchor, anchor + 8))
    if rank_index == 6 and counts[anchor + 3] >= 1:
        partials.append((anchor, anchor + 3))
    if anchor < 10 and counts[anchor + 10] >= 1:
        partials.append((anchor, anchor + 10))
    for partial in partials:
        sub = _cached_max_decomposition_counts(
            _decrement_counts(counts, partial),
            n_needed - 1,
            max_pair_as_full,
            pair_used,
        )
        best = max(best, (sub[0], sub[1] + 1))

    sub = _cached_max_decomposition_counts(
        _decrement_counts(counts, (anchor,)),
        n_needed,
        max_pair_as_full,
        pair_used,
    )
    return max(best, sub)


def _max_decomposition(
    tiles: Counter,
    n_needed: int,
    max_pair_as_full: int,
    pair_used: int,
    cache: dict,
) -> tuple[int, int]:
    """回溯找最大化 (完整门子数, 半门子数)。

    `pair_used` 跟踪已用作完整门子的对子数，必须 < max_pair_as_full
    才能再把对子算作完整门子；超出时对子只能走半门子分支。
    这避免了"5 对没提"被误判为接近胡。
    """
    if n_needed == 0 or not tiles:
        return (0, 0)

    key = (tuple(sorted(tiles.items())), n_needed, pair_used)
    if key in cache:
        return cache[key]

    anchor = min(tiles.keys(), key=lambda t: (t.case, t.num))
    best = (0, 0)

    # 对作为完整门子（受 max_pair_as_full 限制）
    if tiles[anchor] >= 2 and pair_used < max_pair_as_full:
        new_tiles = subtract(tiles, (anchor, anchor))
        sub = _max_decomposition(
            new_tiles, n_needed - 1, max_pair_as_full, pair_used + 1, cache,
        )
        cand = (sub[0] + 1, sub[1])
        if cand > best:
            best = cand

    # 坎/提/句话/绞牌作为完整门子
    for comp in possible_components_at(anchor, tiles):
        new_tiles = subtract(tiles, comp)
        sub = _max_decomposition(
            new_tiles, n_needed - 1, max_pair_as_full, pair_used, cache,
        )
        cand = (sub[0] + 1, sub[1])
        if cand > best:
            best = cand

    # 半门子（差 1 张能成完整门子）—— 含对子作半门子的分支
    for partial in possible_partials_at(anchor, tiles):
        new_tiles = subtract(tiles, partial)
        sub = _max_decomposition(
            new_tiles, n_needed - 1, max_pair_as_full, pair_used, cache,
        )
        cand = (sub[0], sub[1] + 1)
        if cand > best:
            best = cand

    # anchor 作散张
    new_tiles = Counter(tiles)
    new_tiles[anchor] -= 1
    if new_tiles[anchor] == 0:
        del new_tiles[anchor]
    sub = _max_decomposition(
        new_tiles, n_needed, max_pair_as_full, pair_used, cache,
    )
    if sub > best:
        best = sub

    cache[key] = best
    return best
