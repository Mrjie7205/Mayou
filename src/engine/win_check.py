"""胡牌判定：字牌"5 门子 + 15 张 + k=m 约束"模型。

字牌胡型公式（见 docs/07 §4）：
    胡型 = 5 个门子，每个门子是 对(2) / 坎(3) / 提(4) / 句话(3) / 绞牌(3)
    总张数恒等于 15（小七对例外为 14）
    设 k=对数, m=提数, j=3张组件数，则：
        k + m + j = 5
        2k + 4m + 3j = 15
    解出 m = k，即 **对的数量必须等于提的数量**。

合法 (k, m, j) 组合只有三种：
    (0, 0, 5)：5 个 3 张组件（无对无提）
    (1, 1, 3)：1 对 + 1 提 + 3 个 3 张组件
    (2, 2, 1)：2 对 + 2 提 + 1 个 3 张组件

特殊胡型：天/地/五福归 5 门子结构（仅触发条件特殊），
小七对/双龙不属 5 门子，单独判定。
"""
from __future__ import annotations

from collections import Counter
from functools import lru_cache

from src.engine.components import (
    can_take_pair_at,
    can_take_ti_at,
    possible_3_components_at,
    subtract,
)
from src.engine.hand import Hand
from src.engine.tiles import ALL_KINDS, Tile


_TILE_INDEX = {tile: index for index, tile in enumerate(ALL_KINDS)}
_PARTITION_CACHE_SIZE = 65536


def can_win(hand: Hand, win_tile: Tile | None = None) -> bool:
    if standard_can_win(hand, win_tile):
        return True
    if win_tile is not None:
        return False  # Opening bonuses are not ordinary draws.
    if check_xiao_qi_dui(hand, win_tile):
        return True
    if check_shuang_long(hand, win_tile):
        return True
    return False


def standard_can_win(hand: Hand, win_tile: Tile | None = None) -> bool:
    """5 门子 + 15 张 + k=m 约束。"""
    meld_count = len(hand.melds)
    meld_tile_count = sum(m.size for m in hand.melds)

    n_menzi_needed = 5 - meld_count
    target_tiles = 15 - meld_tile_count

    if n_menzi_needed < 0:
        return False
    if hand.closed_size() + (1 if win_tile is not None else 0) != target_tiles:
        return False

    counts = [0] * len(ALL_KINDS)
    for tile, count in hand.closed.items():
        counts[_TILE_INDEX[tile]] = int(count)
    pairs = sum(m.size == 4 for m in hand.melds)
    if win_tile is not None:
        if win_tile in upgrade_tiles(hand):
            return locked_win(tuple(counts), n_menzi_needed, pairs + 1)
        counts[_TILE_INDEX[win_tile]] += 1
    return locked_win(tuple(counts), n_menzi_needed, pairs)


def upgrade_tiles(hand: Hand) -> frozenset[Tile]:
    return frozenset(
        m.tiles[0] for m in hand.melds
        if m.type in ("wei", "peng", "an_ke", "kan", "kan_or_wei")
        and len(m.tiles) == 3 and len(set(m.tiles)) == 1
    )


@lru_cache(maxsize=65536)
def locked_win(counts: tuple[int, ...], groups: int, pairs: int) -> bool:
    """Strip indivisible triples/quads before any pair, phrase or jiao branch."""
    if max(counts) >= 3:
        rest = list(counts)
        for index, count in enumerate(counts):
            if count > 4:
                return False
            if count >= 3:
                rest[index] = 0
                groups -= 1
                pairs += count == 4
        counts = tuple(rest)
    if groups < pairs or 3 * groups - pairs != sum(counts):
        return False
    return _partition_counts(counts, pairs, 0, groups - pairs)


def _partition_into_reference(
    tiles: Counter,
    n_pair: int,
    n_ti: int,
    n_three: int,
) -> bool:
    """按 (对, 提, 3张组件) 三元组拆 tiles。

    通过显式三元组分类避免"自由选择对子"导致违反 k=m 全局约束。
    """
    if n_pair == 0 and n_ti == 0 and n_three == 0:
        return sum(tiles.values()) == 0
    if not tiles:
        return False

    anchor = min(tiles.keys(), key=lambda t: (t.case, t.num))

    if n_pair > 0 and can_take_pair_at(anchor, tiles):
        new_tiles = subtract(tiles, (anchor, anchor))
        if _partition_into_reference(
            new_tiles, n_pair - 1, n_ti, n_three,
        ):
            return True

    if n_ti > 0 and can_take_ti_at(anchor, tiles):
        new_tiles = subtract(tiles, (anchor,) * 4)
        if _partition_into_reference(
            new_tiles, n_pair, n_ti - 1, n_three,
        ):
            return True

    if n_three > 0:
        for comp in possible_3_components_at(anchor, tiles):
            new_tiles = subtract(tiles, comp)
            if _partition_into_reference(
                new_tiles, n_pair, n_ti, n_three - 1,
            ):
                return True

    return False


def _take_counts(
    counts: tuple[int, ...],
    indices: tuple[int, ...],
) -> tuple[int, ...]:
    updated = list(counts)
    for index in indices:
        updated[index] -= 1
    return tuple(updated)


@lru_cache(maxsize=_PARTITION_CACHE_SIZE)
def _partition_counts(
    counts: tuple[int, ...],
    n_pair: int,
    n_ti: int,
    n_three: int,
) -> bool:
    if n_pair == 0 and n_ti == 0 and n_three == 0:
        return not any(counts)
    try:
        anchor = next(
            index for index, count in enumerate(counts) if count
        )
    except StopIteration:
        return False

    if n_pair > 0 and counts[anchor] >= 2:
        if _partition_counts(
            _take_counts(counts, (anchor, anchor)),
            n_pair - 1,
            n_ti,
            n_three,
        ):
            return True

    if n_ti > 0 and counts[anchor] >= 4:
        if _partition_counts(
            _take_counts(counts, (anchor,) * 4),
            n_pair,
            n_ti - 1,
            n_three,
        ):
            return True

    if n_three <= 0:
        return False
    if counts[anchor] >= 3 and _partition_counts(
        _take_counts(counts, (anchor,) * 3),
        n_pair,
        n_ti,
        n_three - 1,
    ):
        return True

    rank_index = anchor % 10
    if (
        rank_index <= 7
        and counts[anchor + 1] >= 1
        and counts[anchor + 2] >= 1
        and _partition_counts(
            _take_counts(counts, (anchor, anchor + 1, anchor + 2)),
            n_pair,
            n_ti,
            n_three - 1,
        )
    ):
        return True

    if (
        rank_index == 1
        and counts[anchor + 5] >= 1
        and counts[anchor + 8] >= 1
        and _partition_counts(
            _take_counts(counts, (anchor, anchor + 5, anchor + 8)),
            n_pair,
            n_ti,
            n_three - 1,
        )
    ):
        return True

    if anchor < 10:
        partner = anchor + 10
        if (
            counts[anchor] >= 2
            and counts[partner] >= 1
            and _partition_counts(
                _take_counts(counts, (anchor, anchor, partner)),
                n_pair,
                n_ti,
                n_three - 1,
            )
        ):
            return True
        if (
            counts[anchor] >= 1
            and counts[partner] >= 2
            and _partition_counts(
                _take_counts(counts, (anchor, partner, partner)),
                n_pair,
                n_ti,
                n_three - 1,
            )
        ):
            return True
    return False


def _partition_into(
    tiles: Counter,
    n_pair: int,
    n_ti: int,
    n_three: int,
) -> bool:
    counts = [0] * len(ALL_KINDS)
    for tile, count in tiles.items():
        counts[_TILE_INDEX[tile]] = int(count)
    return _partition_counts(tuple(counts), n_pair, n_ti, n_three)


def check_xiao_qi_dui(hand: Hand, win_tile: Tile | None = None) -> bool:
    """小七对：起手 14 张恰好 7 对（无副露）。唯一 14 张胡型。"""
    if hand.melds:
        return False
    if hand.closed_size() + (1 if win_tile is not None else 0) != 14:
        return False
    full = Counter(hand.closed)
    if win_tile is not None:
        full[win_tile] += 1
    if sum(full.values()) != 14:
        return False
    return all(c == 2 for c in full.values()) and len(full) == 7


def check_shuang_long(hand: Hand, win_tile: Tile | None = None) -> bool:
    """双龙：起手有 2 个一提（2×4=8 张同字号组），无副露。

    起手即胡，剩余 6-7 张不要求成型（字牌特殊起手胡）。
    """
    if hand.melds:
        return False
    if hand.closed_size() + int(win_tile is not None) not in (14, 15):
        return False
    fours = sum(
        1
        for tile, count in hand.closed.items()
        if count + (1 if tile == win_tile else 0) == 4
    )
    return fours >= 2


def waiting_tiles(hand: Hand) -> list[Tile]:
    """听张：能让你胡的所有牌。"""
    if hand.total_size() != 14:
        return []
    return [k for k in ALL_KINDS if standard_can_win(hand, k)]


def is_tenpai(hand: Hand) -> bool:
    return bool(waiting_tiles(hand))
