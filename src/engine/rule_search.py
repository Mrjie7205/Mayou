"""Deterministic two-draw search from a single player's known tiles.

For each first draw, choose a legal discard *before* seeing the second draw.
Weights sample the unseen pool without replacement. No inferred opponent hand
or speculative future chi/peng is used as established evidence.
"""

from __future__ import annotations

from collections import Counter
from functools import lru_cache

from src.engine.components import SUPPORT_PAIRS
from src.engine.hand import Hand
from src.engine.monte_carlo import AttackScore
from src.engine.score import SCORE_DRAW_PER_PLAYER, SOURCE_SELF_DRAW, WinScore
from src.engine.special_hu import WinContext, WinKind, classify_win
from src.engine.shanten import decomposition_distance, shanten
from src.engine.tiles import ALL_KINDS, Tile
from src.engine.win_check import _partition_counts, locked_win, upgrade_tiles


_INDEX = {t: i for i, t in enumerate(ALL_KINDS)}
_DRAW_POINTS = {kind: 3 * points for kind, points in SCORE_DRAW_PER_PLAYER.items()}


def _change(counts: tuple[int, ...], i: int, delta: int) -> tuple[int, ...]:
    return counts[:i] + (counts[i] + delta,) + counts[i + 1 :]


def _indices():
    # Index by the smallest *held* tile. The missing tile can be smaller.
    partial = [[] for _ in ALL_KINDS]
    whole = [set() for _ in ALL_KINDS]
    for tile, supports in SUPPORT_PAIRS.items():
        i = _INDEX[tile]
        for a, b in supports:
            j, k = _INDEX[a], _INDEX[b]
            partial[j].append((k, i))
            x, y, z = sorted((i, j, k))
            whole[x].add((y, z))
    return partial, whole


_PARTIAL, _WHOLE = _indices()


@lru_cache(maxsize=65536)
def _one_missing(counts: tuple[int, ...], pairs: int, triples: int) -> int:
    """Bitmask of possible completions. Each partition lacks exactly one tile."""
    anchor = next(i for i, n in enumerate(counts) if n)
    work = list(counts)
    work[anchor] -= 1
    mask = 0
    if pairs:
        if _partition_counts(tuple(work), pairs - 1, 0, triples):
            mask |= 1 << anchor
        if work[anchor]:
            work[anchor] -= 1
            mask |= _one_missing(tuple(work), pairs - 1, triples)
            work[anchor] += 1
    if triples:
        for j, draw in _PARTIAL[anchor]:
            if work[j]:
                work[j] -= 1
                if _partition_counts(tuple(work), pairs, 0, triples - 1):
                    mask |= 1 << draw
                work[j] += 1
        for j, k in _WHOLE[anchor]:
            if work[j] and work[k] > (j == k):
                work[j] -= 1
                work[k] -= 1
                mask |= _one_missing(tuple(work), pairs, triples - 1)
                work[j] += 1
                work[k] += 1
    return mask


@lru_cache(maxsize=32768)
def _finishes(counts: tuple[int, ...], groups: int, pairs: int) -> tuple[int, ...]:
    if sum(counts) != 3 * groups - pairs - 1:
        return ()
    free = counts
    if max(counts) >= 3:
        groups -= sum(c >= 3 for c in counts)
        pairs += counts.count(4)
        free = tuple(c if c < 3 else 0 for c in counts)
    if groups < pairs or not any(free):
        return ()
    mask = _one_missing(free, pairs, groups - pairs)
    # A new third copy must form a locked group. A fourth converts one
    # existing triple to a quad and requires one additional pair.
    for i, c in enumerate(counts):
        if c < 2:
            continue
        mask &= ~(1 << i)
        if (
            c == 2
            and groups > pairs
            and _partition_counts(
                _change(free, i, -2),
                pairs,
                0,
                groups - pairs - 1,
            )
        ):
            mask |= 1 << i
        if (
            c == 3
            and groups > pairs
            and _partition_counts(
                free,
                pairs + 1,
                0,
                groups - pairs - 1,
            )
        ):
            mask |= 1 << i
    return tuple(i for i in range(len(counts)) if mask & (1 << i))


def _wait_values(counts, groups, pairs, upgrades):
    for i in _finishes(counts, groups, pairs):
        if i not in upgrades:
            kind = {2: "wei_hu", 3: "ti_hu"}.get(counts[i], "normal")
            yield i, _DRAW_POINTS[kind]
    if upgrades and locked_win(counts, groups, pairs + 1):
        for i, kind in upgrades.items():
            yield i, _DRAW_POINTS[kind]


def _continuation(counts, groups, pairs, pool, drawn, upgrades, unsafe):
    """Best conditional (points, winning copies) for the next unknown draw."""
    best = (0, 0)
    for i, count in enumerate(counts):
        if not 0 < count < 3 or i in unsafe:
            continue
        after = _change(counts, i, -1)
        gain = wins = 0
        for j, points in _wait_values(after, groups, pairs, upgrades):
            copies = pool[j] - int(j == drawn)
            wins += copies
            gain += copies * points
        best = max(best, (gain, wins))
    return best


def alarm_win_points(after: Hand, tile: Tile) -> int:
    """Restrict an explicitly declared alarm to a fifth peng or a run win."""
    kind = classify_win(after, tile, WinContext(turn_number=1, is_baojing=True))
    if kind == WinKind.WU_FU:
        return WinScore.for_special(kind.value, SOURCE_SELF_DRAW).total_received
    if kind == WinKind.PAO_HU:
        return _DRAW_POINTS["pao_hu"]
    return 0


def evaluate_rule_discards(
    hand: Hand,
    pool: Counter,
    candidates: list[Tile],
    unsafe: set[Tile],
    *,
    alerted: bool = False,
) -> list[AttackScore]:
    """Use one pre-discard pool for both attack and opponent exposure."""
    prior_claims = sum(m.type in ("peng", "wei") for m in hand.melds)
    # Non-winning third and fourth wei earn six from each opponent (docs/07 §6.3).
    wei_points = 18 if prior_claims in (2, 3) else 6
    unseen = tuple(pool[t] for t in ALL_KINDS)
    total = sum(unseen)
    groups = 5 - len(hand.melds)
    pairs = sum(m.size == 4 for m in hand.melds)
    danger = frozenset(_INDEX[t] for t in unsafe)
    upgrades = {
        _INDEX[t]: "pao_hu"
        if any(m.type == "peng" and t in m.tiles for m in hand.melds)
        else "ti_hu"
        for t in upgrade_tiles(hand)
    }
    scores = []
    for discard in candidates:
        after = hand.copy()
        after.remove(discard)
        counts = tuple(after.closed[t] for t in ALL_KINDS)
        waits = {
            i: value
            for i, value in _wait_values(counts, groups, pairs, upgrades)
            if unseen[i]
        }
        if alerted:
            # Under a declared alarm the legal winning transactions are
            # restricted. Only value the next draw, without assuming a reshuffle.
            waits = {
                i: points
                for i in waits
                if (points := alarm_win_points(after, ALL_KINDS[i]))
            }
        distance = shanten(after)
        immediate = sum(unseen[i] for i in waits)
        gain = sum(unseen[i] * value for i, value in waits.items())
        next_gain = next_wins = forced_points = 0
        improving = []
        for i, copies in enumerate(unseen):
            if not copies:
                continue
            if i in waits:
                improving.append(i)
                continue
            if alerted:
                continue
            # A known upgrade absorbs the draw. A new triple is locked by
            # its count and cannot be used as a discard or split into parts.
            if i in upgrades:
                drawn = counts
                new_pairs = pairs + 1
                if upgrades[i] == "ti_hu":
                    forced_points += copies * 24
            else:
                drawn = _change(counts, i, 1)
                new_pairs = pairs
                if counts[i] == 2:
                    forced_points += copies * wei_points
                elif counts[i] == 3:
                    forced_points += copies * 30
            points = wins = 0
            if distance <= 2 and total > 1:
                points, wins = _continuation(
                    drawn,
                    groups,
                    new_pairs,
                    unseen,
                    i,
                    upgrades,
                    danger,
                )
                next_gain += copies * points
                next_wins += copies * wins
            if not immediate and (
                wins or decomposition_distance(drawn, groups, new_pairs) < distance
            ):
                improving.append(i)

        denom = max(1, total)
        two = max(1, total * (total - 1))
        scores.append(
            AttackScore(
                tile=discard,
                shanten_after=distance,
                win_prob=immediate / denom + next_wins / two,
                expected_score=(gain + forced_points) / denom + next_gain / two,
                live_wait_count=immediate,
                live_wait_kinds=len(waits),
                waits=tuple(ALL_KINDS[i] for i in sorted(waits)),
                improving_count=sum(unseen[i] for i in improving),
                improving_tiles=tuple(ALL_KINDS[i] for i in improving),
                forced_gain=forced_points / denom,
                unseen_count=total,
            )
        )
    return scores
