"""Pure live action policy.

This module owns strategy decisions over recognized JSON state.  It has no ADB,
OpenCV, filesystem, or automation dependencies, so both the recommendation
panel and the optional auto player consume the same policy implementation.
"""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
from itertools import combinations
from typing import Any

from src.engine.components import SUPPORT_PAIRS, is_jiao, is_jvhua, structural_draws
from src.engine.monte_carlo import remaining_tile_pool
from src.engine.hand import Hand, Meld
from src.engine.shanten import shanten
from src.engine.tiles import (
    ALL_KINDS,
    DECK_COUNT_PER_KIND,
    Tile,
    parse,
    parse_many,
)
from src.engine.win_check import waiting_tiles
from src.recognize.perception import pile_strategy_signals


MIN_STRATEGY_TILE_CONFIDENCE = 0.65
MIN_DEGRADED_TILE_CONFIDENCE = 0.35
STRUCTURAL_DRAW_WEIGHT = 0.05
RESPONSE_DRAW_CACHE_SIZE = 32768
BASELINE_STRATEGY_PROFILE = "baseline_v1"
SAFE_STRATEGY_PROFILE = "baseline_safe_v2"
VALUE_STRATEGY_PROFILE = "baseline_value_v2"
VALUE_V3_STRATEGY_PROFILE = "baseline_value_v3"
SUPPORTED_STRATEGY_PROFILES = (
    BASELINE_STRATEGY_PROFILE,
    SAFE_STRATEGY_PROFILE,
    VALUE_STRATEGY_PROFILE,
    VALUE_V3_STRATEGY_PROFILE,
)
VALUE_CLAIM_MIN_LIVE_DRAWS = 6
VALUE_V3_CLAIM_MIN_LIVE_DRAWS = 12
VALUE_V3_DISCARD_MIN_LIVE_GAIN = 3
VALUE_V3_RED_PRESERVE_MAX_LIVE_LOSS = 2


def _validate_strategy_profile(strategy_profile: str) -> str:
    if strategy_profile not in SUPPORTED_STRATEGY_PROFILES:
        raise ValueError(
            f"unsupported baseline strategy profile: {strategy_profile}"
        )
    return strategy_profile


def _normalize_tile_code(code: str | None) -> str | None:
    if not code:
        return None
    try:
        return parse(str(code)).code
    except (TypeError, ValueError):
        return None


def strategy_melds(
    type_hints: list[str] | tuple[str, ...],
) -> list[Meld]:
    result = []
    for hint in type_hints:
        is_quad = hint in ("pao", "ti", "ti_or_pao", "quad_unknown")
        result.append(
            Meld(hint, (), 4 if is_quad else 3),
        )
    return result


def logical_meld_tile_count(self_layout: dict[str, Any]) -> int:
    total = 0
    for column in self_layout.get("columns", []):
        hint = column.get("type_hint")
        visible = int(column.get("visible_slots", 0))
        if hint is None:
            total += visible
        elif hint in ("pao", "ti", "ti_or_pao", "quad_unknown"):
            occupied = [
                slot.get("state")
                for slot in column.get("slots", [])
                if slot.get("state") != "empty"
            ]
            total += 3 if "occluded" in occupied else 4
        elif visible >= 2:
            total += 3
        else:
            total += visible
    return total


def _quality(
    hand: dict[str, Any],
    self_layout: dict[str, Any],
    *,
    response: bool,
) -> dict[str, Any]:
    recognized = hand["top"] + hand["bottom"]
    unknown_count = sum(code == "?" for code, _ in recognized)
    minimum = min((confidence for _, confidence in recognized), default=0.0)
    best_by_code: dict[str, float] = {}
    for code, confidence in recognized:
        best_by_code[code] = max(best_by_code.get(code, 0.0), confidence)
    unresolved = [
        (code, confidence)
        for code, confidence in recognized
        if confidence < MIN_STRATEGY_TILE_CONFIDENCE
        and best_by_code.get(code, 0.0) < MIN_STRATEGY_TILE_CONFIDENCE
    ]
    meld_count = logical_meld_tile_count(self_layout)
    visible_total = int(hand["detected_count"]) + meld_count
    proven_visible_quads = sum(
        column.get("type_hint")
        in ("pao", "ti", "ti_or_pao", "quad_unknown")
        and int(column.get("visible_slots", 0)) >= 4
        and not any(
            slot.get("state") == "occluded"
            for slot in column.get("slots", [])
        )
        for column in self_layout.get("columns", [])
    )
    ambiguous_quads = sum(
        int(column.get("visible_slots", 0)) >= 4
        and any(
            slot.get("state") == "occluded"
            for slot in column.get("slots", [])
        )
        for column in self_layout.get("columns", [])
    )
    inferred_quads = 0
    if not response:
        missing = 15 - visible_total
        if 0 < missing <= ambiguous_quads:
            inferred_quads = missing
            meld_count += missing
            visible_total += missing
    reasons = []
    if response:
        if hand.get("count_is_lower_bound") and visible_total < 14:
            reasons.append("response hand count is only a lower bound")
        if visible_total not in (13, 14):
            reasons.append(
                f"visible tile total is {visible_total}, expected 13 or 14",
            )
    elif not (
        visible_total == 15
        or visible_total == 16
        and proven_visible_quads > 0
    ):
        reasons.append(f"visible tile total is {visible_total}, expected 15")
    if unknown_count:
        label = "response tile(s)" if response else "hand tile(s)"
        reasons.append(f"{unknown_count} {label} are unknown")
    if unresolved:
        effective_minimum = min(confidence for _, confidence in unresolved)
        reasons.append(
            f"minimum tile confidence {effective_minimum:.2f} is below "
            f"{MIN_STRATEGY_TILE_CONFIDENCE:.2f}",
        )
    result = {
        "strategy_ready": not reasons,
        "visible_total": visible_total,
        "closed_tile_count": int(hand["detected_count"]),
        "meld_tile_count": meld_count,
        "unknown_count": unknown_count,
        "min_confidence": round(float(minimum), 2),
        "duplicate_supported_low_confidence_count": sum(
            confidence < MIN_STRATEGY_TILE_CONFIDENCE
            and best_by_code.get(code, 0.0) >= MIN_STRATEGY_TILE_CONFIDENCE
            for code, confidence in recognized
        ),
        "threshold": MIN_STRATEGY_TILE_CONFIDENCE,
        "reasons": reasons,
    }
    if response:
        result["count_is_lower_bound"] = bool(
            hand.get("count_is_lower_bound"),
        )
    else:
        result.update({
            "proven_visible_quad_count": proven_visible_quads,
            "proven_quad_turn": (
                visible_total == 16 and proven_visible_quads > 0
            ),
            "ambiguous_quad_count": ambiguous_quads,
            "inferred_occluded_quad_count": inferred_quads,
        })
    return result


def strategy_hand_quality(
    hand: dict[str, Any],
    self_layout: dict[str, Any],
) -> dict[str, Any]:
    return _quality(hand, self_layout, response=False)


def response_hand_quality(
    hand: dict[str, Any],
    self_layout: dict[str, Any],
) -> dict[str, Any]:
    return _quality(hand, self_layout, response=True)


def _remaining_improving_draws(
    hand: Hand,
    visible_public_counts: dict[str, int] | None = None,
) -> tuple[list[str], int]:
    closed_counts = tuple(
        int(hand.closed.get(tile, 0)) for tile in ALL_KINDS
    )
    # A known peng can win on the fourth copy. Preserve its identity in
    # the cache so two otherwise identical hands can have different waits.
    melds = tuple(hand.melds)
    public_counts = tuple(sorted(
        (
            str(code),
            max(0, min(DECK_COUNT_PER_KIND, int(count))),
        )
        for code, count in (visible_public_counts or {}).items()
    ))
    codes, count = _cached_remaining_improving_draws(
        closed_counts,
        melds,
        public_counts,
    )
    return list(codes), count


@lru_cache(maxsize=RESPONSE_DRAW_CACHE_SIZE)
def _cached_remaining_improving_draws(
    closed_counts: tuple[int, ...],
    melds: tuple[Meld, ...],
    public_counts: tuple[tuple[str, int], ...],
) -> tuple[tuple[str, ...], int]:
    closed = Counter({
        tile: count
        for tile, count in zip(ALL_KINDS, closed_counts)
        if count
    })
    codes, count = _compute_remaining_improving_draws(
        Hand(closed=closed, melds=list(melds)),
        dict(public_counts),
    )
    return tuple(codes), count


def clear_response_draw_cache() -> None:
    _cached_remaining_improving_draws.cache_clear()


def response_draw_cache_info():
    return _cached_remaining_improving_draws.cache_info()


def _compute_remaining_improving_draws(
    hand: Hand,
    visible_public_counts: dict[str, int] | None = None,
) -> tuple[list[str], int]:
    """Return live improving kinds and copies after confirmed public depletion."""
    public = Counter(visible_public_counts or {})
    current = shanten(hand)
    target_closed_size = 15 - sum(meld.size for meld in hand.melds)

    # A completed chi/peng leaves a full 15-tile shape that must discard
    # before the next draw. Evaluate that immediate discard once, then count
    # the live waits of the best resulting shape.
    if hand.closed_size() >= target_closed_size and hand.closed:
        ranked = _rank_post_claim_discards(
            hand,
            dict(public),
        )
        if not ranked:
            return [], 0
        return (
            list(ranked[0]["improving_codes"]),
            int(ranked[0]["remaining_improving_draws"]),
        )

    if current == 0:
        improving = waiting_tiles(hand)
    else:
        improving = []
        for tile in ALL_KINDS:
            drawn = hand.copy()
            drawn.add(tile)
            if shanten(drawn) < current:
                improving.append(tile)
    unseen = remaining_tile_pool(hand, Counter({t: public[t.code] for t in ALL_KINDS}))
    live_codes = []
    live_count = 0
    for tile in improving:
        remaining = unseen[tile]
        if remaining:
            live_codes.append(tile.code)
            live_count += remaining
    return live_codes, live_count


def _rank_post_claim_discards(
    hand: Hand,
    visible_public_counts: dict[str, int] | None = None,
    *,
    pao_danger_codes: set[str] | None = None,
    visible_discard_counts: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    """Rank the mandatory discard after a completed chi or peng."""
    public = Counter(visible_public_counts or {})
    danger = pao_danger_codes or set()
    discard_counts = visible_discard_counts or {}
    options = []
    for discard in sorted(hand.closed, key=lambda tile: tile.code):
        if hand.closed[discard] >= 3:
            continue
        after = hand.copy()
        after.remove(discard)
        public_after = public.copy()
        public_after[discard.code] += 1
        improving_codes, remaining_draws = _remaining_improving_draws(
            after,
            dict(public_after),
        )
        options.append({
            "code": discard.code,
            "shanten_after": shanten(after),
            "improving_codes": improving_codes,
            "improving_kind_count": len(improving_codes),
            "remaining_improving_draws": remaining_draws,
            "pao_danger": discard.code in danger,
            "visible_discard_count": int(
                discard_counts.get(discard.code, 0)
            ),
        })
    options.sort(key=lambda item: (
        item["shanten_after"],
        item["pao_danger"],
        -item["remaining_improving_draws"],
        -item["visible_discard_count"],
        item["code"],
    ))
    for rank, item in enumerate(options, start=1):
        item["rank"] = rank
        item["selected"] = rank == 1
    return options


def rank_discard_codes(
    hand_codes: list[str],
    bottom_codes: list[str],
    *,
    pao_danger_codes: set[str] | None = None,
    visible_discard_counts: dict[str, int] | None = None,
    visible_public_counts: dict[str, int] | None = None,
    meld_types: list[str] | tuple[str, ...] = (),
    strategy_profile: str = BASELINE_STRATEGY_PROFILE,
    discard_safety_counts: dict[str, int] | None = None,
    high_threat_safety_counts: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    strategy_profile = _validate_strategy_profile(strategy_profile)
    pao_danger_codes = pao_danger_codes or set()
    visible_discard_counts = visible_discard_counts or {}
    visible_public_counts = visible_public_counts or {}
    discard_safety_counts = discard_safety_counts or {}
    high_threat_safety_counts = high_threat_safety_counts or {}
    tiles = parse_many([code for code in hand_codes if code != "?"])
    if len(tiles) < 2:
        return []
    hand = Hand.from_tiles(tiles, strategy_melds(meld_types))
    public = Counter({t: int(visible_public_counts.get(t.code, 0)) for t in ALL_KINDS})
    unseen = remaining_tile_pool(hand, public)
    options = []
    for code in dict.fromkeys(code for code in bottom_codes if code != "?"):
        tile = parse(code)
        if not 0 < hand.closed[tile] < 3:
            continue
        after = hand.copy()
        after.remove(tile)
        neighbors = 0.0
        for delta, weight in ((-1, 1.5), (1, 1.5), (-2, 0.7), (2, 0.7)):
            number = tile.num + delta
            if 1 <= number <= 10:
                neighbors += hand.closed[Tile(tile.case, number)] * weight
        other_case = "U" if tile.case == "L" else "L"
        structure = (
            (hand.closed[tile] - 1) * 4.0
            + neighbors
            + hand.closed[Tile(other_case, tile.num)]
            + (0.5 if tile.is_red else 0.0)
        )
        after_shanten = shanten(after)
        structural_draw_codes, remaining_structural_draws = structural_draws(
            after.closed, unseen,
        )
        live_waits = [
            w for w in waiting_tiles(after) if unseen[w]
        ] if after_shanten == 0 else []
        live_count = sum(unseen[w] for w in live_waits)
        exhausted = after_shanten == 0 and not live_count and after.total_size() == 14
        discard_cost = (
            structure - STRUCTURAL_DRAW_WEIGHT * remaining_structural_draws
        )
        option = {
            "code": code,
            "shanten_after": after_shanten,
            "structural_draw_codes": structural_draw_codes,
            "remaining_structural_draws": remaining_structural_draws,
            "live_wait_count": live_count,
            "exhausted_wait": exhausted,
            "improving_codes": (
                [w.code for w in live_waits] if after_shanten == 0 else structural_draw_codes
            ),
            "remaining_improving_draws": (
                live_count if after_shanten == 0 else remaining_structural_draws
            ),
            "structure_strength": round(structure, 2),
            "discard_cost": round(discard_cost, 2),
            "pao_danger": code in pao_danger_codes,
            "visible_discard_count": visible_discard_counts.get(code, 0),
        }
        if strategy_profile != BASELINE_STRATEGY_PROFILE:
            option.update({
                "discard_safety_seat_count": int(
                discard_safety_counts.get(code, 0)
                ),
                "high_threat_safety_seat_count": int(
                    high_threat_safety_counts.get(code, 0)
                ),
                "discard_is_red": bool(tile.is_red),
            })
        options.append(option)
    if not options:
        return []

    def baseline_key(option):
        return (
            option["shanten_after"],
            option["pao_danger"],
            -option["visible_discard_count"],
            option["discard_cost"],
            option["code"],
        )

    if strategy_profile == SAFE_STRATEGY_PROFILE:
        options.sort(key=lambda option: (
            option["shanten_after"],
            option["pao_danger"],
            -option["high_threat_safety_seat_count"],
            -option["discard_safety_seat_count"],
            -option["visible_discard_count"],
            option["discard_cost"],
            option["code"],
        ))
    elif strategy_profile == VALUE_STRATEGY_PROFILE:
        options.sort(key=lambda option: (
            option["shanten_after"],
            option["pao_danger"],
            option["discard_is_red"],
            -option["remaining_structural_draws"],
            option["discard_cost"],
            -option["visible_discard_count"],
            option["code"],
        ))
    elif strategy_profile == VALUE_V3_STRATEGY_PROFILE:
        baseline_ranked = sorted(options, key=baseline_key)
        baseline = baseline_ranked[0]
        eligible = []
        for option in baseline_ranked[1:]:
            if (
                option["shanten_after"] != baseline["shanten_after"]
                or option["pao_danger"]
                or option["high_threat_safety_seat_count"]
                < baseline["high_threat_safety_seat_count"]
                or option["discard_safety_seat_count"]
                < baseline["discard_safety_seat_count"]
            ):
                continue
            live_gain = (
                option["remaining_structural_draws"]
                - baseline["remaining_structural_draws"]
            )
            red_preservation = bool(
                baseline["discard_is_red"]
                and not option["discard_is_red"]
                and live_gain >= -VALUE_V3_RED_PRESERVE_MAX_LIVE_LOSS
            )
            if (
                live_gain >= VALUE_V3_DISCARD_MIN_LIVE_GAIN
                or red_preservation
            ):
                eligible.append((option, live_gain, red_preservation))
        selected = baseline
        selected_reason = "baseline_retained"
        selected_live_gain = 0
        if eligible:
            selected, selected_live_gain, red_preservation = min(
                eligible,
                key=lambda row: (
                    row[0]["discard_is_red"],
                    -row[1],
                    row[0]["discard_cost"],
                    row[0]["code"],
                ),
            )
            selected_reason = (
                "bounded_red_preservation"
                if red_preservation
                and selected_live_gain < VALUE_V3_DISCARD_MIN_LIVE_GAIN
                else "verified_live_draw_gain"
            )
        options = [selected] + [
            option for option in baseline_ranked if option is not selected
        ]
        for option in options:
            option.update({
                "profile_baseline_code": baseline["code"],
                "profile_switch": option is selected and selected is not baseline,
                "profile_switch_reason": (
                    selected_reason if option is selected else None
                ),
                "profile_live_draw_delta": (
                    selected_live_gain if option is selected else None
                ),
            })
    else:
        options.sort(key=baseline_key)
    # A zero-copy wait cannot outrank a live alternative on distance alone.
    options.sort(key=lambda option: option["exhausted_wait"])
    if strategy_profile != BASELINE_STRATEGY_PROFILE:
        for rank, option in enumerate(options, start=1):
            option["rank"] = rank
            option["selected"] = rank == 1
            option["strategy_profile"] = strategy_profile
    return options


def evaluate_peng_claim(
    hand_codes: list[str],
    offered_code: str | None = None,
    meld_types: list[str] | tuple[str, ...] = (),
    visible_public_counts: dict[str, int] | None = None,
    *,
    pao_danger_codes: set[str] | None = None,
    visible_discard_counts: dict[str, int] | None = None,
    strategy_profile: str = BASELINE_STRATEGY_PROFILE,
) -> dict[str, Any]:
    strategy_profile = _validate_strategy_profile(strategy_profile)
    raw_offered_code = offered_code
    offered_code = _normalize_tile_code(offered_code)
    if raw_offered_code is not None and offered_code is None:
        return {
            "take": False,
            "tile": None,
            "reason": "offered tile is invalid",
        }
    parsed = parse_many([code for code in hand_codes if code != "?"])
    counts = Counter(parsed)
    if offered_code:
        offered = parse(offered_code)
        candidates = [offered] if counts[offered] == 2 else []
    else:
        candidates = [tile for tile, count in counts.items() if count == 2]
    if len(candidates) != 1:
        return {
            "take": False,
            "tile": None,
            "reason": "offered peng pair is unavailable or ambiguous",
        }
    tile = candidates[0]
    hand = Hand.from_tiles(parsed, strategy_melds(meld_types))
    before = shanten(hand)
    after_hand = hand.copy()
    after_hand.remove(tile)
    after_hand.remove(tile)
    after_hand.melds.append(Meld("peng", (tile,) * 3))
    after = shanten(after_hand)
    public_after = Counter(visible_public_counts or {})
    public_after[tile.code] = max(1, public_after[tile.code]) + 2
    improves = before > 0 and after < before
    post_discard_options = []
    selected_post_discard = None
    value_frontier = bool(
        strategy_profile in {
            VALUE_STRATEGY_PROFILE,
            VALUE_V3_STRATEGY_PROFILE,
        }
        and before > 0
        and after <= before
        and (
            strategy_profile != VALUE_V3_STRATEGY_PROFILE
            or before <= 2
        )
    )
    if improves or value_frontier:
        post_discard_options = _rank_post_claim_discards(
            after_hand,
            dict(public_after),
            pao_danger_codes=pao_danger_codes,
            visible_discard_counts=visible_discard_counts,
        )
        selected_post_discard = (
            post_discard_options[0] if post_discard_options else None
        )
        improving_codes = list(
            (selected_post_discard or {}).get("improving_codes") or []
        )
        remaining_draws = int(
            (selected_post_discard or {}).get(
                "remaining_improving_draws", 0,
            )
        )
        draw_analysis = "complete"
    else:
        improving_codes, remaining_draws = [], 0
        draw_analysis = (
            "skipped_no_shanten_improvement"
            if strategy_profile == BASELINE_STRATEGY_PROFILE
            else "skipped_outside_profile_claim_frontier"
        )
    gate_live_draws = visible_public_counts is not None
    selected_post_shanten = (
        (selected_post_discard or {}).get("shanten_after")
    )
    value_take = bool(
        value_frontier
        and not improves
        and gate_live_draws
        and selected_post_shanten is not None
        and int(selected_post_shanten) <= before
        and remaining_draws >= (
            VALUE_V3_CLAIM_MIN_LIVE_DRAWS
            if strategy_profile == VALUE_V3_STRATEGY_PROFILE
            else VALUE_CLAIM_MIN_LIVE_DRAWS
        )
        and not bool((selected_post_discard or {}).get("pao_danger"))
        and (
            strategy_profile != VALUE_V3_STRATEGY_PROFILE
            or tile.is_red
        )
    )
    take = (
        improves and (not gate_live_draws or remaining_draws > 0)
    ) or value_take
    if take and (
        selected_post_shanten is None or selected_post_shanten > before
        or selected_post_discard["pao_danger"]
    ):
        take = False
        value_take = False
    result = {
        "take": take,
        "tile": tile.code,
        "shanten_before": before,
        "shanten_after": after,
        "draw_analysis": draw_analysis,
        "post_claim_discard": (
            (selected_post_discard or {}).get("code")
        ),
        "post_discard_shanten": (
            (selected_post_discard or {}).get("shanten_after")
        ),
        "post_claim_discard_options": post_discard_options,
        "reason": (
            "same-shanten peng preserves post-discard shape and adds exposed value"
            if value_take
            else "unique pair and peng strictly improves shanten"
            if take and not gate_live_draws
            else "unique pair improves shanten with confirmed live follow-up draws"
            if take
            else "preserve current hand or tenpai"
            if not improves
            else "mandatory discard is unsafe or worsens the hand"
            if remaining_draws else "peng improves shanten but every follow-up draw is exhausted"
        ),
        "claim_evidence": {
            "shanten_gain": before - after,
            "post_discard_shanten": (
                (selected_post_discard or {}).get("shanten_after")
            ),
            "remaining_improving_draws": remaining_draws,
            "pao_danger_avoided": bool(
                selected_post_discard
                and not selected_post_discard.get("pao_danger")
                and any(
                    option.get("pao_danger")
                    for option in post_discard_options
                )
            ),
            "gates": {
                "strict_shanten_improvement": improves,
                "live_draws_available": (
                    remaining_draws > 0 if gate_live_draws else None
                ),
            },
        },
    }
    if strategy_profile != BASELINE_STRATEGY_PROFILE:
        result["strategy_profile"] = strategy_profile
        result["claim_evidence"]["gates"][
            "value_profile_same_shanten_claim"
        ] = value_take
    if gate_live_draws:
        result.update({
            "improving_codes": improving_codes,
            "remaining_improving_draws": remaining_draws,
        })
    return result


def _mandatory_groups(remaining: Counter, offered: Tile):
    """Enumerate every legal way to put down the remaining offered copies."""
    if not remaining[offered]:
        yield ()
        return
    if remaining[offered] >= 3:
        return
    for a, b in SUPPORT_PAIRS[offered]:
        group = (offered, a, b)
        required = Counter(group)
        if not required <= remaining or any(remaining[t] >= 3 for t in required):
            continue
        for rest in _mandatory_groups(remaining - required, offered):
            yield (group, *rest)


def evaluate_chi_claim(
    hand_codes: list[str],
    offered_code: str | None,
    meld_types: list[str] | tuple[str, ...] = (),
    visible_public_counts: dict[str, int] | None = None,
    *,
    pao_danger_codes: set[str] | None = None,
    visible_discard_counts: dict[str, int] | None = None,
    strategy_profile: str = BASELINE_STRATEGY_PROFILE,
) -> dict[str, Any]:
    strategy_profile = _validate_strategy_profile(strategy_profile)
    offered_code = _normalize_tile_code(offered_code)
    if not offered_code:
        return {
            "take": False,
            "offered_tile": None,
            "reason": "offered tile unknown",
        }
    parsed = parse_many([code for code in hand_codes if code != "?"])
    offered = parse(offered_code)
    options: dict[tuple[str, ...], tuple[Tile, Tile]] = {}
    held = Counter(parsed)
    for first_index, second_index in combinations(range(len(parsed)), 2):
        support = (parsed[first_index], parsed[second_index])
        if any(held[t] >= 3 for t in support):
            continue
        triple = (offered, *support)
        if is_jvhua(triple) or is_jiao(triple):
            options[tuple(sorted(tile.code for tile in support))] = support
    if not options:
        return {
            "take": False,
            "offered_tile": offered_code,
            "option_count": 0,
            "reason": "no legal chi support pair is available",
        }
    hand = Hand.from_tiles(parsed, strategy_melds(meld_types))
    before = shanten(hand)
    ranked = []
    pending_draw_analysis = []
    plans = [
        (support, groups) for support in options.values()
        for groups in _mandatory_groups(held - Counter(support), offered)
    ]
    if not plans:
        return {
            "take": False, "offered_tile": offered_code, "option_count": 0,
            "reason": "no legal mandatory group for the remaining offered tile",
        }
    for support, groups in plans:
        after_hand = hand.copy()
        for tile in support:
            after_hand.remove(tile)
        meld_type = (
            "chi_jvhua"
            if is_jvhua((offered, *support)) else "chi_jiao"
        )
        after_hand.melds.append(Meld(meld_type, (offered, *support)))
        after = shanten(after_hand)
        public_after = Counter(visible_public_counts or {})
        public_after[offered.code] = max(1, public_after[offered.code])
        public_after.update(tile.code for tile in support)
        for group in groups:
            for tile in group:
                after_hand.remove(tile)
                public_after[tile.code] += 1
            after_hand.melds.append(Meld(
                "chi_jvhua" if is_jvhua(group) else "chi_jiao", group,
            ))
        if groups:
            after = shanten(after_hand)
        item = {
            "mandatory_groups": [[t.code for t in group] for group in groups],
            "support_tiles": [tile.code for tile in support],
            "meld_type": meld_type,
            "shanten_after": after,
            "improving_codes": [],
            "remaining_improving_draws": 0,
            "draw_analysis": "deferred",
            "post_claim_discard": None,
            "post_discard_shanten": None,
            "post_claim_discard_options": [],
        }
        ranked.append(item)
        pending_draw_analysis.append(
            (item, after_hand, dict(public_after)),
        )
    minimum_shanten = min(
        item["shanten_after"] for item in ranked
    )
    improves = before > 0 and minimum_shanten < before
    value_frontier = bool(
        strategy_profile in {
            VALUE_STRATEGY_PROFILE,
            VALUE_V3_STRATEGY_PROFILE,
        }
        and before > 0
        and minimum_shanten <= before
        and (
            strategy_profile != VALUE_V3_STRATEGY_PROFILE
            or before <= 2
        )
    )
    for item, after_hand, public_after in pending_draw_analysis:
        if (
            (improves or value_frontier)
            and item["shanten_after"] == minimum_shanten
        ):
            post_options = _rank_post_claim_discards(
                after_hand,
                public_after,
                pao_danger_codes=pao_danger_codes,
                visible_discard_counts=visible_discard_counts,
            )
            post_discard = post_options[0] if post_options else None
            improving_codes = list(
                (post_discard or {}).get("improving_codes") or []
            )
            remaining_draws = int(
                (post_discard or {}).get(
                    "remaining_improving_draws", 0,
                )
            )
            item.update({
                "improving_codes": improving_codes,
                "remaining_improving_draws": remaining_draws,
                "draw_analysis": "complete",
                "post_claim_discard": (
                    (post_discard or {}).get("code")
                ),
                "post_discard_shanten": (
                    (post_discard or {}).get("shanten_after")
                ),
                "post_claim_discard_options": post_options,
            })
        else:
            item["draw_analysis"] = (
                (
                    "skipped_no_shanten_improvement"
                    if strategy_profile == BASELINE_STRATEGY_PROFILE
                    else "skipped_outside_profile_claim_frontier"
                )
                if not (improves or value_frontier)
                else "skipped_worse_shanten"
            )
    ranked.sort(key=lambda item: (
        item["shanten_after"],
        (
            item["post_discard_shanten"]
            if item["post_discard_shanten"] is not None else 99
        ),
        bool(
            next(
                (
                    option.get("pao_danger")
                    for option in item["post_claim_discard_options"]
                    if option.get("selected")
                ),
                False,
            )
        ),
        -item["remaining_improving_draws"],
        item["support_tiles"],
    ))
    for rank, item in enumerate(ranked, start=1):
        item["rank"] = rank
        item["selected"] = rank == 1
        item["improving_kind_count"] = len(item["improving_codes"])
    selected = ranked[0]
    gate_live_draws = visible_public_counts is not None
    value_take = bool(
        value_frontier
        and not improves
        and gate_live_draws
        and selected.get("meld_type") == "chi_jvhua"
        and selected.get("post_discard_shanten") is not None
        and int(selected["post_discard_shanten"]) <= before
        and selected["remaining_improving_draws"]
        >= (
            VALUE_V3_CLAIM_MIN_LIVE_DRAWS
            if strategy_profile == VALUE_V3_STRATEGY_PROFILE
            else VALUE_CLAIM_MIN_LIVE_DRAWS
        )
        and not bool(
            next(
                (
                    option.get("pao_danger")
                    for option in selected["post_claim_discard_options"]
                    if option.get("selected")
                ),
                False,
            )
        )
    )
    take = improves and (
        not gate_live_draws
        or selected["remaining_improving_draws"] > 0
    ) or value_take
    follow = next(iter(selected["post_claim_discard_options"]), None)
    if take and (not follow or follow["shanten_after"] > before or follow["pao_danger"]):
        take = False
        value_take = False
    result = {
        "take": take,
        "offered_tile": offered_code,
        "support_tiles": selected["support_tiles"],
        "mandatory_groups": selected["mandatory_groups"],
        "meld_type": selected["meld_type"],
        "option_count": len(ranked),
        "shanten_before": before,
        "shanten_after": selected["shanten_after"],
        "option_evaluations": ranked,
        "post_claim_discard": selected.get("post_claim_discard"),
        "post_discard_shanten": selected.get("post_discard_shanten"),
        "selection_policy": (
            "minimum_claim_shanten_then_post_discard_shanten_safety_and_live_draws"
        ),
        "reason": (
            "same-shanten red chi preserves post-discard shape and live draws"
            if value_take
            else "best legal chi option strictly improves shanten"
            if take and not gate_live_draws
            else "best legal chi improves shanten with confirmed live follow-up draws"
            if take
            else "preserve current hand or tenpai"
            if not improves
            else "mandatory discard is unsafe or worsens the hand"
            if selected["remaining_improving_draws"]
            else "chi improves shanten but every follow-up draw is exhausted"
        ),
        "claim_evidence": {
            "shanten_gain": before - selected["shanten_after"],
            "post_discard_shanten": selected.get(
                "post_discard_shanten"
            ),
            "remaining_improving_draws": selected[
                "remaining_improving_draws"
            ],
            "option_count": len(ranked),
            "decision_margin_live_draws": (
                selected["remaining_improving_draws"]
                - ranked[1]["remaining_improving_draws"]
                if len(ranked) > 1
                and ranked[1]["shanten_after"]
                == selected["shanten_after"]
                else None
            ),
            "gates": {
                "strict_shanten_improvement": improves,
                "live_draws_available": (
                    selected["remaining_improving_draws"] > 0
                    if gate_live_draws else None
                ),
            },
        },
    }
    if strategy_profile != BASELINE_STRATEGY_PROFILE:
        result["strategy_profile"] = strategy_profile
        result["claim_evidence"]["gates"][
            "value_profile_same_shanten_claim"
        ] = value_take
    if gate_live_draws:
        result.update({
            "improving_codes": selected["improving_codes"],
            "remaining_improving_draws": (
                selected["remaining_improving_draws"]
            ),
        })
    return result


def evaluate_chi_choice_options(
    hand_codes: list[str],
    options: list[dict[str, Any]],
    meld_types: list[str] | tuple[str, ...] = (),
    prior_claim_codes: list[str] | tuple[str, ...] = (),
    visible_public_counts: dict[str, int] | None = None,
    *,
    pao_danger_codes: set[str] | None = None,
    visible_discard_counts: dict[str, int] | None = None,
) -> dict[str, Any]:
    parsed = parse_many([code for code in hand_codes if code != "?"])
    hand = Hand.from_tiles(parsed, strategy_melds(meld_types))
    inherited_claim = None
    if len(prior_claim_codes) == 3:
        claimed = parse_many(list(prior_claim_codes))
        offered, first, second = claimed
        remaining = list(parsed)
        try:
            remaining.remove(first)
            remaining.remove(second)
        except ValueError:
            pass
        else:
            triple = (offered, first, second)
            if is_jvhua(triple) or is_jiao(triple):
                meld_type = "chi_jvhua" if is_jvhua(triple) else "chi_jiao"
                hand = Hand.from_tiles(remaining, strategy_melds(meld_types))
                hand.melds.append(Meld(meld_type, triple))
                parsed = remaining
                inherited_claim = {
                    "codes": [tile.code for tile in claimed],
                    "support_tiles": [first.code, second.code],
                    "meld_type": meld_type,
                }
    before = shanten(hand)
    ranked = []
    pending_draw_analysis = []
    for option in options:
        tiles = option.get("tiles") or []
        codes = [tile.get("code") for tile in tiles]
        confidences = [float(tile.get("confidence", 0.0)) for tile in tiles]
        if (
            len(codes) != 3
            or any(not code or code == "?" for code in codes)
            or min(confidences, default=0.0) < 0.65
        ):
            continue
        variants = []
        for mask in range(8):
            resolved_codes = []
            for index, code in enumerate(codes):
                if mask & (1 << index):
                    code = ("U" if code.startswith("L") else "L") + code[1:]
                resolved_codes.append(code)
            try:
                triple = tuple(parse(code) for code in resolved_codes)
            except (TypeError, ValueError):
                continue
            if is_jvhua(triple) or is_jiao(triple):
                variants.append((mask.bit_count(), resolved_codes, triple))
        if not variants:
            continue
        _, codes, triple = min(variants, key=lambda item: item[0])
        offered, first, second = triple
        available = Counter(parsed)
        resolved_support = []
        for support in (first, second):
            if hand.closed[support] >= 3:
                break
            if available[support] > 0:
                resolved = support
            else:
                alternate = Tile(
                    "U" if support.case == "L" else "L", support.num,
                )
                resolved = alternate if 0 < available[alternate] < 3 else None
            if resolved is None:
                break
            available[resolved] -= 1
            resolved_support.append(resolved)
        if len(resolved_support) != 2:
            continue
        after_hand = hand.copy()
        after_hand.remove(resolved_support[0])
        after_hand.remove(resolved_support[1])
        meld_type = "chi_jvhua" if is_jvhua(triple) else "chi_jiao"
        after_hand.melds.append(Meld(meld_type, triple))
        after = shanten(after_hand)
        public_after = Counter(visible_public_counts or {})
        public_after.update(tile.code for tile in resolved_support)
        item = {
            "index": int(option.get("index", len(ranked))),
            "point": option.get("point"),
            "tiles": codes,
            "offered_tile": codes[0],
            "support_tiles": codes[1:],
            "resolved_hand_support_tiles": [
                tile.code for tile in resolved_support
            ],
            "meld_type": meld_type,
            "shanten_before": before,
            "shanten_after": after,
            "improving_codes": [],
            "remaining_improving_draws": 0,
            "draw_analysis": "deferred",
            "prior_claim": inherited_claim,
            "post_claim_discard": None,
            "post_discard_shanten": None,
            "post_claim_discard_options": [],
        }
        ranked.append(item)
        pending_draw_analysis.append(
            (item, after_hand, dict(public_after)),
        )
    if not ranked:
        fallback = (
            next((option for option in options if option.get("point")), None)
            if len(options) == 1 else None
        )
        return {
            "status": "recommendation" if fallback else "needs_review",
            "take": bool(fallback),
            "selected_index": fallback.get("index") if fallback else None,
            "point": fallback.get("point") if fallback else None,
            "selection_policy": (
                "single_visible_option_fallback"
                if fallback else "insufficient_readable_options"
            ),
            "reason": (
                "choose the first visible client-validated chi option"
                if fallback
                else "multiple chi options are not clear enough to rank"
                if len(options) > 1
                else "no readable chi option is available"
            ),
            "ranked_options": [],
        }
    minimum_shanten = min(
        item["shanten_after"] for item in ranked
    )
    for item, after_hand, public_after in pending_draw_analysis:
        if item["shanten_after"] == minimum_shanten:
            post_options = _rank_post_claim_discards(
                after_hand,
                public_after,
                pao_danger_codes=pao_danger_codes,
                visible_discard_counts=visible_discard_counts,
            )
            post_discard = post_options[0] if post_options else None
            improving_codes = list(
                (post_discard or {}).get("improving_codes") or []
            )
            remaining_draws = int(
                (post_discard or {}).get(
                    "remaining_improving_draws", 0,
                )
            )
            item.update({
                "improving_codes": improving_codes,
                "remaining_improving_draws": remaining_draws,
                "draw_analysis": "complete",
                "post_claim_discard": (
                    (post_discard or {}).get("code")
                ),
                "post_discard_shanten": (
                    (post_discard or {}).get("shanten_after")
                ),
                "post_claim_discard_options": post_options,
            })
        else:
            item["draw_analysis"] = "skipped_worse_shanten"
    ranked.sort(key=lambda item: (
        item["shanten_after"],
        (
            item["post_discard_shanten"]
            if item["post_discard_shanten"] is not None else 99
        ),
        bool(
            next(
                (
                    option.get("pao_danger")
                    for option in item["post_claim_discard_options"]
                    if option.get("selected")
                ),
                False,
            )
        ),
        -item["remaining_improving_draws"],
        item["resolved_hand_support_tiles"],
        item["index"],
    ))
    for rank, item in enumerate(ranked, start=1):
        item["rank"] = rank
        item["selected"] = rank == 1
        item["improving_kind_count"] = len(item["improving_codes"])
    selected = ranked[0]
    return {
        "status": "recommendation",
        "take": True,
        "selected_index": selected["index"],
        "point": selected["point"],
        "offered_tile": selected["offered_tile"],
        "support_tiles": selected["support_tiles"],
        "resolved_hand_support_tiles": selected[
            "resolved_hand_support_tiles"
        ],
        "meld_type": selected["meld_type"],
        "shanten_before": selected["shanten_before"],
        "shanten_after": selected["shanten_after"],
        "remaining_improving_draws": selected["remaining_improving_draws"],
        "post_claim_discard": selected.get("post_claim_discard"),
        "post_discard_shanten": selected.get("post_discard_shanten"),
        "prior_claim": inherited_claim,
        "selection_policy": (
            "minimum_claim_shanten_then_post_discard_shanten_safety_and_live_draws"
        ),
        "reason": (
            "select the chi option with the best post-claim discard, "
            "shanten, safety, and live draw capacity"
        ),
        "ranked_options": ranked,
    }


def _complete_unique_bi_option_tiles(
    hand_codes: list[str],
    options: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[int]]:
    """Fill one unreadable support tile only when the legal group is unique."""
    available_tiles = Counter(
        parse_many([code for code in hand_codes if code != "?"]),
    )
    completed = []
    inferred_indices = []
    for option in options:
        copy = {
            **option,
            "tiles": [
                dict(tile) for tile in (option.get("tiles") or [])
            ],
        }
        tiles = copy["tiles"]
        codes = [tile.get("code") for tile in tiles]
        unknown_indices = [
            index
            for index, code in enumerate(codes)
            if not isinstance(code, str) or not code or code == "?"
        ]
        if len(tiles) != 3 or len(unknown_indices) != 1:
            completed.append(copy)
            continue
        unknown_index = unknown_indices[0]
        if unknown_index == 0:
            completed.append(copy)
            continue
        candidates = []
        for candidate in ALL_KINDS:
            resolved_codes = list(codes)
            resolved_codes[unknown_index] = candidate.code
            try:
                triple = tuple(parse_many(resolved_codes))
            except (TypeError, ValueError):
                continue
            if not (is_jvhua(triple) or is_jiao(triple)):
                continue
            remaining = available_tiles.copy()
            supports_available = True
            for support in triple[1:]:
                if remaining[support] > 0:
                    resolved = support
                else:
                    alternate = Tile(
                        "U" if support.case == "L" else "L",
                        support.num,
                    )
                    resolved = (
                        alternate if remaining[alternate] > 0 else None
                    )
                if resolved is None:
                    supports_available = False
                    break
                remaining[resolved] -= 1
            if supports_available:
                candidates.append(candidate.code)
        candidates = sorted(set(candidates))
        if len(candidates) == 1:
            tiles[unknown_index].update({
                "code": candidates[0],
                "confidence": max(
                    0.65,
                    float(tiles[unknown_index].get("confidence", 0.0)),
                ),
                "identity_source": "unique_legal_bi_completion",
            })
            inferred_indices.append(int(option.get("index", len(completed))))
        completed.append(copy)
    return completed, inferred_indices


def _validated_mandatory_bi_option(option: dict[str, Any]) -> bool:
    point = option.get("point")
    bbox = option.get("bbox")
    if (
        not isinstance(point, (list, tuple))
        or len(point) != 2
        or not all(
            isinstance(value, (int, float)) and not isinstance(value, bool)
            for value in point
        )
        or not isinstance(bbox, dict)
    ):
        return False
    values = [bbox.get(key) for key in ("x", "y", "w", "h")]
    if not all(
        isinstance(value, (int, float)) and not isinstance(value, bool)
        for value in values
    ):
        return False
    x, y = (float(value) for value in point)
    left, top, width, height = (float(value) for value in values)
    return (
        450 <= left <= 795
        and 73 <= top <= 90
        and 35 <= width <= 65
        and 130 <= height <= 155
        and left <= x <= left + width
        and 145 <= y <= 155
    )


def evaluate_bi_choice_options(
    hand_codes: list[str],
    options: list[dict[str, Any]],
    meld_types: list[str] | tuple[str, ...] = (),
    prior_claim_codes: list[str] | tuple[str, ...] = (),
    visible_public_counts: dict[str, int] | None = None,
    *,
    popup_visible: bool,
) -> dict[str, Any]:
    """Rank a mandatory bi selector without weakening normal chi safeguards."""
    completed, inferred_indices = _complete_unique_bi_option_tiles(
        hand_codes,
        options,
    )
    decision = evaluate_chi_choice_options(
        hand_codes,
        completed,
        meld_types,
        prior_claim_codes,
        visible_public_counts,
    )
    if inferred_indices:
        decision["legal_inferred_option_indices"] = inferred_indices
    if decision.get("point") is not None:
        return decision
    try:
        prior_claim = tuple(parse_many(list(prior_claim_codes)))
    except (TypeError, ValueError):
        prior_claim = ()
    if (
        not popup_visible
        or len(prior_claim) != 3
        or not (is_jvhua(prior_claim) or is_jiao(prior_claim))
    ):
        return decision
    candidates = [
        option for option in completed
        if _validated_mandatory_bi_option(option)
    ]
    if not candidates:
        return decision
    selected = min(
        candidates,
        key=lambda option: (
            int(option.get("index", len(candidates))),
            int(option["point"][0]),
        ),
    )
    selected_tiles = selected.get("tiles") or []
    return {
        **decision,
        "status": "recommendation",
        "take": True,
        "selected_index": selected.get("index"),
        "point": list(selected["point"]),
        "offered_tile": (
            selected_tiles[0].get("code") if selected_tiles else None
        ),
        "selection_policy": "mandatory_client_validated_bi_fallback",
        "reason": (
            "select the first client-validated option in the event-bound "
            "mandatory bi window"
        ),
        "fallback_guards": {
            "popup_visible": True,
            "prior_claim_bound": True,
            "upper_choice_geometry_valid": True,
        },
    }


def choose_chi_response_state(
    hand: dict[str, Any],
    self_layout: dict[str, Any],
    offered_code: str | None = None,
    visible_public_counts: dict[str, int] | None = None,
    *,
    pao_danger_codes: set[str] | None = None,
    visible_discard_counts: dict[str, int] | None = None,
    strategy_profile: str = BASELINE_STRATEGY_PROFILE,
) -> dict[str, Any]:
    strategy_profile = _validate_strategy_profile(strategy_profile)
    offered_code = _normalize_tile_code(offered_code)
    recognized = hand["top"] + hand["bottom"]
    meld_types = [
        column["type_hint"] for column in self_layout.get("columns", [])
    ]
    quality = response_hand_quality(hand, self_layout)
    if offered_code is None:
        return {
            "take": False,
            "status": "needs_review",
            "offered_tile": None,
            "detected_count": hand["detected_count"],
            "hand_quality": quality,
            "reason": "offered tile is not confirmed by the current frame",
        }
    if not quality["strategy_ready"]:
        return {
            "take": False,
            "status": "needs_review",
            "offered_tile": offered_code,
            "detected_count": hand["detected_count"],
            "hand_quality": quality,
            "reason": "; ".join(quality["reasons"]),
        }
    trusted_codes = [code for code, _ in recognized]
    decision = evaluate_chi_claim(
        trusted_codes,
        offered_code,
        meld_types,
        visible_public_counts,
        pao_danger_codes=pao_danger_codes,
        visible_discard_counts=visible_discard_counts,
        strategy_profile=strategy_profile,
    )
    decision.update({
        "status": "recommendation",
        "hand_quality": quality,
        "trusted_hand_codes": trusted_codes,
        "detected_count": hand["detected_count"],
        "top_occluded": hand.get("top_occluded", False),
    })
    return decision


def choose_peng_response_state(
    hand: dict[str, Any],
    self_layout: dict[str, Any],
    offered_code: str | None = None,
    visible_public_counts: dict[str, int] | None = None,
    *,
    pao_danger_codes: set[str] | None = None,
    visible_discard_counts: dict[str, int] | None = None,
    strategy_profile: str = BASELINE_STRATEGY_PROFILE,
) -> dict[str, Any]:
    strategy_profile = _validate_strategy_profile(strategy_profile)
    offered_code = _normalize_tile_code(offered_code)
    quality = response_hand_quality(hand, self_layout)
    if offered_code is None:
        return {
            "take": False,
            "status": "needs_review",
            "tile": None,
            "detected_count": hand["detected_count"],
            "top_occluded": hand.get("top_occluded", False),
            "hand_quality": quality,
            "reason": "offered tile is not confirmed by the current frame",
        }
    if not quality["strategy_ready"]:
        return {
            "take": False,
            "status": "needs_review",
            "tile": offered_code,
            "detected_count": hand["detected_count"],
            "top_occluded": hand.get("top_occluded", False),
            "hand_quality": quality,
            "reason": "; ".join(quality["reasons"]),
        }
    trusted_codes = [code for code, _ in hand["top"] + hand["bottom"]]
    meld_types = [
        column["type_hint"] for column in self_layout.get("columns", [])
    ]
    decision = evaluate_peng_claim(
        trusted_codes,
        offered_code,
        meld_types,
        visible_public_counts,
        pao_danger_codes=pao_danger_codes,
        visible_discard_counts=visible_discard_counts,
        strategy_profile=strategy_profile,
    )
    decision.update({
        "status": "recommendation",
        "hand_quality": quality,
        "trusted_hand_codes": trusted_codes,
        "detected_count": hand["detected_count"],
        "top_occluded": hand.get("top_occluded", False),
    })
    return decision


def choose_strategy_discard_state(
    hand: dict[str, Any],
    pile_layouts: dict[str, Any],
    discard_piles: dict[str, Any],
    *,
    additional_pao_danger_codes: set[str] | None = None,
    ledger_public_counts: dict[str, int] | None = None,
    strategy_profile: str = BASELINE_STRATEGY_PROFILE,
) -> dict[str, Any]:
    """Choose a discard from recognized state and durable public evidence."""
    strategy_profile = _validate_strategy_profile(strategy_profile)
    strategy_signals = pile_strategy_signals(pile_layouts, discard_piles)
    frame_public = copy_counts(
        strategy_signals["visible_public_counts"],
    )
    current_public = (
        copy_counts(ledger_public_counts)
        if ledger_public_counts is not None
        else frame_public
    )
    strategy_signals["frame_visible_public_counts"] = copy_counts(
        frame_public,
    )
    strategy_signals["visible_public_counts"] = current_public
    strategy_signals["public_count_source"] = (
        "round_ledger"
        if ledger_public_counts is not None
        else "current_frame"
    )
    combined_danger = set(strategy_signals["pao_danger_tiles"])
    combined_danger.update(additional_pao_danger_codes or set())
    strategy_signals["local_pao_danger_tiles"] = list(
        strategy_signals["pao_danger_tiles"],
    )
    strategy_signals["pao_danger_tiles"] = sorted(combined_danger)
    discard_safety_counts: Counter[str] = Counter()
    high_threat_safety_counts: Counter[str] = Counter()
    high_threat_seats = set(strategy_signals.get("high_threat_seats") or [])
    for seat in ("left", "top", "right"):
        seat_codes = set()
        for item in (discard_piles.get(seat) or {}).get("tiles", []):
            code = _normalize_tile_code(item.get("code"))
            confidence = float(item.get("confidence", 0.0))
            if code is not None and confidence >= MIN_STRATEGY_TILE_CONFIDENCE:
                seat_codes.add(code)
        discard_safety_counts.update(seat_codes)
        if seat in high_threat_seats:
            high_threat_safety_counts.update(seat_codes)
    hand_quality = strategy_hand_quality(hand, pile_layouts["self"])
    meld_types = [
        column["type_hint"]
        for column in pile_layouts["self"].get("columns", [])
    ]
    bottom_codes = [code for code, _ in hand["bottom"]]
    trusted_codes = [code for code, _ in hand["top"] + hand["bottom"]]
    degraded = bool(
        not hand_quality["strategy_ready"]
        and hand_quality["visible_total"] in (15, 16)
        and hand_quality["unknown_count"] == 0
    )
    common = {
        "hand_codes": hand["codes"],
        "detected_count": hand["detected_count"],
        "unknown_count": hand["codes"].count("?"),
        "hand_quality": hand_quality,
        "meld_pile_layouts": pile_layouts,
        "discard_piles": discard_piles,
        "strategy_signals": strategy_signals,
    }
    if strategy_profile != BASELINE_STRATEGY_PROFILE:
        common["strategy_profile"] = strategy_profile
    if not hand_quality["strategy_ready"] and not degraded:
        return {
            "point": None,
            "code": None,
            "confidence": 0.0,
            "strategy_ready": False,
            "status": "needs_review",
            "trusted_codes": [],
            "ranked_options": [],
            "reason": "; ".join(hand_quality["reasons"]),
            **common,
        }
    ranked = rank_discard_codes(
        trusted_codes,
        bottom_codes,
        pao_danger_codes=combined_danger,
        visible_discard_counts=strategy_signals["visible_discard_counts"],
        visible_public_counts=current_public,
        meld_types=meld_types,
        strategy_profile=strategy_profile,
        discard_safety_counts=dict(discard_safety_counts),
        high_threat_safety_counts=dict(high_threat_safety_counts),
    )
    threshold = (
        MIN_DEGRADED_TILE_CONFIDENCE
        if degraded else MIN_STRATEGY_TILE_CONFIDENCE
    )
    bottom_rows = list(zip(hand["bottom"], hand["positions"]["bottom"]))
    for option in ranked:
        candidates = [
            (index, confidence, position)
            for index, ((code, confidence), position) in enumerate(bottom_rows)
            if code == option["code"] and confidence >= threshold
        ]
        if not candidates:
            continue
        index, confidence, position = max(candidates, key=lambda row: row[1])
        point = (
            int(position["x"] + position["w"] / 2),
            int(position["y"] + position["h"] / 2),
        )
        recognition = position.get("recognition") or {}
        return {
            "point": point,
            "code": option["code"],
            "confidence": round(float(confidence), 2),
            "selected_tile_evidence": {
                "position_key": position.get("position_key"),
                "point": point,
                "code": option["code"],
                "confidence": round(float(confidence), 4),
                "best_code": recognition.get("best_code"),
                "runner_up_code": recognition.get("runner_up_code"),
                "runner_up_confidence": recognition.get(
                    "runner_up_confidence"
                ),
                "margin": recognition.get("margin"),
                "ambiguous": bool(recognition.get("ambiguous", False)),
            },
            "strategy_ready": True,
            "status": "recommendation",
            "decision_mode": (
                "degraded_quad_turn"
                if degraded and hand_quality["visible_total"] == 16
                else "degraded_complete_hand" if degraded else "strict"
            ),
            "bottom_index": index,
            "trusted_codes": trusted_codes,
            "ranked_options": ranked,
            "reason": (
                "complete hand with no unknown tiles; use degraded confidence "
                "fallback and collect for audit"
                if degraded
                else "minimize shanten, then apply the configured safety/value "
                "profile using only verified public evidence"
            ),
            **common,
        }
    return {
        "point": None,
        "code": None,
        "confidence": 0.0,
        "strategy_ready": False,
        "status": "needs_review",
        "trusted_codes": trusted_codes,
        "ranked_options": ranked,
        "reason": "no bottom tile reached the strategy confidence threshold",
        **common,
    }


def _merge_monotonic_counts(
    frame_counts: dict[str, int],
    ledger_counts: dict[str, int] | None,
) -> dict[str, int]:
    merged = copy_counts(frame_counts)
    for code, count in copy_counts(ledger_counts or {}).items():
        merged[code] = max(merged.get(code, 0), count)
    return dict(sorted(merged.items()))


def copy_counts(counts: dict[str, int]) -> dict[str, int]:
    result = {}
    for code, raw_count in counts.items():
        try:
            parse(code)
            count = int(raw_count)
        except (TypeError, ValueError):
            continue
        if 0 < count <= DECK_COUNT_PER_KIND:
            result[code] = count
    return result
