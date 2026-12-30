"""Adapt verified perception snapshots to the full attack/defense engine."""
from __future__ import annotations

import copy
import random
import threading
from collections import Counter, OrderedDict
from typing import Any

from src.engine.components import is_jiao, is_jvhua
from src.engine.defense import OpponentInfo, feeds_run
from src.engine.hand import Hand, Meld
from src.engine.monte_carlo import remaining_tile_pool
from src.engine.rule_search import alarm_win_points
from src.engine.recommend import (
    Recommendation,
    derive_strategy_context,
    recommend,
)
from src.engine.shanten import shanten
from src.engine.tiles import Tile, parse
from src.engine.win_check import waiting_tiles


MIN_VISIBLE_CONFIDENCE = 0.65
LIVE_STRATEGY_SIMULATIONS = 120
RULES_STRATEGY_VARIANT = "rules_v1"
LEGACY_STRATEGY_VARIANT = "legacy_v1"
VALUE_AWARE_STRATEGY_VARIANT = "value_aware_v1"
VALUE_AWARE_V2_STRATEGY_VARIANT = "value_aware_v2"
VALUE_AWARE_V2_1_STRATEGY_VARIANT = "value_aware_v2_1"
SUPPORTED_STRATEGY_VARIANTS = (
    RULES_STRATEGY_VARIANT,
    LEGACY_STRATEGY_VARIANT,
    VALUE_AWARE_STRATEGY_VARIANT,
    VALUE_AWARE_V2_STRATEGY_VARIANT,
    VALUE_AWARE_V2_1_STRATEGY_VARIANT,
)
_DEFAULT_STRATEGY_VARIANT = RULES_STRATEGY_VARIANT
SINGLE_CANDIDATE_SIMULATIONS = 40
TWO_CANDIDATE_SIMULATIONS = 80
BALANCED_MULTI_CANDIDATE_SIMULATIONS = 100
# Reuse the existing "close" confidence boundary.  In late/defensive states,
# Monte Carlo differences below this margin are not strong enough to justify a
# strictly riskier discard with the same shanten.
CLOSE_EV_RISK_GUARD_MARGIN = 0.6
VALUE_AWARE_V2_1_RESAMPLE_MARGIN = 0.3
VALUE_AWARE_V2_1_FLIP_MARGIN = 0.15
VALUE_AWARE_V2_RESAMPLE_SIMULATIONS = 240
QUAD_HINTS = {"pao", "ti", "ti_or_pao", "quad_unknown"}
TRIPLET_HINTS = {"peng", "pao", "ti", "ti_or_pao", "wei", "kan", "kan_or_wei", "an_ke"}
STRATEGY_CACHE_SIZE = 128
_STRATEGY_CACHE: OrderedDict[tuple, dict[str, Any]] = OrderedDict()
_STRATEGY_CACHE_LOCK = threading.Lock()


def _known_tile(item: dict[str, Any]) -> Tile | None:
    code = item.get("code")
    confidence = float(item.get("confidence", 0.0))
    if not code or code == "?" or confidence < MIN_VISIBLE_CONFIDENCE:
        return None
    return parse(code)


def _group_tile(group: dict[str, Any]) -> Tile | None:
    code = group.get("code")
    confidence = float(group.get("confidence", 0.0))
    if not code or code == "?" or confidence < MIN_VISIBLE_CONFIDENCE:
        return None
    return parse(code)


def _group_size(group: dict[str, Any]) -> int:
    visible_slots = int(
        group.get("group_size", group.get("visible_slots", 0))
    )
    type_hint = group.get("type_hint", "")
    return 4 if visible_slots >= 4 or type_hint in QUAD_HINTS else 3


def _self_group_tile(column: dict[str, Any]) -> Tile | None:
    slots = column.get("slots", [])
    if int(column.get("back_count", 0)) > 0 or any(
        slot.get("state") in ("back", "occluded") for slot in slots
    ):
        return None
    visible = [
        item for item in column.get("visible_tiles", [])
        if item.get("code") and item.get("code") != "?"
    ]
    codes = {item["code"] for item in visible}
    if len(visible) != int(column.get("visible_slots", 0)) or len(codes) != 1:
        return None
    return _group_tile(max(
        visible, key=lambda item: float(item.get("confidence", 0.0)),
    ))


def _self_melds(snapshot: dict[str, Any]) -> list[Meld]:
    columns = snapshot["meld_pile_layouts"]["self"].get("columns", [])
    melds = []
    for column in columns:
        size = _group_size(column)
        hint = column.get("type_hint", "unknown")
        same = _self_group_tile(column)
        if same is not None and hint in {"peng", "wei", "kan", "an_ke", "ti", "pao", "ti_or_pao"}:
            melds.append(Meld(hint, (same,) * size))
            continue
        faces = tuple(_known_tile(item) for item in column.get("visible_tiles", []))
        if size == len(faces) == 3 and all(faces) and not column.get("back_count"):
            if is_jvhua(faces) or is_jiao(faces):
                melds.append(Meld("chi_jvhua" if is_jvhua(faces) else "chi_jiao", faces))
                continue
        melds.append(Meld(hint, (), size))
    return melds


def _opponents(
    snapshot: dict[str, Any], viewer: dict[str, Any],
) -> dict[str, OpponentInfo]:
    opponents = {}
    explicit_baojing = set(
        snapshot.get("strategy_signals", {}).get("baojing_seats", []),
    )
    for seat in ("left", "top", "right"):
        discards = [
            tile
            for item in snapshot["discard_piles"][seat].get("tiles", [])
            if (tile := _known_tile(item)) is not None
        ]
        groups = viewer["opponents"][seat].get("groups", [])
        peng_count = sum(
            group.get("type_hint") == "peng"
            for group in groups
        )
        melds = []
        for group in groups:
            tile = _group_tile(group)
            same = group.get("type_hint") in TRIPLET_HINTS
            tiles = (tile,) * _group_size(group) if tile and same else ()
            melds.append((group.get("type_hint", "unknown"), tiles))
        opponents[seat] = OpponentInfo(
            discards=discards,
            passed_tiles=[
                parse(code) for code in viewer["opponents"][seat].get("passed_tiles", [])
                if code and code != "?"
            ],
            melds=melds,
            peng_count=peng_count,
            is_baojing=bool(
                viewer["opponents"][seat].get("is_baojing")
                or seat in explicit_baojing
                or peng_count >= 4
            ),
        )
    return opponents


def _visible_tiles(
    snapshot: dict[str, Any], viewer: dict[str, Any],
) -> Counter:
    visible = Counter()
    for pile in snapshot["discard_piles"].values():
        for item in pile.get("tiles", []):
            tile = _known_tile(item)
            if tile is not None:
                visible[tile] += 1

    # An accepted discard remains painted on the table. Use the physical
    # lower bound just like RoundLedger, not the sum of the two displays.
    melds = Counter()
    for seat, layout in snapshot["meld_pile_layouts"].items():
        for column in layout.get("columns", []):
            if seat != "self" and column.get("type_hint") != "chi":
                continue
            states = [s.get("state") for s in column.get("slots", [])
                      if s.get("state") != "empty"]
            if states and all(state == "face" for state in states):
                for item in column.get("visible_tiles", []):
                    tile = _known_tile(item)
                    if tile is not None:
                        melds[tile] += 1
    for opponent in viewer["opponents"].values():
        for group in opponent.get("groups", []):
            tile = _group_tile(group)
            if tile is not None and group.get("type_hint") in TRIPLET_HINTS:
                melds[tile] += _group_size(group)
    visible |= melds
    for tile in list(visible):
        visible[tile] = min(4, visible[tile])
    return visible


def _serialize_recommendation(
    item: Recommendation, actionable_codes: set[str],
) -> dict[str, Any]:
    return {
        "rank": item.rank,
        "code": item.tile.code,
        "actionable": item.tile.code in actionable_codes,
        "attack": {
            "win_probability": round(item.attack.win_prob, 4),
            "expected_score": round(item.attack.expected_score, 4),
            "shanten_after": item.attack.shanten_after,
            "live_wait_count": item.attack.live_wait_count,
            "live_wait_kinds": item.attack.live_wait_kinds,
            "waits": [tile.code for tile in item.attack.waits],
            "improving_count": item.attack.improving_count,
            "improving_codes": [t.code for t in item.attack.improving_tiles],
            "forced_gain": round(item.attack.forced_gain, 4),
            "unseen_count": item.attack.unseen_count,
        },
        "defense": {
            "safety": round(item.defense.safety, 4),
            "per_seat": {
                seat: round(score, 4)
                for seat, score in item.defense.per_seat.items()
            },
        },
        "ev": {
            "my_gain": round(item.ev_my, 4),
            "loss": round(item.ev_loss, 4),
            "wait_bonus": round(item.wait_bonus, 4),
            "raw_net": round(item.raw_ev, 4),
            "context_adjustment": round(item.context_adjustment, 4),
            "net": round(item.ev, 4),
        },
        "risk": {
            "deal_in": round(item.deal_in_risk, 4),
            "pao_loss": item.pao_loss,
            "peng_exposure_by_seat": {
                seat: round(cost, 4)
                for seat, cost in (item.peng_exposure_by_seat or {}).items()
            },
            "threat_seat": item.threat_seat,
        },
    }


def _shanten_guarded_best_code(
    actionable: list[dict[str, Any]],
) -> tuple[str | None, str | None, bool]:
    """Keep Monte Carlo noise from worsening the hand's minimum shanten."""
    if not actionable:
        return None, None, False
    raw_best_code = actionable[0]["code"]
    known = [
        item for item in actionable
        if (item.get("attack") or {}).get("shanten_after") is not None
    ]
    if not known:
        return raw_best_code, raw_best_code, False
    floor = min(item["attack"]["shanten_after"] for item in known)
    guarded = next(
        item for item in known
        if item["attack"]["shanten_after"] == floor
    )
    best_code = guarded["code"]
    return best_code, raw_best_code, best_code != raw_best_code


def _close_ev_risk_guarded_best_code(
    actionable: list[dict[str, Any]],
    best_code: str | None,
    *,
    phase: str,
    risk_mode: str,
    all_phases: bool = False,
) -> tuple[str | None, dict[str, Any]]:
    """Prefer a Pareto-safer close-EV tile in late defensive states.

    The guard never crosses the shanten frontier and never invents a hidden
    score position.  It only changes a low-confidence choice when another
    candidate is no more than the existing close-confidence margin behind and
    is no worse on either modelled loss or deal-in risk.
    """
    evidence = {
        "applied": False,
        "rule": "same_shanten_close_ev_pareto_safety",
        "margin": CLOSE_EV_RISK_GUARD_MARGIN,
        "previous_code": best_code,
        "selected_code": best_code,
        "scope": "all_phases" if all_phases else "late_or_defense",
    }
    if (
        best_code is None
        or not actionable
        or not (
            all_phases or risk_mode == "defense" or phase == "late"
        )
    ):
        return best_code, evidence
    selected = next(
        (item for item in actionable if item.get("code") == best_code),
        None,
    )
    if selected is None:
        return best_code, evidence

    selected_attack = selected.get("attack") or {}
    selected_ev = selected.get("ev") or {}
    selected_risk = selected.get("risk") or {}
    selected_shanten = selected_attack.get("shanten_after")
    selected_net = float(selected_ev.get("net") or 0.0)
    selected_loss = float(selected_ev.get("loss") or 0.0)
    selected_deal_in = float(selected_risk.get("deal_in") or 0.0)
    pareto_safer = []
    for item in actionable:
        if item.get("code") == best_code:
            continue
        attack = item.get("attack") or {}
        ev = item.get("ev") or {}
        risk = item.get("risk") or {}
        if attack.get("shanten_after") != selected_shanten:
            continue
        net = float(ev.get("net") or 0.0)
        loss = float(ev.get("loss") or 0.0)
        deal_in = float(risk.get("deal_in") or 0.0)
        if selected_net - net > CLOSE_EV_RISK_GUARD_MARGIN:
            continue
        if (
            loss <= selected_loss
            and deal_in <= selected_deal_in
            and (loss < selected_loss or deal_in < selected_deal_in)
        ):
            pareto_safer.append((item, net, loss, deal_in))
    if not pareto_safer:
        return best_code, evidence

    safer, safer_net, safer_loss, safer_deal_in = min(
        pareto_safer,
        key=lambda row: (
            row[2],
            row[3],
            -row[1],
            str(row[0].get("code") or ""),
        ),
    )
    safer_code = str(safer.get("code") or "") or best_code
    evidence.update({
        "applied": safer_code != best_code,
        "selected_code": safer_code,
        "ev_cost": round(max(0.0, selected_net - safer_net), 4),
        "modelled_loss_reduction": round(selected_loss - safer_loss, 4),
        "deal_in_risk_reduction": round(
            selected_deal_in - safer_deal_in,
            4,
        ),
    })
    return safer_code, evidence


def _strategy_cache_key(
    hand: Hand,
    opponents: dict[str, OpponentInfo],
    visible: Counter,
    bottom_codes: list[str],
    candidate_codes: list[str],
    simulations: int,
    seed: int,
    score_position: str,
    strategy_variant: str,
) -> tuple:
    return (
        tuple(sorted((tile.code, count) for tile, count in hand.closed.items())),
        tuple(
            (meld.type, meld.size, tuple(tile.code for tile in meld.tiles))
            for meld in hand.melds
        ),
        tuple(
            (
                seat,
                tuple(tile.code for tile in opponent.discards),
                tuple(
                    (kind, tuple(tile.code for tile in tiles))
                    for kind, tiles in opponent.melds
                ),
                opponent.peng_count,
                opponent.is_baojing,
                tuple(tile.code for tile in opponent.passed_tiles),
            )
            for seat, opponent in sorted(opponents.items())
        ),
        tuple(sorted((tile.code, count) for tile, count in visible.items())),
        tuple(bottom_codes),
        tuple(candidate_codes),
        int(simulations),
        int(seed),
        score_position,
        strategy_variant,
    )


def clear_strategy_cache() -> None:
    with _STRATEGY_CACHE_LOCK:
        _STRATEGY_CACHE.clear()


def configure_default_strategy_variant(strategy_variant: str) -> None:
    """Set the process-local live strategy."""
    if strategy_variant not in SUPPORTED_STRATEGY_VARIANTS:
        raise ValueError(f"unsupported strategy variant: {strategy_variant}")
    global _DEFAULT_STRATEGY_VARIANT
    _DEFAULT_STRATEGY_VARIANT = strategy_variant
    clear_strategy_cache()


def _adaptive_simulation_budget(
    requested: int,
    candidate_count: int,
    risk_mode: str,
) -> tuple[int, str]:
    """Spend more sampling budget only where the decision can use it."""
    requested = max(1, int(requested))
    if candidate_count <= 1:
        cap, rule = SINGLE_CANDIDATE_SIMULATIONS, "single_candidate_cap"
    elif risk_mode == "defense":
        cap, rule = requested, "defense_full_budget"
    elif candidate_count == 2:
        cap, rule = TWO_CANDIDATE_SIMULATIONS, "two_candidate_cap"
    else:
        cap = BALANCED_MULTI_CANDIDATE_SIMULATIONS
        rule = "balanced_multi_candidate_cap"
    return min(requested, cap), rule


def recommend_live_discard(
    snapshot: dict[str, Any],
    viewer: dict[str, Any],
    *,
    simulations: int = LIVE_STRATEGY_SIMULATIONS,
    seed: int = 20260714,
    visible_public_counts: dict[str, int] | None = None,
    candidate_codes: list[str] | None = None,
    score_position: str | None = None,
    strategy_variant: str | None = None,
) -> dict[str, Any]:
    """Run deterministic EV scoring for a perception-gated discard state."""
    strategy_variant = strategy_variant or _DEFAULT_STRATEGY_VARIANT
    if strategy_variant not in SUPPORTED_STRATEGY_VARIANTS:
        raise ValueError(f"unsupported strategy variant: {strategy_variant}")
    hand_codes = [item["code"] for item in snapshot["hand"]["tiles"]]
    hand = Hand.from_tiles(
        [parse(code) for code in hand_codes],
        _self_melds(snapshot),
    )
    all_bottom_codes = [
        item["code"] for item in snapshot["hand"]["bottom"]
        if item.get("code") and item.get("code") != "?"
    ]
    allowed_candidates = (
        set(candidate_codes)
        if candidate_codes is not None else None
    )
    bottom_codes = [
        code for code in all_bottom_codes
        if (allowed_candidates is None or code in allowed_candidates)
        and 0 < hand.closed[parse(code)] < 3
    ]
    actionable_codes = set(bottom_codes)
    opponents = _opponents(snapshot, viewer)
    visible = (
        Counter()
        if visible_public_counts is not None
        else _visible_tiles(snapshot, viewer)
    )
    for code, raw_count in (visible_public_counts or {}).items():
        try:
            tile = parse(code)
            count = int(raw_count)
        except (TypeError, ValueError):
            continue
        if 0 <= count <= 4:
            visible[tile] = count
    all_unique_candidates = list(dict.fromkeys(all_bottom_codes))
    unique_candidates = list(dict.fromkeys(bottom_codes))
    candidates_before_shanten = list(unique_candidates)
    strategy_context = derive_strategy_context(
        hand,
        opponents,
        score_position=score_position,
    )
    alerted = "self" in snapshot.get("strategy_signals", {}).get("baojing_seats", [])
    candidate_shanten = {}
    for code in all_unique_candidates:
        candidate = parse(code)
        if not hand.closed[candidate]:
            candidate_shanten[code] = None
            continue
        after = hand.copy()
        after.remove(candidate)
        candidate_shanten[code] = shanten(after)
    eligible_shanten = {
        code: candidate_shanten[code]
        for code in candidates_before_shanten
    }
    minimum_shanten = min(eligible_shanten.values(), default=None)
    frontier = {c for c in unique_candidates if candidate_shanten[c] == minimum_shanten}
    # Expand a dominated frontier before paying for the deeper search.
    exposed_run = {c for c in unique_candidates if any(
        feeds_run(parse(c), opp) for opp in opponents.values()
    )}
    pool = remaining_tile_pool(hand, visible)
    exhausted = set()
    for code in frontier:
        if candidate_shanten[code] == 0:
            after = hand.copy()
            after.remove(parse(code))
            if not any(
                pool[w] and (not alerted or alarm_win_points(after, w))
                for w in waiting_tiles(after)
            ):
                exhausted.add(code)
    avoid = exposed_run | exhausted
    alternatives = [c for c in unique_candidates if c not in avoid]
    expanded = bool(alternatives) and frontier <= avoid
    if expanded:
        next_best = min(candidate_shanten[c] for c in alternatives)
        frontier.update(c for c in alternatives if candidate_shanten[c] == next_best)
    unique_candidates = [code for code in unique_candidates if code in frontier]
    bottom_codes = [code for code in bottom_codes if code in frontier]
    unsupported = hand.total_size() == 16 and any(m.size == 4 for m in hand.melds)
    if unsupported:
        unique_candidates = []
        bottom_codes = []
    candidate_frontier = []
    for code in all_unique_candidates:
        if unsupported:
            exclusion_reason = "unverified_quad_turn"
        elif not hand.closed[parse(code)]:
            exclusion_reason = "not_held"
        elif hand.closed[parse(code)] >= 3:
            exclusion_reason = "locked_group"
        elif code not in candidates_before_shanten:
            exclusion_reason = "not_requested"
        elif code not in frontier:
            exclusion_reason = "higher_shanten"
        else:
            exclusion_reason = None
        candidate_frontier.append({
            "code": code,
            "shanten_after": candidate_shanten[code],
            "included": exclusion_reason is None,
            "exclusion_reason": exclusion_reason,
        })
    effective_simulations, simulation_rule = _adaptive_simulation_budget(
        simulations,
        len(unique_candidates),
        strategy_context.risk_mode,
    )
    rule_search = strategy_variant == RULES_STRATEGY_VARIANT
    if rule_search:
        effective_simulations, simulation_rule = 0, "enumerate_two_draws"
    simulation_policy = {
        "requested": int(simulations),
        "effective": effective_simulations,
        "candidate_count": len(unique_candidates),
        "risk_mode": strategy_context.risk_mode,
        "rule": simulation_rule,
        "capped": not rule_search and effective_simulations < int(simulations),
    }
    cache_key = _strategy_cache_key(
        hand,
        opponents,
        visible,
        all_bottom_codes,
        unique_candidates,
        effective_simulations,
        seed,
        strategy_context.score_position,
        strategy_variant,
    )
    cache_key += (tuple(hand_codes), None if candidate_codes is None else tuple(candidate_codes), alerted)
    with _STRATEGY_CACHE_LOCK:
        cached = _STRATEGY_CACHE.get(cache_key)
        if cached is not None:
            _STRATEGY_CACHE.move_to_end(cache_key)
            result = copy.deepcopy(cached)
            result["requested_simulations"] = int(simulations)
            result["simulation_policy"] = copy.deepcopy(simulation_policy)
            result["input_contract"]["requested_simulations"] = int(
                simulations
            )
            result["cache_hit"] = True
            result["cache_entries"] = len(_STRATEGY_CACHE)
            return result
    value_aware = strategy_variant in {
        VALUE_AWARE_STRATEGY_VARIANT,
        VALUE_AWARE_V2_STRATEGY_VARIANT,
        VALUE_AWARE_V2_1_STRATEGY_VARIANT,
    }
    risk_aggregation = (
        "sum_capped"
        if strategy_variant in {
            VALUE_AWARE_V2_STRATEGY_VARIANT,
            VALUE_AWARE_V2_1_STRATEGY_VARIANT,
        }
        else "max"
    )
    ranked = recommend(
        hand,
        opponents,
        visible,
        candidate_tiles=[parse(code) for code in bottom_codes],
        simulations=effective_simulations,
        rng=random.Random(seed),
        context=strategy_context,
        value_aware=value_aware,
        risk_aggregation=risk_aggregation,
        rule_search=rule_search,
        alerted=alerted,
    )
    serialized = [
        _serialize_recommendation(item, actionable_codes) for item in ranked
    ]
    actionable = [item for item in serialized if item["actionable"]]
    resample_policy = {
        "applied": False,
        "rule": "top_two_close_ev_common_random_numbers",
        "margin": (
            VALUE_AWARE_V2_1_RESAMPLE_MARGIN
            if strategy_variant == VALUE_AWARE_V2_1_STRATEGY_VARIANT
            else CLOSE_EV_RISK_GUARD_MARGIN
        ),
        "simulations": None,
        "candidate_codes": [],
        "initial_advantage": None,
        "same_shanten_gate": None,
        "hysteresis_margin": (
            VALUE_AWARE_V2_1_FLIP_MARGIN
            if strategy_variant == VALUE_AWARE_V2_1_STRATEGY_VARIANT
            else None
        ),
    }
    if (
        strategy_variant in {
            VALUE_AWARE_V2_STRATEGY_VARIANT,
            VALUE_AWARE_V2_1_STRATEGY_VARIANT,
        }
        and len(actionable) >= 2
    ):
        initial_advantage = (
            float((actionable[0].get("ev") or {}).get("net", 0.0))
            - float((actionable[1].get("ev") or {}).get("net", 0.0))
        )
        resample_policy["initial_advantage"] = round(
            initial_advantage, 4,
        )
        same_shanten = (
            (actionable[0].get("attack") or {}).get("shanten_after")
            == (actionable[1].get("attack") or {}).get("shanten_after")
        )
        resample_policy["same_shanten_gate"] = same_shanten
        resample_margin = float(resample_policy["margin"])
        if (
            initial_advantage < resample_margin
            and (
                strategy_variant == VALUE_AWARE_V2_STRATEGY_VARIANT
                or same_shanten
            )
        ):
            top_codes = [actionable[0]["code"], actionable[1]["code"]]
            resample_simulations = max(
                effective_simulations,
                VALUE_AWARE_V2_RESAMPLE_SIMULATIONS,
            )
            resampled = recommend(
                hand,
                opponents,
                visible,
                candidate_tiles=[parse(code) for code in top_codes],
                simulations=resample_simulations,
                rng=random.Random(seed),
                context=strategy_context,
                value_aware=True,
                risk_aggregation=risk_aggregation,
            )
            replacements = {
                item.tile.code: _serialize_recommendation(
                    item, actionable_codes,
                )
                for item in resampled
            }
            if strategy_variant == VALUE_AWARE_V2_1_STRATEGY_VARIANT:
                resampled_top = sorted(
                    (
                        replacements.get(code)
                        for code in top_codes
                        if replacements.get(code) is not None
                    ),
                    key=lambda item: float(
                        (item.get("ev") or {}).get("net", 0.0)
                    ),
                    reverse=True,
                )
                resampled_leader = (
                    resampled_top[0]["code"] if resampled_top else top_codes[0]
                )
                resampled_advantage = (
                    float((resampled_top[0].get("ev") or {}).get("net", 0.0))
                    - float((resampled_top[1].get("ev") or {}).get("net", 0.0))
                    if len(resampled_top) >= 2 else 0.0
                )
                flip_requested = resampled_leader != top_codes[0]
                flip_accepted = bool(
                    flip_requested
                    and resampled_advantage >= VALUE_AWARE_V2_1_FLIP_MARGIN
                )
                accepted_leader = (
                    resampled_leader if flip_accepted else top_codes[0]
                )
                accepted_runner_up = next(
                    code for code in top_codes if code != accepted_leader
                )
                top_replacements = [
                    replacements.get(accepted_leader),
                    replacements.get(accepted_runner_up),
                ]
                remainder = [
                    replacements.get(item["code"], item)
                    for item in serialized
                    if item["code"] not in top_codes
                ]
                serialized = [
                    item for item in top_replacements if item is not None
                ] + remainder
                resample_policy.update({
                    "resampled_leader": resampled_leader,
                    "resampled_advantage": round(resampled_advantage, 4),
                    "flip_requested": flip_requested,
                    "flip_accepted": flip_accepted,
                })
            else:
                serialized = [
                    replacements.get(item["code"], item)
                    for item in serialized
                ]
                serialized.sort(
                    key=lambda item: float(
                        (item.get("ev") or {}).get("net", 0.0)
                    ),
                    reverse=True,
                )
            for rank, item in enumerate(serialized, start=1):
                item["rank"] = rank
            actionable = [
                item for item in serialized if item["actionable"]
            ]
            resample_policy.update({
                "applied": True,
                "simulations": resample_simulations,
                "candidate_codes": top_codes,
                "selected_code": (
                    actionable[0]["code"] if actionable else None
                ),
            })
    # Keep raw scores for diagnostics. Both tie-breaks use the same eligible
    # options so a later safety adjustment cannot reinstate a dead wait.
    eligible = (
        [item for item in actionable if item["code"] not in avoid]
        or [item for item in actionable if item["code"] not in exposed_run]
        or actionable
    )
    best_code, _, shanten_guard_applied = _shanten_guarded_best_code(eligible)
    raw_best_code = actionable[0]["code"] if actionable else None
    rule_guard_applied = best_code != raw_best_code and raw_best_code in avoid
    best_code, close_ev_risk_guard = _close_ev_risk_guarded_best_code(
        eligible,
        best_code,
        phase=strategy_context.phase,
        risk_mode=strategy_context.risk_mode,
        all_phases=(
            strategy_variant in {
                VALUE_AWARE_V2_STRATEGY_VARIANT,
                VALUE_AWARE_V2_1_STRATEGY_VARIANT,
            }
        ),
    )
    selected = next(
        (item for item in actionable if item.get("code") == best_code),
        actionable[0] if actionable else None,
    )
    alternatives = [
        item for item in eligible if item.get("code") != best_code
    ]
    advantage = (
        float((selected.get("ev") or {}).get("net", 0.0))
        - float((alternatives[0].get("ev") or {}).get("net", 0.0))
        if selected and alternatives
        else None
    )
    if selected is None:
        decision_confidence = "unavailable"
    elif advantage is None:
        decision_confidence = "single_candidate"
    elif advantage >= 2.0:
        decision_confidence = "high"
    elif advantage >= 0.6:
        decision_confidence = "medium"
    else:
        decision_confidence = "close"
    result = {
        "schema": "mayou.live-strategy.v1",
        "strategy_variant": strategy_variant,
        "evaluation_version": "single_view_2",
        "win_value_model": (
            "alert_next_draw_v1" if rule_search and alerted else
            "two_draw_visible_v1" if rule_search else
            "transaction_visible_self_draw_v1"
            if value_aware
            else "unbound_normal_win"
        ),
        "simulations": effective_simulations,
        "requested_simulations": int(simulations),
        "seed": seed,
        "closed_tile_count": hand.closed_size(),
        "meld_count": len(hand.melds),
        "known_visible_tile_count": sum(visible.values()),
        "best_code": best_code,
        "unavailable_reason": (
            "unverified_quad_turn" if unsupported else
            "no_legal_candidates" if not unique_candidates else None
        ),
        "frontier_expanded": expanded,
        "rule_guard_applied": rule_guard_applied,
        "exhausted_wait_codes": sorted(exhausted),
        "run_danger_codes": sorted(exposed_run),
        "raw_best_code": raw_best_code,
        "shanten_guard_applied": shanten_guard_applied,
        "close_ev_risk_guard": close_ev_risk_guard,
        "candidate_count_before": len(set(all_bottom_codes)),
        "candidate_count_evaluated": len(unique_candidates),
        "minimum_candidate_shanten": minimum_shanten,
        "candidate_shanten": candidate_shanten,
        "candidate_frontier": candidate_frontier,
        "strategy_context": strategy_context.as_dict(),
        "simulation_policy": simulation_policy,
        "resample_policy": resample_policy,
        "risk_aggregation": risk_aggregation,
        "decision_confidence": decision_confidence,
        "advantage_over_second": (
            round(advantage, 4) if advantage is not None else None
        ),
        "shanten_prefilter_applied": (
            len(unique_candidates) < len(set(all_bottom_codes))
        ),
        "public_evidence": {
            "self_alerted": alerted,
            "self_melds": [
                [m.type, m.size, [t.code for t in m.tiles]] for m in hand.melds
            ],
            "opponents": {
                seat: {
                    "discards": [t.code for t in opp.discards],
                    "passed": [t.code for t in opp.passed_tiles],
                    "baojing": opp.is_baojing,
                    "melds": [[kind, [t.code for t in tiles]] for kind, tiles in opp.melds],
                }
                for seat, opp in opponents.items()
            },
        },
        "input_contract": {
            "hand_codes": list(hand_codes),
            "bottom_codes": list(all_bottom_codes),
            "requested_candidate_codes": (
                list(dict.fromkeys(candidate_codes))
                if candidate_codes is not None else None
            ),
            "evaluated_candidate_codes": list(unique_candidates),
            "visible_public_counts": dict(sorted(
                (tile.code, int(count))
                for tile, count in visible.items()
                if int(count) > 0
            )),
            "seed": int(seed),
            "requested_simulations": int(simulations),
        },
        "cache_hit": False,
        "ranked_options": serialized,
    }
    with _STRATEGY_CACHE_LOCK:
        _STRATEGY_CACHE[cache_key] = copy.deepcopy(result)
        _STRATEGY_CACHE.move_to_end(cache_key)
        while len(_STRATEGY_CACHE) > STRATEGY_CACHE_SIZE:
            _STRATEGY_CACHE.popitem(last=False)
        result["cache_entries"] = len(_STRATEGY_CACHE)
    return result
