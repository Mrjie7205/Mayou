"""综合推荐：Net EV (Expected Value) 驱动。

Wave 1.1（ADR-003）：废弃静态加权 `α × attack + β × defense`，
改用绝对期望收益：

    EV(T) = (我胡概率 × 我胡的预期得分) - max(对手 i 胡概率 × 放炮失分_i)

字牌得分指数爆炸（普通胡 12 分 vs 五福 120 分），线性加权无法
正确权衡"高安全度但巨额失分"和"低安全度但小额失分"。

对手「胡概率」用 estimate_opponent_shanten 粗估（向听越低概率越高）。
放炮失分按对手类型分档（普通/三大/五福报警）。
"""
from __future__ import annotations

import random
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Optional

from src.engine.defense import (
    DefenseScore,
    feeds_run,
    peng_exposure,
    OpponentInfo,
    estimate_opponent_shanten,
    evaluate_all as eval_defense,
)
from src.engine.hand import Hand
from src.engine.monte_carlo import (
    AttackScore,
    DEFAULT_SIMULATIONS,
    evaluate_all_discards,
    remaining_tile_pool,
)
from src.engine.shanten import shanten
from src.engine.rule_search import evaluate_rule_discards
from src.engine.tiles import Tile


# 放炮失分档位（按对手当前状态预估）
LOSS_PUTONG_HU = 12       # 普通胡放炮基础
LOSS_PENG_HU = 15         # 碰牌胡放炮
LOSS_PAO_HU = 24          # 跑牌胡放炮
LOSS_WU_FU = 120          # 五福放炮（极端）
LOSS_BAOJING_DEFAULT = 60 # 报警家放炮的混合预期（五福或跑胡）
LIVE_WAIT_BONUS = 0.5


@dataclass
class Recommendation:
    tile: Tile
    attack: AttackScore
    defense: DefenseScore
    ev_my: float           # 我胡的期望得分（win_prob × per_win_score）
    ev_loss: float         # 放炮预期失分
    ev: float              # 净期望 = ev_my - ev_loss
    combined: float        # 兼容字段：归一化后的 0-1 分（供旧 UI 用）
    wait_bonus: float = 0.0
    raw_ev: float = 0.0
    context_adjustment: float = 0.0
    deal_in_risk: float = 0.0
    threat_seat: str | None = None
    rank: int = 0
    pao_loss: float = 0.0
    peng_exposure_by_seat: dict[str, float] | None = None


@dataclass(frozen=True)
class StrategyContext:
    """Visible-information context used to tune attack/defense balance."""

    phase: str
    risk_mode: str
    own_shanten: int
    opponent_discard_count: int
    opponent_meld_count: int
    public_progress_count: int
    baojing_seats: tuple[str, ...]
    threat_seat: str | None
    threat_level: float
    attack_multiplier: float
    loss_multiplier: float
    score_position: str = "unknown"
    source: str = "visible_information"
    risk_reasons: tuple[str, ...] = ()

    def as_dict(self) -> dict:
        return asdict(self)


def derive_strategy_context(
    hand: Hand,
    opponents: dict[str, OpponentInfo],
    *,
    score_position: str | None = None,
) -> StrategyContext:
    """Derive a conservative mode without inventing hidden score facts."""
    own_shanten = shanten(hand)
    discard_count = sum(len(opp.discards) for opp in opponents.values())
    meld_count = sum(len(opp.melds) for opp in opponents.values())
    public_progress = discard_count + 3 * meld_count
    if public_progress <= 18:
        phase = "early"
    elif public_progress <= 36:
        phase = "middle"
    else:
        phase = "late"

    baojing_seats = tuple(sorted(
        seat for seat, opp in opponents.items() if opp.is_baojing
    ))
    seat_threats = {
        seat: min(
            1.0,
            estimate_opp_win_prob_factor(opp)
            * (1.0 if not opp.is_baojing else 1.25),
        )
        for seat, opp in opponents.items()
    }
    threat_seat = (
        max(seat_threats, key=seat_threats.get) if seat_threats else None
    )
    threat_level = seat_threats.get(threat_seat, 0.0)

    risk_reasons = []
    if baojing_seats and own_shanten >= 1:
        risk_mode = "defense"
        risk_reasons.append("baojing_opponent")
    elif phase == "late" and own_shanten >= 2:
        risk_mode = "defense"
        risk_reasons.append("late_and_two_plus_shanten")
    elif own_shanten <= 1 and threat_level < 0.8:
        risk_mode = "pressure"
        risk_reasons.append("near_tenpai_without_extreme_threat")
    else:
        risk_mode = "balanced"
        risk_reasons.append("no_extreme_visible_signal")

    multipliers = {
        "pressure": (1.08, 0.90),
        "balanced": (1.0, 1.0),
        "defense": (0.92, 1.22),
    }
    attack_multiplier, loss_multiplier = multipliers[risk_mode]
    normalized_position = (
        score_position
        if score_position in {"leading", "middle", "trailing"}
        else "unknown"
    )
    if normalized_position == "leading":
        attack_multiplier *= 0.94
        loss_multiplier *= 1.12
        risk_reasons.append("score_leading")
    elif normalized_position == "trailing":
        attack_multiplier *= 1.06
        loss_multiplier *= 0.94
        risk_reasons.append("score_trailing")

    return StrategyContext(
        phase=phase,
        risk_mode=risk_mode,
        own_shanten=own_shanten,
        opponent_discard_count=discard_count,
        opponent_meld_count=meld_count,
        public_progress_count=public_progress,
        baojing_seats=baojing_seats,
        threat_seat=threat_seat,
        threat_level=round(threat_level, 4),
        attack_multiplier=round(attack_multiplier, 4),
        loss_multiplier=round(loss_multiplier, 4),
        score_position=normalized_position,
        risk_reasons=tuple(risk_reasons),
    )


def estimate_loss_per_seat(opp: OpponentInfo) -> float:
    """估算给该家放炮时的预期失分。"""
    if opp.is_baojing:
        return LOSS_BAOJING_DEFAULT
    if opp.peng_count >= 3:
        # 三大状态，他可能凑五福，但失分上限有限
        return LOSS_PAO_HU * 1.5  # 36
    if opp.peng_count >= 1:
        return LOSS_PENG_HU
    return LOSS_PUTONG_HU


def estimate_opp_win_prob_factor(opp: OpponentInfo) -> float:
    """对手当前胡牌"威胁系数" ∈ [0..1]。

    用 estimate_opponent_shanten 反推：向听越低系数越高。
    实际 P(对手胡 这张) = 系数 × (1 - safety)，由 EV 公式分别使用。
    """
    sh = estimate_opponent_shanten(opp)
    if sh <= 1:
        return 1.0   # 接近听，威胁满
    if sh == 2:
        return 0.7
    if sh == 3:
        return 0.4
    if sh == 4:
        return 0.2
    return 0.1


def determine_weights(
    hand: Hand,
    opponents: dict[str, OpponentInfo],
) -> tuple[float, float]:
    """旧的 (α, β) 配置 — 仅给 combined 兼容字段用，新代码用 EV。"""
    own_shanten = shanten(hand)
    any_baojing = any(opp.is_baojing for opp in opponents.values())
    if own_shanten == 0:
        return (0.85, 0.15)
    if any_baojing:
        return (0.3, 0.7)
    if own_shanten == 1:
        return (0.65, 0.35)
    return (0.55, 0.45)


def recommend(
    hand: Hand,
    opponents: dict[str, OpponentInfo],
    all_visible: Counter,
    *,
    candidate_tiles: list[Tile] | None = None,
    simulations: int = DEFAULT_SIMULATIONS,
    rng: Optional[random.Random] = None,
    context: StrategyContext | None = None,
    value_aware: bool = False,
    risk_aggregation: str = "max",
    rule_search: bool = False,
    alerted: bool = False,
) -> list[Recommendation]:
    if risk_aggregation not in {"max", "sum_capped"}:
        raise ValueError(
            f"unsupported risk aggregation: {risk_aggregation}"
        )
    rng = rng or random.Random()
    candidates = list(dict.fromkeys(hand.closed if candidate_tiles is None else candidate_tiles))
    candidates = [tile for tile in candidates if 0 < hand.closed[tile] < 3]

    if rule_search:
        pool = remaining_tile_pool(hand, all_visible)
        unsafe = {t for opp in opponents.values() for _, tiles in opp.melds
                  for t in tiles if feeds_run(t, opp)}
        attack_scores = evaluate_rule_discards(
            hand, pool, candidates, unsafe, alerted=alerted,
        )
    else:
        attack_scores = evaluate_all_discards(
            hand, all_visible, candidate_tiles=candidates, simulations=simulations,
            rng=rng, value_aware=value_aware,
        )
    attack_by_tile = {a.tile: a for a in attack_scores}

    defense_scores = eval_defense(candidates, opponents, all_visible)
    defense_by_tile = {d.tile: d for d in defense_scores}

    alpha, beta = determine_weights(hand, opponents)
    context = context or derive_strategy_context(hand, opponents)

    # 预算每家的放炮失分档
    loss_by_seat = {
        seat: estimate_loss_per_seat(opp) * estimate_opp_win_prob_factor(opp)
        for seat, opp in opponents.items()
    }

    recs: list[Recommendation] = []
    for tile in candidates:
        a = attack_by_tile[tile]
        d = defense_by_tile[tile]

        # 我胡的期望（attack.expected_score 已经是 per_win × win_prob）
        ev_my = a.expected_score

        # 放炮预期失分：对每家算 (1 - per_seat_safety) × per_seat_loss。
        ev_loss = 0.0
        threat_seat = None
        seat_threats = []
        largest_seat_threat = -1.0
        for seat, opp_loss in loss_by_seat.items():
            seat_safety = d.per_seat.get(seat, 1.0)
            seat_threat = (1.0 - seat_safety) * opp_loss
            seat_threats.append((seat, seat_threat, opp_loss))
            if seat_threat > largest_seat_threat:
                largest_seat_threat = seat_threat
                threat_seat = seat
        if risk_aggregation == "sum_capped" and seat_threats:
            # A discard can feed more than one opponent.  Treat those visible
            # risks as concurrent, while capping the result at the largest
            # plausible single settlement so the model cannot triple-charge
            # one physical discard.
            ev_loss = min(
                sum(threat for _seat, threat, _loss in seat_threats),
                max(loss for _seat, _threat, loss in seat_threats),
            )
        elif seat_threats:
            ev_loss = max(
                threat for _seat, threat, _loss in seat_threats
            )

        # A confirmed wei runs on this discard even without winning.
        # Price the larger consequence once, never stack mutually exclusive losses.
        pao_loss = 12.0 if any(feeds_run(tile, opp) for opp in opponents.values()) else 0.0
        exposures = {}
        if rule_search:
            copies = pool[tile]
            exposures = {
                seat: peng_exposure(tile, opp, a.unseen_count, copies)
                for seat, opp in opponents.items()
            }
        ev_loss = max(ev_loss, pao_loss, sum(exposures.values()))
        # A progress bonus is a ranking heuristic, separate from earned points.
        wait_bonus = (
            a.improving_count / max(1, a.unseen_count)
            if rule_search else min(a.live_wait_count, 4) * LIVE_WAIT_BONUS
        )
        raw_ev = ev_my - ev_loss + wait_bonus
        contextual_ev = (
            ev_my * context.attack_multiplier
            - ev_loss * context.loss_multiplier
            + wait_bonus
        )
        context_adjustment = contextual_ev - raw_ev
        ev = contextual_ev

        # 兼容字段：旧线性加权（UI 仍能读到，但不参与排序）
        combined = a.composite * alpha + d.safety * beta

        recs.append(Recommendation(
            tile=tile, attack=a, defense=d,
            ev_my=ev_my, ev_loss=ev_loss, ev=ev,
            combined=combined, wait_bonus=wait_bonus, pao_loss=pao_loss,
            peng_exposure_by_seat=exposures,
            raw_ev=raw_ev,
            context_adjustment=context_adjustment,
            deal_in_risk=max(0.0, min(1.0, 1.0 - d.safety)),
            threat_seat=threat_seat,
        ))

    # 按 EV 降序
    recs.sort(key=lambda r: r.ev, reverse=True)
    for i, r in enumerate(recs):
        r.rank = i + 1
    return recs
