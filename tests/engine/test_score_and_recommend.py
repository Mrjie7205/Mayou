import random
from collections import Counter

from src.engine.defense import OpponentInfo, evaluate_defense, is_genbutsu, is_jin
from src.engine.hand import Hand, Meld
from src.engine.monte_carlo import (
    AttackScore,
    _draw_random,
    _fast_discard_top_indices,
    _fast_eval_discard,
    _fast_eval_discard_reference,
    evaluate_all_discards,
    evaluate_attack,
)
from src.engine.recommend import recommend
from src.engine.score import (
    SOURCE_DIANPAO,
    SOURCE_SELF_DRAW,
    WinScore,
    estimate_win_kind,
    infer_self_draw_win_kind,
)
from src.engine.tiles import Tile, parse_many


def test_score_normal_self_draw():
    s = WinScore.for_normal_win("normal", SOURCE_SELF_DRAW)
    assert s.base_score == 4
    assert s.total_received == 12


def test_weighted_draw_preserves_choice_result_and_rng_state() -> None:
    pool = Counter({
        Tile("L", 1): 4,
        Tile("L", 7): 2,
        Tile("U", 10): 3,
    })
    for seed in range(100):
        reference_rng = random.Random(seed)
        optimized_rng = random.Random(seed)

        expected = reference_rng.choice(list(pool.elements()))
        actual = _draw_random(pool, optimized_rng)

        assert actual == expected
        assert optimized_rng.getstate() == reference_rng.getstate()


def test_score_pao_dianpao():
    s = WinScore.for_normal_win("pao_hu", SOURCE_DIANPAO)
    assert s.base_score == 24
    assert s.total_received == 24


def test_estimate_win_kind_normal():
    hand = Hand.from_tiles([])
    assert estimate_win_kind(hand) == "normal"


def test_existing_meld_does_not_inflate_unbound_win_kind():
    tile = Tile("L", 1)
    hand = Hand.from_tiles([], [Meld("peng", (tile,) * 3)])

    assert estimate_win_kind(hand) == "normal"
    assert estimate_win_kind(hand, "peng") == "peng_hu"
    assert estimate_win_kind(hand, "pao") == "pao_hu"
    assert estimate_win_kind(hand, "an_ti") == "ti_hu"


def test_self_draw_win_kind_uses_only_transaction_visible_upgrade():
    tile = Tile("L", 5)

    assert infer_self_draw_win_kind(
        Hand.from_tiles([tile, tile]), tile,
    ) == "wei_hu"
    assert infer_self_draw_win_kind(
        Hand.from_tiles([tile, tile, tile]), tile,
    ) == "ti_hu"
    assert infer_self_draw_win_kind(
        Hand.from_tiles([], [Meld("peng", (tile,) * 3)]), tile,
    ) == "pao_hu"
    assert infer_self_draw_win_kind(
        Hand.from_tiles([], [Meld("wei", (tile,) * 3)]), tile,
    ) == "ti_hu"
    assert infer_self_draw_win_kind(
        Hand.from_tiles([Tile("U", 8)]), tile,
    ) == "normal"


def test_value_aware_tenpai_scores_visible_wei_completion(monkeypatch):
    tile = Tile("L", 5)
    discard = Tile("U", 1)
    hand = Hand.from_tiles([tile, tile, discard])
    monkeypatch.setattr("src.engine.monte_carlo.shanten", lambda _hand: 0)
    monkeypatch.setattr(
        "src.engine.monte_carlo.waiting_tiles", lambda _hand: (tile,),
    )

    legacy = evaluate_attack(
        hand, discard, Counter(), simulations=1, rng=random.Random(1),
    )
    value_aware = evaluate_attack(
        hand,
        discard,
        Counter(),
        simulations=1,
        rng=random.Random(1),
        value_aware=True,
    )

    assert value_aware.win_prob == legacy.win_prob
    assert value_aware.expected_score == legacy.expected_score * 1.5


def test_genbutsu():
    opp = OpponentInfo(discards=[Tile("L", 5), Tile("U", 9)])
    assert is_genbutsu(Tile("L", 5), opp)
    assert not is_genbutsu(Tile("L", 6), opp)


def test_jin_basic():
    opp = OpponentInfo(discards=[Tile("L", 5)])
    # L2 因为 num=2 硬拦截，不算筋（Gemini 评审）
    assert not is_jin(Tile("L", 2), opp)
    # L8 仍算筋
    assert is_jin(Tile("L", 8), opp)
    assert not is_jin(Tile("L", 3), opp)


def test_defense_genbutsu_is_safest():
    opp = OpponentInfo(discards=[Tile("L", 5)])
    score = evaluate_defense(
        Tile("L", 5),
        {"across": opp},
        Counter(),
    )
    assert score.safety == 1.0


def test_recommend_returns_sorted():
    codes = [
        "L1", "L2", "L3",
        "L5", "L6", "L7",
        "L9", "L9", "L9",
        "U2", "U2",
        "U7", "U8",
    ]
    hand = Hand.from_tiles(parse_many(codes))
    opponents = {
        "left": OpponentInfo(discards=[Tile("L", 1)]),
        "across": OpponentInfo(discards=[Tile("U", 5), Tile("L", 6)]),
        "right": OpponentInfo(discards=[]),
    }
    recs = recommend(
        hand,
        opponents,
        all_visible=Counter(),
        simulations=50,
        rng=random.Random(42),
    )
    assert len(recs) > 0
    # 按 EV 降序（Wave 1.1）
    for i in range(len(recs) - 1):
        assert recs[i].ev >= recs[i + 1].ev
    # 排名连续
    assert [r.rank for r in recs] == list(range(1, len(recs) + 1))
    # combined 字段仍存在但不再保证排序顺序（兼容字段）
    assert all(hasattr(r, "ev_my") and hasattr(r, "ev_loss") for r in recs)


def test_recommend_can_limit_candidates_to_clickable_tiles():
    hand = Hand.from_tiles(parse_many([
        "L1", "L2", "L3", "L4", "L5", "L6", "L7", "L8",
        "U1", "U2", "U3", "U4", "U5", "U6", "U10",
    ]))

    recs = recommend(
        hand,
        {},
        all_visible=Counter(),
        candidate_tiles=[Tile("U", 10)],
        simulations=1,
        rng=random.Random(7),
    )

    assert [item.tile for item in recs] == [Tile("U", 10)]


def test_attack_counts_only_live_waiting_copies():
    hand = Hand.from_tiles(parse_many([
        "L1", "L2", "L3",
        "L4", "L5", "L6",
        "L7", "L8", "L9",
        "U1", "U2", "U3",
        "U5", "U6", "U10",
    ]))
    visible = Counter({Tile("U", 4): 4, Tile("U", 7): 3})

    attack = evaluate_attack(
        hand,
        Tile("U", 10),
        visible,
        simulations=5,
        rng=random.Random(1),
    )

    assert attack.shanten_after == 0
    assert attack.waits == (Tile("U", 7),)
    assert attack.live_wait_kinds == 1
    assert attack.live_wait_count == 1


def test_fast_simulated_discard_preserves_reference_rng_sequence():
    source = list(parse_many([
        "L1", "L2", "L3", "L4", "L5",
        "L6", "L7", "L8", "L9", "L10",
        "U1", "U2", "U3", "U4", "U5",
        "U6", "U7", "U8", "U9", "U10",
    ]))
    generator = random.Random(20260727)
    _fast_discard_top_indices.cache_clear()

    for seed in range(300):
        closed = Counter(generator.choices(
            source, k=generator.randint(1, 15),
        ))
        forbidden = generator.choice([None, *list(closed)])
        reference_rng = random.Random(seed)
        optimized_rng = random.Random(seed)

        reference = _fast_eval_discard_reference(
            closed, reference_rng, forbidden=forbidden,
        )
        optimized = _fast_eval_discard(
            closed, optimized_rng, forbidden=forbidden,
        )

        assert optimized == reference
        assert optimized_rng.getstate() == reference_rng.getstate()


def test_all_discards_compare_candidates_with_common_random_numbers(monkeypatch):
    first_draws = []

    def fake_evaluate_attack(
        _hand,
        discard_tile,
        _visible_tiles,
        *,
        simulations,
        rng,
    ):
        first_draws.append(rng.random())
        return AttackScore(discard_tile, 0.0, 0.0, 1)

    monkeypatch.setattr(
        "src.engine.monte_carlo.evaluate_attack",
        fake_evaluate_attack,
    )
    hand = Hand.from_tiles(parse_many(["L1", "L2"]))

    scores = evaluate_all_discards(
        hand,
        Counter(),
        simulations=3,
        rng=random.Random(20260727),
    )

    assert len(scores) == 2
    assert first_draws[0] == first_draws[1]
