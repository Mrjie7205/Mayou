from collections import Counter

from src.engine.claims import ClaimOption, choose_response, live_wait_count
from src.engine.tiles import Tile


def test_peng_has_priority_over_chi_without_tenpai():
    result = choose_response([ClaimOption("chi"), ClaimOption("peng")])
    assert result.action == "peng"


def test_hu_always_has_priority():
    result = choose_response([ClaimOption("peng"), ClaimOption("hu")])
    assert result.action == "hu"


def test_passes_claim_that_breaks_live_wide_tenpai():
    l7 = Tile("L", 7)
    u7 = Tile("U", 7)
    remaining = Counter({l7: 3, u7: 1})
    result = choose_response(
        [ClaimOption("chi", waits_after=())],
        current_waits=(l7, u7),
        remaining=remaining,
    )
    assert result.action == "pass"
    assert "4 live" in result.note


def test_dead_current_wait_does_not_block_peng():
    l7 = Tile("L", 7)
    remaining = Counter({l7: 0})
    result = choose_response(
        [ClaimOption("chi"), ClaimOption("peng")],
        current_waits=(l7,),
        remaining=remaining,
    )
    assert result.action == "peng"
    assert live_wait_count((l7,), remaining) == 0
