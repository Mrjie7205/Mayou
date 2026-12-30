"""Offline, reproducible per-hand latency and seed sensitivity. Run with -m."""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import time
from collections import Counter

from src.engine.action_policy import rank_discard_codes
from src.engine.hand import Hand
from src.engine.live_strategy import (
    RULES_STRATEGY_VARIANT,
    SUPPORTED_STRATEGY_VARIANTS,
    clear_strategy_cache,
    recommend_live_discard,
)
from src.engine.tiles import full_deck
from src.engine.win_check import can_win


def sample_hands(count: int):
    """Use the same open-turn sample as the 8b87cc3 audit."""
    rng = random.Random(20261229)
    deck = full_deck()
    while count > 0:
        tiles = rng.sample(deck, 15)
        if max(Counter(tiles).values()) > 2 or can_win(Hand.from_tiles(tiles)):
            continue
        codes = [t.code for t in tiles]
        yield codes, rng.sample(list(dict.fromkeys(codes)), 8)
        count -= 1


def _view(codes, bottom):
    def faces(values):
        return [{"code": c, "confidence": 0.99} for c in values]

    seats = ("left", "top", "right")
    return (
        {
            "hand": {"tiles": faces(codes), "bottom": faces(bottom)},
            "meld_pile_layouts": {"self": {"columns": []}},
            "discard_piles": {s: {"tiles": []} for s in ("self", *seats)},
        },
        {"opponents": {s: {"groups": []} for s in seats}},
    )


def benchmark(count: int, variant: str) -> dict:
    """Time the two strategy stages only, excluding image processing and I/O."""
    if count < 1:
        raise ValueError("count must be positive")
    clear_strategy_cache()
    cases = []
    times = []
    for codes, bottom in sample_hands(count):
        snapshot, viewer = _view(codes, bottom)
        kwargs = dict(
            candidate_codes=bottom,
            visible_public_counts={},
            strategy_variant=variant,
        )
        start = time.perf_counter_ns()
        fast = rank_discard_codes(codes, bottom)
        full = recommend_live_discard(snapshot, viewer, seed=20260714, **kwargs)
        times.append((time.perf_counter_ns() - start) / 1e6)
        if full["best_code"] not in {row["code"] for row in fast}:
            raise RuntimeError(f"Unexpected recommendation for {codes!r}")
        cases.append((snapshot, viewer, kwargs, full["best_code"]))

    # Re-run only after all timing samples have been taken.
    clear_strategy_cache()
    flips = [
        i
        for i, (snapshot, viewer, kwargs, code) in enumerate(cases)
        if recommend_live_discard(snapshot, viewer, seed=20260715, **kwargs)[
            "best_code"
        ]
        != code
    ]
    return {
        "strategy_variant": variant,
        "hands": count,
        "median_ms": round(statistics.median(times), 3),
        "p95_ms": round(sorted(times)[math.ceil(0.95 * count) - 1], 3),
        "over_80_ms": sum(ms > 80 for ms in times),
        "seed_changed_indices": flips,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hands", type=int, default=40)
    parser.add_argument(
        "--variant", choices=SUPPORTED_STRATEGY_VARIANTS, default=RULES_STRATEGY_VARIANT
    )
    args = parser.parse_args()
    print(json.dumps(benchmark(args.hands, args.variant), indent=2))
