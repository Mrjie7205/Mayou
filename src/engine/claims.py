"""Deterministic response selection for chi, peng, and hu decisions."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Iterable

from src.engine.tiles import Tile


ACTION_PRIORITY = {
    "pass": 0,
    "chi": 1,
    "peng": 2,
    "wei": 3,
    "ti": 4,
    "pao": 4,
    "hu": 5,
}


@dataclass(frozen=True)
class ClaimOption:
    action: str
    waits_after: tuple[Tile, ...] | None = None
    huxi_gain: int = 0
    note: str = ""


def live_wait_count(waits: Iterable[Tile], remaining: Counter) -> int:
    return sum(max(remaining.get(tile, 0), 0) for tile in set(waits))


def choose_response(
    options: Iterable[ClaimOption],
    *,
    current_waits: Iterable[Tile] = (),
    remaining: Counter | None = None,
) -> ClaimOption:
    """Choose an action while protecting an established live tenpai.

    Hu and forced upgrades always win. Otherwise peng has priority over chi.
    When there is a live current wait, an optional claim must preserve at least
    as many live copies; unknown post-claim waits are passed conservatively.
    """
    remaining = remaining or Counter()
    choices = list(options)
    if not choices:
        return ClaimOption("pass", note="no available claim")

    for action in ("hu", "pao", "ti", "wei"):
        match = next((option for option in choices if option.action == action), None)
        if match is not None:
            return match

    current_live = live_wait_count(current_waits, remaining)
    optional = [option for option in choices if option.action in ("peng", "chi")]
    if current_live > 0:
        preserving = []
        for option in optional:
            if option.waits_after is None:
                continue
            if live_wait_count(option.waits_after, remaining) >= current_live:
                preserving.append(option)
        if not preserving:
            return ClaimOption(
                "pass",
                waits_after=tuple(current_waits),
                note=f"preserve {current_live} live waiting copies",
            )
        optional = preserving

    if not optional:
        return ClaimOption("pass", note="no optional claim improves the hand")

    return max(
        optional,
        key=lambda option: (
            ACTION_PRIORITY.get(option.action, -1),
            live_wait_count(option.waits_after or (), remaining),
            option.huxi_gain,
        ),
    )
