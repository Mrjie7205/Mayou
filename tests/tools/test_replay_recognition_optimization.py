from pathlib import Path

from tools.replay_recognition_optimization import (
    _exact_check_codes,
    boundary_frame_paths,
)


def test_boundary_frames_choose_last_actionable_before_settlement():
    def state(screen: str, frame: str | None):
        return {
            "perception": {"screen": screen},
            "input": {"frames": {"V1-5": frame} if frame else {}},
        }

    rows = [
        (Path("1.json"), state("in_game", "round1-a.png")),
        (Path("2.json"), state("in_game", "round1-b.png")),
        (Path("3.json"), state("round_settlement", "settle.png")),
        (Path("4.json"), state("ready", "ready.png")),
        (Path("5.json"), state("chi_choice", "round2.png")),
    ]

    assert boundary_frame_paths(rows, target="V1-5") == [
        Path("round1-b.png"),
        Path("round2.png"),
    ]


def test_exact_check_uses_direct_resolution_when_temporal_candidate_is_absent():
    column = {
        "identity_resolution_candidate": None,
        "identity_resolution": {"codes": ["U10", "L10", "U10"]},
    }

    assert _exact_check_codes(
        column,
        kind="temporal_legal_candidate",
    ) == ["U10", "L10", "U10"]
