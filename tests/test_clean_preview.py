from __future__ import annotations

import json
from tools.adb import clean_preview


def test_capture_complete_frame_uses_strict_h264_backend(
    tmp_path, monkeypatch,
) -> None:
    calls = []

    def fake_capture(serial, destination, **kwargs):
        calls.append((serial, destination, kwargs))
        destination.write_bytes(b"complete-image")
        return destination

    monkeypatch.setattr(clean_preview, "capture_h264_frame", fake_capture)

    image = clean_preview.capture_complete_frame(
        "V1-5",
        serial="127.0.0.1:12345",
        output_dir=tmp_path,
        adb=tmp_path / "adb.exe",
    )

    assert image == tmp_path / "V1-5.png"
    assert image.read_bytes() == b"complete-image"
    assert calls == [(
        "127.0.0.1:12345",
        tmp_path / "V1-5.png",
        {"timeout": 30.0, "adb_path": tmp_path / "adb.exe"},
    )]


def test_preview_signature_tracks_hand_and_action_window() -> None:
    state = {
        "perception": {
            "screen": "in_game",
            "hand": {"tiles": [{"code": "L1"}], "top": [], "bottom": []},
            "actions": {"dealing": False, "discard_guide": False},
        },
    }
    same = {
        "perception": {
            "screen": "in_game",
            "hand": {"tiles": [{"code": "L1"}], "top": [], "bottom": []},
            "actions": {"dealing": False, "discard_guide": False},
        },
    }
    changed = {
        "perception": {
            "screen": "in_game",
            "hand": {"tiles": [{"code": "L2"}], "top": [], "bottom": []},
            "actions": {"dealing": False, "discard_guide": False},
        },
    }

    assert clean_preview.preview_signature(state) == clean_preview.preview_signature(same)
    assert clean_preview.preview_signature(state) != clean_preview.preview_signature(changed)


def test_recent_signature_consensus_tolerates_one_occluded_frame() -> None:
    history = []

    assert clean_preview.matching_signature_count(history, "complete") == 1
    assert clean_preview.matching_signature_count(history, "occluded") == 1
    assert clean_preview.matching_signature_count(history, "complete") == 2
    assert history == ["complete", "occluded", "complete"]


def test_preview_signature_tracks_offered_and_public_tiles() -> None:
    state = {
        "perception": {
            "screen": "in_game",
            "hand": {"tiles": [], "top": [], "bottom": [], "count": 0},
            "actions": {"action_bar": True, "pass_button": True},
            "response_offered_tile": {"visible": True, "code": "L1"},
            "strategy_signals": {"visible_public_counts": {"L1": 1}},
        },
    }
    changed = json.loads(json.dumps(state))
    changed["perception"]["response_offered_tile"]["code"] = "L2"

    assert clean_preview.preview_signature(state) != clean_preview.preview_signature(changed)


def test_preview_signature_ignores_pointer_variation_in_self_meld() -> None:
    state = {
        "perception": {
            "screen": "in_game",
            "hand": {"tiles": [], "top": [], "bottom": [], "count": 12},
            "actions": {"discard_guide": True},
            "meld_pile_layouts": {
                "self": {"columns": [{
                    "visible_slots": 3,
                    "type_hint": "kan_or_wei",
                    "visible_tiles": [{"code": "L6"}],
                }]},
            },
        },
    }
    pointer_covered = json.loads(json.dumps(state))
    column = pointer_covered["perception"]["meld_pile_layouts"]["self"][
        "columns"
    ][0]
    column["type_hint"] = "triplet_occluded"
    column["visible_tiles"] = []

    assert clean_preview.preview_signature(state) == clean_preview.preview_signature(
        pointer_covered
    )
