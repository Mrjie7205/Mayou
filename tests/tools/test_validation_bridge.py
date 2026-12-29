import copy
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import tools.run_validation_bridge as validation_bridge

from src.recognize.multiview import DEVICE_ORDER
from src.recognize.perception import pile_strategy_signals, snapshot_frame
from tools.build_validation_state import apply_known_self_melds
from tools.run_validation_bridge import (
    apply_confirmed_claims_for_event,
    apply_confirmed_discard_receipts,
    attach_round_continuity,
    attach_snapshot_contract,
    archive_history_frames,
    atomic_write_json,
    confirm_compact_claim_ledger_discard,
    confirm_repeated_degraded_discard,
    enforce_decision_quality_gate,
    enforce_ledger_strategy_gate,
    frame_paths,
    infer_response_offered_code,
    idle_heartbeat_state,
    ledger_verified_response_hand,
    latest_offered_code,
    lightweight_state,
    load_claim_memory,
    mark_pending_bi_choice_seen,
    pending_self_claim_from_state,
    process_live_state,
    promote_opening_guide_partial_discard,
    promote_pass_only_recovery,
    publish_display_frame,
    read_active_room_context,
    promote_conservation_reconciled_discard,
    reconcile_confirmed_auto_meld,
    reconcile_conservation_proven_hand,
    reconcile_conservation_proven_discard,
    recover_claim_ledger_discard,
    recover_opening_guide_pointer_hand,
    recover_initial_ledger_occluded_discard,
    recover_ledger_chi_choice,
    promote_pending_self_claim,
    retain_pending_self_claim,
    resolve_superseded_pending_self_claim,
    read_json,
    save_claim_memory,
    should_reset_meld_memory,
    usable_clean_preview,
    update_known_hand,
    update_round_public_memory,
    update_known_self_columns,
    update_known_self_melds,
    update_metrics,
)


def _opening_guide_pointer_state(
    *,
    action_event_id: int = 1270,
    hidden_candidate: str = "L10",
    count_is_lower_bound: bool = False,
) -> dict:
    top_codes = ["L2", "L3", "U7", "L6", "L10"]
    bottom_codes = [
        "U1", "L2", "U3", "L4", "L5",
        "U6", "U7", "U8", "L9", "?",
    ]
    top_centers = [287, 368, 690, 771, 931]
    bottom_starts = [167, 247, 328, 409, 489, 569, 650, 731, 811, 891]
    top_positions = []
    bottom_positions = []
    observations = []
    top_tiles = []
    bottom_tiles = []
    for center, code in zip(top_centers, top_codes, strict=True):
        confidence = 0.81 if code == "L10" else 0.9
        key = f"top:{center}:1"
        recognition = {
            "code": code,
            "best_code": code,
            "confidence": confidence,
            "ambiguous": False,
            "context": "hand",
            "candidates": [{"code": code, "confidence": confidence}],
        }
        top_positions.append({
            "x": center - 36,
            "y": 540,
            "w": 72,
            "h": 78,
            "level": 1,
            "position_key": key,
            "recognition": recognition,
        })
        tile = {
            "code": code,
            "confidence": confidence,
            "position_key": key,
        }
        top_tiles.append(tile)
        observations.append({
            "row": "top",
            "position_key": key,
            **recognition,
        })
    for start, code in zip(bottom_starts, bottom_codes, strict=True):
        key = f"bottom:{start}"
        confidence = 0.644 if code == "L4" else 0.9
        recognition = {
            "code": code,
            "best_code": code,
            "confidence": confidence if code != "?" else 0.0,
            "ambiguous": code == "?",
            "context": "hand",
            "candidates": (
                [{
                    "code": hidden_candidate,
                    "confidence": 0.30,
                }]
                if code == "?" else [{
                    "code": code,
                    "confidence": confidence,
                }]
            ),
        }
        bottom_positions.append({
            "x": start,
            "y": 619,
            "w": 81,
            "h": 93,
            "position_key": key,
            "recognition": recognition,
        })
        observations.append({
            "row": "bottom",
            "position_key": key,
            **recognition,
        })
        if code != "?":
            bottom_tiles.append({
                "code": code,
                "confidence": confidence,
                "position_key": key,
            })
    return {
        "target_device": "V1-5",
        "input": {
            "controller_epoch": "epoch-1",
            "controller_event_id": 3550,
            "target_action_event_id": action_event_id,
        },
        "decision": {
            "status": "needs_review",
            "action": None,
            "reason": "1 hand tile is unknown",
        },
        "perception": {
            "actions": {"game_table": True, "discard_guide": True},
            "quality": {},
            "hand": {
                "tiles": top_tiles + bottom_tiles,
                "top": top_tiles,
                "bottom": bottom_tiles,
                "positions": {
                    "top": top_positions,
                    "bottom": bottom_positions,
                },
                "observations": observations,
                "count": 15,
                "recognized_count": 14,
                "unknown_count": 1,
                "count_is_lower_bound": count_is_lower_bound,
            },
            "meld_pile_layouts": {
                "self": {"column_count": 0, "columns": []},
            },
        },
    }


def _mixed_ten_opening_guide_pointer_state(
    frame_name: str = "opening-guide-mixed-u10-l10-pointer.png",
) -> dict:
    state = _opening_guide_pointer_state(hidden_candidate="L10")
    hand = state["perception"]["hand"]
    top_key = str(hand["positions"]["top"][-1]["position_key"])
    ambiguous_top = {
        "code": "?",
        "best_code": "L7",
        "confidence": 0.7405,
        "ambiguous": True,
        "context": "hand",
        "candidates": [
            {"code": "L7", "confidence": 0.7405},
            {"code": "U10", "confidence": 0.7292},
            {"code": "L10", "confidence": 0.7266},
        ],
    }
    hand["positions"]["top"][-1]["recognition"] = dict(ambiguous_top)
    for observation in hand["observations"]:
        if observation.get("position_key") == top_key:
            observation.update(ambiguous_top)
    hand["top"] = hand["top"][:-1]
    hand["tiles"] = hand["top"] + hand["bottom"]
    hand["recognized_count"] = 13
    hand["unknown_count"] = 2
    state["decision"]["reason"] = "2 hand tiles are unknown"
    fixture = (
        Path(__file__).resolve().parents[2]
        / "tests"
        / "cv_fixtures"
        / "20260731-recognition"
        / frame_name
    )
    state["input"]["frames"] = {"V1-5": str(fixture)}
    return state


def _cycle6_middle_stack_opening_guide_state() -> dict:
    fixture = (
        Path(__file__).resolve().parents[2]
        / "tests"
        / "cv_fixtures"
        / "20260731-recognition"
        / "cycle6-opening-guide-middle-stack-l4-v1-5.png"
    )
    return {
        "target_device": "V1-5",
        "input": {
            "controller_epoch": "cycle6-epoch",
            "controller_event_id": 828,
            "target_action_event_id": 298,
            "frames": {"V1-5": str(fixture)},
        },
        "decision": {
            "status": "needs_review",
            "action": None,
            "reason": "1 hand tile is unknown",
        },
        "perception": snapshot_frame(fixture),
    }


def _settled_opening_ledger() -> dict:
    return {
        "phase": "settled",
        "health": {"strategy_safe": False},
        "self_hand": {
            "confirmed": True,
            "codes": ["L4", "L5", "L6", "L6", "L7"],
        },
        "events": [
            {"type": "self_discard_applied"},
            {"type": "round_settled"},
            {"type": "next_round_armed"},
        ],
    }


def test_opening_guide_same_stack_consensus_recovers_exact_hand() -> None:
    memory = {}
    recovered = None
    for _ in range(12):
        state = _opening_guide_pointer_state()
        if recover_opening_guide_pointer_hand(
            state,
            memory,
            _settled_opening_ledger(),
        ):
            recovered = state

    assert recovered is not None
    hand = recovered["perception"]["hand"]
    assert hand["unknown_count"] == 0
    assert hand["count_is_lower_bound"] is False
    assert hand["opening_guide_recovered"] is True
    assert [tile["code"] for tile in hand["tiles"]].count("L10") == 2
    assert hand["bottom"][-1]["code"] == "L10"
    assert hand["bottom"][-1]["confidence"] == 0.65
    assert hand["opening_guide_proof"]["frames"] == 12
    assert hand["opening_guide_proof"]["candidate_hits"] == 12


def test_cycle6_middle_stack_reference_recovers_without_lowering_thresholds():
    base_state = _cycle6_middle_stack_opening_guide_state()
    base_hand = base_state["perception"]["hand"]
    # Preserve this bridge-specific fallback exercise after the independent
    # clean L4 template makes the historical source directly recognizable.
    for collection_name in ("tiles", "bottom"):
        target = next(
            tile for tile in base_hand[collection_name]
            if tile["position_key"] == "bottom:489"
        )
        target.update({
            "code": "?",
            "confidence": 0.0,
            "ambiguous": True,
        })
    target_observation = next(
        observation for observation in base_hand["observations"]
        if observation["position_key"] == "bottom:489"
    )
    target_observation.update({
        "code": "?",
        "confidence": 0.0,
        "ambiguous": True,
    })
    base_hand.update({
        "recognized_count": 14,
        "unknown_count": 1,
        "count_is_lower_bound": True,
    })
    assert base_hand["count"] == 15
    assert base_hand["recognized_count"] == 14
    assert base_hand["unknown_count"] == 1

    memory = {}
    recovered = None
    for _ in range(12):
        state = copy.deepcopy(base_state)
        if recover_opening_guide_pointer_hand(
            state,
            memory,
            _settled_opening_ledger(),
        ):
            recovered = state

    assert recovered is not None
    hand = recovered["perception"]["hand"]
    target = next(
        tile for tile in hand["bottom"]
        if tile["position_key"] == "bottom:489"
    )
    proof = hand["opening_guide_proof"]
    assert hand["recognized_count"] == 15
    assert hand["unknown_count"] == 0
    assert target["code"] == "L4"
    assert target["confidence"] == 0.9
    assert (
        target["source"]
        == "opening_guide_exact_stack_reference_consensus"
    )
    assert proof["type"] == "exact_stack_reference_consensus"
    assert proof["hidden_position_key"] == "bottom:489"
    assert proof["aligned_top_position_key"] == "top:529:1"
    assert (
        proof["top_average_confidence"]
        < validation_bridge.OPENING_GUIDE_MIN_STACK_CONFIDENCE
    )
    assert proof["reference_hits"] == 12
    assert proof["reference_frame_ratio"] == 1.0
    assert proof["reference_average_confidence"] >= 0.99
    assert proof["reference_min_top_cell_confidence"] >= 0.99
    assert proof["reference_min_bottom_cell_confidence"] >= 0.99
    assert (
        validation_bridge.OPENING_GUIDE_MIN_STACK_CONFIDENCE
        == 0.75
    )


def test_cycle6_middle_stack_reference_rejects_unrelated_frame():
    base_state = _cycle6_middle_stack_opening_guide_state()
    unrelated = (
        Path(__file__).resolve().parents[2]
        / "tests"
        / "cv_fixtures"
        / "20260731-recognition"
        / "opening-guide-mixed-u10-l10-pointer.png"
    )
    base_state["input"]["frames"]["V1-5"] = str(unrelated)

    memory = {}
    for _ in range(20):
        assert not recover_opening_guide_pointer_hand(
            copy.deepcopy(base_state),
            memory,
            _settled_opening_ledger(),
        )
    assert memory.get("proven") is not True
    assert memory.get("same_stack_references") in (None, {})


def test_cycle6_middle_stack_reference_requires_exact_alignment():
    base_state = _cycle6_middle_stack_opening_guide_state()
    top_position = next(
        position
        for position in base_state["perception"]["hand"]["positions"]["top"]
        if position["position_key"] == "top:529:1"
    )
    top_position["x"] += 8

    memory = {}
    for _ in range(20):
        assert not recover_opening_guide_pointer_hand(
            copy.deepcopy(base_state),
            memory,
            _settled_opening_ledger(),
        )
    assert memory.get("proven") is not True
    assert memory.get("same_stack_references") in (None, {})


def test_opening_guide_mixed_ten_reference_recovers_exact_hand() -> None:
    memory = {}
    recovered = None
    for _ in range(12):
        state = _mixed_ten_opening_guide_pointer_state()
        if recover_opening_guide_pointer_hand(
            state,
            memory,
            _settled_opening_ledger(),
        ):
            recovered = state

    assert recovered is not None
    hand = recovered["perception"]["hand"]
    assert hand["unknown_count"] == 0
    assert hand["top"][-1]["code"] == "U10"
    assert hand["bottom"][-1]["code"] == "L10"
    assert hand["top"][-1]["confidence"] == 0.8
    assert hand["bottom"][-1]["confidence"] == 0.8
    assert (
        hand["top"][-1]["source"]
        == "opening_guide_mixed_ten_reference_consensus"
    )
    proof = hand["opening_guide_proof"]
    assert proof["type"] == "mixed_ten_reference_consensus"
    assert proof["frames"] == 12
    assert proof["pair_hits"] == 12
    assert proof["pair_frame_ratio"] == 1.0
    assert proof["top_code"] == "U10"
    assert proof["bottom_code"] == "L10"
    assert proof["min_cell_confidence"] >= 0.99
    assert proof["min_glyph_confidence"] >= 0.99


def test_opening_guide_mixed_ten_accepts_six_strict_hits_in_23_frames() -> None:
    memory = {}
    for _ in range(17):
        state = _mixed_ten_opening_guide_pointer_state(
            "stacked-bi-selector-shifted-close-button.png",
        )
        assert not recover_opening_guide_pointer_hand(
            state,
            memory,
            _settled_opening_ledger(),
        )

    recovered = None
    for _ in range(6):
        state = _mixed_ten_opening_guide_pointer_state()
        if recover_opening_guide_pointer_hand(
            state,
            memory,
            _settled_opening_ledger(),
        ):
            recovered = state

    assert recovered is not None
    proof = recovered["perception"]["hand"]["opening_guide_proof"]
    assert proof["frames"] == 23
    assert proof["pair_hits"] == 6
    assert proof["pair_frame_ratio"] >= 0.25


def test_opening_guide_mixed_ten_rejects_unrelated_frame() -> None:
    memory = {}
    for _ in range(20):
        state = _mixed_ten_opening_guide_pointer_state(
            "stacked-bi-selector-shifted-close-button.png",
        )
        assert not recover_opening_guide_pointer_hand(
            state,
            memory,
            _settled_opening_ledger(),
        )
    assert memory.get("proven") is not True
    assert memory.get("mixed_ten_pairs") in (None, {})


def test_opening_guide_mixed_ten_requires_aligned_rightmost_stack() -> None:
    memory = {}
    for _ in range(20):
        state = _mixed_ten_opening_guide_pointer_state()
        state["perception"]["hand"]["positions"]["top"][-1]["x"] -= 12
        assert not recover_opening_guide_pointer_hand(
            state,
            memory,
            _settled_opening_ledger(),
        )
    assert memory.get("proven") is not True


def test_opening_guide_recovery_rejects_sparse_same_code_candidate() -> None:
    memory = {}
    for index in range(25):
        state = _opening_guide_pointer_state(
            hidden_candidate="L10" if index >= 19 else "U10",
        )
        assert not recover_opening_guide_pointer_hand(
            state,
            memory,
            _settled_opening_ledger(),
        )
    assert memory.get("proven") is not True


def test_opening_guide_recovery_rejects_current_round_transaction() -> None:
    memory = {}
    ledger = _settled_opening_ledger()
    ledger["events"].append({"type": "self_discard_applied"})
    for _ in range(20):
        state = _opening_guide_pointer_state()
        assert not recover_opening_guide_pointer_hand(
            state,
            memory,
            ledger,
        )
    assert memory.get("frames", 0) == 0


def test_opening_guide_memory_resets_on_new_action_event() -> None:
    memory = {}
    for _ in range(11):
        state = _opening_guide_pointer_state(
            action_event_id=1270,
            count_is_lower_bound=True,
        )
        assert not recover_opening_guide_pointer_hand(
            state,
            memory,
            _settled_opening_ledger(),
        )
    assert memory["frames"] == 11

    state = _opening_guide_pointer_state(action_event_id=1271)
    assert not recover_opening_guide_pointer_hand(
        state,
        memory,
        _settled_opening_ledger(),
    )
    assert memory["identity"] == ("epoch-1", 1271)
    assert memory["frames"] == 1


def test_opening_guide_memory_rebases_after_slot_geometry_moves() -> None:
    base = _room718258_opening_guide_state(
        "validation-live-event425-later.json",
    )
    shifted = copy.deepcopy(base)
    hand = shifted["perception"]["hand"]
    key_map = {}
    for row in ("top", "bottom"):
        for position in hand["positions"][row]:
            old_key = position["position_key"]
            parts = old_key.split(":")
            parts[1] = str(int(parts[1]) + 1)
            new_key = ":".join(parts)
            key_map[old_key] = new_key
            position["x"] += 1
            position["position_key"] = new_key
    for observation in hand["observations"]:
        observation["position_key"] = key_map[
            observation["position_key"]
        ]

    ledger = _waiting_room718258_ledger()
    memory = {}
    assert not recover_opening_guide_pointer_hand(base, memory, ledger)
    original_keys = memory["position_keys"]
    assert memory["frames"] == 1

    assert not recover_opening_guide_pointer_hand(shifted, memory, ledger)
    assert memory["position_keys"] != original_keys
    assert memory["frames"] == 1
    for _ in range(11):
        state = copy.deepcopy(shifted)
        assert not recover_opening_guide_pointer_hand(
            state,
            memory,
            ledger,
        )
    assert memory["frames"] == 12
    assert state["perception"]["hand"].get(
        "opening_guide_partial_proof",
    )


def _room718258_opening_guide_state(
    filename: str = "validation-live-event425.json",
) -> dict:
    fixture = (
        Path(__file__).resolve().parents[2]
        / "tests"
        / "cv_fixtures"
        / "20260810-opening-guide-covered-stack-room718258"
        / filename
    )
    return json.loads(fixture.read_text(encoding="utf-8"))


def _room724508_opening_guide_state() -> dict:
    fixture = (
        Path(__file__).resolve().parents[2]
        / "tests"
        / "cv_fixtures"
        / "20260812-opening-guide-six-nine-room724508"
        / "validation-live-event50.json"
    )
    return json.loads(fixture.read_text(encoding="utf-8"))


def _room857284_opening_guide_state() -> dict:
    fixture = (
        Path(__file__).resolve().parents[2]
        / "tests"
        / "cv_fixtures"
        / "20260812-opening-guide-shifted-pointer-room857284"
    )
    state = json.loads(
        (fixture / "validation-live-event6313.json").read_text(
            encoding="utf-8",
        ),
    )
    state["input"]["frames"]["V1-5"] = str(
        fixture / "room857284-v1-5-opening-guide-event6313.png",
    )
    return state


def test_room857284_shifted_pointer_recovers_only_safe_bottom_discard() -> None:
    state_template = _room857284_opening_guide_state()
    hand = state_template["perception"]["hand"]
    low_confidence = {
        item["position_key"]: float(item["confidence"])
        for item in hand["observations"]
        if float(item.get("confidence", 0.0)) < 0.65
        or item.get("code") in {None, "?"}
        or item.get("ambiguous", False)
    }
    assert low_confidence == {
        "top:771:1": 0.6453,
        "bottom:811": 0.4053,
    }

    ledger = copy.deepcopy(state_template["ledger"])
    memory = {}
    for _ in range(11):
        state = copy.deepcopy(state_template)
        assert not recover_opening_guide_pointer_hand(
            state,
            memory,
            ledger,
        )
        assert not promote_opening_guide_partial_discard(state, ledger)

    state = copy.deepcopy(state_template)
    assert not recover_opening_guide_pointer_hand(state, memory, ledger)
    proof = state["perception"]["hand"]["opening_guide_partial_proof"]
    assert proof["frames"] == 12
    assert proof["unresolved_position_keys"] == [
        "bottom:811",
        "top:771:1",
    ]
    assert proof["current_unknown_position_keys"] == ["top:771:1"]
    assert proof["current_untrusted_position_keys"] == [
        "bottom:811",
        "top:771:1",
    ]
    assert proof["right_guide_hidden_position_key"] == "bottom:811"

    assert promote_opening_guide_partial_discard(state, ledger)
    decision = state["decision"]
    assert decision["action"] == "discard"
    assert decision["decision_mode"] == (
        "opening_guide_partial_visible_baseline"
    )
    selected = decision["opening_guide_partial_proof"]
    assert selected["selected_position_key"].startswith("bottom:")
    assert selected["selected_position_key"] not in low_confidence
    assert selected["selected_confidence"] >= 0.75


def test_room857284_shifted_pointer_rejects_public_progress() -> None:
    state_template = _room857284_opening_guide_state()
    ledger = copy.deepcopy(state_template["ledger"])
    memory = {}
    for _ in range(12):
        state = copy.deepcopy(state_template)
        recover_opening_guide_pointer_hand(state, memory, ledger)
    state["perception"]["strategy_signals"][
        "visible_public_counts"
    ] = {"L1": 1}
    assert not promote_opening_guide_partial_discard(state, ledger)


def test_room724508_real_frame_preserves_six_nine_layout() -> None:
    fixture = (
        Path(__file__).resolve().parents[2]
        / "tests"
        / "cv_fixtures"
        / "20260812-opening-guide-six-nine-room724508"
        / "room724508-v1-5-opening-guide-event50.png"
    )
    image = validation_bridge.cv2.imread(str(fixture))
    assert image is not None
    actions = validation_bridge.detect_actions(image)
    hand = validation_bridge.hand_reader.read_hand_image(
        image,
        validation_bridge.hand_reader.load_templates(),
    )

    assert actions.game_table
    assert actions.discard_guide
    assert hand["detected_count"] == 15
    assert len(hand["positions"]["top"]) == 6
    assert len(hand["positions"]["bottom"]) == 9
    assert sum(
        observation.get("code") in {None, "?"}
        or observation.get("ambiguous", False)
        for observation in hand["observations"]
    ) == 1


def test_room724508_six_nine_opening_layout_recovers_safe_discard() -> None:
    state_template = _room724508_opening_guide_state()
    hand = state_template["perception"]["hand"]
    assert len(hand["positions"]["top"]) == 6
    assert len(hand["positions"]["bottom"]) == 9
    assert hand["count"] == 15
    assert hand["unknown_count"] == 1

    ledger = _settled_opening_ledger()
    ledger.update({
        "awaiting_next_round": True,
        "round_id": "room724508-round-1",
    })
    memory = {}
    for _ in range(12):
        state = copy.deepcopy(state_template)
        assert not recover_opening_guide_pointer_hand(
            state,
            memory,
            ledger,
        )

    proof = state["perception"]["hand"][
        "opening_guide_partial_proof"
    ]
    assert proof["frames"] == 12
    assert proof["trusted_position_count"] == 14
    assert proof["right_guide_hidden_position_key"] in (
        proof["current_unknown_position_keys"]
    )

    assert promote_opening_guide_partial_discard(state, ledger)
    decision = state["decision"]
    assert decision["action"] == "discard"
    assert decision["decision_mode"] == (
        "opening_guide_partial_visible_baseline"
    )
    selected = decision["opening_guide_partial_proof"]
    assert selected["selected_position_key"].startswith("bottom:")
    assert selected["selected_position_key"] not in (
        selected["current_unknown_position_keys"]
    )
    assert selected["selected_confidence"] >= 0.75


def _waiting_room718258_ledger() -> dict:
    return {
        "phase": "waiting",
        "revision": 42,
        "health": {
            "strategy_safe": False,
            "reasons": [
                "waiting for two matching complete hand readings",
            ],
        },
        "self_hand": {
            "confirmed": False,
            "codes": [],
        },
        "public_counts": {},
        "events": [
            {"type": "room_changed"},
            {"type": "video_gap"},
        ],
    }


def test_room718258_opening_guide_promotes_only_visible_bottom_tile() -> None:
    base = _room718258_opening_guide_state()
    ledger = _waiting_room718258_ledger()
    memory = {}
    state = None
    for _ in range(11):
        state = copy.deepcopy(base)
        assert not recover_opening_guide_pointer_hand(
            state,
            memory,
            ledger,
        )
        assert "opening_guide_partial_proof" not in (
            state["perception"]["hand"]
        )
        assert not promote_opening_guide_partial_discard(state, ledger)

    state = copy.deepcopy(base)
    assert not recover_opening_guide_pointer_hand(
        state,
        memory,
        ledger,
    )
    proof = state["perception"]["hand"][
        "opening_guide_partial_proof"
    ]
    assert proof["frames"] == 12
    assert proof["unresolved_position_keys"] == [
        "top:449:1",
        "top:931:1",
    ]
    assert proof["right_guide_hidden_position_key"] == "top:931:1"
    assert proof["trusted_position_count"] == 13
    assert proof["unknown_identity_metric_resolved"] is False
    assert proof["strict_metric_increment"] == 0

    assert promote_opening_guide_partial_discard(state, ledger)
    decision = state["decision"]
    assert decision["status"] == "recommendation"
    assert decision["action"] == "discard"
    assert decision["decision_mode"] == (
        "opening_guide_partial_visible_baseline"
    )
    assert decision["code"] == "L3"
    assert decision["point"] == (368, 665)
    assert decision["confidence"] >= 0.90
    assert decision["strategy_ready"] is True
    assert decision["hand_quality"]["strategy_ready"] is True
    assert decision["hand_quality"]["strict_strategy_ready"] is False
    selected_proof = decision["opening_guide_partial_proof"]
    assert selected_proof["selected_position_key"] == "bottom:328"
    assert selected_proof["selected_position_key"] not in (
        selected_proof["unresolved_position_keys"]
    )
    assert selected_proof["selected_confidence"] >= 0.90
    strategy_context = decision["strategy"]["partial"][
        "strategy_context"
    ]
    assert strategy_context["opponent_meld_count"] == 0
    assert strategy_context["public_progress_count"] == 0


def test_room718258_pointer_shift_keeps_current_unknowns_click_ineligible() -> None:
    early = _room718258_opening_guide_state()
    later = _room718258_opening_guide_state(
        "validation-live-event425-later.json",
    )
    ledger = _waiting_room718258_ledger()
    memory = {}
    state = None
    for index in range(12):
        state = copy.deepcopy(early if index % 2 == 0 else later)
        assert not recover_opening_guide_pointer_hand(
            state,
            memory,
            ledger,
        )
    assert state is not None
    proof = state["perception"]["hand"][
        "opening_guide_partial_proof"
    ]
    assert proof["unresolved_position_keys"] == ["top:449:1"]
    assert proof["current_unknown_position_keys"] == [
        "bottom:891",
        "top:449:1",
    ]
    assert proof["right_guide_hidden_position_key"] == "bottom:891"
    assert proof["trusted_position_count"] == 14

    assert promote_opening_guide_partial_discard(state, ledger)
    selected = state["decision"]["opening_guide_partial_proof"]
    assert selected["selected_position_key"] not in (
        selected["current_unknown_position_keys"]
    )
    assert selected["selected_confidence"] >= 0.75


def test_opening_guide_raw_burst_allows_pointer_hidden_bottom_to_stay_unknown(
    monkeypatch, tmp_path,
) -> None:
    state = _room718258_opening_guide_state(
        "validation-live-event425-later.json",
    )
    hand = state["perception"]["hand"]
    observations = {
        item["position_key"]: item
        for item in hand["observations"]
    }
    rows = {}
    for row in ("top", "bottom"):
        rows[row] = [
            (
                observations[position["position_key"]].get("code", "?"),
                float(
                    observations[position["position_key"]].get(
                        "confidence", 0.0,
                    ),
                ),
            )
            for position in hand["positions"][row]
        ]
    raw_hand = {
        "top": rows["top"],
        "bottom": rows["bottom"],
        "detected_count": 15,
        "positions": copy.deepcopy(hand["positions"]),
        "observations": copy.deepcopy(hand["observations"]),
    }

    frame_root = tmp_path / "runtime" / "frames"
    frame_root.mkdir(parents=True)
    burst_frames = []
    for index, frame_id in enumerate(range(100, 112)):
        path = frame_root / f"V1-5.{frame_id}.png"
        path.write_bytes(b"frame")
        burst_frames.append({
            "frame": str(path),
            "stream_frame_id": frame_id,
            "captured_at_epoch": 1000.0 + index * 0.125,
        })

    epoch = state["input"]["controller_epoch"]
    action_event_id = state["input"]["target_action_event_id"]
    state["input"]["target_frame_id"] = 112
    live = {
        "devices": {
            "V1-5": {
                "opening_guide_burst": {
                    "schema": "mayou.opening-guide-burst.v1",
                    "controller_epoch": epoch,
                    "controller_action_event_id": action_event_id,
                    "started_frame_id": 100,
                    "complete": True,
                    "frames": burst_frames,
                },
            },
        },
    }
    monkeypatch.setattr(validation_bridge, "ROOT", tmp_path)
    monkeypatch.setattr(
        validation_bridge.cv2,
        "imread",
        lambda _path: np.zeros((720, 1280, 3), dtype=np.uint8),
    )
    monkeypatch.setattr(
        validation_bridge,
        "detect_actions",
        lambda _image: SimpleNamespace(
            game_table=True,
            discard_guide=True,
        ),
    )
    monkeypatch.setattr(
        validation_bridge.hand_reader,
        "load_templates",
        lambda: {},
    )
    monkeypatch.setattr(
        validation_bridge.hand_reader,
        "read_hand_image",
        lambda _image, _templates: copy.deepcopy(raw_hand),
    )

    ledger = _waiting_room718258_ledger()
    memory = {
        "identity": (epoch, action_event_id),
        "frames": 0,
        "positions": {},
        "live_frame_ids": [105],
    }
    assert validation_bridge.ingest_opening_guide_burst(
        live,
        state,
        memory,
        ledger,
        target="V1-5",
    ) == 11
    assert not recover_opening_guide_pointer_hand(
        state,
        memory,
        ledger,
    )
    proof = state["perception"]["hand"][
        "opening_guide_partial_proof"
    ]
    assert proof["unresolved_position_keys"] == [
        "bottom:891",
        "top:449:1",
    ]
    assert proof["right_guide_hidden_position_key"] == "bottom:891"
    assert proof["burst_frames_ingested"] == 11
    assert promote_opening_guide_partial_discard(state, ledger)
    selected = state["decision"]["opening_guide_partial_proof"]
    assert selected["selected_position_key"] not in {
        "bottom:891",
        "top:449:1",
    }
    assert selected["selected_confidence"] >= 0.75


def test_opening_guide_raw_burst_rejects_wrong_action_event() -> None:
    state = _room718258_opening_guide_state(
        "validation-live-event425-later.json",
    )
    live = {
        "devices": {
            "V1-5": {
                "opening_guide_burst": {
                    "schema": "mayou.opening-guide-burst.v1",
                    "controller_epoch": state["input"]["controller_epoch"],
                    "controller_action_event_id": 426,
                    "started_frame_id": 100,
                    "frames": [{
                        "frame": "must-not-be-read.png",
                        "stream_frame_id": 100,
                        "captured_at_epoch": 1000.0,
                    }],
                },
            },
        },
    }
    memory = {}

    assert validation_bridge.ingest_opening_guide_burst(
        live,
        state,
        memory,
        _waiting_room718258_ledger(),
        target="V1-5",
    ) == 0
    assert memory == {}


def test_opening_guide_raw_burst_attempts_invalid_frame_once(
    monkeypatch, tmp_path,
) -> None:
    state = _room718258_opening_guide_state(
        "validation-live-event425-later.json",
    )
    frame_root = tmp_path / "runtime" / "frames"
    frame_root.mkdir(parents=True)
    path = frame_root / "V1-5.100.png"
    path.write_bytes(b"frame")
    epoch = state["input"]["controller_epoch"]
    action_event_id = state["input"]["target_action_event_id"]
    live = {
        "devices": {
            "V1-5": {
                "opening_guide_burst": {
                    "schema": "mayou.opening-guide-burst.v1",
                    "controller_epoch": epoch,
                    "controller_action_event_id": action_event_id,
                    "started_frame_id": 100,
                    "complete": True,
                    "frames": [{
                        "frame": str(path),
                        "stream_frame_id": 100,
                        "captured_at_epoch": 1000.0,
                    }],
                },
            },
        },
    }
    monkeypatch.setattr(validation_bridge, "ROOT", tmp_path)
    monkeypatch.setattr(
        validation_bridge.cv2,
        "imread",
        lambda _path: np.zeros((720, 1280, 3), dtype=np.uint8),
    )
    monkeypatch.setattr(
        validation_bridge,
        "detect_actions",
        lambda _image: SimpleNamespace(
            game_table=True,
            discard_guide=True,
        ),
    )
    monkeypatch.setattr(
        validation_bridge.hand_reader,
        "load_templates",
        lambda: {},
    )
    calls = {"reads": 0}

    def invalid_hand(_image, _templates):
        calls["reads"] += 1
        return {
            "detected_count": 14,
            "positions": {"top": [], "bottom": []},
            "observations": [],
        }

    monkeypatch.setattr(
        validation_bridge.hand_reader,
        "read_hand_image",
        invalid_hand,
    )
    memory = {}
    ledger = _waiting_room718258_ledger()

    assert validation_bridge.ingest_opening_guide_burst(
        live, state, memory, ledger, target="V1-5",
    ) == 0
    assert memory["burst_consumed_frame_ids"] == [100]
    assert state["bridge"]["opening_guide_burst"]["rejected_frames"] == 1

    assert validation_bridge.ingest_opening_guide_burst(
        live, state, memory, ledger, target="V1-5",
    ) == 0
    assert calls["reads"] == 1
    assert state["bridge"]["opening_guide_burst"]["rejected_frames"] == 0


def test_opening_guide_uses_clean_settled_boundary_not_prior_round_facts() -> None:
    state_template = _room718258_opening_guide_state()
    ledger = {
        "phase": "settled",
        "awaiting_next_round": True,
        "round_id": "prior-round-4",
        "revision": 88,
        "self_hand": {
            "confirmed": True,
            "codes": ["L1", "L2", "L3"],
        },
        "public_counts": {"U4": 3, "L8": 2},
        "events": [
            {"type": "self_discard_applied"},
            {"type": "round_settled"},
            {"type": "next_round_armed"},
        ],
    }
    memory = {}
    for _ in range(12):
        state = copy.deepcopy(state_template)
        recover_opening_guide_pointer_hand(state, memory, ledger)

    assert promote_opening_guide_partial_discard(state, ledger)
    decision = state["decision"]
    assert decision["prior_ledger_round_id"] == "prior-round-4"
    assert decision["opening_guide_partial_proof"][
        "preledger_phase"
    ] == "settled"


def test_opening_guide_rejects_current_fact_after_settled_boundary() -> None:
    state_template = _room718258_opening_guide_state()
    ledger = {
        "phase": "settled",
        "awaiting_next_round": True,
        "round_id": "prior-round-4",
        "revision": 89,
        "self_hand": {"confirmed": True, "codes": ["L1"]},
        "public_counts": {"L1": 1},
        "events": [
            {"type": "round_settled"},
            {"type": "next_round_armed"},
            {"type": "public_tiles_confirmed"},
        ],
    }
    memory = {}
    for _ in range(12):
        state = copy.deepcopy(state_template)
        recover_opening_guide_pointer_hand(state, memory, ledger)

    assert not promote_opening_guide_partial_discard(state, ledger)


def test_room718258_opening_guide_partial_gate_rejects_public_progress() -> None:
    base = _room718258_opening_guide_state()
    ledger = _waiting_room718258_ledger()
    memory = {}
    state = None
    for _ in range(12):
        state = copy.deepcopy(base)
        recover_opening_guide_pointer_hand(state, memory, ledger)
    assert state is not None
    assert state["perception"]["hand"].get(
        "opening_guide_partial_proof",
    )

    state["perception"]["strategy_signals"][
        "visible_public_counts"
    ] = {"L1": 1}
    assert not promote_opening_guide_partial_discard(state, ledger)


def test_room718258_opening_guide_partial_gate_never_clicks_low_confidence() -> None:
    base = _room718258_opening_guide_state()
    ledger = _waiting_room718258_ledger()
    memory = {}
    state = None
    for _ in range(12):
        state = copy.deepcopy(base)
        recover_opening_guide_pointer_hand(state, memory, ledger)
    assert state is not None
    for observation in state["perception"]["hand"]["observations"]:
        if observation.get("row") == "bottom":
            observation["confidence"] = 0.74
    assert not promote_opening_guide_partial_discard(state, ledger)


def test_room718258_opening_guide_partial_gate_rejects_face_up_group() -> None:
    base = _room718258_opening_guide_state()
    top_column = base["perception"]["meld_pile_layouts"]["top"][
        "columns"
    ][0]
    top_column.update({
        "face_count": 1,
        "visible_tiles": [{"code": "L5", "confidence": 0.95}],
    })
    ledger = _waiting_room718258_ledger()
    memory = {}
    for _ in range(20):
        state = copy.deepcopy(base)
        assert not recover_opening_guide_pointer_hand(
            state,
            memory,
            ledger,
        )
        assert "opening_guide_partial_proof" not in (
            state["perception"]["hand"]
        )


def _live_state(tmp_path: Path, urgency: str = "idle") -> dict:
    devices = {}
    for device in DEVICE_ORDER:
        frame = tmp_path / f"{device}.123.png"
        frame.touch()
        devices[device] = {
            "frame": str(frame),
            "urgency": urgency if device == "V1-4" else "idle",
        }
    return {
        "sequence": 123,
        "event_id": 4,
        "captured_at": "2026-07-14 01:02:03",
        "devices": devices,
    }


def test_frame_paths_returns_all_synchronized_devices(tmp_path):
    frames = frame_paths(_live_state(tmp_path))

    assert tuple(frames) == DEVICE_ORDER
    assert all(path.exists() for path in frames.values())


def test_room_context_requires_fresh_valid_room_manager_state(tmp_path):
    path = tmp_path / "room_manager.json"
    path.write_text(json.dumps({
        "room_code": "461452",
        "stage": "monitoring",
        "completed_rooms": 3,
        "updated_at": "2026-07-27 22:12:48",
    }), encoding="utf-8")
    modified = path.stat().st_mtime

    assert read_active_room_context(
        path, max_age=10.0, now=modified + 9.0,
    ) == {
        "room_code": "461452",
        "stage": "monitoring",
        "completed_rooms": 3,
        "updated_at": "2026-07-27 22:12:48",
    }
    assert read_active_room_context(
        path, max_age=10.0, now=modified + 11.0,
    ) is None


def test_room_context_rejects_non_room_stages(tmp_path):
    path = tmp_path / "room_manager.json"
    path.write_text(json.dumps({
        "room_code": "461452",
        "stage": "creating",
    }), encoding="utf-8")

    assert read_active_room_context(path) is None


def test_idle_state_skips_expensive_perception(tmp_path):
    result = process_live_state(_live_state(tmp_path), target="V1-4")

    assert result["decision"]["status"] == "observing"
    assert result["perception"] is None
    assert result["bridge"]["read_only"] is True


def test_bridge_preserves_global_and_target_action_events(tmp_path):
    live = _live_state(tmp_path)
    live["controller_epoch"] = "controller-epoch-a"
    live["event_id"] = 44
    live["devices"]["V1-4"]["action_event_id"] = 7

    result = process_live_state(live, target="V1-4")

    assert result["bridge"]["controller_event_id"] == 44
    assert result["bridge"]["controller_epoch"] == "controller-epoch-a"
    assert result["bridge"]["target_action_event_id"] == 7
    assert result["input"]["controller_event_id"] == 44
    assert result["input"]["controller_epoch"] == "controller-epoch-a"
    assert result["input"]["target_action_event_id"] == 7


def test_android_home_creates_a_verified_launch_recommendation(tmp_path):
    live = _live_state(tmp_path, urgency="navigation")
    live["devices"]["V1-4"].update({
        "screen": "android_home",
        "active_actions": ["android_home"],
        "actions": {"android_home": True},
    })

    result = process_live_state(live, target="V1-4")

    assert result["decision"]["status"] == "recommendation"
    assert result["decision"]["action"] == "launch_game"
    assert result["perception"]["actions"]["android_home"] is True
    assert result["bridge"]["target_urgency"] == "navigation"


def test_idle_verified_table_keeps_live_perception(tmp_path, monkeypatch):
    live = _live_state(tmp_path)
    live["devices"]["V1-4"]["actions"] = {"game_table": True}
    monkeypatch.setattr(
        validation_bridge,
        "build_validation_state",
        lambda frames, **_kwargs: {
            "input": {"frames": {key: str(value) for key, value in frames.items()}},
            "perception": {"hand": {"tiles": []}},
            "decision": {
                "status": "observing",
                "action": None,
                "reason": "verified table has no local action",
            },
        },
    )

    result = process_live_state(live, target="V1-4")

    assert result["decision"]["status"] == "observing"
    assert result["perception"] is not None


def test_passive_transition_skips_expensive_perception(tmp_path):
    live = _live_state(tmp_path, urgency="transition")
    live["devices"]["V1-4"]["active_actions"] = ["dealing"]

    result = process_live_state(live, target="V1-4")

    assert result["decision"]["status"] == "observing"
    assert result["perception"] is None


def test_verified_table_transition_keeps_live_perception(
    tmp_path, monkeypatch,
):
    live = _live_state(tmp_path, urgency="transition")
    live["devices"]["V1-4"]["active_actions"] = ["dealing"]
    live["devices"]["V1-4"]["actions"] = {
        "dealing": True,
        "game_table": True,
    }
    monkeypatch.setattr(
        validation_bridge,
        "build_validation_state",
        lambda frames, **_kwargs: {
            "input": {"frames": {key: str(value) for key, value in frames.items()}},
            "perception": {"hand": {"tiles": []}},
            "decision": {
                "status": "observing",
                "action": None,
                "reason": "verified table has no local action",
            },
        },
    )

    result = process_live_state(live, target="V1-4")

    assert result["decision"]["status"] == "observing"
    assert result["perception"] is not None


def test_stable_clean_preview_overrides_smeared_transition(
    tmp_path, monkeypatch,
):
    live = _live_state(tmp_path, urgency="transition")
    live["devices"]["V1-4"]["active_actions"] = ["dealing"]
    clean_frame = tmp_path / "clean.png"
    clean_frame.touch()
    monkeypatch.setattr(
        validation_bridge,
        "action_snapshot",
        lambda _path: {
            "urgency": "discard",
            "active_actions": ["discard_guide"],
        },
    )
    monkeypatch.setattr(
        validation_bridge,
        "build_validation_state",
        lambda frames, **_kwargs: {
            "input": {"frames": {key: str(value) for key, value in frames.items()}},
            "decision": {
                "status": "recommendation",
                "action": "discard",
                "strategy_ready": True,
                "hand_quality": {"strategy_ready": True},
            },
        },
    )

    result = process_live_state(
        live,
        target="V1-4",
        clean_target_frame=clean_frame,
        decision_sequence="123:456",
    )

    assert result["decision"]["action"] == "discard"
    assert result["input"]["frames"]["V1-4"] == str(clean_frame)
    assert result["bridge"]["target_urgency"] == "discard"
    assert result["bridge"]["target_frame_source"] == "complete_h264_preview"
    assert result["bridge"]["decision_sequence"] == "123:456"


def test_actionable_controller_frame_is_strategy_input(
    tmp_path, monkeypatch,
):
    live = _live_state(tmp_path, urgency="discard")
    live["devices"]["V1-4"]["active_actions"] = ["discard_guide"]
    monkeypatch.setattr(
        validation_bridge,
        "build_validation_state",
        lambda frames, **_kwargs: {
            "input": {"frames": {key: str(value) for key, value in frames.items()}},
            "decision": {
                "status": "recommendation",
                "action": "discard",
                "strategy_ready": True,
                "hand_quality": {"strategy_ready": True},
            },
        },
    )

    result = process_live_state(live, target="V1-4")

    assert result["decision"]["status"] == "recommendation"
    assert result["input"]["frames"]["V1-4"].endswith("V1-4.123.png")
    assert result["bridge"]["target_frame_source"] == "controller_complete_h264"


def test_response_tile_uses_only_target_stream_event(
    tmp_path, monkeypatch,
):
    live = _live_state(tmp_path, urgency="response")
    live["devices"]["V1-4"].update({
        "active_actions": ["chi_button", "pass_button"],
        "event_context": {"response_tile": "U6"},
    })
    captured = {}

    def fake_build(frames, **kwargs):
        captured.update(kwargs)
        return {
            "input": {
                "frames": {
                    key: str(value) for key, value in frames.items()
                },
            },
            "perception": {
                "hand": {"tiles": []},
                "strategy_signals": {"visible_public_counts": {}},
            },
            "decision": {
                "status": "recommendation",
                "action": "pass",
            },
        }

    monkeypatch.setattr(
        validation_bridge,
        "latest_offered_code",
        lambda: (_ for _ in ()).throw(
            AssertionError("external discard history must not be read"),
        ),
    )
    monkeypatch.setattr(
        validation_bridge, "build_validation_state", fake_build,
    )

    result = process_live_state(live, target="V1-4")

    assert captured["offered_code"] == "U6"
    assert result["input"]["offered_code_source"] == "target_stream_event"
    assert tuple(result["input"]["frames"]) == ("V1-4",)


def test_self_meld_memory_only_uses_clear_proven_identity():
    known = {}
    clear_state = {
        "perception": {
            "meld_pile_layouts": {
                "self": {
                    "columns": [{
                        "x": 1004,
                        "visible_slots": 3,
                        "visible_tiles": [
                            {"code": "U4", "confidence": 0.90},
                        ],
                        "slots": [
                            {"state": "empty"},
                            {"state": "face"},
                            {"state": "back"},
                            {"state": "back"},
                        ],
                    }],
                },
            },
        },
    }

    update_known_self_melds(known, clear_state)

    assert known["1004"] == {
        "code": "U4",
        "codes": ["U4"],
        "confidence": 0.9,
        "visible_slots": 3,
        "same_tile": True,
        "type_hint": None,
        "source": "visible_same_tile_group",
        "candidate_signature": (("U4",), True, None),
        "confirmation_hits": 1,
        "confirmation_hits_required": 2,
        "confirmed": False,
    }
    update_known_self_melds(known, clear_state)
    assert known["1004"]["confirmed"] is True

    occluded = clear_state.copy()
    occluded["perception"] = {
        "meld_pile_layouts": {
            "self": {
                "columns": [{
                    "x": 1004,
                    "visible_slots": 3,
                    "visible_tiles": [{"code": "L6", "confidence": 0.9}],
                    "slots": [{"state": "occluded"}],
                }],
            },
        },
    }
    update_known_self_melds(known, occluded)
    assert known["1004"]["code"] == "U4"


def test_temporal_legal_meld_candidate_requires_three_matching_frames():
    known = {}
    state = {
        "perception": {
            "meld_pile_layouts": {
                "right": {
                    "columns": [{
                        "x": 1149,
                        "visible_slots": 3,
                        "visible_tiles": [],
                        "identity_resolution_candidate": {
                            "codes": ["L6", "L7", "L8"],
                            "score": 0.64,
                            "confirmation_hits_required": 3,
                        },
                        "slots": [
                            {"state": "face"},
                            {"state": "face"},
                            {"state": "face"},
                        ],
                    }],
                },
            },
        },
    }

    update_known_self_melds(known, state)
    update_known_self_melds(known, state)
    assert known["right:1149"]["confirmed"] is False
    update_known_self_melds(known, state)

    assert known["right:1149"]["confirmed"] is True
    assert known["right:1149"]["codes"] == ["L6", "L7", "L8"]
    assert known["right:1149"]["same_tile"] is False
    assert known["right:1149"]["source"] == "temporal_legal_candidate"


def test_low_confidence_same_tile_candidate_requires_three_frames():
    known = {}
    state = {
        "perception": {
            "meld_pile_layouts": {
                "right": {
                    "columns": [{
                        "x": 1149,
                        "visible_slots": 4,
                        "same_tile_group": True,
                        "visible_tiles": [],
                        "identity_candidates": [{
                            "code": "U7",
                            "confidence": 0.628,
                            "margin": 0.089,
                            "ambiguous": False,
                        }],
                        "slots": [
                            {"state": "face"},
                            {"state": "back"},
                            {"state": "back"},
                            {"state": "back"},
                        ],
                    }],
                },
            },
        },
    }

    for _ in range(2):
        update_known_self_melds(known, state)
    assert known["right:1149"]["confirmed"] is False
    update_known_self_melds(known, state)

    assert known["right:1149"]["confirmed"] is True
    assert known["right:1149"]["code"] == "U7"
    assert known["right:1149"]["source"] == "temporal_same_tile_candidate"


def test_ambiguous_concealed_triplet_candidate_counts_after_three_frames():
    known = {}
    perception = {
        "meld_pile_layouts": {
            "self": {
                "columns": [{
                    "key": "1039",
                    "x": 1039,
                    "visible_slots": 3,
                    "face_count": 1,
                    "back_count": 2,
                    "type_hint": "kan_or_wei",
                    "same_tile_group": True,
                    "visible_tiles": [],
                    "identity_candidates": [{
                        "code": "U6",
                        "confidence": 0.5405,
                        "runner_up_code": "U4",
                        "runner_up_confidence": 0.4548,
                        "margin": 0.0857,
                        "ambiguous": True,
                    }],
                    "slots": [
                        {"state": "empty"},
                        {"state": "face"},
                        {"state": "back"},
                        {"state": "back"},
                    ],
                }],
            },
            "left": {"column_count": 0, "columns": []},
            "top": {"column_count": 0, "columns": []},
            "right": {"column_count": 0, "columns": []},
        },
        "discard_piles": {},
    }
    state = {"perception": perception}

    update_known_self_melds(known, state)
    update_known_self_melds(known, state)
    assert known["1039"]["confirmed"] is False

    update_known_self_melds(known, state)
    assert known["1039"]["confirmed"] is True
    assert known["1039"]["code"] == "U6"
    assert known["1039"]["source"] == (
        "temporal_concealed_triplet_candidate"
    )

    replayed = copy.deepcopy(perception)
    assert apply_known_self_melds(replayed, known) == 1
    signals = pile_strategy_signals(
        replayed["meld_pile_layouts"],
        replayed["discard_piles"],
    )
    assert signals["visible_meld_counts"]["U6"] == 3


def test_ambiguous_candidate_outside_concealed_triplet_stays_unknown():
    known = {}
    state = {
        "perception": {
            "meld_pile_layouts": {
                "self": {
                    "columns": [{
                        "x": 1039,
                        "visible_slots": 3,
                        "face_count": 3,
                        "back_count": 0,
                        "type_hint": "peng",
                        "same_tile_group": True,
                        "visible_tiles": [],
                        "identity_candidates": [{
                            "code": "U6",
                            "confidence": 0.5405,
                            "margin": 0.0857,
                            "ambiguous": True,
                        }],
                        "slots": [
                            {"state": "face"},
                            {"state": "face"},
                            {"state": "face"},
                        ],
                    }],
                },
            },
        },
    }

    for _ in range(5):
        update_known_self_melds(known, state)

    assert known == {}


def test_round_transition_resets_self_meld_memory(tmp_path):
    live = _live_state(tmp_path)
    live["devices"]["V1-4"]["actions"] = {
        "game_table": True,
        "round_settlement": True,
    }

    assert should_reset_meld_memory(live, target="V1-4")


def test_regular_draw_animation_keeps_round_memory(tmp_path):
    live = _live_state(tmp_path, urgency="transition")
    live["devices"]["V1-4"]["actions"] = {
        "game_table": True,
        "dealing": True,
    }

    assert not should_reset_meld_memory(live, target="V1-4")


def test_single_frame_table_miss_keeps_round_memory(tmp_path):
    live = _live_state(tmp_path, urgency="transition")
    live["devices"]["V1-4"]["actions"] = {}

    assert not should_reset_meld_memory(live, target="V1-4")


def test_round_public_memory_confirms_then_never_regresses():
    memory = {}
    state = {
        "perception": {
            "strategy_signals": {
                "visible_public_counts": {"L1": 2, "U2": 1},
            },
        },
        "bridge": {"controller_event_id": 9},
    }

    update_round_public_memory(memory, state)
    assert memory["public_counts"] == {}

    update_round_public_memory(memory, state)
    assert memory["public_counts"] == {"L1": 2, "U2": 1}

    state["perception"]["strategy_signals"]["visible_public_counts"] = {
        "L1": 1,
    }
    update_round_public_memory(memory, state)
    assert memory["public_counts"] == {"L1": 2, "U2": 1}

    attach_round_continuity(
        state, memory, round_epoch=3, active=True,
    )
    assert state["continuity"]["round_epoch"] == 3
    assert state["continuity"]["public_counts_carried"] is True
    assert state["continuity"]["strategy_safe"] is False


def test_hand_memory_requires_two_matching_complete_readings():
    state = {
        "perception": {
            "hand": {
                "tiles": [
                    {"code": "L1", "confidence": 0.9},
                    {"code": "U2", "confidence": 0.8},
                ],
                "top": [],
                "bottom": [
                    {"code": "L1", "confidence": 0.9},
                    {"code": "U2", "confidence": 0.8},
                ],
                "count": 2,
                "unknown_count": 0,
                "count_is_lower_bound": False,
            },
            "quality": {"hand_min_confidence": 0.8},
        },
    }
    known = {}

    update_known_hand(known, state)
    assert known.get("confirmed") is not True
    update_known_hand(known, state)
    assert known["confirmed"] is True
    assert known["signature"] == ("L1", "U2")


def test_hand_memory_confirms_each_visual_position_before_whole_hand():
    observations = [
        {
            "position_key": "top:371:1",
            "code": "L10",
            "confidence": 0.94,
            "runner_up_code": "L7",
            "runner_up_confidence": 0.86,
            "margin": 0.08,
            "ambiguous": False,
        },
        {
            "position_key": "bottom:412",
            "code": "U2",
            "confidence": 0.98,
            "runner_up_code": "U7",
            "runner_up_confidence": 0.36,
            "margin": 0.62,
            "ambiguous": False,
        },
    ]
    state = {
        "perception": {
            "hand": {
                "tiles": [
                    {"code": "L10", "confidence": 0.94},
                    {"code": "U2", "confidence": 0.98},
                ],
                "top": [{"code": "L10", "confidence": 0.94}],
                "bottom": [{"code": "U2", "confidence": 0.98}],
                "observations": observations,
                "count": 2,
                "unknown_count": 0,
                "count_is_lower_bound": False,
            },
            "quality": {"hand_min_confidence": 0.94},
        },
    }
    known = {}

    update_known_hand(known, state)
    assert known.get("confirmed") is not True
    assert known["position_evidence"]["top:371:1"]["hits"] == 1

    update_known_hand(known, state)

    assert known["confirmed"] is True
    assert known["position_evidence"]["top:371:1"]["confirmed"] is True
    assert known["position_evidence"]["bottom:412"]["confirmed"] is True


def test_hand_memory_never_confirms_an_ambiguous_position():
    state = {
        "perception": {
            "hand": {
                "tiles": [{"code": "L7", "confidence": 0.86}],
                "top": [{"code": "L7", "confidence": 0.86}],
                "bottom": [],
                "observations": [{
                    "position_key": "top:779:1",
                    "code": "L7",
                    "confidence": 0.86,
                    "runner_up_code": "L10",
                    "runner_up_confidence": 0.85,
                    "margin": 0.01,
                    "ambiguous": True,
                }],
                "count": 1,
                "unknown_count": 0,
                "count_is_lower_bound": False,
            },
            "quality": {"hand_min_confidence": 0.86},
        },
    }
    known = {}

    update_known_hand(known, state)
    update_known_hand(known, state)

    assert known.get("confirmed") is not True


def test_hand_memory_accepts_low_confidence_duplicate_with_clear_peer():
    state = {
        "perception": {
            "hand": {
                "tiles": [
                    {"code": "U5", "confidence": 0.92},
                    {"code": "U5", "confidence": 0.62},
                    {"code": "L2", "confidence": 0.98},
                ],
                "top": [{"code": "U5", "confidence": 0.92}],
                "bottom": [
                    {"code": "U5", "confidence": 0.62},
                    {"code": "L2", "confidence": 0.98},
                ],
                "count": 3,
                "unknown_count": 0,
                "count_is_lower_bound": False,
            },
            "quality": {"hand_min_confidence": 0.62},
        },
    }
    known = {}

    update_known_hand(known, state)
    update_known_hand(known, state)

    assert known["confirmed"] is True
    assert known["signature"] == ("L2", "U5", "U5")
    assert known["min_confidence"] == 0.62


def test_hand_memory_rejects_unproven_low_confidence_identity():
    state = {
        "perception": {
            "hand": {
                "tiles": [
                    {"code": "U5", "confidence": 0.62},
                    {"code": "L2", "confidence": 0.98},
                ],
                "top": [],
                "bottom": [],
                "count": 2,
                "unknown_count": 0,
                "count_is_lower_bound": False,
            },
            "quality": {"hand_min_confidence": 0.62},
        },
    }
    known = {}

    update_known_hand(known, state)
    update_known_hand(known, state)

    assert known.get("confirmed") is not True


def test_exposed_column_memory_requires_two_matching_readings():
    state = {
        "perception": {
            "hand": {
                "tiles": [{"code": "L1"}, {"code": "L2"}],
                "unknown_count": 0,
                "count_is_lower_bound": False,
            },
            "meld_pile_layouts": {
                "self": {
                    "columns": [{
                        "x": 1004,
                        "visible_slots": 3,
                        "face_count": 3,
                        "type_hint": "chi",
                        "visible_tiles": [
                            {"code": "U3", "confidence": 0.99},
                            {"code": "U1", "confidence": 0.99},
                            {"code": "U2", "confidence": 0.99},
                        ],
                    }],
                },
            },
        },
    }
    known = {}

    update_known_self_columns(known, state)
    assert known["1004"]["confirmed"] is False
    update_known_self_columns(known, state)
    assert known["1004"]["confirmed"] is True


def test_accepted_claim_promotes_exact_meld_identity():
    response_state = {
        "input": {"controller_event_id": 49},
        "perception": {
            "meld_pile_layouts": {
                "self": {"column_count": 1, "columns": [{}]},
            },
        },
        "decision": {
            "status": "recommendation",
            "action": "chi",
            "response_decision": {
                "take": True,
                "offered_tile": "L5",
                "support_tiles": ["L5", "U5"],
                "meld_type": "chi_jvhua",
            },
        },
    }
    pending = pending_self_claim_from_state(response_state)
    assert pending == {
        "action": "chi",
        "meld_type": "chi_jvhua",
        "codes": ["L5", "L5", "U5"],
        "consumed_codes": ["L5", "U5"],
        "before_column_count": 1,
        "controller_event_id": 49,
    }

    post_claim_state = {
        "input": {"controller_event_id": 50},
        "perception": {
            "meld_pile_layouts": {
                "self": {"column_count": 2, "columns": [{}, {}]},
            },
        },
    }
    known = {}
    assert promote_pending_self_claim(pending, post_claim_state, known)
    assert known == {
        "1": {
            "confirmed": True,
            "action": "chi",
            "meld_type": "chi_jvhua",
            "codes": ["L5", "L5", "U5"],
            "consumed_codes": ["L5", "U5"],
            "confirmed_event_id": 50,
            "origin_controller_event_id": 49,
            "controller_action_event_id": None,
        },
    }


def test_bi_choice_promotes_both_exact_claim_groups():
    bi_state = {
        "input": {"controller_event_id": 60},
        "perception": {
            "meld_pile_layouts": {
                "self": {"column_count": 1, "columns": [{}]},
            },
        },
        "decision": {
            "status": "recommendation",
            "action": "choose_bi_option",
            "bi_choice_decision": {
                "take": True,
                "offered_tile": "U9",
                "support_tiles": ["U8", "U10"],
                "meld_type": "chi_jvhua",
                "prior_claim": {
                    "codes": ["U9", "U7", "U8"],
                    "support_tiles": ["U7", "U8"],
                    "meld_type": "chi_jvhua",
                },
            },
        },
    }

    pending = pending_self_claim_from_state(bi_state)
    assert pending["action"] == "chi_chain"
    assert [claim["codes"] for claim in pending["claims"]] == [
        ["U9", "U7", "U8"],
        ["U9", "U8", "U10"],
    ]
    assert [claim["consumed_codes"] for claim in pending["claims"]] == [
        ["U7", "U8"],
        ["U9", "U8", "U10"],
    ]

    post_claim_state = {
        "input": {"controller_event_id": 61},
        "perception": {
            "meld_pile_layouts": {
                "self": {"column_count": 3, "columns": [{}, {}, {}]},
            },
        },
    }
    known = {}
    assert promote_pending_self_claim(pending, post_claim_state, known)
    assert known["1"]["codes"] == ["U9", "U7", "U8"]
    assert known["2"]["codes"] == ["U9", "U8", "U10"]
    assert known["2"]["action"] == "bi"


def test_selected_chi_refreshes_pending_with_resolved_hand_supports():
    state = {
        "input": {
            "controller_event_id": 6390,
            "target_action_event_id": 2287,
            "controller_epoch": "controller-a",
        },
        "perception": {
            "meld_pile_layouts": {
                "self": {"column_count": 0, "columns": []},
            },
        },
        "decision": {
            "status": "recommendation",
            "action": "choose_chi_option",
            "code": "U5",
            "chi_choice_decision": {
                "offered_tile": "U5",
                "support_tiles": ["L5", "L5"],
                "meld_type": "chi_jiao",
                "selected_index": 2,
                "ranked_options": [{
                    "index": 2,
                    "selected": True,
                    "resolved_hand_support_tiles": ["L5", "U5"],
                }],
            },
        },
        "ledger": {
            "round_id": "room-910686-round-6",
            "public_counts": {"U8": 2},
        },
    }

    pending = pending_self_claim_from_state(state)

    assert pending["action"] == "chi"
    assert pending["codes"] == ["U5", "L5", "U5"]
    assert pending["consumed_codes"] == ["L5", "U5"]
    assert pending["selected_option_index"] == 2
    assert pending["target_action_event_id"] == 2287
    assert pending["controller_epoch"] == "controller-a"
    assert pending["ledger_round_id"] == "room-910686-round-6"


def test_bi_window_latches_and_blocks_early_claim_promotion():
    pending = {
        "action": "chi",
        "codes": ["U5", "L5", "U5"],
        "consumed_codes": ["L5", "U5"],
        "before_column_count": 0,
        "controller_event_id": 6390,
    }
    state = {
        "input": {
            "controller_event_id": 6391,
            "target_action_event_id": 2288,
        },
        "perception": {
            "actions": {"bi_choice_popup": True},
            "meld_pile_layouts": {
                "self": {"column_count": 1, "columns": [{}]},
            },
        },
    }

    marked = mark_pending_bi_choice_seen(pending, state)

    assert marked is not pending
    assert marked["bi_choice_seen"] is True
    assert marked["bi_choice_controller_event_id"] == 6391
    assert marked["bi_choice_action_event_id"] == 2288
    known = {}
    assert not promote_pending_self_claim(marked, state, known)
    assert known == {}


def test_accepted_claim_survives_delayed_other_player_responses():
    pending = {
        "action": "chi",
        "meld_type": "chi_jiao",
        "codes": ["L1", "L1", "U1"],
        "before_column_count": 2,
        "controller_event_id": 40,
    }
    post_claim_state = {
        "input": {"controller_event_id": 52},
        "perception": {
            "meld_pile_layouts": {
                "self": {"column_count": 3, "columns": [{}, {}, {}]},
            },
        },
    }
    known = {}

    assert promote_pending_self_claim(pending, post_claim_state, known)
    assert known["2"]["codes"] == ["L1", "L1", "U1"]


def test_competing_peng_strictly_supersedes_pending_chi():
    hand = [
        "L1", "L2", "L3", "L5", "L5", "L6", "U1",
        "U4", "U4", "U6", "U7", "U7", "U8", "U9",
    ]
    pending = {
        "action": "chi",
        "codes": ["U5", "U4", "U6"],
        "consumed_codes": ["U4", "U6"],
        "controller_event_id": 3147,
        "target_action_event_id": 1127,
        "controller_epoch": "controller-a",
        "ledger_round_id": "round-90",
        "hand_codes_before": hand,
        "before_meld_column_counts": {
            "self": 0,
            "left": 0,
            "top": 0,
            "right": 0,
        },
        "public_counts_before": {},
    }
    state = {
        "input": {
            "controller_event_id": 3156,
            "target_action_event_id": 1130,
            "controller_epoch": "controller-a",
        },
        "bridge": {
            "controller_event_id": 3156,
            "target_action_event_id": 1130,
            "controller_epoch": "controller-a",
        },
        "decision": {"status": "observing", "action": None},
        "perception": {
            "actions": {"game_table": True},
            "hand": {
                "tiles": [
                    {"code": code, "confidence": 0.9}
                    for code in hand
                ],
                "count": len(hand),
                "unknown_count": 0,
                "count_is_lower_bound": True,
            },
            "meld_pile_layouts": {
                "self": {"column_count": 0, "columns": []},
                "left": {"column_count": 0, "columns": []},
                "top": {
                    "column_count": 1,
                    "columns": [{
                        "visible_tiles": [
                            {
                                "code": "U5",
                                "confidence": 0.96,
                                "ambiguous": False,
                            },
                            {
                                "code": "U5",
                                "confidence": 0.73,
                                "ambiguous": False,
                            },
                        ],
                    }],
                },
                "right": {"column_count": 0, "columns": []},
            },
        },
        "ledger": {
            "round_id": "round-90",
            "phase": "active",
            "self_hand": {"confirmed": True, "codes": hand},
            "public_counts": {"U5": 2},
            "health": {"strategy_safe": True},
        },
    }

    result = resolve_superseded_pending_self_claim(pending, state)

    assert result is not None
    assert result["controller_event_id"] == 3147
    assert result["controller_action_event_id"] == 1127
    assert result["competing_seats"] == ["top"]
    assert result["competing_identity_hits"] == {"top": 2}
    assert result["public_count_after"] == 2
    assert result["hand_codes"] == sorted(hand)


def test_repeated_claim_frame_keeps_the_first_action_event_baseline():
    first = {
        "action": "chi",
        "codes": ["L10", "L8", "L9"],
        "controller_event_id": 3463,
        "target_action_event_id": 1243,
        "controller_epoch": "controller-a",
        "ledger_round_id": "round-1",
        "before_meld_column_counts": {
            "self": 0,
            "left": 1,
            "top": 0,
            "right": 1,
        },
        "public_counts_before": {},
    }
    repeated = {
        **first,
        "before_meld_column_counts": {
            "self": 0,
            "left": 1,
            "top": 0,
            "right": 2,
        },
        "public_counts_before": {"L10": 3},
    }

    assert retain_pending_self_claim(first, repeated) is first

    next_event = {**repeated, "target_action_event_id": 1244}
    assert retain_pending_self_claim(first, next_event) is next_event


def test_delayed_supersession_uses_only_new_matching_meld_columns():
    hand = ["L3", "L8", "L9", "U1"]
    pending = {
        "action": "chi",
        "codes": ["L10", "L8", "L9"],
        "controller_event_id": 3463,
        "target_action_event_id": 1243,
        "controller_epoch": "controller-a",
        "ledger_round_id": "round-1",
        "hand_codes_before": hand,
        "before_meld_column_counts": {
            "self": 0,
            "left": 1,
            "top": 0,
            "right": 1,
        },
        "public_counts_before": {},
    }
    old_column = {
        "visible_tiles": [
            {"code": "U10", "confidence": 0.9},
            {"code": "U10", "confidence": 0.9},
        ],
    }
    competing_column = {
        "visible_tiles": [
            {"code": "L10", "confidence": 0.85},
            {"code": "L10", "confidence": 0.86},
            {"code": "L10", "confidence": 0.86},
        ],
    }
    later_column = {
        "visible_tiles": [
            {"code": "L2", "confidence": 0.85},
            {"code": "L2", "confidence": 0.84},
            {"code": "L2", "confidence": 0.86},
        ],
    }
    state = {
        "bridge": {
            "controller_event_id": 3471,
            "target_action_event_id": 1244,
            "controller_epoch": "controller-a",
        },
        "decision": {"status": "observing", "action": None},
        "perception": {
            "actions": {"game_table": True},
            "hand": {
                "tiles": [
                    {"code": code, "confidence": 0.9}
                    for code in hand
                ],
                "count": len(hand),
                "unknown_count": 0,
            },
            "meld_pile_layouts": {
                "self": {"column_count": 0, "columns": []},
                "left": {"column_count": 1, "columns": [old_column]},
                "top": {"column_count": 0, "columns": []},
                "right": {
                    "column_count": 3,
                    "columns": [
                        old_column,
                        competing_column,
                        later_column,
                    ],
                },
            },
        },
        "ledger": {
            "round_id": "round-1",
            "phase": "active",
            "self_hand": {"confirmed": True, "codes": hand},
            "public_counts": {"L10": 3, "L2": 3},
            "health": {"strategy_safe": True},
        },
    }

    result = resolve_superseded_pending_self_claim(pending, state)

    assert result is not None
    assert result["competing_seats"] == ["right"]
    assert result["competing_identity_hits"] == {"right": 3}
    assert result["meld_column_counts"]["right"] == 3


def test_claim_supersession_requires_unchanged_self_hand_and_public_delta():
    pending = {
        "action": "chi",
        "codes": ["U5", "U4", "U6"],
        "controller_event_id": 10,
        "target_action_event_id": 20,
        "controller_epoch": "controller-a",
        "ledger_round_id": "round-a",
        "hand_codes_before": ["U4", "U6"],
        "before_meld_column_counts": {
            "self": 0,
            "left": 0,
            "top": 0,
            "right": 0,
        },
        "public_counts_before": {},
    }
    state = {
        "bridge": {
            "controller_event_id": 11,
            "target_action_event_id": 21,
            "controller_epoch": "controller-a",
        },
        "decision": {"status": "observing", "action": None},
        "perception": {
            "actions": {"game_table": True},
            "hand": {
                "tiles": [
                    {"code": "U4", "confidence": 0.9},
                    {"code": "U6", "confidence": 0.9},
                ],
                "count": 2,
                "unknown_count": 0,
            },
            "meld_pile_layouts": {
                "self": {"column_count": 0, "columns": []},
                "left": {"column_count": 0, "columns": []},
                "top": {
                    "column_count": 1,
                    "columns": [{
                        "visible_tiles": [
                            {"code": "U5", "confidence": 0.9},
                            {"code": "U5", "confidence": 0.9},
                        ],
                    }],
                },
                "right": {"column_count": 0, "columns": []},
            },
        },
        "ledger": {
            "round_id": "round-a",
            "phase": "active",
            "self_hand": {"confirmed": True, "codes": ["U4", "U6"]},
            "public_counts": {},
            "health": {"strategy_safe": True},
        },
    }

    assert resolve_superseded_pending_self_claim(pending, state) is None
    state["ledger"]["public_counts"] = {"U5": 2}
    state["ledger"]["self_hand"]["codes"] = ["U4"]
    assert resolve_superseded_pending_self_claim(pending, state) is None


def test_degraded_discard_is_exposed_as_review_not_advice():
    state = {
        "decision": {
            "status": "recommendation",
            "action": "discard",
            "code": "U1",
            "strategy_ready": True,
            "decision_mode": "degraded_complete_hand",
            "hand_quality": {"strategy_ready": False},
        },
    }

    gated = enforce_decision_quality_gate(state)

    assert gated["decision"]["status"] == "needs_review"
    assert gated["decision"]["action"] is None
    assert gated["decision"]["audit_candidate"]["code"] == "U1"


def _degraded_review_state() -> dict:
    state = {
        "perception": {
            "hand": {
                "tiles": [
                    {"code": "L3", "confidence": 0.62},
                    {"code": "U5", "confidence": 0.90},
                ],
            },
        },
        "decision": {
            "status": "recommendation",
            "action": "discard",
            "point": (371, 665),
            "code": "L3",
            "confidence": 0.78,
            "strategy_ready": True,
            "decision_mode": "degraded_complete_hand",
            "hand_codes": ["L3", "U5"],
            "hand_quality": {
                "strategy_ready": False,
                "visible_total": 15,
                "unknown_count": 0,
                "min_confidence": 0.62,
            },
        },
    }
    return enforce_decision_quality_gate(state)


def test_repeated_complete_degraded_hand_can_recover_one_action_event():
    memory = {}
    ledger = {
        "phase": "active",
        "health": {"strategy_safe": True},
    }

    first = _degraded_review_state()
    assert not confirm_repeated_degraded_discard(
        first,
        memory,
        controller_sequence=1,
        controller_event_id=70,
        ledger_snapshot=ledger,
    )
    miss = {
        "decision": {
            "status": "needs_review",
            "reason": "one tile is temporarily occluded",
        },
    }
    assert not confirm_repeated_degraded_discard(
        miss,
        memory,
        controller_sequence=2,
        controller_event_id=70,
        ledger_snapshot=ledger,
    )
    second = _degraded_review_state()
    assert not confirm_repeated_degraded_discard(
        second,
        memory,
        controller_sequence=3,
        controller_event_id=70,
        ledger_snapshot=ledger,
    )
    third = _degraded_review_state()

    assert confirm_repeated_degraded_discard(
        third,
        memory,
        controller_sequence=4,
        controller_event_id=70,
        ledger_snapshot=ledger,
    )
    assert third["decision"]["status"] == "recommendation"
    assert third["decision"]["action"] == "discard"
    assert third["decision"]["code"] == "L3"
    assert third["decision"]["point"] == (371, 665)
    assert third["decision"]["hand_quality"]["confirmed_degraded"] is True
    assert third["decision"]["degraded_confirmation"]["hits"] == 3


def test_stable_lower_confidence_hand_requires_five_matching_frames():
    memory = {}
    ledger = {
        "phase": "active",
        "health": {"strategy_safe": True},
    }

    for sequence in range(1, 5):
        state = _degraded_review_state()
        candidate = state["decision"]["audit_candidate"]
        candidate["hand_quality"]["min_confidence"] = 0.41
        candidate["confidence"] = 0.95
        assert not confirm_repeated_degraded_discard(
            state,
            memory,
            controller_sequence=sequence,
            controller_event_id=71,
            ledger_snapshot=ledger,
        )
        assert candidate["confirmation_hits_required"] == 5

    state = _degraded_review_state()
    candidate = state["decision"]["audit_candidate"]
    candidate["hand_quality"]["min_confidence"] = 0.41
    candidate["confidence"] = 0.95

    assert confirm_repeated_degraded_discard(
        state,
        memory,
        controller_sequence=5,
        controller_event_id=71,
        ledger_snapshot=ledger,
    )
    assert state["decision"]["action"] == "discard"
    assert state["decision"]["degraded_confirmation"]["required"] == 5


def _selected_tile_temporal_review_state() -> dict:
    state = _degraded_review_state()
    candidate = state["decision"]["audit_candidate"]
    candidate["point"] = (697, 665)
    candidate["code"] = "L8"
    candidate["confidence"] = 0.6371
    candidate["hand_codes"] = ["U5", "L3", "L4", "L5", "L8"]
    candidate["hand_quality"].update({
        "visible_total": 15,
        "unknown_count": 0,
        "min_confidence": 0.6371,
    })
    candidate["selected_tile_evidence"] = {
        "position_key": "bottom:656",
        "point": (697, 665),
        "code": "L8",
        "confidence": 0.6371,
        "best_code": "L8",
        "runner_up_code": "L9",
        "runner_up_confidence": 0.3668,
        "margin": 0.2703,
        "ambiguous": False,
    }
    return state


def _selected_tile_temporal_ledger() -> dict:
    return {
        "round_id": "round-l8",
        "phase": "active",
        "self_hand": {
            "confirmed": True,
            "codes": ["U5", "L3", "L4", "L5", "L8"],
        },
        "health": {"strategy_safe": True},
    }


def test_selected_tile_below_global_floor_uses_strict_temporal_proof():
    memory = {}
    ledger = _selected_tile_temporal_ledger()

    for sequence in range(1, 5):
        state = _selected_tile_temporal_review_state()
        assert not confirm_repeated_degraded_discard(
            state,
            memory,
            controller_sequence=sequence,
            controller_event_id=901,
            target_action_event_id=412,
            ledger_snapshot=ledger,
        )
        assert state["decision"]["audit_candidate"][
            "confirmation_hits_required"
        ] == 5

    state = _selected_tile_temporal_review_state()
    assert confirm_repeated_degraded_discard(
        state,
        memory,
        controller_sequence=5,
        controller_event_id=901,
        target_action_event_id=412,
        ledger_snapshot=ledger,
    )
    proof = state["decision"]["degraded_confirmation"]
    assert state["decision"]["code"] == "L8"
    assert proof["selected_tile_temporal_proof"]["position_key"] == (
        "bottom:656"
    )
    assert proof["ledger_hand_exact"] is True


def test_selected_tile_temporal_proof_rejects_each_safety_drift():
    ledger = _selected_tile_temporal_ledger()

    low_margin = _selected_tile_temporal_review_state()
    low_margin["decision"]["audit_candidate"][
        "selected_tile_evidence"
    ]["margin"] = 0.19
    assert not confirm_repeated_degraded_discard(
        low_margin,
        {},
        controller_sequence=1,
        controller_event_id=902,
        target_action_event_id=413,
        ledger_snapshot=ledger,
    )

    mismatch = _selected_tile_temporal_ledger()
    mismatch["self_hand"]["codes"][-1] = "L9"
    assert not confirm_repeated_degraded_discard(
        _selected_tile_temporal_review_state(),
        {},
        controller_sequence=1,
        controller_event_id=902,
        target_action_event_id=413,
        ledger_snapshot=mismatch,
    )

    point_drift = _selected_tile_temporal_review_state()
    point_drift["decision"]["audit_candidate"][
        "selected_tile_evidence"
    ]["point"] = (696, 665)
    assert not confirm_repeated_degraded_discard(
        point_drift,
        {},
        controller_sequence=1,
        controller_event_id=902,
        target_action_event_id=413,
        ledger_snapshot=ledger,
    )


def test_selected_tile_temporal_proof_resets_on_action_event_change():
    memory = {}
    ledger = _selected_tile_temporal_ledger()
    for sequence in range(1, 5):
        assert not confirm_repeated_degraded_discard(
            _selected_tile_temporal_review_state(),
            memory,
            controller_sequence=sequence,
            controller_event_id=903,
            target_action_event_id=414,
            ledger_snapshot=ledger,
        )

    assert not confirm_repeated_degraded_discard(
        _selected_tile_temporal_review_state(),
        memory,
        controller_sequence=5,
        controller_event_id=903,
        target_action_event_id=415,
        ledger_snapshot=ledger,
    )
    assert memory["hits"] == 1
    assert memory["target_action_event_id"] == 415


def test_degraded_confirmation_requires_safe_ledger_and_same_event():
    memory = {}
    unsafe = {
        "phase": "active",
        "health": {"strategy_safe": False},
    }
    for sequence in range(1, 5):
        state = _degraded_review_state()
        assert not confirm_repeated_degraded_discard(
            state,
            memory,
            controller_sequence=sequence,
            controller_event_id=80,
            ledger_snapshot=unsafe,
        )
    safe = {
        "phase": "active",
        "health": {"strategy_safe": True},
    }
    for sequence, event in ((5, 81), (6, 81), (7, 82)):
        state = _degraded_review_state()
        assert not confirm_repeated_degraded_discard(
            state,
            memory,
            controller_sequence=sequence,
            controller_event_id=event,
            ledger_snapshot=safe,
        )
    assert memory["hits"] == 1
    assert memory["controller_event_id"] == 82


def test_impossible_visible_count_blocks_strategic_recommendation():
    state = {
        "perception": {
            "hand": {
                "tiles": [
                    {"code": "U5", "confidence": 0.9},
                    {"code": "U5", "confidence": 0.9},
                ],
            },
            "strategy_signals": {
                "visible_public_counts": {"U5": 3, "L1": 2},
            },
        },
        "decision": {
            "status": "recommendation",
            "action": "chi",
            "reason": "claim appears profitable",
        },
    }

    gated = enforce_decision_quality_gate(state)

    assert gated["decision"]["status"] == "needs_review"
    assert gated["decision"]["action"] is None
    assert gated["decision"]["audit_candidate"][
        "visible_tile_conflicts"
    ] == {"U5": 5}


def test_verified_ledger_demotes_a_conflicting_frame_identity():
    state = {
        "perception": {
            "hand": {"tiles": [{"code": "U5", "confidence": 0.9}]},
            "strategy_signals": {
                "visible_public_counts": {"U5": 4},
            },
        },
        "decision": {
            "status": "recommendation",
            "action": "discard",
            "code": "U1",
            "strategy_ready": True,
            "hand_quality": {"strategy_ready": True},
        },
    }
    ledger = {
        "phase": "active",
        "health": {"strategy_safe": True},
        "public_counts": {"U5": 3},
        "rejected_public_counts": {"U5": 4},
    }

    gated = enforce_decision_quality_gate(
        state,
        ledger_snapshot=ledger,
    )

    assert gated["decision"]["status"] == "recommendation"
    assert gated["decision"]["action"] == "discard"


def test_clean_preview_requires_fresh_stable_matching_frame(tmp_path):
    frame = tmp_path / "V1-5.png"
    frame.touch()
    state_path = tmp_path / "V1-5.json"
    state_path.write_text(
        '{"target_device":"V1-5","frame":"'
        + str(frame).replace("\\", "\\\\")
        + '","stability":{"review_ready":true}}',
        encoding="utf-8",
    )
    now = state_path.stat().st_mtime

    assert usable_clean_preview(
        state_path, target="V1-5", now=now,
    ) == frame
    assert usable_clean_preview(
        state_path, target="V1-4", now=now,
    ) is None
    assert usable_clean_preview(
        state_path, target="V1-5", max_age=1.0, now=now + 2.0,
    ) is None


def test_missing_audit_frame_does_not_block_single_view_production(tmp_path):
    live = _live_state(tmp_path)
    Path(live["devices"]["V1-7"]["frame"]).unlink()

    result = process_live_state(live, target="V1-4")

    assert result["decision"]["status"] == "observing"
    assert result["provenance"]["strategy_input_devices"] == ["V1-4"]


def test_missing_target_frame_still_reports_unavailable(tmp_path):
    live = _live_state(tmp_path)
    Path(live["devices"]["V1-4"]["frame"]).unlink()

    result = process_live_state(live, target="V1-4")

    assert result["decision"]["status"] == "unavailable"
    assert "V1-4" in result["decision"]["reason"]


def test_ledger_gate_blocks_unconfirmed_discard():
    state = {
        "decision": {
            "status": "recommendation",
            "action": "discard",
            "hand_codes": ["L1", "L2"],
        },
    }
    ledger = {
        "revision": 3,
        "self_hand": {
            "confirmed": True,
            "codes": ["L1", "L3"],
        },
        "health": {
            "strategy_safe": True,
            "reasons": [],
        },
    }

    gated = enforce_ledger_strategy_gate(state, ledger)

    assert gated["decision"]["status"] == "needs_review"
    assert gated["decision"]["action"] is None
    assert gated["decision"]["ledger_revision"] == 3


def _pass_only_recovery_state() -> dict:
    fixture = (
        Path(__file__).resolve().parents[2]
        / "tests"
        / "cv_fixtures"
        / "20260804-pass-only-recovery"
        / "room306887-v1-5-response.png"
    )
    perception = snapshot_frame(fixture)
    return {
        "target_device": "V1-5",
        "decision": {
            "status": "needs_review",
            "action": None,
            "reason": "response hand does not match the verified ledger",
            "audit_candidate": {
                "status": "recommendation",
                "action": "peng",
                "code": "U2",
            },
        },
        "bridge": {
            "controller_event_id": 467,
            "target_action_event_id": 188,
            "target_urgency": "response",
            "target_active_actions": ["peng_button", "pass_button"],
            "target_frame_source": "persistent_h264_pyav",
            "target_capture_health": {
                "backend": "persistent_h264_pyav",
                "available": True,
                "stale": False,
                "fallback_active": False,
                "thread_alive": True,
                "effective_fps_10s": 7.13,
                "frame_age_seconds": 0.141,
                "p95_gap_ms": 204.0,
            },
        },
        "input": {
            "controller_event_id": 467,
            "target_action_event_id": 188,
            "offered_code": "U2",
            "frames": {"V1-5": str(fixture)},
        },
        "perception": perception,
        "provenance": {
            "mode": "production_single_view",
            "strategy_eligible": True,
            "strategy_input_devices": ["V1-5"],
        },
        "account_context": {
            "target_device": "V1-5",
            "identity_verified": True,
            "role": "strategy",
        },
        "room_context": {"room_code": "306887", "stage": "monitoring"},
        "ledger": {
            "round_id": "20260804-015431-V1-5-5",
            "revision": 45,
            "health": {
                "status": "verified",
                "strategy_safe": True,
                "reasons": [],
            },
            "self_hand": {"confirmed": True, "codes": ["U2", "U2"]},
        },
        "execution": {
            "stage": "ledger_committed",
            "controller_action_event_id": 186,
        },
        "snapshot": {"coherent": True},
    }


def test_real_response_frame_promotes_only_guarded_pass():
    state = _pass_only_recovery_state()

    assert state["perception"]["actions"]["peng_button"] is True
    assert state["perception"]["actions"]["pass_button"] is True
    assert not state["perception"]["actions"].get("hu_button")
    assert promote_pass_only_recovery(state)
    assert state["decision"]["status"] == "recommendation"
    assert state["decision"]["action"] == "pass"
    assert state["decision"]["decision_mode"] == "guarded_pass_only_recovery"
    assert state["decision"]["pass_only_recovery_eligible"] is True
    assert state["decision"]["blocked_claim"] == {
        "action": "peng",
        "code": "U2",
        "reason": "response hand does not match the verified ledger",
    }


def test_pass_only_recovery_accepts_fresh_idle_execution_context():
    state = _pass_only_recovery_state()
    state["execution"] = {
        "schema": "mayou.execution-state.v1",
        "target_device": "V1-5",
        "stage": "idle",
        "updated_at_epoch": 10.0,
    }

    assert promote_pass_only_recovery(state)
    assert state["decision"]["status"] == "recommendation"
    assert state["decision"]["action"] == "pass"
    assert state["decision"]["pass_only_recovery_checks"][
        "no_pending_execution"
    ] is True


def test_pass_only_recovery_rejects_every_safety_control():
    controls = {
        "hu_present": lambda state: (
            state["bridge"]["target_active_actions"].append("hu_button"),
            state["perception"]["actions"].__setitem__("hu_button", True),
        ),
        "pass_missing": lambda state: (
            state["bridge"].__setitem__(
                "target_active_actions", ["peng_button"],
            ),
            state["perception"]["actions"].__setitem__("pass_button", False),
        ),
        "ledger_unsafe": lambda state: state["ledger"]["health"].update({
            "status": "reconciling",
            "strategy_safe": False,
            "reasons": ["tile conservation mismatch"],
        }),
        "execution_pending": lambda state: state["execution"].update({
            "stage": "queued",
            "controller_action_event_id": 188,
        }),
        "event_missing": lambda state: (
            state["bridge"].__setitem__("target_action_event_id", None),
            state["input"].__setitem__("target_action_event_id", None),
        ),
        "fallback_capture": lambda state: state["bridge"][
            "target_capture_health"
        ].__setitem__("fallback_active", True),
        "room_not_monitoring": lambda state: state["room_context"].__setitem__(
            "stage", "complete",
        ),
        "incoherent_snapshot": lambda state: state["snapshot"].__setitem__(
            "coherent", False,
        ),
    }

    for expected_rejection, mutate in controls.items():
        state = _pass_only_recovery_state()
        mutate(state)

        assert not promote_pass_only_recovery(state), expected_rejection
        assert state["decision"]["status"] == "needs_review"
        assert state["decision"]["action"] is None
        assert state["decision"]["pass_only_recovery_eligible"] is False
        rejection_names = set(
            state["decision"]["pass_only_recovery_rejections"]
        )
        if expected_rejection == "hu_present":
            assert "hu_absent" in rejection_names
        elif expected_rejection == "pass_missing":
            assert "pass_visible" in rejection_names
        elif expected_rejection == "ledger_unsafe":
            assert "ledger_verified" in rejection_names
        elif expected_rejection == "execution_pending":
            assert "no_pending_execution" in rejection_names
        elif expected_rejection == "event_missing":
            assert "event_identity_present" in rejection_names
        elif expected_rejection == "fallback_capture":
            assert "production_source" in rejection_names
        elif expected_rejection == "room_not_monitoring":
            assert "room_monitoring" in rejection_names
        else:
            assert "snapshot_coherent" in rejection_names


def test_pass_only_recovery_rejects_other_review_reasons_and_hu_candidates():
    other_reason = _pass_only_recovery_state()
    other_reason["decision"]["reason"] = (
        "response hand does not match the verified ledger; tile conservation mismatch"
    )
    assert not promote_pass_only_recovery(other_reason)
    assert "pass_only_recovery_eligible" not in other_reason["decision"]

    hu_candidate = _pass_only_recovery_state()
    hu_candidate["decision"]["audit_candidate"]["action"] = "hu"
    assert not promote_pass_only_recovery(hu_candidate)
    assert hu_candidate["decision"]["status"] == "needs_review"
    assert "blocked_claim_is_non_winning" in hu_candidate["decision"][
        "pass_only_recovery_rejections"
    ]


def test_claim_memory_applies_only_to_matching_controller_event(
    tmp_path,
) -> None:
    ledger = validation_bridge.RoundLedger(
        target="V1-5", root=tmp_path,
    )
    hand = ["L1", "U1", "U1", "U4"]
    ledger.observe({
        **validation_bridge.copy.deepcopy({
            "target_device": "V1-5",
            "created_at": "frame-1",
            "provenance": {
                "mode": "production_single_view",
                "target_device": "V1-5",
                "strategy_input_devices": ["V1-5"],
                "strategy_eligible": True,
            },
            "bridge": {"decision_sequence": 1},
            "decision": {"status": "observing", "action": None},
            "perception": {
                "actions": {"game_table": True},
                "hand": {
                    "tiles": [
                        {"code": code, "confidence": 0.9}
                        for code in hand
                    ],
                    "count": len(hand),
                    "recognized_count": len(hand),
                    "unknown_count": 0,
                    "count_is_lower_bound": False,
                },
                "quality": {"hand_min_confidence": 0.9},
                "strategy_signals": {"visible_public_counts": {}},
                "discard_piles": {},
                "meld_pile_layouts": {},
            },
        }),
    })
    second = validation_bridge.copy.deepcopy(
        {
            "target_device": "V1-5",
            "created_at": "frame-2",
            "provenance": {
                "mode": "production_single_view",
                "target_device": "V1-5",
                "strategy_input_devices": ["V1-5"],
                "strategy_eligible": True,
            },
            "bridge": {"decision_sequence": 2},
            "decision": {"status": "observing", "action": None},
            "perception": {
                "actions": {"game_table": True},
                "hand": {
                    "tiles": [
                        {"code": code, "confidence": 0.9}
                        for code in hand
                    ],
                    "count": len(hand),
                    "recognized_count": len(hand),
                    "unknown_count": 0,
                    "count_is_lower_bound": False,
                },
                "quality": {"hand_min_confidence": 0.9},
                "strategy_signals": {"visible_public_counts": {}},
                "discard_piles": {},
                "meld_pile_layouts": {},
            },
        },
    )
    ledger.observe(second)
    claims = {
        "0": {
            "confirmed": True,
            "action": "peng",
            "codes": ["U1", "U1", "U1"],
            "consumed_codes": ["U1", "U1"],
            "confirmed_event_id": 50,
        },
    }

    assert apply_confirmed_claims_for_event(
        ledger, claims, {"input": {"controller_event_id": 49}},
    ) == 0
    assert apply_confirmed_claims_for_event(
        ledger, claims, {"input": {"controller_event_id": 50}},
    ) == 1
    assert ledger.snapshot()["self_hand"]["codes"] == ["L1", "U4"]


def test_post_claim_recovery_uses_exact_ledger_and_safe_bottom(
    monkeypatch,
) -> None:
    state = {
        "target_device": "V1-5",
        "input": {"controller_event_id": 53},
        "perception": {
            "actions": {"discard_guide": True},
            "hand": {
                "tiles": [
                    {"code": "L1", "confidence": 0.61},
                    {"code": "L3", "confidence": 0.9},
                    {"code": "L4", "confidence": 1.0},
                    {"code": "U5", "confidence": 0.9},
                    {"code": "U5", "confidence": 0.9},
                ],
                "bottom": [
                    {"code": "L3", "confidence": 0.9},
                    {"code": "L4", "confidence": 1.0},
                    {"code": "U5", "confidence": 0.9},
                ],
                "positions": {
                    "bottom": [
                        {"x": 10, "y": 20, "w": 20, "h": 30},
                        {"x": 40, "y": 20, "w": 20, "h": 30},
                        {"x": 70, "y": 20, "w": 20, "h": 30},
                    ],
                },
            },
            "meld_pile_layouts": {"self": {"columns": []}},
            "discard_piles": {
                seat: {"tiles": []}
                for seat in ("self", "left", "top", "right")
            },
        },
        "multiview": {
            "viewers": {
                "V1-5": {
                    "opponents": {
                        seat: {"groups": []}
                        for seat in ("left", "top", "right")
                    },
                },
            },
        },
        "decision": {"status": "needs_review", "action": None},
    }
    ledger = {
        "phase": "active",
        "revision": 9,
        "self_hand": {
            "confirmed": True,
            "codes": ["L3", "L4", "L5", "U5"],
        },
        "public_counts": {"U1": 3},
        "events": [{
            "type": "self_claim_applied",
            "claim_key": "1:50",
            "controller_event_id": 50,
            "confirmation_controller_event_id": 53,
            "consumed_codes": ["U1", "U1"],
        }],
        "health": {"strategy_safe": True},
    }
    captured = {}

    def fake_strategy(snapshot, viewer, **kwargs):
        captured["codes"] = [
            tile["code"] for tile in snapshot["hand"]["tiles"]
        ]
        captured["candidates"] = kwargs["candidate_codes"]
        return {
            "best_code": "L4",
            "raw_best_code": "L4",
            "ranked_options": [{"code": "L4"}],
        }

    monkeypatch.setattr(
        validation_bridge, "recommend_live_discard", fake_strategy,
    )

    assert recover_claim_ledger_discard(state, ledger)
    assert captured["codes"] == ["L3", "L4", "L5", "U5"]
    assert captured["candidates"] == ["L3", "L4"]
    assert state["decision"]["action"] == "discard"
    assert state["decision"]["code"] == "L4"
    assert state["decision"]["point"] == (50, 35)
    assert state["decision"]["hand_codes"] == [
        "L3", "L4", "L5", "U5",
    ]


def _compact_post_chi_state(
    *,
    frame_id: int = 1,
    controller_event_id: int = 685,
    code: str = "U8",
    point: tuple[int, int] = (524, 665),
) -> dict:
    tiles = [
        {"code": "L9", "confidence": 0.9333, "ambiguous": False},
        {"code": "U8", "confidence": 0.4331, "ambiguous": False},
        {"code": "U9", "confidence": 0.4189, "ambiguous": False},
    ]
    return {
        "target_device": "V1-5",
        "input": {
            "controller_event_id": controller_event_id,
            "target_frame_id": frame_id,
        },
        "perception": {
            "actions": {"discard_guide": True},
            "hand": {
                "tiles": tiles,
                "bottom": tiles[1:],
                "positions": {"bottom": [
                    {"x": 493, "y": 619, "w": 62, "h": 93},
                    {"x": 555, "y": 619, "w": 102, "h": 93},
                ]},
                "count": 3,
                "recognized_count": 3,
                "unknown_count": 0,
                "count_is_lower_bound": False,
            },
            "meld_pile_layouts": {"self": {"columns": []}},
            "discard_piles": {},
        },
        "multiview": {"viewers": {"V1-5": {"opponents": {}}}},
        "decision": {
            "status": "needs_review",
            "action": None,
            "reason": "hand recognition did not pass the strategy quality gate",
            "audit_candidate": {
                "action": "discard",
                "code": code,
                "point": point,
                "confidence": 0.4331,
                "decision_mode": "degraded_complete_hand",
                "strategy_ready": True,
                "hand_codes": ["L9", "U8", "U9"],
                "hand_quality": {
                    "strategy_ready": False,
                    "visible_total": 15,
                    "closed_tile_count": 3,
                    "meld_tile_count": 12,
                    "unknown_count": 0,
                    "min_confidence": 0.4189,
                    "threshold": 0.65,
                },
                "ranked_options": [{"code": code}],
                "strategy": {"selection_policy": "fast_stable_primary"},
            },
        },
    }


def _compact_post_chi_ledger() -> dict:
    return {
        "phase": "active",
        "revision": 77,
        "self_hand": {
            "confirmed": True,
            "codes": ["L9", "U8", "U9"],
            "count": 3,
            "confidence": 0.752,
            "confirmed_source_revision": "controller-event:685",
            "confirmation_source": "accepted_claim_transaction",
        },
        "public_counts": {"U9": 2},
        "events": [{
            "type": "self_claim_applied",
            "source_revision": "controller-event:685",
            "claim_key": "3:685",
            "controller_event_id": 683,
            "controller_action_event_id": 236,
            "confirmation_controller_event_id": 685,
            "action": "chi",
            "code": "U6",
            "consumed_codes": ["L6", "U6"],
            "previous_codes": ["L6", "L9", "U6", "U8", "U9"],
            "codes": ["L9", "U8", "U9"],
        }],
        "health": {"strategy_safe": True},
    }


def test_compact_post_chi_recovery_requires_five_distinct_frames(
    monkeypatch,
) -> None:
    memory = {}
    ledger = _compact_post_chi_ledger()
    captured = {}

    def fake_strategy(snapshot, viewer, **kwargs):
        captured["hand_codes"] = [
            tile["code"] for tile in snapshot["hand"]["tiles"]
        ]
        captured["candidate_codes"] = kwargs["candidate_codes"]
        return {
            "best_code": "U8",
            "raw_best_code": "U8",
            "ranked_options": [{"code": "U8"}, {"code": "U9"}],
        }

    monkeypatch.setattr(
        validation_bridge, "recommend_live_discard", fake_strategy,
    )
    first = _compact_post_chi_state(frame_id=1)
    assert not confirm_compact_claim_ledger_discard(
        first, ledger, memory, controller_sequence=1,
    )
    duplicate = _compact_post_chi_state(frame_id=1)
    assert not confirm_compact_claim_ledger_discard(
        duplicate, ledger, memory, controller_sequence=2,
    )
    assert memory["hits"] == 1

    for frame_id in range(2, 5):
        state = _compact_post_chi_state(frame_id=frame_id)
        assert not confirm_compact_claim_ledger_discard(
            state, ledger, memory, controller_sequence=frame_id + 1,
        )
    promoted = _compact_post_chi_state(frame_id=5)
    assert confirm_compact_claim_ledger_discard(
        promoted, ledger, memory, controller_sequence=6,
    )

    assert captured["hand_codes"] == ["L9", "U8", "U9"]
    assert captured["candidate_codes"] == ["U8", "U9"]
    assert promoted["decision"]["action"] == "discard"
    assert promoted["decision"]["code"] == "U8"
    assert promoted["decision"]["point"] == (524, 665)
    assert promoted["decision"]["decision_mode"] == (
        "claim_compact_ledger_temporal_full_ev"
    )
    quality = promoted["decision"]["hand_quality"]
    assert quality["strategy_ready"] is True
    assert quality["visual_strategy_threshold_unchanged"] == 0.65
    assert promoted["decision"]["compact_claim_confirmation"][
        "distinct_target_frames"
    ] == 5
    assert promoted["decision"]["claim_reconciliation"][
        "transaction_multiset_verified"
    ] is True


def test_compact_post_chi_recovery_rejects_unproven_ledger(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        validation_bridge,
        "recommend_live_discard",
        lambda *args, **kwargs: {"best_code": "U8"},
    )
    cases = []

    low_confidence = _compact_post_chi_ledger()
    low_confidence["self_hand"]["confidence"] = 0.749
    cases.append(low_confidence)

    bad_transaction = _compact_post_chi_ledger()
    bad_transaction["events"][0]["consumed_codes"] = ["L6", "L9"]
    cases.append(bad_transaction)

    wrong_source = _compact_post_chi_ledger()
    wrong_source["self_hand"]["confirmed_source_revision"] = (
        "controller-event:684"
    )
    cases.append(wrong_source)

    unsafe = _compact_post_chi_ledger()
    unsafe["health"]["strategy_safe"] = False
    cases.append(unsafe)

    for ledger in cases:
        memory = {}
        state = _compact_post_chi_state()
        assert not confirm_compact_claim_ledger_discard(
            state, ledger, memory, controller_sequence=1,
        )
        assert "hits" not in memory
        assert state["decision"]["action"] is None


def test_compact_post_chi_recovery_resets_on_visual_conflict(
    monkeypatch,
) -> None:
    selected = {"code": "U8"}

    def fake_strategy(*args, **kwargs):
        return {"best_code": selected["code"]}

    monkeypatch.setattr(
        validation_bridge, "recommend_live_discard", fake_strategy,
    )
    memory = {}
    ledger = _compact_post_chi_ledger()
    for frame_id in (1, 2):
        assert not confirm_compact_claim_ledger_discard(
            _compact_post_chi_state(frame_id=frame_id),
            ledger,
            memory,
            controller_sequence=frame_id,
        )
    assert memory["hits"] == 2

    selected["code"] = "U9"
    changed = _compact_post_chi_state(
        frame_id=3,
        code="U9",
        point=(606, 665),
    )
    assert not confirm_compact_claim_ledger_discard(
        changed, ledger, memory, controller_sequence=3,
    )
    assert memory["hits"] == 1

    wrong_point = _compact_post_chi_state(
        frame_id=4,
        code="U9",
        point=(607, 665),
    )
    assert not confirm_compact_claim_ledger_discard(
        wrong_point, ledger, memory, controller_sequence=4,
    )
    assert "hits" not in memory


def test_compact_post_chi_recovery_requires_full_strategy_agreement(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        validation_bridge,
        "recommend_live_discard",
        lambda *args, **kwargs: {"best_code": "U9"},
    )
    memory = {}
    state = _compact_post_chi_state()
    assert not confirm_compact_claim_ledger_discard(
        state,
        _compact_post_chi_ledger(),
        memory,
        controller_sequence=1,
    )
    assert "hits" not in memory
    assert state["decision"]["action"] is None


def test_auto_meld_reconciliation_consumes_pair_and_recovers_discard(
    tmp_path,
    monkeypatch,
) -> None:
    ledger = validation_bridge.RoundLedger(
        target="V1-5", root=tmp_path / "ledger",
    )
    initial = [
        "L1", "L2", "L3", "L6", "L8", "L8",
        "U10", "U6", "U6", "U8", "U8",
    ]
    seed = {
        "target_device": "V1-5",
        "provenance": {
            "mode": "production_single_view",
            "target_device": "V1-5",
            "strategy_input_devices": ["V1-5"],
            "strategy_eligible": True,
        },
        "decision": {"status": "observing", "action": None},
        "perception": {
            "actions": {"game_table": True},
            "hand": {
                "tiles": [
                    {"code": code, "confidence": 0.9}
                    for code in initial
                ],
                "count": len(initial),
                "recognized_count": len(initial),
                "unknown_count": 0,
                "count_is_lower_bound": False,
            },
            "quality": {"hand_min_confidence": 0.9},
            "strategy_signals": {"visible_public_counts": {}},
            "discard_piles": {},
            "meld_pile_layouts": {},
        },
    }
    for sequence in (1, 2):
        seed["bridge"] = {"decision_sequence": sequence}
        ledger.observe(seed)

    observed_codes = [
        "L1", "L2", "L3", "L6", "U10", "U5", "U6", "U6", "U8",
    ]
    state = {
        "target_device": "V1-5",
        "input": {"controller_event_id": 60},
        "bridge": {"controller_event_id": 60},
        "decision": {
            "status": "needs_review",
            "action": None,
            "audit_candidate": {
                "action": "discard",
                "code": "U10",
                "point": [90, 35],
                "confidence": 0.9,
                "hand_codes": observed_codes,
                "hand_quality": {"visible_total": 15},
            },
        },
        "perception": {
            "actions": {"discard_guide": True},
            "hand": {
                "tiles": [
                    {
                        "code": code,
                        "confidence": 0.62 if code == "U5" else 0.9,
                    }
                    for code in observed_codes
                ],
                "bottom": [
                    {"code": "L1", "confidence": 0.9},
                    {"code": "U10", "confidence": 0.9},
                    {"code": "U8", "confidence": 0.9},
                ],
                "positions": {"bottom": [
                    {"x": 10, "y": 20, "w": 20, "h": 30},
                    {"x": 80, "y": 20, "w": 20, "h": 30},
                    {"x": 120, "y": 20, "w": 20, "h": 30},
                ]},
                "count": len(observed_codes),
                "recognized_count": len(observed_codes),
                "unknown_count": 0,
                "count_is_lower_bound": False,
            },
            "meld_pile_layouts": {"self": {"columns": [{
                "x": 1039,
                "visible_slots": 3,
                "face_count": 1,
                "back_count": 2,
                "type_hint": "triplet_occluded",
                "identity_source": "temporal_carry",
                "visible_tiles": [{
                    "code": "L8",
                    "confidence": 0.9,
                    "source": "temporal_carry",
                }],
            }]}},
            "discard_piles": {
                seat: {"tiles": []}
                for seat in ("self", "left", "top", "right")
            },
        },
        "multiview": {"viewers": {"V1-5": {"opponents": {}}}},
    }
    memory = {}
    assert not reconcile_confirmed_auto_meld(
        ledger, state, memory, controller_sequence=3,
    )
    flicker_state = validation_bridge.copy.deepcopy(state)
    flicker_state["perception"]["meld_pile_layouts"]["self"]["columns"][0][
        "visible_tiles"
    ] = [{
        "code": "L1",
        "confidence": 0.73,
    }]
    assert not reconcile_confirmed_auto_meld(
        ledger, flicker_state, memory, controller_sequence=4,
    )
    assert memory["hits"] == 1
    assert memory["transient_misses"] == 1
    assert not reconcile_confirmed_auto_meld(
        ledger, state, memory, controller_sequence=5,
    )
    assert reconcile_confirmed_auto_meld(
        ledger, state, memory, controller_sequence=6,
    )
    ledger_state = ledger.snapshot()
    assert ledger_state["self_hand"]["codes"] == [
        "L1", "L2", "L3", "L6", "U10", "U6", "U6", "U8", "U8",
    ]

    def fake_strategy(snapshot, viewer, **kwargs):
        assert kwargs["candidate_codes"] == ["L1", "U10"]
        return {
            "best_code": "U10",
            "raw_best_code": "U10",
            "ranked_options": [{"code": "U10"}],
        }

    monkeypatch.setattr(
        validation_bridge, "recommend_live_discard", fake_strategy,
    )
    assert recover_claim_ledger_discard(state, ledger_state)
    assert state["decision"]["code"] == "U10"
    assert state["decision"]["decision_mode"] == (
        "auto_meld_ledger_reconciled_full_ev"
    )


def test_room547624_auto_meld_recovers_one_cross_case_ting_unknown(
    tmp_path,
) -> None:
    fixture_dir = (
        Path(__file__).resolve().parents[2]
        / "tests"
        / "cv_fixtures"
        / "20260807-auto-meld-top-ting-room547624"
    )
    state = json.loads(
        (fixture_dir / "validation-live-event8672.json").read_text(
            encoding="utf-8",
        )
    )
    frame = fixture_dir / "room547624-v1-5-auto-meld-top-ting-event8672.png"
    state["input"]["frames"]["V1-5"] = str(frame)
    initial = [
        "L10", "L10", "L2", "L3", "L4", "L7",
        "L8", "L9", "U1", "U10", "U9", "U9",
    ]
    ledger = validation_bridge.RoundLedger(
        target="V1-5", root=tmp_path / "ledger",
    )
    seed = {
        "target_device": "V1-5",
        "provenance": {
            "mode": "production_single_view",
            "target_device": "V1-5",
            "strategy_input_devices": ["V1-5"],
            "strategy_eligible": True,
        },
        "decision": {"status": "observing", "action": None},
        "perception": {
            "actions": {"game_table": True},
            "hand": {
                "tiles": [
                    {"code": code, "confidence": 0.9}
                    for code in initial
                ],
                "count": len(initial),
                "recognized_count": len(initial),
                "unknown_count": 0,
                "count_is_lower_bound": False,
            },
            "quality": {"hand_min_confidence": 0.9},
            "strategy_signals": {
                "visible_public_counts": {"U8": 3},
            },
            "discard_piles": {},
            "meld_pile_layouts": {"self": {"columns": [{
                "x": 1004,
                "visible_slots": 3,
                "face_count": 1,
                "back_count": 2,
                "type_hint": "kan_or_wei",
                "visible_tiles": [{
                    "code": "U8", "confidence": 0.9,
                }],
            }]}},
        },
    }
    for sequence in (1, 2):
        seed["bridge"] = {"decision_sequence": sequence}
        ledger.observe(seed)
    assert ledger.apply_confirmed_discard(
        "U1",
        source_key="fixture-discard:8659",
        discard_key="fixture-room547624-U1",
        controller_event_id=8659,
    )

    memory = {}
    assert not reconcile_confirmed_auto_meld(
        ledger, state, memory, controller_sequence=3,
    )
    assert not reconcile_confirmed_auto_meld(
        ledger, state, memory, controller_sequence=4,
    )
    assert reconcile_confirmed_auto_meld(
        ledger, state, memory, controller_sequence=5,
    )
    ledger_state = ledger.snapshot()
    assert ledger_state["self_hand"]["codes"] == [
        "L2", "L3", "L4", "L7", "L8", "L9", "U10", "U9", "U9",
    ]
    proof = ledger_state["events"][-1]["transaction_evidence"]
    assert proof == {
        "mode": "exact_ledger_cross_case_tenpai_unknown",
        "unknown_position_key": "top:738:1",
        "missing_code": "U9",
        "missing_candidate_confidence": 0.6086,
        "ambiguous_margin": 0.0015,
        "tenpai_badge_ratio": 0.3714,
        "aligned_position_key": "top:738:2",
        "aligned_code": "L9",
        "aligned_confidence": 0.8647,
        "shared_rank": 9,
        "global_strategy_threshold_unchanged": 0.65,
        "unknown_tile_clickable": False,
    }
    assert recover_claim_ledger_discard(state, ledger_state)
    assert state["decision"]["status"] == "recommendation"
    assert state["decision"]["code"] == "U10"
    assert state["decision"]["decision_mode"] == (
        "auto_meld_ledger_reconciled_full_ev"
    )
    candidate_evaluation = state["decision"]["strategy"][
        "candidate_evaluation"
    ]
    assert "U9" not in candidate_evaluation["candidate_codes"]
    assert candidate_evaluation["ambiguous_codes"] == ["U9"]

    no_badge = validation_bridge.cv2.imread(str(frame))
    assert no_badge is not None
    position = next(
        item
        for item in state["perception"]["hand"]["positions"]["top"]
        if item["position_key"] == "top:738:1"
    )
    x, y = int(position["x"]), int(position["y"])
    width, height = int(position["w"]), int(position["h"])
    cell = no_badge[y:y + height, x:x + width]
    cell[validation_bridge.hand_reader._tenpai_badge_mask(cell)] = 255
    no_badge_path = tmp_path / "no-tenpai-badge.png"
    assert validation_bridge.cv2.imwrite(str(no_badge_path), no_badge)
    rejected = copy.deepcopy(state)
    rejected["input"]["frames"]["V1-5"] = str(no_badge_path)
    expected = validation_bridge.Counter(
        ledger_state["self_hand"]["codes"],
    )
    observed = validation_bridge.Counter(
        str(tile["code"])
        for tile in rejected["perception"]["hand"]["tiles"]
        if tile.get("code") not in {None, "?"}
    )
    assert validation_bridge._auto_meld_tenpai_unknown_proof(
        rejected,
        rejected["perception"]["hand"],
        expected,
        observed,
    ) is None


def _room239483_round_start_ting_state() -> tuple[dict, Path]:
    fixture_dir = (
        Path(__file__).resolve().parents[2]
        / "tests"
        / "cv_fixtures"
        / "20260807-round-start-top-ting-room239483"
    )
    state = json.loads(
        (fixture_dir / "validation-live-event10301.json").read_text(
            encoding="utf-8",
        )
    )
    frame = (
        fixture_dir
        / "room239483-v1-5-round-start-top-ting-event10301.png"
    )
    state["input"]["frames"]["V1-5"] = str(frame)
    return state, frame


def test_room239483_round_start_ting_recovers_ledger_then_clicks_bottom(
    monkeypatch,
) -> None:
    state, _frame = _room239483_round_start_ting_state()
    memory = {}
    for sequence in range(1, 5):
        assert not validation_bridge.recover_round_start_tenpai_badge_hand(
            state,
            memory,
            state["ledger"],
            controller_sequence=sequence,
        )
        assert state["perception"]["hand"]["unknown_count"] == 1
    assert validation_bridge.recover_round_start_tenpai_badge_hand(
        state,
        memory,
        state["ledger"],
        controller_sequence=5,
    )

    hand = state["perception"]["hand"]
    assert hand["recognized_count"] == 15
    assert hand["unknown_count"] == 0
    recovered = next(
        tile for tile in hand["tiles"]
        if tile["position_key"] == "top:738:1"
    )
    assert recovered == {
        "code": "U9",
        "confidence": 0.65,
        "ambiguous": False,
        "recognition_context": "hand",
        "position_key": "top:738:1",
        "source": "round_start_tenpai_cross_case_inference",
    }
    proof = hand["round_start_tenpai_proof"]
    assert proof == {
        "mode": "round_start_cross_case_tenpai_unknown",
        "unknown_position_key": "top:738:1",
        "inferred_code": "U9",
        "inferred_candidate_confidence": 0.6086,
        "ambiguous_margin": 0.0015,
        "tenpai_badge_ratio": 0.3714,
        "aligned_position_key": "top:738:2",
        "aligned_code": "L9",
        "aligned_confidence": 0.8647,
        "shared_rank": 9,
        "global_strategy_threshold_unchanged": 0.65,
        "unknown_tile_clickable": False,
        "confirmation_hits": 5,
        "confirmation_required": 5,
        "controller_epoch": "5220-1785958457880622400",
        "controller_action_event_id": 3225,
    }
    assert max(validation_bridge.Counter(
        tile["code"] for tile in hand["tiles"]
    ).values()) <= validation_bridge.DECK_COUNT_PER_KIND

    expected_codes = [tile["code"] for tile in hand["tiles"]]
    ledger = {
        "phase": "active",
        "self_hand": {
            "confirmed": True,
            "codes": expected_codes,
            "confirmation_source": "repeated_complete_round_start",
        },
        "health": {"strategy_safe": True},
        "events": [
            {"type": "round_started"},
            {"type": "hand_confirmed"},
        ],
        "public_counts": {},
    }
    bottom_position = hand["positions"]["bottom"][5]

    def fake_strategy(snapshot, viewer, **kwargs):
        assert [
            tile["code"] for tile in snapshot["hand"]["tiles"]
        ] == expected_codes
        assert kwargs["candidate_codes"] == [
            "U1", "U2", "U3", "L7", "U8", "U9", "U10",
        ]
        return {
            "best_code": "U9",
            "raw_best_code": "U9",
            "ranked_options": [{"code": "U9"}],
        }

    monkeypatch.setattr(
        validation_bridge, "recommend_live_discard", fake_strategy,
    )
    assert recover_initial_ledger_occluded_discard(state, ledger)
    assert state["decision"]["code"] == "U9"
    assert state["decision"]["point"] == (
        int(bottom_position["x"] + bottom_position["w"] / 2),
        int(bottom_position["y"] + bottom_position["h"] / 2),
    )
    obscured_position = next(
        position for position in hand["positions"]["top"]
        if position["position_key"] == "top:738:1"
    )
    assert state["decision"]["point"] != (
        int(obscured_position["x"] + obscured_position["w"] / 2),
        int(obscured_position["y"] + obscured_position["h"] / 2),
    )
    recovery = state["decision"]["ledger_occlusion_recovery"]
    assert recovery["round_start_tenpai_proof"][
        "unknown_tile_clickable"
    ] is False


def test_room239483_round_start_ting_requires_badge_geometry_and_epoch(
    tmp_path,
) -> None:
    state, frame = _room239483_round_start_ting_state()
    hand = state["perception"]["hand"]
    assert validation_bridge._round_start_tenpai_unknown_frame_proof(
        state, hand,
    ) is not None

    no_badge = validation_bridge.cv2.imread(str(frame))
    assert no_badge is not None
    position = next(
        item for item in hand["positions"]["top"]
        if item["position_key"] == "top:738:1"
    )
    x, y = int(position["x"]), int(position["y"])
    width, height = int(position["w"]), int(position["h"])
    cell = no_badge[y:y + height, x:x + width]
    cell[validation_bridge.hand_reader._tenpai_badge_mask(cell)] = 255
    no_badge_path = tmp_path / "no-round-start-tenpai-badge.png"
    assert validation_bridge.cv2.imwrite(str(no_badge_path), no_badge)
    rejected = copy.deepcopy(state)
    rejected["input"]["frames"]["V1-5"] = str(no_badge_path)
    assert validation_bridge._round_start_tenpai_unknown_frame_proof(
        rejected, rejected["perception"]["hand"],
    ) is None

    interrupted_memory = {}
    for sequence in range(1, 5):
        assert not validation_bridge.recover_round_start_tenpai_badge_hand(
            state,
            interrupted_memory,
            state["ledger"],
            controller_sequence=sequence,
        )
    assert not validation_bridge.recover_round_start_tenpai_badge_hand(
        rejected,
        interrupted_memory,
        rejected["ledger"],
        controller_sequence=5,
    )
    assert interrupted_memory == {}
    assert not validation_bridge.recover_round_start_tenpai_badge_hand(
        state,
        interrupted_memory,
        state["ledger"],
        controller_sequence=6,
    )
    assert interrupted_memory["hits"] == 1

    weak_alignment = copy.deepcopy(state)
    aligned = next(
        item for item in weak_alignment["perception"]["hand"][
            "observations"
        ]
        if item["position_key"] == "top:738:2"
    )
    aligned["confidence"] = 0.79
    assert validation_bridge._round_start_tenpai_unknown_frame_proof(
        weak_alignment, weak_alignment["perception"]["hand"],
    ) is None

    wide_margin = copy.deepcopy(state)
    unknown = next(
        item for item in wide_margin["perception"]["hand"]["observations"]
        if item["position_key"] == "top:738:1"
    )
    unknown["margin"] = 0.031
    assert validation_bridge._round_start_tenpai_unknown_frame_proof(
        wide_margin, wide_margin["perception"]["hand"],
    ) is None

    memory = {}
    for sequence in range(1, 5):
        assert not validation_bridge.recover_round_start_tenpai_badge_hand(
            state,
            memory,
            state["ledger"],
            controller_sequence=sequence,
        )
    changed_action = copy.deepcopy(state)
    changed_action["input"]["target_action_event_id"] += 1
    assert not validation_bridge.recover_round_start_tenpai_badge_hand(
        changed_action,
        memory,
        changed_action["ledger"],
        controller_sequence=5,
    )
    assert memory["hits"] == 1


def test_opening_ledger_recovers_one_occluded_tile_without_clicking_alias(
    monkeypatch,
) -> None:
    expected = [
        "L1", "L10", "L3", "L4", "L5", "L6", "L7", "L9",
        "U10", "U10", "U2", "U2", "U3", "U6", "U8",
    ]
    observed = [
        ("U2", 0.93), ("L3", 0.72), ("L6", 0.82), ("L7", 0.68),
        ("L1", 0.95), ("U2", 0.98), ("U3", 0.78), ("L4", 0.64),
        ("L5", 0.99), ("U6", 0.99), ("L7", 0.99), ("U8", 1.0),
        ("L9", 0.94), ("U10", 0.90),
    ]
    bottom = [
        {"code": code, "confidence": confidence}
        for code, confidence in observed[4:]
    ]
    positions = [
        {"x": index * 20, "y": 20, "w": 20, "h": 30}
        for index in range(len(bottom))
    ]
    state = {
        "target_device": "V1-5",
        "decision": {
            "status": "needs_review",
            "action": None,
            "reason": "one hand tile is unknown",
        },
        "perception": {
            "actions": {"discard_guide": True},
            "hand": {
                "tiles": [
                    {"code": code, "confidence": confidence}
                    for code, confidence in observed
                ],
                "bottom": bottom,
                "positions": {"bottom": positions},
                "count": 15,
                "recognized_count": 14,
                "unknown_count": 1,
                "count_is_lower_bound": True,
            },
        },
        "multiview": {"viewers": {"V1-5": {}}},
    }
    ledger = {
        "phase": "active",
        "self_hand": {
            "confirmed": True,
            "codes": expected,
            "confirmation_source": "repeated_degraded_round_start",
        },
        "health": {"strategy_safe": True},
        "events": [
            {"type": "round_started"},
            {"type": "hand_confirmed"},
        ],
        "public_counts": {},
    }

    def fake_strategy(snapshot, viewer, **kwargs):
        assert [tile["code"] for tile in snapshot["hand"]["tiles"]] == expected
        assert "L7" not in kwargs["candidate_codes"]
        assert "U10" not in kwargs["candidate_codes"]
        assert kwargs["candidate_codes"] == [
            "L1", "U2", "U3", "L5", "U6", "U8", "L9",
        ]
        return {
            "best_code": "L1",
            "raw_best_code": "L1",
            "ranked_options": [{"code": "L1"}],
        }

    monkeypatch.setattr(
        validation_bridge, "recommend_live_discard", fake_strategy,
    )
    assert recover_initial_ledger_occluded_discard(state, ledger)
    assert state["decision"]["code"] == "L1"
    assert state["decision"]["point"] == (10, 35)
    assert state["decision"]["decision_mode"] == (
        "initial_ledger_visual_recovered_full_ev"
    )


def test_opening_ledger_maps_bottom_positions_when_unknown_is_in_bottom(
    monkeypatch,
) -> None:
    expected = [
        "L2", "L4", "L6", "L7", "L10",
        "U1", "U2", "U3", "U4", "L5", "U6", "L7", "L8", "L9", "U10",
    ]
    top_positions = [
        {
            "x": 250 + index * 80, "y": 540, "w": 72, "h": 78,
            "position_key": f"top:{index}",
        }
        for index in range(5)
    ]
    bottom_positions = [
        {
            "x": 167 + index * 80, "y": 619, "w": 80, "h": 93,
            "position_key": f"bottom:{index}",
        }
        for index in range(10)
    ]
    observations = [
        {
            "row": "top", "position_key": position["position_key"],
            "code": code, "confidence": 0.95, "ambiguous": False,
        }
        for code, position in zip(expected[:5], top_positions)
    ]
    observations.extend(
        {
            "row": "bottom", "position_key": position["position_key"],
            "code": "?" if index == 9 else code,
            "confidence": 0.50 if index == 9 else 0.95,
            "ambiguous": index == 9,
        }
        for index, (code, position) in enumerate(
            zip(expected[5:], bottom_positions)
        )
    )
    state = {
        "target_device": "V1-5",
        "decision": {
            "status": "needs_review", "action": None,
            "reason": "1 hand tile(s) are unknown",
        },
        "perception": {
            "actions": {"discard_guide": True},
            "hand": {
                "tiles": [
                    {"code": code, "confidence": 0.95}
                    for code in expected[:-1]
                ],
                "bottom": [
                    {
                        "code": code, "confidence": 0.95,
                        "position_key": bottom_positions[index]["position_key"],
                    }
                    for index, code in enumerate(expected[5:-1])
                ],
                "observations": observations,
                "positions": {
                    "top": top_positions,
                    "bottom": bottom_positions,
                },
                "count": 15,
                "recognized_count": 14,
                "unknown_count": 1,
                "count_is_lower_bound": False,
            },
        },
        "multiview": {"viewers": {"V1-5": {}}},
    }
    ledger = {
        "phase": "active",
        "self_hand": {
            "confirmed": True,
            "codes": expected,
            "confirmation_source": "repeated_degraded_round_start",
        },
        "health": {"strategy_safe": True},
        "events": [
            {"type": "round_started"},
            {"type": "hand_confirmed"},
        ],
        "public_counts": {},
    }

    def fake_strategy(snapshot, viewer, **kwargs):
        assert [
            tile["code"] for tile in snapshot["hand"]["tiles"]
        ] == expected
        assert "U10" not in kwargs["candidate_codes"]
        return {
            "best_code": "U1",
            "raw_best_code": "U1",
            "ranked_options": [{"code": "U1"}],
        }

    monkeypatch.setattr(
        validation_bridge, "recommend_live_discard", fake_strategy,
    )
    assert recover_initial_ledger_occluded_discard(state, ledger)
    assert state["decision"]["code"] == "U1"
    assert state["decision"]["point"] == (207, 665)
    assert state["decision"]["point"] != (927, 665)


def test_chi_choice_uses_verified_ledger_under_selector_occlusion() -> None:
    hand_codes = [
        "L5", "L6", "L7", "L7", "U10", "U10",
        "U2", "U6", "U6", "U7", "U9",
    ]
    options = [
        {
            "index": 0,
            "tiles": [
                {"code": "U8", "confidence": 0.9},
                {"code": "U9", "confidence": 0.9},
                {"code": "U10", "confidence": 0.9},
            ],
            "point": [557, 410],
        },
        {
            "index": 1,
            "tiles": [
                {"code": "U8", "confidence": 0.9},
                {"code": "U7", "confidence": 0.9},
                {"code": "U9", "confidence": 0.9},
            ],
            "point": [637, 410],
        },
        {
            "index": 2,
            "tiles": [
                {"code": "U8", "confidence": 0.9},
                {"code": "U6", "confidence": 0.9},
                {"code": "U7", "confidence": 0.9},
            ],
            "point": [718, 410],
        },
    ]
    state = {
        "decision": {
            "status": "needs_review",
            "action": None,
            "reason": "visible tile count exceeds four copies",
        },
        "perception": {
            "actions": {"chi_choice_popup": True},
            "chi_choice": {"visible": True, "options": options},
            "meld_pile_layouts": {"self": {"columns": []}},
        },
    }
    ledger = {
        "phase": "active",
        "self_hand": {"confirmed": True, "codes": hand_codes},
        "health": {"strategy_safe": True},
    }

    assert recover_ledger_chi_choice(state, ledger)
    assert state["decision"]["status"] == "recommendation"
    assert state["decision"]["action"] == "choose_chi_option"
    assert state["decision"]["point"] in (
        [557, 410], [637, 410], [718, 410],
    )
    assert state["decision"]["hand_codes"] == hand_codes
    assert state["decision"]["ledger_choice_source"] == "round_ledger"


def test_discard_receipt_waits_for_next_event_and_matching_round(
    tmp_path,
) -> None:
    ledger = validation_bridge.RoundLedger(
        target="V1-5", root=tmp_path / "ledger",
    )
    first = {
        "target_device": "V1-5",
        "created_at": "frame-1",
        "provenance": {
            "mode": "production_single_view",
            "target_device": "V1-5",
            "strategy_input_devices": ["V1-5"],
            "strategy_eligible": True,
        },
        "bridge": {"decision_sequence": 1},
        "decision": {"status": "observing", "action": None},
        "perception": {
            "actions": {"game_table": True},
            "hand": {
                "tiles": [
                    {"code": code, "confidence": 0.9}
                    for code in ("L1", "L2", "U4")
                ],
                "count": 3,
                "recognized_count": 3,
                "unknown_count": 0,
                "count_is_lower_bound": False,
            },
            "quality": {"hand_min_confidence": 0.9},
            "strategy_signals": {"visible_public_counts": {}},
            "discard_piles": {},
            "meld_pile_layouts": {},
        },
    }
    ledger.observe(first)
    first["bridge"]["decision_sequence"] = 2
    ledger.observe(first)
    round_id = ledger.snapshot()["round_id"]
    receipts = tmp_path / "receipts"
    receipts.mkdir()
    (receipts / "discard.json").write_text(
        json.dumps({
            "schema": "mayou.execution-receipt.v2",
            "target_device": "V1-5",
            "action": "discard",
            "code": "U4",
            "controller_event_id": 12,
            "controller_action_event_id": 7,
            "ledger_round_id": round_id,
        }),
        encoding="utf-8",
    )

    assert apply_confirmed_discard_receipts(
        ledger,
        receipts,
        {"input": {
            "controller_event_id": 12,
            "target_action_event_id": 7,
        }},
    ) == 0
    assert apply_confirmed_discard_receipts(
        ledger,
        receipts,
        {
            "input": {
                "controller_event_id": 13,
                "target_action_event_id": 7,
            },
            "bridge": {"target_active_actions": ["discard_guide"]},
        },
    ) == 0
    assert apply_confirmed_discard_receipts(
        ledger,
        receipts,
        {
            "input": {
                "controller_event_id": 14,
                "target_action_event_id": 8,
            },
            "bridge": {"target_active_actions": []},
        },
    ) == 1
    assert ledger.snapshot()["self_hand"]["codes"] == ["L1", "L2"]


def test_conservation_proven_subset_recovers_stale_discard(
    tmp_path,
) -> None:
    ledger = validation_bridge.RoundLedger(
        target="V1-5", root=tmp_path,
    )
    state = {
        "target_device": "V1-5",
        "created_at": "frame-1",
        "provenance": {
            "mode": "production_single_view",
            "target_device": "V1-5",
            "strategy_input_devices": ["V1-5"],
            "strategy_eligible": True,
        },
        "bridge": {
            "decision_sequence": 1,
            "controller_event_id": 20,
        },
        "decision": {"status": "observing", "action": None},
        "perception": {
            "actions": {"game_table": True},
            "hand": {
                "tiles": [
                    {"code": "L1", "confidence": 0.9},
                    {"code": "U4", "confidence": 0.9},
                ],
                "count": 2,
                "recognized_count": 2,
                "unknown_count": 0,
                "count_is_lower_bound": False,
            },
            "quality": {"hand_min_confidence": 0.9},
            "strategy_signals": {"visible_public_counts": {"U4": 4}},
            "discard_piles": {},
            "meld_pile_layouts": {},
        },
    }
    ledger.observe(state)
    state["bridge"]["decision_sequence"] = 2
    ledger.observe(state)
    observed = validation_bridge.copy.deepcopy(state)
    observed["bridge"] = {
        "decision_sequence": 3,
        "controller_event_id": 21,
    }
    observed["decision"] = {
        "status": "recommendation",
        "action": "discard",
        "hand_quality": {"unknown_count": 0},
        "degraded_confirmation": {"hits": 3, "required": 3},
    }
    observed["perception"]["actions"]["discard_guide"] = True
    observed["perception"]["hand"]["tiles"] = [{
        "code": "L1",
        "confidence": 0.62,
    }]
    observed["perception"]["hand"].update({
        "count": 1,
        "recognized_count": 1,
    })

    assert reconcile_conservation_proven_discard(ledger, observed)
    assert ledger.snapshot()["self_hand"]["codes"] == ["L1"]
    assert ledger.snapshot()["events"][-1]["evidence"] == (
        "repeated_complete_subset_and_public_conservation"
    )


def test_four_copy_meld_reconciles_one_stale_hand_identity(
    tmp_path,
) -> None:
    ledger = validation_bridge.RoundLedger(
        target="V1-5", root=tmp_path,
    )
    seed = {
        "target_device": "V1-5",
        "provenance": {
            "mode": "production_single_view",
            "target_device": "V1-5",
            "strategy_input_devices": ["V1-5"],
            "strategy_eligible": True,
        },
        "decision": {"status": "observing", "action": None},
        "perception": {
            "actions": {"game_table": True},
            "hand": {
                "tiles": [
                    {"code": code, "confidence": 0.9}
                    for code in ("L5", "L7", "U7")
                ],
                "count": 3,
                "recognized_count": 3,
                "unknown_count": 0,
                "count_is_lower_bound": False,
            },
            "quality": {"hand_min_confidence": 0.9},
            "strategy_signals": {"visible_public_counts": {"L7": 4}},
            "discard_piles": {},
            "meld_pile_layouts": {},
        },
    }
    for sequence in (1, 2, 3):
        seed["bridge"] = {
            "decision_sequence": sequence,
            "controller_event_id": 19,
        }
        ledger.observe(seed)

    state = {
        "target_device": "V1-5",
        "bridge": {
            "decision_sequence": 4,
            "controller_event_id": 20,
        },
        "decision": {
            "status": "needs_review",
            "action": None,
            "audit_candidate": {
                "action": "discard",
                "code": "U7",
                "point": [100, 200],
                "confidence": 0.9,
                "hand_codes": ["L1", "L5", "U7"],
                "hand_quality": {
                    "visible_total": 10,
                    "unknown_count": 0,
                    "min_confidence": 0.55,
                },
                "ranked_options": [{"code": "U7"}],
            },
        },
        "perception": {
            "actions": {"game_table": True, "discard_guide": True},
            "hand": {
                "tiles": [
                    {"code": "L1", "confidence": 0.55},
                    {"code": "L5", "confidence": 0.9},
                    {"code": "U7", "confidence": 0.9},
                ],
                "count": 3,
                "recognized_count": 3,
                "unknown_count": 0,
                "count_is_lower_bound": False,
            },
            "meld_pile_layouts": {
                "self": {
                    "columns": [{
                        "visible_slots": 4,
                        "face_count": 4,
                        "visible_tiles": [
                            {"code": "L7", "confidence": 0.9}
                            for _ in range(4)
                        ],
                    }],
                },
            },
        },
    }
    memory = {}
    assert not reconcile_conservation_proven_hand(
        ledger, state, memory, controller_sequence=4,
    )
    assert not reconcile_conservation_proven_hand(
        ledger, state, memory, controller_sequence=5,
    )
    assert reconcile_conservation_proven_hand(
        ledger, state, memory, controller_sequence=6,
    )
    ledger_state = ledger.snapshot()

    assert ledger_state["self_hand"]["codes"] == ["L1", "L5", "U7"]
    assert ledger_state["public_counts"]["L7"] == 4
    assert promote_conservation_reconciled_discard(state, ledger_state)
    assert state["decision"]["status"] == "recommendation"
    assert state["decision"]["code"] == "U7"
    assert state["decision"]["decision_mode"] == (
        "public_conservation_reconciled"
    )


def test_verified_ledger_recovers_occluded_response_alias() -> None:
    snapshot = {
        "actions": {"action_bar": True, "chi_button": True},
        "hand": {
            "tiles": [
                {"code": "U1", "confidence": 0.99},
                {"code": "U2", "confidence": 0.99},
                {"code": "U3", "confidence": 0.99},
                {"code": "U5", "confidence": 0.98},
                {"code": "U5", "confidence": 0.88},
                {"code": "L7", "confidence": 0.64},
            ],
            "count_is_lower_bound": True,
        },
        "quality": {"hand_top_occluded": True},
    }
    ledger = {
        "phase": "active",
        "round_id": "round-1",
        "revision": 42,
        "health": {"strategy_safe": True},
        "self_hand": {
            "confirmed": True,
            "codes": ["L1", "L5", "U1", "U2", "U3", "U5", "U5"],
        },
        "public_counts": {"L7": 4},
        "events": [{
            "type": "self_hand_conservation_reconciled",
            "controller_event_id": 10,
            "stale_code": "L7",
            "replacement_code": "L1",
            "proven_public_count": 4,
        }],
    }

    hand, proof = ledger_verified_response_hand(snapshot, ledger)

    assert hand is not None
    assert hand["codes"] == ledger["self_hand"]["codes"]
    assert hand["count_is_lower_bound"] is False
    assert proof["missing_count"] == 1
    assert proof["applied_conservation_repairs"] == [{
        "stale_code": "L7",
        "replacement_code": "L1",
        "count": 1,
        "controller_event_id": 10,
    }]


def test_verified_ledger_resolves_one_unique_same_rank_case_alias() -> None:
    snapshot = {
        "actions": {"action_bar": True, "chi_button": True},
        "hand": {
            "tiles": [
                {"code": "U5", "confidence": 0.99},
                {"code": "U5", "confidence": 0.96},
                {"code": "U6", "confidence": 0.95},
            ],
            "observations": [
                {
                    "position_key": "top:493:1",
                    "code": "U5",
                    "confidence": 0.99,
                    "runner_up_code": "L5",
                    "runner_up_confidence": 0.84,
                    "candidates": [
                        {"code": "U5", "confidence": 0.99},
                        {"code": "L5", "confidence": 0.84},
                    ],
                },
                {
                    "position_key": "bottom:453",
                    "code": "U5",
                    "confidence": 0.96,
                    "runner_up_code": "U9",
                    "runner_up_confidence": 0.42,
                    "candidates": [
                        {"code": "U5", "confidence": 0.96},
                        {"code": "U9", "confidence": 0.42},
                    ],
                },
                {
                    "position_key": "bottom:534",
                    "code": "U6",
                    "confidence": 0.95,
                    "runner_up_code": "U8",
                    "runner_up_confidence": 0.40,
                    "candidates": [
                        {"code": "U6", "confidence": 0.95},
                        {"code": "U8", "confidence": 0.40},
                    ],
                },
            ],
            "count_is_lower_bound": True,
        },
        "quality": {"hand_top_occluded": True},
    }
    ledger = {
        "phase": "active",
        "round_id": "round-1",
        "revision": 294,
        "health": {"strategy_safe": True},
        "self_hand": {
            "confirmed": True,
            "codes": ["L5", "U5", "U6"],
        },
        "public_counts": {},
        "events": [],
    }

    hand, proof = ledger_verified_response_hand(snapshot, ledger)

    assert hand is not None
    assert hand["codes"] == ["L5", "U5", "U6"]
    assert proof["applied_candidate_aliases"] == [{
        "position_key": "top:493:1",
        "visual_code": "U5",
        "ledger_code": "L5",
        "visual_confidence": 0.99,
        "candidate_confidence": 0.84,
        "margin": 0.15,
    }]


def test_verified_ledger_rejects_non_case_candidate_alias() -> None:
    snapshot = {
        "actions": {"action_bar": True, "chi_button": True},
        "hand": {
            "tiles": [{"code": "U5", "confidence": 0.90}],
            "observations": [{
                "position_key": "top:493:1",
                "code": "U5",
                "confidence": 0.90,
                "runner_up_code": "L3",
                "runner_up_confidence": 0.85,
                "candidates": [
                    {"code": "U5", "confidence": 0.90},
                    {"code": "L3", "confidence": 0.85},
                ],
            }],
            "count_is_lower_bound": True,
        },
    }
    ledger = {
        "phase": "active",
        "health": {"strategy_safe": True},
        "self_hand": {"confirmed": True, "codes": ["L3"]},
        "public_counts": {},
        "events": [],
    }

    hand, proof = ledger_verified_response_hand(snapshot, ledger)

    assert hand is None
    assert proof is None


def test_verified_ledger_rejects_high_confidence_response_mismatch() -> None:
    snapshot = {
        "actions": {"action_bar": True, "chi_button": True},
        "hand": {
            "tiles": [{"code": "L7", "confidence": 0.90}],
            "count_is_lower_bound": True,
        },
    }
    ledger = {
        "phase": "active",
        "health": {"strategy_safe": True},
        "self_hand": {"confirmed": True, "codes": ["L1", "L5"]},
        "public_counts": {"L7": 4},
        "events": [{
            "type": "self_hand_conservation_reconciled",
            "stale_code": "L7",
            "replacement_code": "L1",
            "proven_public_count": 4,
        }],
    }

    hand, proof = ledger_verified_response_hand(snapshot, ledger)

    assert hand is None
    assert proof is None


def test_quality_gate_never_blocks_conservative_pass() -> None:
    state = {
        "decision": {
            "status": "recommendation",
            "action": "pass",
            "confidence": "conservative_fallback",
        },
        "perception": {
            "hand": {"tiles": [{"code": "L7", "confidence": 0.64}]},
        },
    }
    ledger = {
        "phase": "active",
        "health": {"strategy_safe": True},
        "public_counts": {"L7": 4},
    }

    assert enforce_decision_quality_gate(
        state, ledger_snapshot=ledger,
    )["decision"]["action"] == "pass"


def test_lightweight_state_can_carry_the_target_frame_revision():
    state = lightweight_state(
        {
            "sequence": 9,
            "target_frame_id": 1234,
            "devices": {
                "V1-5": {
                    "frame": "target.png",
                    "stream_frame_id": 5678,
                },
            },
        },
        target="V1-5",
        status="observing",
        reason="navigation",
    )

    assert state["input"]["target_frame_id"] == 5678


def test_display_frame_is_atomically_frozen_and_reused(tmp_path):
    source = tmp_path / "source.png"
    source.write_bytes(b"complete-frame")
    state = {
        "input": {"frames": {"V1-5": str(source)}},
    }
    display_dir = tmp_path / "display"

    first = publish_display_frame(
        state, target="V1-5", display_dir=display_dir,
    )
    source.unlink()
    gap_state = {"input": {}}
    second = publish_display_frame(
        gap_state, target="V1-5", display_dir=display_dir,
    )

    assert first == second
    assert first.read_bytes() == b"complete-frame"
    assert state["input"]["display_frame_fresh"] is True
    assert gap_state["input"]["display_frame_fresh"] is False


def test_display_frames_are_immutable_across_revisions(tmp_path):
    source = tmp_path / "source.png"
    display_dir = tmp_path / "display"
    source.write_bytes(b"frame-101")
    first_state = {
        "input": {
            "frames": {"V1-5": str(source)},
            "target_frame_id": 101,
        },
    }
    first = publish_display_frame(
        first_state, target="V1-5", display_dir=display_dir,
    )

    source.write_bytes(b"frame-102")
    second_state = {
        "input": {
            "frames": {"V1-5": str(source)},
            "target_frame_id": 102,
        },
    }
    second = publish_display_frame(
        second_state, target="V1-5", display_dir=display_dir,
    )

    assert first != second
    assert first.read_bytes() == b"frame-101"
    assert second.read_bytes() == b"frame-102"
    assert first_state["input"]["display_frame_revision"] == "101"
    assert second_state["input"]["display_frame_revision"] == "102"


def test_display_frame_copy_is_streamed_without_path_read_bytes(
    tmp_path,
    monkeypatch,
):
    source = tmp_path / "source.png"
    source.write_bytes(b"streamed-frame")
    state = {
        "input": {
            "frames": {"V1-5": str(source)},
            "target_frame_id": 103,
        },
    }

    def reject_read_bytes(_path):
        raise AssertionError("display publishing must not allocate the full file")

    monkeypatch.setattr(Path, "read_bytes", reject_read_bytes)
    result = publish_display_frame(
        state,
        target="V1-5",
        display_dir=tmp_path / "display",
    )

    with result.open("rb") as handle:
        assert handle.read() == b"streamed-frame"


def test_display_frame_retention_is_bounded(tmp_path):
    source = tmp_path / "source.png"
    display_dir = tmp_path / "display"
    for revision in range(24):
        source.write_bytes(f"frame-{revision}".encode("ascii"))
        publish_display_frame(
            {
                "input": {
                    "frames": {"V1-5": str(source)},
                    "target_frame_id": revision,
                },
            },
            target="V1-5",
            display_dir=display_dir,
        )

    assert len(list(display_dir.glob("V1-5.*.png"))) == 16


def test_snapshot_contract_binds_all_panel_modules_to_one_revision():
    state = {
        "input": {
            "target_frame_id": 1234,
            "display_frame_fresh": True,
            "display_frame_revision": "1234",
        },
        "decision": {"status": "observing"},
        "ledger": {
            "revision": 7,
            "round_id": "round-1",
        },
    }

    attach_snapshot_contract(state)

    assert state["state_revision"] == "1234:7"
    assert state["decision"]["state_revision"] == "1234:7"
    assert state["decision"]["ledger_revision"] == 7
    assert state["snapshot"]["coherent"] is True
    assert set(state["snapshot"]["module_revisions"].values()) == {
        "1234:7",
    }


def test_metrics_accumulate_status_and_latency(tmp_path):
    state = process_live_state(_live_state(tmp_path), target="V1-4")
    state["decision"]["status"] = "needs_review"
    state["latency_ms"]["total"] = 1200.0

    first = update_metrics({}, state)
    second = update_metrics(first, state)

    assert second["processed"] == 2
    assert second["needs_review"] == 2
    assert second["average_latency_ms"] == 1200.0
    assert second["average_analyzed_latency_ms"] == 1200.0
    assert second["max_analyzed_latency_ms"] == 1200.0


def test_latest_offered_code_only_accepts_a_fresh_audited_discard(tmp_path):
    decision = tmp_path / "sample-discard-decision.json"
    decision.write_text('{"code": "U10"}', encoding="utf-8")

    assert latest_offered_code(collection=tmp_path) == "U10"

    old = 1_700_000_000
    os.utime(decision, (old, old))
    assert latest_offered_code(collection=tmp_path) is None


def test_response_offer_is_inferred_from_one_public_count_increment():
    memory = {
        "current_public_counts": {"L8": 2, "U1": 1},
    }
    state = {
        "perception": {
            "strategy_signals": {
                "visible_public_counts": {
                    "L8": 2,
                    "U1": 1,
                    "U3": 1,
                },
            },
        },
    }

    assert infer_response_offered_code(memory, state) == "U3"


def test_response_offer_delta_rejects_ambiguous_increments():
    memory = {
        "current_public_counts": {"L8": 1},
    }
    state = {
        "perception": {
            "strategy_signals": {
                "visible_public_counts": {
                    "L8": 2,
                    "U3": 1,
                },
            },
        },
    }

    assert infer_response_offered_code(memory, state) is None


def test_actionable_history_archives_synchronized_frames(tmp_path):
    live = _live_state(tmp_path)
    state = {
        "input": {
            "frames": {
                device: payload["frame"]
                for device, payload in live["devices"].items()
            },
        },
    }

    archived = archive_history_frames(
        state,
        history_dir=tmp_path / "history",
        sequence=123,
    )

    assert archived["input"]["archived_frame_count"] == 4
    assert all(
        Path(path).exists() for path in archived["input"]["frames"].values()
    )


def test_atomic_write_retries_windows_reader_lock(tmp_path, monkeypatch):
    destination = tmp_path / "live.json"
    real_replace = os.replace
    attempts = 0

    def flaky_replace(source, target):
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise PermissionError("temporarily locked")
        real_replace(source, target)

    monkeypatch.setattr(validation_bridge.os, "replace", flaky_replace)
    atomic_write_json(destination, {"status": "ok"})

    assert attempts == 3
    assert destination.read_text(encoding="utf-8").startswith("{")


def test_claim_memory_round_trips_only_for_matching_target(tmp_path):
    destination = tmp_path / "claims.json"
    claims = {
        "0": {
            "confirmed": True,
            "action": "chi",
            "codes": ["L6", "L5", "L7"],
        },
    }

    save_claim_memory(
        destination,
        target="V1-5",
        known_self_claims=claims,
    )

    assert load_claim_memory(destination, target="V1-5") == claims
    assert load_claim_memory(destination, target="V1-4") == {}


def test_json_read_retries_windows_writer_lock(tmp_path, monkeypatch):
    source = tmp_path / "live.json"
    source.write_text('{"status": "ok"}', encoding="utf-8")
    real_read_text = Path.read_text
    attempts = 0

    def flaky_read_text(path, *args, **kwargs):
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise PermissionError("temporarily locked")
        return real_read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", flaky_read_text)

    assert read_json(source) == {"status": "ok"}
    assert attempts == 3


def test_idle_heartbeat_withdraws_stale_action_without_advancing_ledger(
    tmp_path,
):
    execution_state = tmp_path / "execution-state.json"
    execution_state.write_text("{}", encoding="utf-8")
    ledger = {
        "round_id": "round-7",
        "revision": 52,
        "phase": "active",
        "invariants": {"conservation_ok": True},
    }
    live = {
        "controller_epoch": "controller-1",
        "sequence": 200,
        "event_id": 850,
        "devices": {
            "V1-5": {
                "stream_frame_id": 123,
                "action_event_id": 248,
                "urgency": "discard",
                "actions": {"discard_guide": True},
                "frame": "frame.png",
            },
        },
    }

    state = idle_heartbeat_state(
        live,
        target="V1-5",
        target_frame_id=123,
        ledger_snapshot=ledger,
        execution_state_path=execution_state,
    )

    assert state["decision"] == {
        "status": "unavailable",
        "action": None,
        "reason": "waiting for a new target controller frame",
        "state_revision": "123:52",
        "ledger_revision": 52,
    }
    assert state["bridge"]["idle_heartbeat"] is True
    assert state["bridge"]["decision_sequence"] is None
    assert state["provenance"]["strategy_eligible"] is False
    assert state["ledger"] == ledger
    assert state["snapshot"]["revision"] == "123:52"
