from tools.build_validation_state import (
    _freeze_frame_paths,
    _reader_hand,
    _recommend_action,
    apply_confirmed_self_claims,
    apply_known_hand,
    apply_known_self_columns,
    apply_known_self_melds,
)


def test_freeze_frame_paths_preserves_a_synchronized_source_set(tmp_path):
    source_dir = tmp_path / "live"
    source_dir.mkdir()
    source_paths = {}
    for index, device in enumerate(("V1-4", "V1-5", "V1-6", "V1-7")):
        path = source_dir / f"{device}.123.png"
        path.write_bytes(f"frame-{index}".encode("ascii"))
        source_paths[device] = path

    frozen = _freeze_frame_paths(source_paths, tmp_path / "frozen")
    for index, device in enumerate(source_paths):
        source_paths[device].unlink()
        assert frozen[device].read_bytes() == f"frame-{index}".encode("ascii")


def test_reader_hand_preserves_unknown_detected_slots():
    snapshot = {
        "hand": {
            "top": [{"code": "L1", "confidence": 0.9}],
            "bottom": [{"code": "U1", "confidence": 0.8}],
            "count": 3,
            "positions": {"top": [], "bottom": []},
        },
    }

    hand = _reader_hand(snapshot)

    assert hand["detected_count"] == 3
    assert hand["codes"].count("?") == 1
    assert hand["top"][-1] == ("?", 0.0)


def test_known_self_meld_is_carried_through_pointer_occlusion():
    layouts = {
        seat: {"column_count": 0, "columns": []}
        for seat in ("self", "left", "top", "right")
    }
    layouts["self"] = {
        "column_count": 1,
        "columns": [{
            "x": 1004,
            "visible_slots": 3,
            "back_count": 2,
            "type_hint": "triplet_occluded",
            "visible_tiles": [],
            "slots": [
                {"state": "empty"},
                {"state": "occluded"},
                {"state": "back"},
                {"state": "back"},
            ],
        }],
        "tile_identity_pending": True,
    }
    snapshot = {
        "meld_pile_layouts": layouts,
        "self_meld_layout": layouts["self"],
        "discard_piles": {
            seat: {"tiles": []}
            for seat in ("self", "left", "top", "right")
        },
        "quality": {},
    }

    applied = apply_known_self_melds(
        snapshot,
        {
            "1004": {
                "code": "U4",
                "confidence": 0.84,
                "visible_slots": 3,
                "confirmed": True,
            },
        },
    )

    column = snapshot["meld_pile_layouts"]["self"]["columns"][0]
    assert applied == 1
    assert column["visible_tiles"][0]["code"] == "U4"
    assert column["identity_source"] == "temporal_carry"
    assert snapshot["strategy_signals"]["visible_public_counts"]["U4"] == 3


def test_known_opponent_quad_identity_is_carried_as_four_tiles():
    layouts = {
        seat: {"column_count": 0, "columns": []}
        for seat in ("self", "left", "top", "right")
    }
    layouts["left"] = {
        "column_count": 1,
        "columns": [{
            "x": 163,
            "visible_slots": 4,
            "face_count": 0,
            "back_count": 4,
            "type_hint": "quad_unknown",
            "same_tile_group": True,
            "group_size": 4,
            "visible_tiles": [],
            "slots": [
                {"state": "back"},
                {"state": "back"},
                {"state": "back"},
                {"state": "back"},
            ],
        }],
        "tile_identity_pending": True,
    }
    snapshot = {
        "meld_pile_layouts": layouts,
        "self_meld_layout": layouts["self"],
        "discard_piles": {
            seat: {"tiles": []}
            for seat in ("self", "left", "top", "right")
        },
        "quality": {},
    }

    applied = apply_known_self_melds(
        snapshot,
        {
            "left:163": {
                "code": "L6",
                "confidence": 0.93,
                "visible_slots": 4,
                "confirmed": True,
            },
        },
    )

    column = snapshot["meld_pile_layouts"]["left"]["columns"][0]
    assert applied == 1
    assert column["visible_tiles"][0]["code"] == "L6"
    assert column["identity_source"] == "temporal_group"
    assert snapshot["strategy_signals"]["visible_public_counts"]["L6"] == 4


def test_repeated_same_tile_evidence_can_follow_group_size_change():
    layouts = {
        seat: {"column_count": 0, "columns": []}
        for seat in ("self", "left", "top", "right")
    }
    layouts["right"] = {
        "column_count": 1,
        "columns": [{
            "x": 1149,
            "visible_slots": 3,
            "face_count": 0,
            "back_count": 3,
            "type_hint": "triplet_unknown",
            "same_tile_group": True,
            "visible_tiles": [],
            "slots": [{"state": "back"}] * 3,
        }],
    }
    snapshot = {
        "meld_pile_layouts": layouts,
        "self_meld_layout": layouts["self"],
        "discard_piles": {
            seat: {"tiles": []}
            for seat in ("self", "left", "top", "right")
        },
        "quality": {},
    }

    applied = apply_known_self_melds(
        snapshot,
        {
            "right:1149": {
                "code": "L3",
                "codes": ["L3"],
                "confidence": 0.88,
                "visible_slots": 2,
                "same_tile": True,
                "confirmed": True,
            },
        },
    )

    column = snapshot["meld_pile_layouts"]["right"]["columns"][0]
    assert applied == 1
    assert column["visible_tiles"][0]["code"] == "L3"
    assert column["group_size"] == 3
    assert snapshot["strategy_signals"]["visible_public_counts"]["L3"] == 3


def test_multicode_meld_memory_requires_matching_exposed_geometry():
    def snapshot_with(states, *, type_hint):
        layouts = {
            seat: {"column_count": 0, "columns": []}
            for seat in ("self", "left", "top", "right")
        }
        layouts["right"] = {
            "column_count": 1,
            "columns": [{
                "x": 1149,
                "visible_slots": 3,
                "face_count": states.count("face"),
                "back_count": states.count("back"),
                "type_hint": type_hint,
                "same_tile_group": False,
                "visible_tiles": [],
                "slots": [{"state": state} for state in states],
            }],
        }
        return {
            "meld_pile_layouts": layouts,
            "self_meld_layout": layouts["self"],
            "discard_piles": {
                seat: {"tiles": []}
                for seat in ("self", "left", "top", "right")
            },
            "quality": {},
        }

    memory = {
        "right:1149": {
            "code": None,
            "codes": ["L6", "L7", "L8"],
            "confidence": 0.66,
            "visible_slots": 3,
            "same_tile": False,
            "type_hint": "chi",
            "confirmed": True,
        },
    }
    exposed = snapshot_with(
        ["face", "face", "face"],
        type_hint="exposed_group_unknown",
    )
    concealed = snapshot_with(
        ["back", "back", "back"],
        type_hint="triplet_unknown",
    )

    assert apply_known_self_melds(exposed, memory) == 1
    assert [
        tile["code"]
        for tile in exposed["meld_pile_layouts"]["right"]
        ["columns"][0]["visible_tiles"]
    ] == ["L6", "L7", "L8"]
    assert apply_known_self_melds(concealed, memory) == 0
    assert not concealed["meld_pile_layouts"]["right"][
        "columns"
    ][0]["visible_tiles"]


def test_known_hand_fills_only_matching_transient_unknown():
    snapshot = {
        "hand": {
            "tiles": [
                {"code": "L1", "confidence": 0.9},
                {"code": "U2", "confidence": 0.9},
            ],
            "top": [],
            "bottom": [],
            "count": 3,
            "recognized_count": 2,
            "unknown_count": 1,
            "count_is_lower_bound": False,
            "positions": {"top": [], "bottom": []},
        },
        "quality": {
            "hand_min_confidence": 0.0,
            "hand_low_confidence": True,
        },
    }
    known = {
        "confirmed": True,
        "tiles": [
            {"code": "L1", "confidence": 0.9},
            {"code": "L3", "confidence": 0.88},
            {"code": "U2", "confidence": 0.9},
        ],
        "top": [],
        "bottom": [
            {"code": "L1", "confidence": 0.9},
            {"code": "L3", "confidence": 0.88},
            {"code": "U2", "confidence": 0.9},
        ],
        "min_confidence": 0.88,
        "avg_confidence": 0.8933,
    }

    assert apply_known_hand(snapshot, known)
    assert snapshot["hand"]["unknown_count"] == 0
    assert snapshot["hand"]["temporal_carried"] is True
    assert [item["code"] for item in snapshot["hand"]["tiles"]] == [
        "L1", "L3", "U2",
    ]
    assert snapshot["quality"]["temporal_hand_identity"] is True

    conflicting = {
        "hand": {
            "tiles": [
                {"code": "L1"},
                {"code": "U4"},
            ],
            "count": 3,
            "unknown_count": 1,
            "count_is_lower_bound": False,
        },
        "quality": {},
    }
    assert not apply_known_hand(conflicting, known)


def test_known_hand_fills_response_overlay_lower_bound_subset():
    snapshot = {
        "actions": {
            "action_bar": True,
            "chi_choice_popup": False,
            "bi_choice_popup": False,
        },
        "hand": {
            "tiles": [
                {"code": "L1", "confidence": 0.9},
                {"code": "U2", "confidence": 0.9},
            ],
            "top": [],
            "bottom": [],
            "count": 2,
            "recognized_count": 2,
            "unknown_count": 0,
            "count_is_lower_bound": True,
            "positions": {"top": [], "bottom": []},
        },
        "quality": {},
    }
    known = {
        "confirmed": True,
        "tiles": [
            {"code": "L1", "confidence": 0.9},
            {"code": "L3", "confidence": 0.88},
            {"code": "U2", "confidence": 0.9},
        ],
        "top": [{"code": "L3", "confidence": 0.88}],
        "bottom": [
            {"code": "L1", "confidence": 0.9},
            {"code": "U2", "confidence": 0.9},
        ],
        "min_confidence": 0.88,
        "avg_confidence": 0.8933,
    }

    assert apply_known_hand(snapshot, known)
    assert snapshot["hand"]["count"] == 3
    assert snapshot["hand"]["recognized_count"] == 3
    assert snapshot["hand"]["count_is_lower_bound"] is False
    assert snapshot["hand"]["temporal_carried"] is True
    assert [item["code"] for item in snapshot["hand"]["tiles"]] == [
        "L1", "L3", "U2",
    ]


def test_known_hand_rejects_lower_bound_without_response_overlay():
    snapshot = {
        "actions": {
            "action_bar": False,
            "chi_choice_popup": False,
            "bi_choice_popup": False,
        },
        "hand": {
            "tiles": [{"code": "L1", "confidence": 0.9}],
            "count": 1,
            "recognized_count": 1,
            "unknown_count": 0,
            "count_is_lower_bound": True,
        },
        "quality": {},
    }
    known = {
        "confirmed": True,
        "tiles": [
            {"code": "L1", "confidence": 0.9},
            {"code": "U2", "confidence": 0.9},
        ],
        "top": [],
        "bottom": [],
        "min_confidence": 0.9,
        "avg_confidence": 0.9,
    }

    assert not apply_known_hand(snapshot, known)


def test_known_hand_fills_discard_guide_pointer_occlusion():
    snapshot = {
        "actions": {
            "action_bar": False,
            "discard_guide": True,
            "chi_choice_popup": False,
            "bi_choice_popup": False,
        },
        "hand": {
            "tiles": [
                {"code": "L1", "confidence": 0.9},
                {"code": "U2", "confidence": 0.9},
            ],
            "count": 3,
            "recognized_count": 2,
            "unknown_count": 1,
            "count_is_lower_bound": True,
        },
        "quality": {},
    }
    known = {
        "confirmed": True,
        "tiles": [
            {"code": "L1", "confidence": 0.9},
            {"code": "L3", "confidence": 0.88},
            {"code": "U2", "confidence": 0.9},
        ],
        "top": [{"code": "L3", "confidence": 0.88}],
        "bottom": [
            {"code": "L1", "confidence": 0.9},
            {"code": "U2", "confidence": 0.9},
        ],
        "min_confidence": 0.88,
        "avg_confidence": 0.8933,
    }

    assert apply_known_hand(snapshot, known)
    assert snapshot["hand"]["unknown_count"] == 0
    assert snapshot["hand"]["count_is_lower_bound"] is False
    assert snapshot["hand"]["temporal_carried"] is True


def test_known_exposed_columns_restore_pointer_hidden_group():
    current_layouts = {
        seat: {"column_count": 0, "columns": []}
        for seat in ("self", "left", "top", "right")
    }
    current_layouts["self"] = {
        "column_count": 1,
        "columns": [{
            "x": 1039,
            "visible_slots": 3,
            "face_count": 3,
            "back_count": 0,
            "type_hint": "chi",
            "slots": [
                {"state": "empty"},
                {"state": "face"},
                {"state": "face"},
                {"state": "face"},
            ],
            "visible_tiles": [
                {"code": "U3", "confidence": 0.99},
                {"code": "U4", "confidence": 0.99},
                {"code": "U5", "confidence": 0.99},
            ],
        }],
    }
    known_column = {
        "x": 1004,
        "visible_slots": 3,
        "face_count": 3,
        "back_count": 0,
        "type_hint": "chi",
        "slots": [
            {"state": "empty"},
            {"state": "face"},
            {"state": "face"},
            {"state": "face"},
        ],
        "visible_tiles": [
            {"code": "U3", "confidence": 0.99},
            {"code": "U1", "confidence": 0.99},
            {"code": "U2", "confidence": 0.99},
        ],
    }
    snapshot = {
        "hand": {
            "tiles": [
                {"code": "L1"},
                {"code": "L2"},
            ],
        },
        "meld_pile_layouts": current_layouts,
        "discard_piles": {
            seat: {"tiles": []}
            for seat in ("self", "left", "top", "right")
        },
        "quality": {},
    }

    applied = apply_known_self_columns(
        snapshot,
        {
            "1004": {
                "confirmed": True,
                "hand_signature": ("L1", "L2"),
                "column": known_column,
            },
        },
    )

    assert applied == 1
    assert snapshot["meld_pile_layouts"]["self"]["column_count"] == 2
    assert snapshot["quality"]["temporal_meld_columns"] == 1
    assert snapshot["strategy_signals"]["visible_public_counts"] == {
        "U1": 1,
        "U2": 1,
        "U3": 2,
        "U4": 1,
        "U5": 1,
    }


def test_confirmed_claim_overrides_wrong_vertical_meld_ocr():
    layouts = {
        seat: {"column_count": 0, "columns": []}
        for seat in ("self", "left", "top", "right")
    }
    layouts["self"] = {
        "column_count": 2,
        "columns": [
            {
                "x": 1004,
                "visible_slots": 3,
                "face_count": 3,
                "back_count": 0,
                "type_hint": "chi",
                "visible_tiles": [
                    {"code": "L8", "confidence": 0.95},
                    {"code": "L9", "confidence": 0.95},
                    {"code": "L10", "confidence": 0.95},
                ],
                "slots": [{"state": "face"}] * 3,
            },
            {
                "x": 1039,
                "visible_slots": 3,
                "face_count": 3,
                "back_count": 0,
                "type_hint": "peng",
                "visible_tiles": [
                    {"code": "U5", "confidence": 0.78},
                    {"code": "U5", "confidence": 0.80},
                    {"code": "U5", "confidence": 0.99},
                ],
                "slots": [{"state": "face"}] * 3,
            },
        ],
    }
    snapshot = {
        "meld_pile_layouts": layouts,
        "discard_piles": {
            seat: {"tiles": []}
            for seat in ("self", "left", "top", "right")
        },
        "quality": {},
    }

    applied = apply_confirmed_self_claims(
        snapshot,
        {
            "1": {
                "confirmed": True,
                "action": "chi",
                "meld_type": "chi_jvhua",
                "codes": ["L5", "L5", "U5"],
            },
        },
    )

    column = snapshot["meld_pile_layouts"]["self"]["columns"][1]
    assert applied == 1
    assert [tile["code"] for tile in column["visible_tiles"]] == [
        "L5", "L5", "U5",
    ]
    assert column["type_hint"] == "chi"
    assert column["identity_source"] == "confirmed_claim"
    assert snapshot["strategy_signals"]["visible_public_counts"] == {
        "L5": 2,
        "L8": 1,
        "L9": 1,
        "L10": 1,
        "U5": 1,
    }

    column["visible_slots"] = 4
    column["group_size"] = 4
    column["type_hint"] = "quad_unknown"
    column["face_count"] = 2
    column["back_count"] = 1
    column["slots"] = [
        {"state": "back", "y": 505},
        {"state": "occluded", "y": 540},
        {"state": "face", "y": 575},
        {"state": "face", "y": 610},
    ]
    column["visible_tiles"] = []
    assert apply_confirmed_self_claims(
        snapshot,
        {
            "1": {
                "confirmed": True,
                "action": "chi",
                "meld_type": "chi_jvhua",
                "codes": ["L5", "L5", "U5"],
            },
        },
    ) == 1
    assert column["visible_slots"] == 3
    assert column["group_size"] == 3
    assert column["face_count"] == 3
    assert column["back_count"] == 0
    assert [slot["state"] for slot in column["slots"]] == [
        "face", "face", "face",
    ]
    assert column["structure_source"] == (
        "confirmed_claim_occlusion_recovery"
    )
    assert column["structure_recovered_from_occlusion"] is True
    assert column["occluded_visual_structure"] == {
        "visible_slots": 4,
        "group_size": 4,
        "type_hint": "quad_unknown",
        "back_count": 1,
        "face_count": 2,
        "slot_states": ["back", "occluded", "face", "face"],
    }
    assert column["same_tile_group"] is False
    assert snapshot["strategy_signals"]["visible_public_counts"] == {
        "L5": 2,
        "L8": 1,
        "L9": 1,
        "L10": 1,
        "U5": 1,
    }


def test_confirmed_peng_rejects_occluded_false_fourth_slot():
    layouts = {
        seat: {"column_count": 0, "columns": []}
        for seat in ("self", "left", "top", "right")
    }
    layouts["self"] = {
        "column_count": 1,
        "columns": [{
            "key": "1004",
            "x": 1004,
            "visible_slots": 4,
            "group_size": 4,
            "face_count": 2,
            "back_count": 1,
            "type_hint": "quad_unknown",
            "same_tile_group": False,
            "visible_tiles": [],
            "slots": [
                {"state": "back", "y": 505},
                {"state": "occluded", "y": 540},
                {"state": "face", "y": 575},
                {"state": "face", "y": 610},
            ],
        }],
    }
    snapshot = {
        "meld_pile_layouts": layouts,
        "discard_piles": {
            seat: {"tiles": []}
            for seat in ("self", "left", "top", "right")
        },
        "quality": {},
    }

    assert apply_confirmed_self_claims(
        snapshot,
        {
            "0": {
                "confirmed": True,
                "action": "peng",
                "meld_type": None,
                "codes": ["L6", "L6", "L6"],
            },
        },
    ) == 1

    column = snapshot["meld_pile_layouts"]["self"]["columns"][0]
    assert column["visible_slots"] == 3
    assert column["group_size"] == 3
    assert column["type_hint"] == "peng"
    assert column["same_tile_group"] is True
    assert column["identity_source"] == "confirmed_claim"
    assert [tile["code"] for tile in column["visible_tiles"]] == [
        "L6", "L6", "L6",
    ]
    assert snapshot["strategy_signals"]["visible_public_counts"] == {
        "L6": 3,
    }


def _action_snapshot(**actions):
    defaults = {
        "room_released": False,
        "final_score": False,
        "game_table": True,
        "submit_selected": False,
        "discard_guide": False,
        "hu_button": False,
        "action_bar": False,
        "ready": False,
        "confirm_button": False,
        "round_reveal_confirm": False,
        "chi_choice_popup": False,
        "bi_choice_popup": False,
    }
    defaults.update(actions)
    return {"actions": defaults}


def test_chi_choice_is_exposed_as_a_coordinate_action(monkeypatch):
    snapshot = _action_snapshot(chi_choice_popup=True)
    snapshot.update({
        "hand": {
            "top": [],
            "bottom": [],
            "count": 0,
            "positions": {"top": [], "bottom": []},
        },
        "quality": {"hand_top_occluded": True},
        "meld_pile_layouts": {"self": {"columns": []}},
        "chi_choice": {"options": [{"index": 0, "point": [597, 410]}]},
    })
    monkeypatch.setattr(
        "tools.build_validation_state.evaluate_chi_choice_options",
        lambda *_args: {
            "status": "recommendation",
            "point": [597, 410],
            "selected_index": 0,
            "reason": "test",
        },
    )

    decision = _recommend_action(snapshot, None, {}, "V1-4", None)

    assert decision["action"] == "choose_chi_option"
    assert decision["point"] == [597, 410]


def test_chi_choice_recovers_offered_tile_from_pending_claim():
    snapshot = _action_snapshot(chi_choice_popup=True)
    snapshot.update({
        "hand": {
            "top": [],
            "bottom": [
                {"code": code, "confidence": 0.9}
                for code in ("U2", "U4", "U5", "U5", "U8")
            ],
            "count": 5,
            "positions": {"top": [], "bottom": []},
        },
        "quality": {"hand_top_occluded": True},
        "meld_pile_layouts": {"self": {"columns": []}},
        "chi_choice": {
            "options": [
                {
                    "index": 0,
                    "point": [597, 410],
                    "tiles": [
                        {"code": "?", "confidence": 0.0},
                        {"code": "U4", "confidence": 0.6797},
                        {"code": "U5", "confidence": 0.7419},
                    ],
                },
                {
                    "index": 1,
                    "point": [678, 410],
                    "tiles": [
                        {"code": "?", "confidence": 0.0},
                        {"code": "U2", "confidence": 0.6042},
                        {"code": "U4", "confidence": 0.6599},
                    ],
                },
            ],
        },
    })
    ledger = {
        "phase": "active",
        "self_hand": {
            "confirmed": True,
            "codes": ["U2", "U4", "U5", "U5", "U8"],
        },
        "public_counts": {},
        "health": {"strategy_safe": True},
    }
    pending = {
        "action": "chi",
        "codes": ["U3", "U2", "U4"],
        "consumed_codes": ["U2", "U4"],
    }

    decision = _recommend_action(
        snapshot,
        None,
        {},
        "V1-5",
        None,
        pending_self_claim=pending,
        ledger_snapshot=ledger,
    )

    assert decision["status"] == "recommendation"
    assert decision["action"] == "choose_chi_option"
    assert decision["option_index"] == 1
    assert decision["point"] == [678, 410]
    assert decision["code"] == "U3"
    assert decision["choice_hand_source"] == "round_ledger"
    assert decision["offered_tile_source"] == "pending_self_claim"


def test_chi_choice_maps_occluded_supports_from_unique_legal_assignment():
    snapshot = _action_snapshot(chi_choice_popup=True)
    snapshot.update({
        "hand": {
            "top": [],
            "bottom": [],
            "count": 0,
            "positions": {"top": [], "bottom": []},
        },
        "quality": {"hand_top_occluded": True},
        "meld_pile_layouts": {"self": {"columns": []}},
        "chi_choice": {
            "options": [
                {
                    "index": 0,
                    "point": [597, 410],
                    "tiles": [
                        {"code": "U2", "confidence": 0.7358},
                        {"code": "?", "confidence": 0.7080},
                        {"code": "?", "confidence": 0.6487},
                    ],
                },
                {
                    "index": 1,
                    "point": [678, 410],
                    "tiles": [
                        {"code": "U2", "confidence": 0.7358},
                        {"code": "U1", "confidence": 0.6931},
                        {"code": "?", "confidence": 0.6858},
                    ],
                },
            ],
        },
    })
    ledger = {
        "phase": "active",
        "self_hand": {
            "confirmed": True,
            "codes": [
                "L1", "L1", "L2", "L4", "L5", "L7",
                "U1", "U3", "U4", "U7", "U7",
            ],
        },
        "public_counts": {},
        "health": {"strategy_safe": True},
    }
    pending = {
        "action": "chi",
        "codes": ["U2", "U3", "U4"],
        "consumed_codes": ["U3", "U4"],
    }

    decision = _recommend_action(
        snapshot,
        None,
        {},
        "V1-5",
        None,
        pending_self_claim=pending,
        ledger_snapshot=ledger,
    )

    assert decision["status"] == "recommendation"
    assert decision["action"] == "choose_chi_option"
    assert decision["option_index"] == 0
    assert decision["point"] == [597, 410]
    assert decision["support_tiles"] == ["U3", "U4"]
    assert decision["offered_tile_source"] == "pending_self_claim"


def test_three_option_chi_uses_canonical_order_to_resolve_tied_unknowns():
    snapshot = _action_snapshot(chi_choice_popup=True)
    snapshot.update({
        "hand": {
            "top": [],
            "bottom": [],
            "count": 0,
            "positions": {"top": [], "bottom": []},
        },
        "quality": {"hand_top_occluded": True},
        "meld_pile_layouts": {"self": {"columns": []}},
        "chi_choice": {
            "options": [
                {
                    "index": 0,
                    "point": [557, 410],
                    "tiles": [
                        {"code": "U4", "confidence": 0.7876},
                        {"code": "U5", "confidence": 0.7217},
                        {"code": "?", "confidence": 0.5107},
                    ],
                },
                {
                    "index": 1,
                    "point": [637, 410],
                    "tiles": [
                        {"code": "U4", "confidence": 0.7876},
                        {"code": "?", "confidence": 0.7017},
                        {"code": "U5", "confidence": 0.7278},
                    ],
                },
                {
                    "index": 2,
                    "point": [718, 410],
                    "tiles": [
                        {"code": "U4", "confidence": 0.7876},
                        {"code": "U2", "confidence": 0.6060},
                        {"code": "?", "confidence": 0.6865},
                    ],
                },
            ],
        },
    })
    ledger = {
        "phase": "active",
        "self_hand": {
            "confirmed": True,
            "codes": [
                "L10", "L3", "L4", "L5", "L6", "L6", "L8",
                "U2", "U3", "U5", "U6", "U7", "U8", "U8",
            ],
        },
        "public_counts": {
            "L1": 1, "L2": 1, "L4": 1, "L5": 1, "L8": 1,
            "L9": 1, "U1": 1, "U4": 1, "U7": 1, "U9": 2,
        },
        "health": {"strategy_safe": True},
    }
    pending = {
        "action": "chi",
        "codes": ["U4", "U2", "U3"],
        "consumed_codes": ["U2", "U3"],
    }

    decision = _recommend_action(
        snapshot,
        None,
        {},
        "V1-5",
        None,
        pending_self_claim=pending,
        ledger_snapshot=ledger,
    )

    assert decision["status"] == "recommendation"
    assert decision["action"] == "choose_chi_option"
    assert decision["option_index"] == 2
    assert decision["point"] == [718, 410]
    assert decision["support_tiles"] == ["U2", "U3"]


def test_bi_choice_is_exposed_as_an_upper_coordinate_action(monkeypatch):
    snapshot = _action_snapshot(bi_choice_popup=True)
    snapshot.update({
        "hand": {
            "top": [],
            "bottom": [],
            "count": 0,
            "positions": {"top": [], "bottom": []},
        },
        "quality": {"hand_top_occluded": True},
        "meld_pile_layouts": {"self": {"columns": []}},
        "bi_choice": {"options": [{"index": 0, "point": [590, 150]}]},
    })
    monkeypatch.setattr(
        "tools.build_validation_state.evaluate_bi_choice_options",
        lambda *_args, **_kwargs: {
            "status": "recommendation",
            "point": [590, 150],
            "selected_index": 0,
            "reason": "test",
        },
    )

    decision = _recommend_action(snapshot, None, {}, "V1-4", None)

    assert decision["action"] == "choose_bi_option"
    assert decision["point"] == [590, 150]


def test_bi_choice_uses_event_bound_mandatory_fallback():
    snapshot = _action_snapshot(bi_choice_popup=True)
    snapshot.update({
        "hand": {
            "top": [],
            "bottom": [
                {"code": code, "confidence": 0.9}
                for code in (
                    "L3", "L4", "L5", "U3", "U4", "U5", "U5", "U6",
                )
            ],
            "count": 8,
            "positions": {"top": [], "bottom": []},
        },
        "quality": {"hand_top_occluded": True},
        "meld_pile_layouts": {"self": {"columns": []}},
        "bi_choice": {
            "options": [
                {
                    "index": 0,
                    "point": [590, 150],
                    "bbox": {"x": 566, "y": 75, "w": 49, "h": 145},
                    "tiles": [
                        {"code": "U5", "confidence": 0.84},
                        {"code": "U4", "confidence": 0.67},
                        {"code": "?", "confidence": 0.53},
                    ],
                },
                {
                    "index": 1,
                    "point": [693, 150],
                    "bbox": {"x": 669, "y": 75, "w": 49, "h": 145},
                    "tiles": [
                        {"code": "U5", "confidence": 0.84},
                        {"code": "?", "confidence": 0.69},
                        {"code": "U4", "confidence": 0.67},
                    ],
                },
            ],
        },
    })
    pending = {
        "action": "chi",
        "codes": ["U5", "L5", "U5"],
        "consumed_codes": ["L5", "U5"],
    }

    decision = _recommend_action(
        snapshot,
        None,
        {},
        "V1-5",
        None,
        pending_self_claim=pending,
        ledger_snapshot={"public_counts": {}},
    )

    assert decision["status"] == "recommendation"
    assert decision["action"] == "choose_bi_option"
    assert decision["point"] == [590, 150]
    assert decision["bi_choice_decision"]["selection_policy"] == (
        "mandatory_client_validated_bi_fallback"
    )


def test_lower_chi_selector_is_suppressed_after_bi_was_observed():
    decision = _recommend_action(
        _action_snapshot(chi_choice_popup=True),
        None,
        {},
        "V1-5",
        None,
        pending_self_claim={
            "action": "chi",
            "codes": ["U5", "L5", "U5"],
            "bi_choice_seen": True,
        },
    )

    assert decision["status"] == "needs_review"
    assert decision["action"] is None
    assert decision["choice_lifecycle_guard"] == (
        "bi_seen_lower_selector_suppressed"
    )


def test_selected_discard_recommends_submit_before_reranking():
    decision = _recommend_action(
        _action_snapshot(submit_selected=True, discard_guide=True),
        None,
        {},
        "V1-4",
        None,
    )

    assert decision["action"] == "submit"


def test_round_controls_are_exposed_as_panel_actions():
    ready = _recommend_action(
        _action_snapshot(ready=True), None, {}, "V1-4", None,
    )
    confirm = _recommend_action(
        _action_snapshot(confirm_button=True), None, {}, "V1-4", None,
    )

    assert ready["action"] == "ready"
    assert confirm["action"] == "confirm"


def test_wufu_baojing_is_exposed_as_explicit_confirmation():
    decision = _recommend_action(
        _action_snapshot(game_table=False, baojing_confirm=True),
        None,
        {},
        "V1-7",
        None,
    )

    assert decision["status"] == "recommendation"
    assert decision["action"] == "confirm_baojing"


def test_round_controls_do_not_require_blue_table_background():
    confirm = _recommend_action(
        _action_snapshot(game_table=False, confirm_button=True),
        None,
        {},
        "V1-4",
        None,
    )

    assert confirm["status"] == "recommendation"
    assert confirm["action"] == "confirm"


def test_final_score_recommends_return_to_lobby():
    decision = _recommend_action(
        _action_snapshot(game_table=False, final_score=True),
        None,
        {},
        "V1-4",
        None,
    )

    assert decision["status"] == "recommendation"
    assert decision["action"] == "final_back"


def test_pregame_room_suppresses_false_system_settings_back():
    decision = _recommend_action(
        _action_snapshot(
            game_table=True,
            pregame_room=True,
            system_settings=True,
        ),
        None,
        {},
        "V1-4",
        None,
    )

    assert decision["action"] != "back"


def test_player_info_popup_recommends_close_before_table_check():
    decision = _recommend_action(
        _action_snapshot(game_table=False, player_info_popup=True),
        None,
        {},
        "V1-4",
        None,
    )

    assert decision["status"] == "recommendation"
    assert decision["action"] == "close_player_info"


def test_startup_popups_are_exposed_as_panel_actions():
    guidance = _recommend_action(
        _action_snapshot(game_table=False, permission_guidance=True),
        None, {}, "V1-4", None,
    )
    announcement = _recommend_action(
        _action_snapshot(game_table=False, announcement_popup=True),
        None, {}, "V1-4", None,
    )
    promotion = _recommend_action(
        _action_snapshot(game_table=False, promotion_popup=True),
        None, {}, "V1-4", None,
    )
    room_error = _recommend_action(
        _action_snapshot(game_table=False, room_not_found_popup=True),
        None, {}, "V1-4", None,
    )

    assert guidance["action"] == "confirm_permission_guidance"
    assert announcement["action"] == "close_announcement"
    assert promotion["action"] == "close_promotion"
    assert room_error["action"] == "confirm_room_error"


def test_uncertain_claim_recommends_conservative_pass():
    snapshot = _action_snapshot(action_bar=True, chi_button=True)
    snapshot.update({
        "response_offered_tile": {
            "visible": True,
            "code": "L3",
            "confidence": 0.9,
        },
        "hand": {
            "top": [{"code": "?", "confidence": 0.0}],
            "bottom": [],
            "count": 1,
            "positions": {"top": [], "bottom": []},
        },
        "quality": {"hand_top_occluded": True},
        "meld_pile_layouts": {"self": {"columns": []}},
    })

    decision = _recommend_action(snapshot, None, {}, "V1-4", None)

    assert decision["status"] == "recommendation"
    assert decision["action"] == "pass"
    assert decision["confidence"] == "conservative_fallback"


def test_claim_archives_exact_response_input_contract(monkeypatch):
    hand_codes = [
        "L1", "L2", "L3", "L4", "L5", "L6", "L7",
        "U1", "U2", "U3", "U4", "U5", "U6", "U7",
    ]
    snapshot = _action_snapshot(action_bar=True, chi_button=True)
    snapshot.update({
        "response_offered_tile": {
            "visible": True,
            "code": "L3",
            "confidence": 0.95,
        },
        "hand": {
            "top": [],
            "bottom": [
                {"code": code, "confidence": 1.0}
                for code in hand_codes
            ],
            "count": len(hand_codes),
            "positions": {"top": [], "bottom": []},
        },
        "quality": {"hand_top_occluded": False},
        "meld_pile_layouts": {
            "self": {
                "columns": [{"type_hint": "peng"}],
            },
        },
        "strategy_signals": {
            "pao_danger_tiles": ["U9"],
            "visible_discard_counts": {"L8": 2},
        },
    })
    monkeypatch.setattr(
        "tools.build_validation_state.choose_chi_response_state",
        lambda *_args, **_kwargs: {
            "take": True,
            "offered_tile": "L3",
        },
    )

    decision = _recommend_action(
        snapshot,
        None,
        {},
        "V1-5",
        None,
        ledger_snapshot={"public_counts": {"U4": 2}},
    )

    assert decision["response_input_contract"] == {
        "schema": "mayou.response-input.v1",
        "hand_codes": hand_codes,
        "offered_code": "L3",
        "meld_types": ["peng"],
        "visible_public_counts": {"U4": 2},
        "pao_danger_codes": ["U9"],
        "visible_discard_counts": {"L8": 2},
    }


def test_visible_unknown_response_tile_recommends_conservative_pass():
    snapshot = _action_snapshot(
        action_bar=True,
        chi_button=True,
        pass_button=True,
    )
    snapshot.update({
        "response_offered_tile": {
            "visible": True,
            "code": "?",
            "confidence": 0.0,
        },
        "hand": {
            "top": [{"code": "L1", "confidence": 0.9}] * 5,
            "bottom": [{"code": "U1", "confidence": 0.9}] * 9,
            "count": 14,
            "positions": {"top": [], "bottom": []},
        },
        "quality": {"hand_top_occluded": False},
        "meld_pile_layouts": {"self": {"columns": []}},
    })

    decision = _recommend_action(snapshot, None, {}, "V1-5", "?")

    assert decision["status"] == "recommendation"
    assert decision["action"] == "pass"
    assert decision["confidence"] == "conservative_fallback"
    assert decision["offered_tile_resolution"] == {
        "code": None,
        "source": "unresolved_response_overlay",
        "audited_code": None,
        "visual_code": "?",
        "visual_confidence": 0.0,
        "visual_disagrees": False,
    }
    assert "visible but unreadable" in decision["reason"]


def test_ambiguous_response_case_overrides_matching_audited_alias():
    snapshot = _action_snapshot(
        action_bar=True,
        chi_button=True,
        pass_button=True,
    )
    snapshot.update({
        "response_offered_tile": {
            "visible": True,
            "code": None,
            "best_code": "U5",
            "confidence": 0.8721,
            "runner_up_code": "L5",
            "runner_up_confidence": 0.8599,
            "margin": 0.0122,
            "ambiguous": True,
            "candidates": [
                {"code": "U5", "confidence": 0.8721},
                {"code": "L5", "confidence": 0.8599},
            ],
        },
        "hand": {
            "top": [],
            "bottom": [],
            "count": 0,
            "positions": {"top": [], "bottom": []},
        },
        "quality": {"hand_top_occluded": False},
        "meld_pile_layouts": {"self": {"columns": []}},
    })

    decision = _recommend_action(snapshot, None, {}, "V1-5", "U5")

    assert decision["status"] == "recommendation"
    assert decision["action"] == "pass"
    assert decision["confidence"] == "conservative_fallback"
    assert decision["offered_tile_resolution"] == {
        "code": None,
        "source": "ambiguous_response_overlay",
        "audited_code": "U5",
        "visual_code": "U5",
        "visual_confidence": 0.8721,
        "visual_disagrees": False,
        "visual_ambiguous": True,
        "visual_candidates": [
            {"code": "U5", "confidence": 0.8721},
            {"code": "L5", "confidence": 0.8599},
        ],
    }


def test_claim_uses_audited_discard_when_response_overlay_is_not_visible():
    snapshot = _action_snapshot(action_bar=True, chi_button=True)
    snapshot.update({
        "response_offered_tile": {
            "visible": False,
            "code": None,
            "confidence": 0.0,
        },
        "hand": {
            "top": [],
            "bottom": [],
            "count": 0,
            "positions": {"top": [], "bottom": []},
        },
        "quality": {"hand_top_occluded": False},
        "meld_pile_layouts": {"self": {"columns": []}},
    })

    decision = _recommend_action(snapshot, None, {}, "V1-4", "L6")

    assert decision["status"] == "recommendation"
    assert decision["action"] == "pass"
    assert decision["offered_tile_resolution"]["code"] == "L6"
    assert decision["offered_tile_resolution"]["source"] == "audited_discard"
    assert decision["offered_tile_resolution"]["audited_code"] == "L6"


def test_response_overlay_rank_guards_a_misread_audited_discard():
    snapshot = _action_snapshot(action_bar=True, chi_button=True)
    snapshot.update({
        "response_offered_tile": {
            "visible": True,
            "code": "U2",
            "confidence": 0.95,
        },
        "hand": {
            "top": [],
            "bottom": [],
            "count": 0,
            "positions": {"top": [], "bottom": []},
        },
        "quality": {"hand_top_occluded": False},
        "meld_pile_layouts": {"self": {"columns": []}},
    })

    decision = _recommend_action(snapshot, None, {}, "V1-4", "U3")

    assert decision["offered_tile_resolution"] == {
        "code": "U2",
        "source": "response_overlay_rank_guard",
        "audited_code": "U3",
        "visual_code": "U2",
        "visual_confidence": 0.95,
        "visual_disagrees": True,
    }


def test_response_case_conflict_passes_before_input_contract_is_frozen():
    snapshot = _action_snapshot(
        action_bar=True,
        chi_button=True,
        pass_button=True,
    )
    snapshot.update({
        "response_offered_tile": {
            "visible": True,
            "code": "U8",
            "confidence": 0.95,
            "ambiguous": False,
        },
        "hand": {
            "top": [],
            "bottom": [],
            "count": 0,
            "positions": {"top": [], "bottom": []},
        },
        "quality": {"hand_top_occluded": False},
        "meld_pile_layouts": {"self": {"columns": []}},
    })

    decision = _recommend_action(snapshot, None, {}, "V1-5", "L8")

    assert decision["action"] == "pass"
    assert decision["confidence"] == "conservative_fallback"
    assert "response_input_contract" not in decision
    assert decision["offered_tile_resolution"] == {
        "code": None,
        "source": "response_tile_case_conflict",
        "audited_code": "L8",
        "visual_code": "U8",
        "visual_confidence": 0.95,
        "visual_disagrees": True,
        "case_conflict": True,
    }


def test_strict_discard_uses_full_ev_primary_point(monkeypatch):
    snapshot = _action_snapshot(discard_guide=True)
    snapshot.update({
        "hand": {
            "top": [],
            "bottom": [
                {"code": "L1", "confidence": 0.9},
                {"code": "L2", "confidence": 0.95},
            ],
            "count": 2,
            "positions": {
                "top": [],
                "bottom": [
                    {
                        "x": 200,
                        "y": 620,
                        "w": 80,
                        "h": 90,
                        "position_key": "bottom:200",
                        "recognition": {
                            "best_code": "L1",
                            "runner_up_code": "L7",
                            "runner_up_confidence": 0.4,
                            "margin": 0.5,
                            "ambiguous": False,
                        },
                    },
                    {
                        "x": 280,
                        "y": 620,
                        "w": 80,
                        "h": 90,
                        "position_key": "bottom:280",
                        "recognition": {
                            "best_code": "L2",
                            "runner_up_code": "L7",
                            "runner_up_confidence": 0.35,
                            "margin": 0.6,
                            "ambiguous": False,
                        },
                    },
                ],
            },
        },
        "quality": {"hand_top_occluded": False},
        "meld_pile_layouts": {"self": {"columns": []}},
        "discard_piles": {},
    })
    monkeypatch.setattr(
        "tools.build_validation_state.choose_strategy_discard_state",
        lambda *_args, **_kwargs: {
            "status": "recommendation",
            "strategy_ready": True,
            "code": "L1",
            "point": (240, 665),
            "hand_quality": {"strategy_ready": True, "threshold": 0.65},
            "ranked_options": [
                {"code": "L1", "shanten_after": 2},
                {"code": "L2", "shanten_after": 1},
            ],
        },
    )
    captured = {}
    monkeypatch.setattr(
        "tools.build_validation_state.recommend_live_discard",
        lambda *_args, **kwargs: (
            captured.update(kwargs)
            or {
                "best_code": "L2",
                "simulations": kwargs["simulations"],
                "candidate_count_evaluated": 2,
            }
        ),
    )

    decision = _recommend_action(
        snapshot,
        None,
        {"viewers": {"V1-4": {"pao_danger_tiles": []}}},
        "V1-4",
        None,
        include_full_strategy=True,
    )

    assert decision["action"] == "discard"
    assert decision["code"] == "L2"
    assert decision["point"] == (320, 665)
    assert decision["decision_mode"] == "strict_full_ev"
    assert decision["selected_tile_evidence"] == {
        "position_key": "bottom:280",
        "point": (320, 665),
        "code": "L2",
        "confidence": 0.95,
        "best_code": "L2",
        "runner_up_code": "L7",
        "runner_up_confidence": 0.35,
        "margin": 0.6,
        "ambiguous": False,
    }
    assert decision["strategy"]["selection_policy"] == (
        "strict_shanten_guarded_full_ev"
    )
    assert decision["strategy"]["full"]["simulations"] == 120
    assert decision["strategy"]["candidate_evaluation"] == {
        "mode": "all_clickable_candidates",
        "candidate_codes": ["L1", "L2"],
        "candidate_count_before": 2,
        "candidate_count_evaluated": 2,
    }
    assert captured["candidate_codes"] == ["L1", "L2"]
