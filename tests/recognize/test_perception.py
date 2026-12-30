from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

import src.recognize.perception as perception
from src.recognize.hand_reader import MatchResult
from src.recognize.perception import (
    _resolve_face_up_quad,
    _resolve_legal_exposed_group,
    _yellow_pixels,
    action_snapshot,
    classify_screen,
    detect_actions,
    detect_chi_choice_options,
    detect_response_offered_tile,
    detect_discard_piles,
    detect_meld_pile_layouts,
    detect_self_meld_layout,
    has_create_room_success,
    has_android_home_screen,
    has_claim_animation,
    has_bi_choice_popup,
    has_baojing_confirm,
    has_chi_choice_popup,
    has_beans_popup,
    has_discard_guide,
    has_dealing_screen,
    has_invite_popup,
    has_game_table,
    has_lobby_page,
    has_game_selector_page,
    has_friend_room_page,
    has_final_score_page,
    has_android_system_page,
    has_permission_guidance_popup,
    has_player_info_popup,
    has_promotion_popup,
    has_room_settings_page,
    has_round_settlement_page,
    has_round_reveal_confirm,
    has_room_number_input,
    has_room_not_found_popup,
    has_room_released_notice,
    has_ready_button,
    has_update_prompt,
    pile_strategy_signals,
    snapshot_frame,
    temporal_legal_exposed_group_candidate,
)

ROOT = Path(__file__).resolve().parents[2]


def _glyph_result(code: str, score: float) -> MatchResult:
    return MatchResult(
        code=code,
        score=score,
        runner_up_code="L1",
        runner_up_score=max(0.0, score - 0.1),
        margin=0.1,
        ambiguous=False,
        context="public_small",
        candidates=((code, score),),
    )


def test_legal_exposed_group_beam_can_use_runner_up_glyph() -> None:
    resolved = _resolve_legal_exposed_group([
        {
            "candidates": [
                {"code": "L1", "confidence": 0.68},
                {"code": "L6", "confidence": 0.64},
            ],
        },
        {
            "candidates": [
                {"code": "L7", "confidence": 0.66},
                {"code": "U4", "confidence": 0.50},
            ],
        },
        {
            "candidates": [
                {"code": "L8", "confidence": 0.67},
                {"code": "L9", "confidence": 0.49},
            ],
        },
    ])

    assert resolved is not None
    assert resolved["codes"] == ["L6", "L7", "L8"]
    assert resolved["source"] == "legal_candidate_beam"


def test_legal_exposed_group_beam_rejects_near_tied_legal_groups() -> None:
    resolved = _resolve_legal_exposed_group([
        {
            "candidates": [
                {"code": "L1", "confidence": 0.68},
                {"code": "L2", "confidence": 0.67},
            ],
        },
        {
            "candidates": [
                {"code": "L2", "confidence": 0.68},
                {"code": "L3", "confidence": 0.67},
            ],
        },
        {
            "candidates": [
                {"code": "L3", "confidence": 0.68},
                {"code": "L4", "confidence": 0.67},
            ],
        },
    ])

    assert resolved is None


def test_legal_exposed_group_rejects_legality_without_visual_support() -> None:
    resolved = _resolve_legal_exposed_group([
        {
            "candidates": [
                {"code": "L8", "confidence": 0.7983},
                {"code": "L3", "confidence": 0.7905},
                {"code": "U9", "confidence": 0.7822},
            ],
        },
        {
            "candidates": [
                {"code": "L1", "confidence": 0.9165},
                {"code": "L8", "confidence": 0.8064},
                {"code": "U9", "confidence": 0.7493},
            ],
        },
        {
            "candidates": [
                {"code": "U1", "confidence": 0.6790},
                {"code": "U9", "confidence": 0.5962},
                {"code": "L3", "confidence": 0.5952},
            ],
        },
    ])

    assert resolved is None


def test_legal_exposed_group_accepts_three_clear_visual_top_choices() -> None:
    resolved = _resolve_legal_exposed_group([
        {
            "code": "L3",
            "confidence": 0.9062,
            "margin": 0.2244,
            "ambiguous": False,
            "candidates": [
                {"code": "L3", "confidence": 0.9062},
                {"code": "L5", "confidence": 0.6819},
                {"code": "L8", "confidence": 0.6614},
            ],
        },
        {
            "code": "L3",
            "confidence": 0.8772,
            "margin": 0.1748,
            "ambiguous": False,
            "candidates": [
                {"code": "L3", "confidence": 0.8772},
                {"code": "L5", "confidence": 0.7024},
                {"code": "L8", "confidence": 0.6497},
            ],
        },
        {
            "code": "U3",
            "confidence": 0.6711,
            "margin": 0.0742,
            "ambiguous": False,
            "candidates": [
                {"code": "U3", "confidence": 0.6711},
                {"code": "L3", "confidence": 0.5969},
                {"code": "L5", "confidence": 0.5774},
            ],
        },
    ])

    assert resolved is not None
    assert resolved["codes"] == ["L3", "L3", "U3"]
    assert resolved["clear_top_choice"] is True


def test_temporal_legal_group_keeps_gate_but_requires_confirmation() -> None:
    candidates = [
        {"candidates": [{"code": "L6", "confidence": 0.64}]},
        {"candidates": [{"code": "L7", "confidence": 0.63}]},
        {
            "candidates": [
                {"code": "L8", "confidence": 0.62},
                {"code": "L9", "confidence": 0.61},
            ],
        },
    ]

    resolved = temporal_legal_exposed_group_candidate(candidates)

    assert resolved is not None
    assert resolved["codes"] == ["L6", "L7", "L8"]
    assert resolved["confirmation_hits_required"] == 3


def test_face_up_quad_requires_three_consistent_clear_glyphs() -> None:
    resolved = _resolve_face_up_quad([
        {"code": "U4", "confidence": 0.72, "margin": 0.08},
        {"code": "U4", "confidence": 0.71, "margin": 0.07},
        {"code": "U4", "confidence": 0.70, "margin": 0.06},
        {"code": "U4", "confidence": 0.69, "margin": 0.05},
    ])
    conflict = _resolve_face_up_quad([
        {"code": "U4", "confidence": 0.72, "margin": 0.08},
        {"code": "U4", "confidence": 0.71, "margin": 0.07},
        {"code": "U7", "confidence": 0.70, "margin": 0.06},
    ])

    assert resolved is not None
    assert resolved["codes"] == ["U4"] * 4
    assert conflict is None


def test_chi_choice_popup_is_an_actionable_claim_state(tmp_path):
    img = np.full((720, 1280, 3), (145, 95, 55), dtype=np.uint8)
    img[225:295, 740:805] = (20, 190, 40)
    img[338:485, 573:622] = 235
    img[338:485, 654:703] = 235

    assert has_chi_choice_popup(img) is True
    actions = detect_actions(img)
    assert actions.chi_choice_popup is True
    assert actions.discard_guide is False
    assert classify_screen(actions, 10) == "chi_choice"
    frame = tmp_path / "chi-choice.png"
    assert cv2.imwrite(str(frame), img)
    assert action_snapshot(frame)["urgency"] == "claim_choice"


def test_real_three_option_chi_selector_reads_all_support_tiles():
    image = cv2.imread(str(
        ROOT
        / "tests"
        / "cv_fixtures"
        / "20260728-recognition"
        / "chi-choice-u4-three-options.png"
    ))

    assert image is not None
    choice = detect_chi_choice_options(
        image,
        offered_code="U4",
        offered_confidence=0.7876,
    )

    assert choice["option_count"] == 3
    assert [
        [tile["code"] for tile in option["tiles"]]
        for option in choice["options"]
    ] == [
        ["U4", "U5", "U6"],
        ["U4", "U3", "U5"],
        ["U4", "U2", "U3"],
    ]


def test_real_four_option_chi_selector_rejects_false_response_override():
    image = cv2.imread(str(
        ROOT
        / "tests"
        / "cv_fixtures"
        / "20260728-recognition"
        / "round7-four-option-chi-l8.png"
    ))

    assert image is not None
    response = detect_response_offered_tile(image)
    assert response["visible"] is False
    assert response["code"] is None
    assert response["border_pixels"] == 0
    assert response["cyan_border_pixels"] < 3000

    choice = detect_chi_choice_options(
        image,
        offered_code="L10",
        offered_confidence=0.7722,
    )

    assert choice["offered_code"] == "L8"
    assert [
        [tile["code"] for tile in option["tiles"]]
        for option in choice["options"]
    ] == [
        ["L8", "L9", "L10"],
        ["L8", "L7", "L9"],
        ["L8", "L8", "U8"],
        ["L8", "U8", "U8"],
    ]
    conflict = choice["offered_code_conflict"]
    assert conflict["external_code"] == "L10"
    assert conflict["external_confidence"] == 0.7722
    assert conflict["slot_consensus_code"] == "L8"
    assert conflict["minimum_slot_confidence"] >= 0.90


def test_real_cyan_response_border_exposes_the_offered_tile():
    image = cv2.imread(str(
        ROOT
        / "tests"
        / "cv_fixtures"
        / "20260728-recognition"
        / "response-u10-cyan-border.png"
    ))

    assert image is not None
    response = detect_response_offered_tile(image)

    assert response["visible"] is True
    assert response["code"] == "U10"
    assert response["seat"] == "left"
    assert response["confidence"] >= 0.80
    assert response["border_pixels"] == 0
    assert response["cyan_border_pixels"] >= 6000


def test_response_small_five_uses_the_lower_five_template_family():
    rotated_cell = cv2.imread(str(
        ROOT
        / "tests"
        / "cv_fixtures"
        / "20260728-recognition"
        / "response-l5-black-case-tie.png"
    ))

    assert rotated_cell is not None
    image = np.zeros((720, 1280, 3), dtype=np.uint8)
    image[370:475, 500:780] = (20, 180, 230)
    image[385:460, 530:620] = cv2.rotate(
        rotated_cell,
        cv2.ROTATE_90_COUNTERCLOCKWISE,
    )
    detected = detect_response_offered_tile(image)

    assert detected["visible"] is True
    assert detected["code"] == "L5"
    assert detected["best_code"] == "L5"
    assert detected["runner_up_code"] != "U5"
    assert detected["confidence"] >= 0.85
    assert detected["margin"] >= 0.05
    assert detected["ambiguous"] is False


def test_real_response_case_near_tie_is_not_accepted_as_lower_eight():
    image = cv2.imread(str(
        ROOT
        / "tests"
        / "cv_fixtures"
        / "20260804-response-contract"
        / "room762497-v1-5-response-u8.png"
    ))

    assert image is not None
    detected = detect_response_offered_tile(image)

    assert detected["visible"] is True
    assert detected["code"] is None
    assert detected["best_code"] == "L8"
    assert detected["margin"] < 0.03
    assert detected["ambiguous"] is True


def test_bi_choice_popup_has_priority_over_the_lower_chi_selector(tmp_path):
    img = np.full((720, 1280, 3), (145, 95, 55), dtype=np.uint8)
    img[15:65, 760:810] = (20, 190, 40)
    img[75:220, 566:615] = 235
    img[75:220, 669:718] = 235
    img[225:295, 740:805] = (20, 190, 40)
    img[338:485, 573:622] = 235

    assert has_bi_choice_popup(img) is True
    actions = detect_actions(img)
    assert actions.bi_choice_popup is True
    assert actions.chi_choice_popup is False
    assert classify_screen(actions, 10) == "bi_choice"
    frame = tmp_path / "bi-choice.png"
    assert cv2.imwrite(str(frame), img)
    snapshot = action_snapshot(frame)
    assert snapshot["urgency"] == "bi_choice"
    assert snapshot["active_actions"] == ["bi_choice_popup"]


def test_bi_choice_popup_tolerates_h264_close_button_pixel_drift():
    img = np.full((720, 1280, 3), (145, 95, 55), dtype=np.uint8)
    close_button = img[0:80, 725:880]
    close_button[:5, :] = (20, 190, 40)
    close_button[5, :124] = (20, 190, 40)
    img[75:220, 618:667] = 235
    img[225:295, 740:805] = (20, 190, 40)
    img[338:485, 573:622] = 235
    img[338:485, 654:703] = 235

    assert perception._green_pixels(close_button) == 899
    assert has_bi_choice_popup(img) is True
    actions = detect_actions(img)
    assert actions.bi_choice_popup is True
    assert actions.chi_choice_popup is False


def test_real_stacked_bi_selector_allows_right_shifted_close_button():
    image = cv2.imread(str(
        ROOT
        / "tests"
        / "cv_fixtures"
        / "20260731-recognition"
        / "stacked-bi-selector-shifted-close-button.png"
    ))

    assert image is not None
    assert perception._green_pixels(image[0:80, 725:880]) == 710
    assert perception._green_pixels(image[0:90, 725:930]) == 1574
    assert has_bi_choice_popup(image) is True
    actions = detect_actions(image)
    assert actions.bi_choice_popup is True
    assert actions.chi_choice_popup is False
    assert classify_screen(actions, 10) == "bi_choice"


def test_shifted_close_button_still_requires_upper_option_geometry():
    image = cv2.imread(str(
        ROOT
        / "tests"
        / "cv_fixtures"
        / "20260731-recognition"
        / "stacked-bi-selector-shifted-close-button.png"
    ))

    assert image is not None
    image[73:228, 450:830] = 0
    assert perception._green_pixels(image[0:90, 725:930]) >= 880
    assert has_bi_choice_popup(image) is False


def test_response_tile_waits_for_the_yellow_card_border():
    img = np.full((720, 1280, 3), (145, 95, 55), dtype=np.uint8)
    assert detect_response_offered_tile(img)["visible"] is False

    img[375:470, 515:640] = (20, 180, 230)
    img[385:460, 530:620] = 235
    detected = detect_response_offered_tile(img)
    assert detected["visible"] is True
    assert detected["border_pixels"] > 1200


def test_cloud_phone_android_home_is_navigation(tmp_path):
    img = np.full((1280, 720, 3), (150, 130, 205), dtype=np.uint8)

    assert has_android_home_screen(img) is True
    actions = detect_actions(img)
    assert actions.android_home is True
    assert classify_screen(actions, 0) == "android_home"
    frame = tmp_path / "home.png"
    assert cv2.imwrite(str(frame), img)
    snapshot = action_snapshot(frame)
    assert snapshot["urgency"] == "navigation"
    assert snapshot["active_actions"] == ["android_home"]


def test_cloud_phone_home_tolerates_icons_and_dark_dock():
    img = np.full((1280, 720, 3), (150, 130, 205), dtype=np.uint8)
    img[1000:1280] = (35, 20, 45)
    for x in (45, 215, 385, 555):
        img[470:585, x:x + 115] = 240

    assert has_android_home_screen(img) is True


def test_action_bar_reports_each_available_button():
    img = np.full((720, 1280, 3), (145, 95, 55), dtype=np.uint8)
    img[620:710, 190:970] = 235
    img[380:480, 650:780] = (20, 200, 20)
    img[380:480, 800:925] = (20, 200, 20)
    img[380:480, 1085:1215] = (20, 200, 20)

    actions = detect_actions(img)

    assert actions.action_bar is True
    assert actions.chi_button is True
    assert actions.peng_button is True
    assert actions.hu_button is False
    assert actions.pass_button is True


def test_action_snapshot_includes_response_tile_event_context(
    tmp_path, monkeypatch,
):
    img = np.full((720, 1280, 3), (145, 95, 55), dtype=np.uint8)
    img[620:710, 190:970] = 235
    img[380:480, 650:780] = (20, 200, 20)
    img[380:480, 1085:1215] = (20, 200, 20)
    frame = tmp_path / "response.png"
    assert cv2.imwrite(str(frame), img)
    monkeypatch.setattr(
        perception,
        "detect_response_offered_tile",
        lambda _img: {
            "visible": True,
            "code": "L3",
            "seat": "self",
        },
    )

    snapshot = action_snapshot(frame)

    assert snapshot["urgency"] == "response"
    assert snapshot["event_context"] == {
        "response_tile": "L3",
        "response_seat": "self",
    }


def test_game_table_guard_rejects_non_table_navigation():
    table = np.full((720, 1280, 3), (145, 95, 55), dtype=np.uint8)
    lobby = np.full((720, 1280, 3), 200, dtype=np.uint8)

    assert has_game_table(table) is True
    assert has_game_table(lobby) is False


def test_self_meld_layout_reports_occupied_columns():
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    for y in (540, 575, 610):
        img[y - 15:y + 16, 1004 - 14:1004 + 15] = 235

    layout = detect_self_meld_layout(img)

    assert layout["column_count"] == 1
    assert layout["columns"][0]["visible_slots"] == 3


def test_self_meld_layout_accepts_pointer_over_two_stable_backs():
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    img[540 - 15:540 + 16, 1004 - 14:1004 + 15] = (100, 160, 230)
    for y in (575, 610):
        roi = img[y - 15:y + 16, 1004 - 14:1004 + 15]
        roi[:] = 120
        roi[:, ::4] = 190

    layout = detect_self_meld_layout(img)

    assert layout["column_count"] == 1
    assert layout["columns"][0]["visible_slots"] == 3
    assert layout["columns"][0]["back_count"] == 2
    assert layout["columns"][0]["type_hint"] == "triplet_occluded"
    assert layout["columns"][0]["visible_tiles"] == []


def test_strategy_signals_count_public_meld_tiles_once_per_group():
    layouts = {
        seat: {"column_count": 0, "columns": []}
        for seat in ("self", "left", "top", "right")
    }
    layouts["left"] = {
        "column_count": 1,
        "columns": [{
            "visible_slots": 3,
            "type_hint": "peng",
            "visible_tiles": [
                {"code": "L4", "confidence": 0.8},
                {"code": "L4", "confidence": 0.7},
            ],
        }],
    }
    discards = {
        seat: {"tiles": []}
        for seat in ("self", "left", "top", "right")
    }
    discards["right"]["tiles"] = [{"code": "L4", "confidence": 0.8}]

    signals = pile_strategy_signals(layouts, discards)

    assert signals["visible_public_counts"]["L4"] == 3
    assert signals["visual_public_counts"]["L4"] == 4
    assert signals["overlap_ambiguities"] == [{
        "code": "L4",
        "discard_count": 1,
        "meld_count": 3,
        "min_public_count": 3,
        "max_public_count": 4,
    }]


def test_strategy_signals_exclude_occluded_self_meld_identity():
    layouts = {
        seat: {"column_count": 0, "columns": []}
        for seat in ("self", "left", "top", "right")
    }
    layouts["self"] = {
        "column_count": 1,
        "columns": [{
            "visible_slots": 3,
            "type_hint": "kan_or_wei",
            "visible_tiles": [{"code": "L6", "confidence": 0.73}],
            "slots": [
                {"state": "face"},
                {"state": "occluded"},
                {"state": "back"},
            ],
        }],
    }

    signals = pile_strategy_signals(layouts)

    assert "L6" not in signals["visible_public_counts"]


def test_strategy_signals_count_known_self_concealed_group():
    layouts = {
        seat: {"column_count": 0, "columns": []}
        for seat in ("self", "left", "top", "right")
    }
    layouts["self"] = {
        "column_count": 1,
        "columns": [{
            "visible_slots": 3,
            "type_hint": "kan_or_wei",
            "visible_tiles": [{"code": "U4", "confidence": 0.90}],
            "slots": [
                {"state": "empty"},
                {"state": "face"},
                {"state": "back"},
                {"state": "back"},
            ],
        }],
    }

    signals = pile_strategy_signals(layouts)

    assert signals["visible_public_counts"]["U4"] == 3


def test_strategy_signals_accept_clear_one_face_two_back_identity_at_80_percent():
    layouts = {
        seat: {"column_count": 0, "columns": []}
        for seat in ("self", "left", "top", "right")
    }
    layouts["self"] = {
        "column_count": 1,
        "columns": [{
            "visible_slots": 3,
            "face_count": 1,
            "back_count": 2,
            "type_hint": "kan_or_wei",
            "visible_tiles": [{"code": "L8", "confidence": 0.83}],
            "slots": [
                {"state": "empty"},
                {"state": "face"},
                {"state": "back"},
                {"state": "back"},
            ],
        }],
    }

    signals = pile_strategy_signals(layouts)

    assert signals["visible_public_counts"]["L8"] == 3


def test_strategy_signals_count_fully_read_exposed_group_per_tile():
    layouts = {
        seat: {"column_count": 0, "columns": []}
        for seat in ("self", "left", "top", "right")
    }
    layouts["self"] = {
        "column_count": 1,
        "columns": [{
            "visible_slots": 3,
            "type_hint": "chi",
            "visible_tiles": [
                {"code": "L1", "confidence": 0.90},
                {"code": "L2", "confidence": 0.91},
                {"code": "L3", "confidence": 0.92},
            ],
            "slots": [
                {"state": "empty"},
                {"state": "face"},
                {"state": "face"},
                {"state": "face"},
            ],
        }],
    }

    signals = pile_strategy_signals(layouts)

    assert signals["visible_public_counts"] == {
        "L1": 1, "L2": 1, "L3": 1,
    }


def test_meld_piles_distinguish_opponent_kan_and_public_wei():
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    # Left: three patterned/darker backs. Top: one bright face and two backs.
    for y in (345, 380, 415):
        roi = img[y - 15:y + 16, 163 - 14:163 + 15]
        roi[:] = 120
        roi[::4, :] = 190
    img[57 - 15:57 + 16, 810 - 14:810 + 15] = 235
    for y in (92, 127):
        roi = img[y - 15:y + 16, 810 - 14:810 + 15]
        roi[:] = 120
        roi[:, ::4] = 190

    layouts = detect_meld_pile_layouts(img, templates={})

    assert layouts["left"]["columns"][0]["type_hint"] == "kan"
    assert layouts["top"]["columns"][0]["type_hint"] == "wei"


def test_right_meld_groups_are_vertical_columns(monkeypatch):
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    for y in (228, 263, 298):
        img[y - 15:y + 16, 1149 - 14:1149 + 15] = 235
    matches = iter((
        _glyph_result("U6", 0.81),
        _glyph_result("U7", 0.82),
        _glyph_result("U8", 0.83),
    ))
    monkeypatch.setattr(
        "src.recognize.perception.hand_reader.rank_glyph",
        lambda _cell, _templates: next(matches),
    )

    layouts = detect_meld_pile_layouts(img, templates={})

    assert layouts["right"]["column_count"] == 1
    group = layouts["right"]["columns"][0]
    assert group["key"] == "1149"
    assert group["group_axis"] == "x"
    assert {slot["x"] for slot in group["slots"]} == {1149}
    assert [slot["y"] for slot in group["slots"]] == [
        193, 228, 263, 298,
    ]
    assert group["type_hint"] == "chi"
    assert [tile["code"] for tile in group["visible_tiles"]] == [
        "U6", "U7", "U8",
    ]

    public_group = next(
        item for item in pile_strategy_signals(layouts)["public_groups"]
        if item["seat"] == "right"
    )
    assert public_group["key"] == "right:1149"


def test_right_backed_quad_is_a_same_tile_pao(monkeypatch):
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    back = img[193 - 15:193 + 16, 1149 - 14:1149 + 15]
    back[:] = 120
    back[:, ::4] = 190
    for y in (228, 263, 298):
        img[y - 15:y + 16, 1149 - 14:1149 + 15] = 235
    matches = iter((
        _glyph_result("L7", 0.86),
        _glyph_result("L7", 0.84),
        _glyph_result("L7", 0.83),
    ))
    monkeypatch.setattr(
        "src.recognize.perception.hand_reader.rank_glyph",
        lambda _cell, _templates: next(matches),
    )

    layouts = detect_meld_pile_layouts(img, templates={})
    group = layouts["right"]["columns"][0]
    signals = pile_strategy_signals(layouts)

    assert group["type_hint"] == "pao"
    assert group["same_tile_group"] is True
    assert group["group_size"] == 4
    assert signals["visible_public_counts"]["L7"] == 4


def test_real_right_meld_fixture_uses_four_vertical_groups():
    image = cv2.imread(str(
        ROOT
        / "tests"
        / "cv_fixtures"
        / "20260803-right-meld"
        / "right-vertical-live.png"
    ))

    assert image is not None
    groups = detect_meld_pile_layouts(image)["right"]["columns"]

    assert [group["key"] for group in groups] == [
        "1149", "1113", "1077", "1041",
    ]
    assert all(group["group_axis"] == "x" for group in groups)
    assert [group["visible_slots"] for group in groups] == [3, 3, 3, 3]
    assert [group["face_count"] for group in groups] == [3, 3, 3, 0]
    assert [group["back_count"] for group in groups] == [0, 0, 0, 3]
    assert groups[-1]["type_hint"] == "kan"


def test_real_l8_incident_preserves_strong_selected_tile_evidence():
    frame = (
        ROOT
        / "tests"
        / "cv_fixtures"
        / "20260803-l8-discard"
        / "V1-5.png"
    )

    data = snapshot_frame(frame)
    selected = next(
        item for item in data["hand"]["bottom"]
        if item["position_key"] == "bottom:656"
    )

    assert data["actions"]["discard_guide"] is True
    assert data["hand"]["count"] == 5
    assert data["hand"]["unknown_count"] == 0
    assert selected["code"] == "L8"
    assert selected["confidence"] >= 0.70
    assert selected["margin"] >= 0.40
    assert selected["ambiguous"] is False


def test_real_pao_upgrade_frame_stays_blocked_without_receipt():
    frame = (
        ROOT
        / "tests"
        / "cv_fixtures"
        / "20260803-pao-upgrade"
        / "V1-6-current.png"
    )

    data = snapshot_frame(frame)
    observations = data["hand"]["observations"]

    assert data["actions"]["discard_guide"] is True
    assert data["hand"]["count"] == 2
    assert data["hand"]["recognized_count"] == 2
    assert data["hand"]["unknown_count"] == 0
    assert [item["best_code"] for item in observations] == ["U8", "U10"]
    assert observations[0]["confidence"] < 0.65
    assert observations[1]["ambiguous"] is False
    assert (
        observations[1]["context"]
        == "hand_ting_bottom_overwide_consensus"
    )
    assert data["meld_pile_layouts"]["self"]["column_count"] == 4


def test_meld_pile_accepts_low_confidence_glyphs_when_triplet_is_legal(
    monkeypatch,
):
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    for y in (345, 380, 415):
        img[y - 15:y + 16, 163 - 14:163 + 15] = 235
    matches = iter((
        _glyph_result("U6", 0.61),
        _glyph_result("U7", 0.63),
        _glyph_result("U8", 0.62),
    ))
    monkeypatch.setattr(
        "src.recognize.perception.hand_reader.rank_glyph",
        lambda _cell, _templates: next(matches),
    )

    layouts = detect_meld_pile_layouts(img, templates={})
    column = layouts["left"]["columns"][0]

    assert column["type_hint"] == "chi"
    assert [tile["code"] for tile in column["visible_tiles"]] == [
        "U6", "U7", "U8",
    ]


def test_meld_pile_rejects_low_confidence_illegal_triplet(monkeypatch):
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    for y in (345, 380, 415):
        img[y - 15:y + 16, 163 - 14:163 + 15] = 235
    matches = iter((
        _glyph_result("U1", 0.61),
        _glyph_result("U4", 0.63),
        _glyph_result("U8", 0.62),
    ))
    monkeypatch.setattr(
        "src.recognize.perception.hand_reader.rank_glyph",
        lambda _cell, _templates: next(matches),
    )

    layouts = detect_meld_pile_layouts(img, templates={})
    column = layouts["left"]["columns"][0]

    assert column["type_hint"] == "exposed_group_unknown"
    assert column["visible_tiles"] == []


def test_real_one_face_three_back_u6_group_counts_all_four_tiles():
    image = cv2.imread(str(
        ROOT
        / "tests"
        / "cv_fixtures"
        / "20260727-recognition"
        / "self-u6-quad.png"
    ))

    assert image is not None
    layouts = detect_meld_pile_layouts(image)
    column = next(
        item
        for item in layouts["self"]["columns"]
        if item["x"] == 1004
    )
    signals = pile_strategy_signals(layouts)

    assert column["same_tile_group"] is True
    assert column["group_size"] == 4
    assert column["visible_tiles"][0]["code"] == "U6"
    assert signals["visible_public_counts"]["U6"] == 4
    assert next(
        group
        for group in signals["public_groups"]
        if group["key"] == "self:1004"
    )["identity"] == "U6"


def test_self_pointer_does_not_turn_concealed_triplet_into_quad():
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    # Finger/palm at the upper two slots; the real concealed group continues
    # through the lower slots.  This matches the live discard tutorial frame.
    img[505 - 15:505 + 16, 1004 - 14:1004 + 15] = (100, 160, 230)
    img[540 - 15:540 + 16, 1004 - 14:1004 + 15] = (100, 160, 230)
    for y in (575, 610):
        roi = img[y - 15:y + 16, 1004 - 14:1004 + 15]
        roi[:] = 120
        roi[:, ::4] = 190

    layouts = detect_meld_pile_layouts(img, templates={})
    column = layouts["self"]["columns"][0]

    assert column["visible_slots"] == 3
    assert column["type_hint"] == "triplet_occluded"
    assert column["slots"][0]["state"] == "empty"


def test_self_pointer_animation_face_is_still_treated_as_occlusion():
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    # A different pointer animation phase makes both upper sampling cells
    # look like bright faces while skin remains visible beside the column.
    for y in (505, 540):
        img[y - 15:y + 16, 1004 - 14:1004 + 15] = 235
    img[489:557, 970:985] = (100, 160, 230)
    for y in (575, 610):
        roi = img[y - 15:y + 16, 1004 - 14:1004 + 15]
        roi[:] = 120
        roi[:, ::4] = 190

    layouts = detect_meld_pile_layouts(img, templates={})
    column = layouts["self"]["columns"][0]

    assert column["visible_slots"] == 3
    assert column["type_hint"] == "triplet_occluded"
    assert column["face_count"] == 0
    assert column["visible_tiles"] == []


def test_self_pointer_without_lower_cards_is_not_a_meld():
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    upper = img[505 - 15:505 + 16, 1004 - 14:1004 + 15]
    upper[:] = 120
    upper[:, ::4] = 190
    img[540 - 15:540 + 16, 1004 - 14:1004 + 15] = 235
    img[489:557, 970:985] = (100, 160, 230)

    layouts = detect_meld_pile_layouts(img, templates={})

    assert layouts["self"]["column_count"] == 0


def test_adjacent_top_discard_cards_are_segmented_and_recognized():
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    template = np.full((34, 35, 3), 235, dtype=np.uint8)
    template[8:27, 15:20] = 20
    img[4:38, 340:375] = template
    img[4:38, 375:410] = template

    piles = detect_discard_piles(img, templates={"lower_1": [template]})

    assert piles["top"]["detected_count"] == 2
    assert [tile["code"] for tile in piles["top"]["tiles"]] == ["L1", "L1"]


def test_wrapped_discard_regions_include_second_lines_and_edge_cards():
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    template = np.full((34, 35, 3), 235, dtype=np.uint8)
    template[8:27, 15:20] = 20

    # Self and top wrap vertically; left has a second column; right starts
    # above the old y=160 boundary.
    img[647:681, 986:1021] = template
    img[682:716, 986:1021] = template
    img[4:38, 270:305] = template
    img[39:73, 410:445] = template
    img[293:327, 48:83] = template
    img[293:327, 83:118] = template
    img[98:132, 1230:1265] = template

    piles = detect_discard_piles(img, templates={"lower_1": [template]})

    assert piles["self"]["detected_count"] == 2
    assert piles["top"]["detected_count"] == 2
    assert piles["left"]["detected_count"] == 2
    assert piles["right"]["detected_count"] == 1


def test_round_settlement_blocks_hand_screen():
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    img[0:130, 300:980] = (20, 180, 230)
    img[100:650, 60:620] = 150
    img[630:710, 1100:1270] = (20, 180, 230)

    assert has_round_settlement_page(img) is True
    actions = detect_actions(img)
    assert actions.round_settlement is True
    assert classify_screen(actions, 12) == "round_settlement"


def test_final_score_requires_the_neutral_information_footer():
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    img[55:175, 360:920] = 180
    img[230:660, 80:1210] = 120
    img[15:80, 1100:1265] = (20, 180, 230)

    assert has_final_score_page(img) is False

    img[640:710, 60:1220] = 130
    assert has_final_score_page(img) is True


def test_dim_real_style_settlement_button_still_confirms():
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    img[0:130, 300:980] = (20, 180, 230)
    img[100:650, 60:620] = 150
    img[645:705, 1120:1250] = 150
    img[655:690, 1150:1210] = (20, 180, 230)

    assert has_round_settlement_page(img) is True
    assert detect_actions(img).confirm_button is True


def test_sparse_settlement_card_columns_still_confirm():
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    img[0:130, 300:980] = (20, 180, 230)
    img[130:650, 60:225] = 150
    img[630:710, 1100:1270] = (20, 180, 230)

    assert has_round_settlement_page(img) is True
    assert detect_actions(img).confirm_button is True


def test_invite_screen_is_a_pregame_transition():
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    img[285:425, 400:875] = (20, 200, 20)
    img[445:545, 530:750] = (20, 180, 230)

    assert has_invite_popup(img) is True
    actions = detect_actions(img)
    assert actions.invite_popup is True
    assert actions.pregame_room is True
    assert classify_screen(actions, 10) == "pregame_room"


def test_pregame_right_rail_never_becomes_system_settings():
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    img[285:425, 400:875] = (20, 200, 20)
    img[445:545, 530:750] = (20, 180, 230)
    img[:, 1080:1280] = 20
    for y in (110, 195, 280, 365):
        img[y:y + 20, 1110:1190] = 235

    actions = detect_actions(img)

    assert actions.pregame_room is True
    assert actions.system_settings is False


def test_room_settings_is_not_player_info():
    img = np.full((720, 1280, 3), 225, dtype=np.uint8)
    img[150:680, 0:260] = (20, 180, 230)
    img[220:620, 300:1200] = 235
    img[610:670, 860:1050] = (80, 190, 40)

    assert has_room_settings_page(img) is True
    assert has_player_info_popup(img) is False
    actions = detect_actions(img)
    assert actions.room_settings_page is True
    assert classify_screen(actions, 0) == "room_settings"


def test_friend_room_and_game_selector_are_navigation_pages():
    friend = np.full((720, 1280, 3), 180, dtype=np.uint8)
    friend[380:575, 680:940] = 225
    friend[380:575, 945:1200] = 225
    assert has_friend_room_page(friend) is True

    selector = np.full((720, 1280, 3), (80, 50, 70), dtype=np.uint8)
    selector[120:180, 300:1180] = (20, 140, 200)
    assert has_game_selector_page(selector) is True


def test_real_light_game_hall_selectors_are_navigation_pages():
    fixture_dir = (
        ROOT
        / "tests"
        / "cv_fixtures"
        / "20260806-light-game-hall-selector"
    )
    for name in (
        "light-game-hall-selector-v1-6.png",
        "light-game-hall-selector-v1-7.png",
    ):
        image = cv2.imread(str(fixture_dir / name))

        assert image is not None
        assert has_game_selector_page(image) is True
        actions = detect_actions(image)
        assert actions.game_selector_page is True
        assert classify_screen(actions, 0) == "game_selector"


def test_light_game_hall_selector_branch_rejects_real_neighbor_pages():
    fixture_dir = (
        ROOT
        / "tests"
        / "cv_fixtures"
        / "20260806-light-game-hall-selector"
    )
    for name in (
        "negative-room-settings-v1-4.png",
        "negative-final-score-v1-5.png",
        "negative-lobby-v1-6.png",
    ):
        image = cv2.imread(str(fixture_dir / name))

        assert image is not None
        assert has_game_selector_page(image) is False


def test_permission_guidance_is_not_beans_popup():
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    img[125:590, 295:985] = 210
    img[320:340, 380:850] = 100
    img[485:565, 535:745] = (20, 180, 230)

    assert has_permission_guidance_popup(img) is True
    actions = detect_actions(img)
    assert actions.permission_guidance is True
    assert actions.beans_popup is False
    assert classify_screen(actions, 0) == "permission_guidance"


def test_login_page_is_not_misclassified_as_welfare_popup(tmp_path):
    img = np.full((720, 1280, 3), (150, 120, 95), dtype=np.uint8)
    img[485:585, 245:545] = (40, 205, 65)
    img[485:585, 735:1045] = (220, 150, 35)
    frame = tmp_path / "login.png"
    assert cv2.imwrite(str(frame), img)

    actions = detect_actions(img)

    assert actions.login_page is True
    assert actions.welfare_popup is False
    assert classify_screen(actions, 0) == "login"
    snapshot = action_snapshot(frame)
    assert snapshot["urgency"] == "navigation"
    assert snapshot["active_actions"] == ["login_page"]


def test_short_room_lookup_error_is_not_permission_guidance(tmp_path):
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    img[125:590, 295:985] = 210
    img[320:340, 600:640] = 100
    img[485:565, 535:745] = (20, 180, 230)

    assert has_room_not_found_popup(img) is True
    assert has_permission_guidance_popup(img) is False
    actions = detect_actions(img)
    assert actions.room_not_found_popup is True
    assert classify_screen(actions, 0) == "room_not_found"
    frame = tmp_path / "room-error.png"
    assert cv2.imwrite(str(frame), img)
    snapshot = action_snapshot(frame)
    assert snapshot["urgency"] == "blocking_popup"
    assert snapshot["active_actions"] == ["room_not_found_popup"]


def test_room_number_input_detects_keypad_panel():
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    img[60:650, 260:1015] = 220
    img[70:130, 450:820] = 230
    img[285:610, 295:985] = (80, 185, 230)

    assert has_room_number_input(img) is True
    actions = detect_actions(img)
    assert actions.room_number_input is True
    assert classify_screen(actions, 0) == "room_number_input"


def test_bright_lobby_is_not_room_number_input():
    img = np.full((720, 1280, 3), (200, 160, 120), dtype=np.uint8)
    img[610:715, 850:1270] = (20, 180, 230)

    assert has_lobby_page(img) is True
    assert has_room_number_input(img) is False
    actions = detect_actions(img)
    assert actions.lobby is True
    assert classify_screen(actions, 0) == "lobby"


def test_bright_game_grid_is_not_a_promotion_popup():
    img = np.full((720, 1280, 3), 190, dtype=np.uint8)
    img[40:680, 50:1160] = (20, 180, 230)

    assert has_promotion_popup(img) is False


def test_player_info_overlay_is_not_center_confirm_popup():
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    img[35:675, 140:1190] = 225
    img[580:660, 390:1160] = (20, 180, 230)

    assert has_player_info_popup(img) is True
    actions = detect_actions(img)
    assert actions.player_info_popup is True
    assert actions.center_popup_confirm is False
    assert classify_screen(actions, 10) == "player_info_popup"


def test_player_info_overlay_is_not_room_number_input():
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    img[35:675, 140:1190] = 225
    img[580:660, 390:1160] = (20, 180, 230)

    actions = detect_actions(img)
    assert actions.player_info_popup is True
    assert actions.room_number_input is False


def test_generic_center_notice_is_recoverable_not_room_release():
    img = np.full((720, 1280, 3), (145, 95, 55), dtype=np.uint8)
    img[620:710, 190:970] = 235
    img[235:505, 290:990] = 220
    img[420:450, 600:640] = (20, 180, 230)

    actions = detect_actions(img)

    assert actions.center_popup_confirm is True
    assert actions.room_released is False
    assert classify_screen(actions, 0) == "popup_confirm"


def test_room635419_exact_wufu_baojing_modal_is_a_blocking_action():
    frame = (
        ROOT / "tests" / "cv_fixtures"
        / "20260812-wufu-baojing-room635419"
        / "room635419-v1-7-wufu-baojing.png"
    )
    img = cv2.imread(str(frame), cv2.IMREAD_COLOR)

    assert img is not None
    assert has_baojing_confirm(img) is True
    actions = detect_actions(img)
    assert actions.baojing_confirm is True
    assert actions.center_popup_confirm is False
    assert classify_screen(actions, 0) == "baojing_confirm"
    snapshot = action_snapshot(frame)
    assert snapshot["urgency"] == "blocking_popup"
    assert snapshot["active_actions"] == ["baojing_confirm"]


def test_two_button_shape_without_wufu_title_is_not_baojing():
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    img[235:505, 290:990] = 225
    img[235:305, 450:830] = (20, 20, 210)
    img[405:475, 375:545] = (20, 180, 230)
    img[405:475, 735:905] = (20, 180, 230)

    assert has_baojing_confirm(img) is False
    assert detect_actions(img).baojing_confirm is False


def test_packaged_room_release_text_is_a_terminal_state():
    template = cv2.imread(
        str(perception.ROOM_RELEASE_TEMPLATE_PATH),
        cv2.IMREAD_COLOR,
    )
    assert template is not None
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    height, width = template.shape[:2]
    img[305:305 + height, 470:470 + width] = template

    assert has_room_released_notice(img) is True
    actions = detect_actions(img)
    assert actions.room_released is True
    assert actions.center_popup_confirm is False
    assert classify_screen(actions, 0) == "room_released"


def test_room_release_match_rejects_other_center_notice_text():
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    other_notice = np.full((37, 340, 3), 230, dtype=np.uint8)
    cv2.putText(
        other_notice,
        "permission notice",
        (20, 27),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (20, 20, 20),
        2,
        cv2.LINE_AA,
    )
    img[305:342, 470:810] = other_notice

    assert has_room_released_notice(img) is False


def test_portrait_android_system_page_blocks_game_actions():
    img = np.full((1280, 720, 3), 240, dtype=np.uint8)

    assert has_android_system_page(img) is True
    actions = detect_actions(img)
    assert actions.system_settings is True
    assert actions.action_bar is False
    assert actions.discard_guide is False
    assert classify_screen(actions, 12) == "system_settings"


def test_landscape_game_settings_drawer_blocks_game_actions():
    img = np.full((720, 1280, 3), (145, 95, 55), dtype=np.uint8)
    img[:, 1080:1280] = 20
    for y in (110, 195, 280, 365):
        img[y:y + 20, 1110:1190] = 235

    assert has_android_system_page(img) is True
    actions = detect_actions(img)
    assert actions.system_settings is True
    assert actions.action_bar is False


def test_wide_text_game_settings_drawer_is_blocking():
    img = np.full((720, 1280, 3), (145, 95, 55), dtype=np.uint8)
    img[:, 1020:1280] = 20
    for y in (120, 205, 290, 375):
        img[y:y + 20, 1100:1250] = 235

    assert has_android_system_page(img) is True


def test_full_game_settings_dialog_is_a_blocking_system_layer():
    img = np.full((720, 1280, 3), (145, 95, 55), dtype=np.uint8)
    img[55:650, 120:1160] = 220
    img[150:620, 125:350] = (20, 180, 230)

    actions = detect_actions(img)

    assert actions.system_settings is True
    assert actions.discard_guide is False


def test_right_side_revealed_cards_are_not_a_settings_drawer():
    img = np.full((720, 1280, 3), 20, dtype=np.uint8)
    for y in (110, 195, 280, 365):
        img[y:y + 20, 1230:1275] = 235

    assert has_android_system_page(img) is False


def test_dealing_animation_blocks_false_hand_reading():
    img = np.full((720, 1280, 3), (145, 95, 55), dtype=np.uint8)

    actions = detect_actions(img)
    assert actions.dealing is True
    assert classify_screen(actions, 10) == "dealing"


def test_partial_hand_with_flying_card_is_still_dealing():
    img = np.full((720, 1280, 3), (145, 95, 55), dtype=np.uint8)
    img[620:710, 190:580] = (235, 235, 235)
    img[383:479, 625:705] = (220, 220, 220)

    assert has_dealing_screen(img) is True
    actions = detect_actions(img)
    assert actions.dealing is True
    assert classify_screen(actions, 5) == "dealing"


def test_fragmented_center_highlights_are_not_a_flying_deal_card():
    img = np.full((720, 1280, 3), (145, 95, 55), dtype=np.uint8)
    img[620:710, 190:970] = (235, 235, 235)
    for x in (566, 596, 610, 633, 660, 674):
        img[383:479, x:x + 8] = (220, 220, 220)

    assert has_dealing_screen(img) is False


def test_disconnected_stacked_highlights_are_not_a_flying_deal_card():
    img = np.full((720, 1280, 3), (145, 95, 55), dtype=np.uint8)
    img[620:710, 190:970] = (235, 235, 235)
    img[370:397, 587:659] = (220, 220, 220)
    img[463:480, 587:659] = (220, 220, 220)

    assert has_dealing_screen(img) is False


def test_action_controls_are_not_a_flying_deal_card():
    img = np.full((720, 1280, 3), (145, 95, 55), dtype=np.uint8)
    img[620:710, 190:970] = (235, 235, 235)
    img[370:480, 610:715] = (185, 185, 185)
    img[385:475, 650:770] = (25, 190, 40)

    assert has_dealing_screen(img) is False


def test_claim_animation_blocks_early_discard_guide():
    img = np.full((720, 1280, 3), (145, 95, 55), dtype=np.uint8)
    for x in (480, 790):
        img[425:435, x - 5:x + 5] = (215, 150, 70)
    img[340:440, 560:700] = (20, 180, 230)

    assert has_claim_animation(img) is True
    actions = detect_actions(img)
    assert actions.claim_animation is True
    assert actions.discard_guide is False
    assert classify_screen(actions, 12) == "claim_animation"


def test_real_fading_chi_animation_blocks_visible_discard_guide():
    image = cv2.imread(str(
        ROOT
        / "tests"
        / "cv_fixtures"
        / "20260730-recognition"
        / "chi-animation-discard-guide-overlap.png"
    ))

    assert image is not None
    assert has_discard_guide(image) is True
    assert has_claim_animation(image) is True
    actions = detect_actions(image)
    assert actions.claim_animation is True
    assert actions.discard_guide is False
    assert classify_screen(actions, 0) == "claim_animation"


def test_real_fading_peng_animation_blocks_visible_discard_guide():
    image = cv2.imread(str(
        ROOT
        / "tests"
        / "cv_fixtures"
        / "20260730-recognition"
        / "peng-animation-discard-guide-overlap.png"
    ))

    assert image is not None
    assert has_discard_guide(image) is True
    assert has_claim_animation(image) is True
    actions = detect_actions(image)
    assert actions.claim_animation is True
    assert actions.discard_guide is False


def test_clean_discard_after_claim_animation_remains_actionable():
    image = cv2.imread(str(
        ROOT
        / "tests"
        / "cv_fixtures"
        / "20260730-recognition"
        / "post-chi-clean-discard-guide.png"
    ))

    assert image is not None
    assert has_claim_animation(image) is False
    actions = detect_actions(image)
    assert actions.claim_animation is False
    assert actions.discard_guide is True
    assert classify_screen(actions, 12) == "in_game"


def test_room114015_post_chi_discard_incident_is_actionable():
    image = cv2.imread(str(
        ROOT
        / "tests"
        / "cv_fixtures"
        / "20260805-post-chi-discard"
        / "room114015-v1-7-post-chi-discard-event28.png"
    ))

    assert image is not None
    assert has_claim_animation(image) is False
    actions = detect_actions(image)
    assert actions.game_table is True
    assert actions.discard_guide is True
    assert classify_screen(actions, 12) == "in_game"


def test_response_bar_is_not_compact_claim_animation():
    image = cv2.imread(str(
        ROOT
        / "tests"
        / "cv_fixtures"
        / "20260730-recognition"
        / "response-bar-negative.png"
    ))

    assert image is not None
    assert has_claim_animation(image) is False


def test_paid_beans_prompt_is_a_blocking_popup():
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    img[125:590, 295:985] = 225
    img[480:565, 535:745] = (20, 180, 230)
    img[430:450, 450:850] = 80

    assert has_beans_popup(img) is True
    actions = detect_actions(img)
    assert actions.beans_popup is True
    assert classify_screen(actions, 0) == "beans_popup"


def test_horizontal_center_discard_is_not_dealing():
    img = np.full((720, 1280, 3), (145, 95, 55), dtype=np.uint8)
    img[620:710, 190:970] = (235, 235, 235)
    img[385:465, 520:760] = (220, 220, 220)

    assert has_dealing_screen(img) is False


def test_discard_guide_wins_over_vertical_center_animation():
    img = np.full((720, 1280, 3), (145, 95, 55), dtype=np.uint8)
    img[620:710, 190:970] = (235, 235, 235)
    img[383:479, 625:705] = (220, 220, 220)
    for x in (480, 790):
        img[425:435, x - 5:x + 5] = (215, 150, 70)
    img[500:650, 900:1000] = (100, 160, 230)

    assert has_discard_guide(img) is True
    assert has_dealing_screen(img) is False


def test_exposed_hands_and_center_button_are_round_reveal():
    img = np.full((720, 1280, 3), (145, 95, 55), dtype=np.uint8)
    img[575:650, 570:710] = (20, 180, 230)
    img[130:210, 590:850] = 235
    img[225:420, 260:420] = 235
    img[290:420, 860:1110] = 235

    assert has_round_reveal_confirm(img) is True
    actions = detect_actions(img)
    assert actions.round_reveal_confirm is True
    assert actions.submit_selected is False
    assert classify_screen(actions, 38) == "round_reveal"


def test_real_sparse_final_round_hands_are_round_reveal():
    image = cv2.imread(str(
        ROOT
        / "tests"
        / "cv_fixtures"
        / "20260729-recognition"
        / "v1-5-final-round-sparse-reveal.png"
    ))

    assert image is not None
    assert has_round_reveal_confirm(image) is True
    actions = detect_actions(image)
    assert actions.round_reveal_confirm is True
    assert actions.submit_selected is False
    assert classify_screen(actions, 0) == "round_reveal"


def test_two_weak_exposed_hand_zones_do_not_trigger_round_reveal():
    img = np.full((720, 1280, 3), (145, 95, 55), dtype=np.uint8)
    img[575:650, 570:710] = (20, 180, 230)
    img[130:145, 590:850] = 235
    img[225:253, 260:420] = 235

    assert has_round_reveal_confirm(img) is False


def test_ready_button_wins_over_revealed_hand_dealing_shape():
    img = np.full((720, 1280, 3), (145, 95, 55), dtype=np.uint8)
    img[620:710, 190:970] = 235
    img[130:210, 590:850] = 235
    img[570:655, 720:850] = (20, 180, 230)
    img[585:642, 735:835] = 235

    actions = detect_actions(img)
    assert actions.ready is True
    assert actions.dealing is False
    assert classify_screen(actions, 20) == "ready"


def test_ready_button_wins_over_false_claim_animation_shape():
    img = np.full((720, 1280, 3), (145, 95, 55), dtype=np.uint8)
    img[300:550, 500:760] = (20, 180, 230)
    img[570:655, 720:850] = (20, 180, 230)
    img[585:642, 735:835] = 235

    assert has_claim_animation(img) is True
    actions = detect_actions(img)
    assert actions.ready is True
    assert actions.claim_animation is False
    assert classify_screen(actions, 20) == "ready"


def test_fragmented_yellow_hand_glyphs_are_not_a_ready_button():
    img = np.full((720, 1280, 3), (145, 95, 55), dtype=np.uint8)
    for row in range(2):
        for column in range(5):
            x = 700 + column * 29
            y = 578 + row * 34
            img[y:y + 18, x:x + 18] = (20, 180, 230)

    assert _yellow_pixels(img[570:655, 690:850]) > 1300
    assert has_ready_button(img) is False
    assert detect_actions(img).ready is False


def test_muted_connected_ready_button_is_detected():
    img = np.full((720, 1280, 3), (145, 95, 55), dtype=np.uint8)
    img[584:636, 700:837] = (130, 165, 210)
    img[584:590, 700:837] = (20, 180, 230)
    img[630:636, 700:837] = (20, 180, 230)
    img[584:636, 700:706] = (20, 180, 230)
    img[584:636, 831:837] = (20, 180, 230)
    img[600:620, 735:805] = 235

    assert has_ready_button(img) is True
    assert detect_actions(img).ready is True


def test_red_tile_glyph_is_not_a_discard_pointer():
    img = np.full((720, 1280, 3), (150, 100, 50), dtype=np.uint8)
    img[500:650, 850:930] = (20, 120, 220)

    assert has_discard_guide(img) is False

    for x in (480, 790):
        img[425:435, x - 5:x + 5] = (215, 150, 70)
    img[500:650, 900:1000] = (100, 160, 220)
    assert has_discard_guide(img) is True


def test_create_room_success_detects_mixed_bottom_buttons():
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    img[135:545, 300:980] = 225
    img[455:535, 320:650] = (80, 190, 40)
    img[455:535, 760:965] = (60, 190, 230)

    assert has_create_room_success(img) is True
    actions = detect_actions(img)
    assert actions.create_room_success is True
    assert classify_screen(actions, 0) == "create_room_success"


def test_update_prompt_is_not_create_room_success():
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    img[125:585, 295:985] = 225
    img[475:565, 350:585] = (20, 180, 230)
    img[475:565, 700:935] = (20, 190, 40)

    assert has_update_prompt(img) is True
    actions = detect_actions(img)
    assert actions.update_prompt is True
    assert actions.create_room_success is False
    assert classify_screen(actions, 0) == "update_prompt"


def test_in_game_when_hand_tiles_present():
    img = np.full((720, 1280, 3), (145, 95, 55), dtype=np.uint8)
    img[620:710, 190:970] = 235
    actions = detect_actions(img)

    assert classify_screen(actions, 10) == "in_game"


def test_coin_table_discard_needs_down_arrow_text_and_hand_pointer():
    img = np.full((720, 1280, 3), (170, 120, 65), np.uint8)
    cv2.fillConvexPoly(img, np.array([[612, 329], [668, 329], [640, 366]]), (105, 192, 231))
    img[533:555, 911:932] = (100, 160, 220)
    assert not has_discard_guide(img)
    img[428:444, 549:702:4] = (93, 70, 32)
    assert has_discard_guide(img)
    assert perception.action_snapshot_image(img)["urgency"] == "discard"
    no_arrow = img.copy()
    no_arrow[326:369, 604:676] = (170, 120, 65)
    assert not has_discard_guide(no_arrow)
    img[533:555, 911:932] = (170, 120, 65)
    assert not has_discard_guide(img)


def test_coin_table_settlement_and_return_are_not_ready_actions():
    gold = (45, 180, 222)
    score = np.full((720, 1280, 3), (64, 43, 24), np.uint8)
    score[30:71, 544:737] = gold
    score[639:690, 368:528] = gold
    assert not has_round_settlement_page(score)
    score[641:691, 748:915] = (219, 150, 48)
    table = np.full_like(score, (170, 120, 65))
    table[586:630, 432:568] = gold
    table[586:630, 713:844] = gold
    assert not has_round_settlement_page(table)
    table[:46, 131:259] = (180, 207, 237)
    for frame in (score, table):
        assert has_round_settlement_page(frame)
        snapshot = perception.action_snapshot_image(frame)
        assert snapshot["urgency"] == "settlement"
        assert not snapshot["actions"]["ready"]
