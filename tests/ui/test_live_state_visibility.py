from __future__ import annotations

import os
import json
from collections import Counter

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication

from src.engine.tiles import parse
from src.state.game_state import GameState
from src.ui.main_window import (
    MainWindow,
    ledger_live_hand,
    ledger_remaining_counter,
    live_snapshot_coherence,
    live_snapshot_order,
    live_remaining_counter,
    live_reason_text,
    review_live_hand,
    trusted_live_hand,
    visible_remaining_counter,
)
from src.ui.panels.capture import CapturePanel
from src.ui.panels.counter import CounterPanel
from src.ui.panels.situation import SituationPanel
from src.ui.panels.suggestion import SuggestionPanel


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def valid_discard_state() -> dict:
    tiles = [
        {"code": "L3"}, {"code": "L8"}, {"code": "L1"},
        {"code": "L2"}, {"code": "U3"}, {"code": "U5"},
        {"code": "L7"}, {"code": "U8"}, {"code": "U9"},
    ]
    return {
        "decision": {
            "status": "recommendation",
            "action": "discard",
            "strategy_ready": True,
            "hand_codes": [item["code"] for item in tiles],
            "hand_quality": {
                "strategy_ready": True,
                "closed_tile_count": 9,
                "meld_tile_count": 6,
                "visible_total": 15,
                "unknown_count": 0,
                "min_confidence": 0.87,
            },
        },
        "perception": {
            "hand": {
                "tiles": tiles,
                "top": tiles[:2],
                "bottom": tiles[2:],
            },
        },
    }


def test_navigation_reason_is_presented_as_no_active_game() -> None:
    assert live_reason_text(
        "controller reports navigation; no local decision is required"
    ) == "当前在大厅，暂无牌局数据"


def test_round_transition_reason_is_localized() -> None:
    assert live_reason_text(
        "the round transition confirmation is visible"
    ) == "本局结算已显示，请确认继续"


def test_trusted_live_hand_requires_matching_strategy_and_perception() -> None:
    state = valid_discard_state()
    payload = trusted_live_hand(state)
    assert payload is not None
    assert payload["top_codes"] == ["L3", "L8"]
    assert payload["bottom_codes"][-1] == "U9"

    state["perception"]["hand"]["tiles"][0]["code"] = "U3"
    assert trusted_live_hand(state) is None


def test_capture_panel_freezes_old_pixmap_on_stream_gap(
    app, tmp_path,
) -> None:
    frame = tmp_path / "frame.png"
    assert QImage(20, 20, QImage.Format.Format_RGB32).save(str(frame))
    panel = CapturePanel()
    panel.update_live_frame(str(frame), target="V1-5")
    assert panel._preview.pixmap() is not None

    panel.show_live_unavailable("V1-5", "动画帧", "22:30:11")
    assert panel._preview.pixmap() is not None
    assert not panel._preview.pixmap().isNull()
    assert "保留最后完整帧" in panel._live_status.text()


def test_capture_preview_pixmap_does_not_change_layout_hint(
    app, tmp_path,
) -> None:
    frame = tmp_path / "wide-frame.png"
    assert QImage(1280, 720, QImage.Format.Format_RGB32).save(str(frame))
    panel = CapturePanel()
    panel.resize(900, 560)
    panel.show()
    app.processEvents()
    expected_hint = panel._preview.sizeHint()
    expected_size = panel._preview.size()

    for _ in range(30):
        panel.update_live_frame(str(frame), target="V1-5")
        app.processEvents()

    assert panel._preview.sizeHint() == expected_hint
    assert panel._preview.size() == expected_size
    assert panel._preview.pixmap() is not None
    assert not panel._preview.pixmap().isNull()


def test_situation_panel_clears_old_hand_on_unusable_frame(app) -> None:
    state = valid_discard_state()
    payload = trusted_live_hand(state)
    assert payload is not None
    panel = SituationPanel()
    panel.update_live_hand(
        payload["codes"],
        "U5",
        "V1-5",
        top_codes=payload["top_codes"],
        bottom_codes=payload["bottom_codes"],
        hand_quality=payload["quality"],
        captured_at="22:11:01",
        decision_mode="strict",
    )
    assert "小三" in panel._hand_label.text()
    assert "手牌 9 + 堆牌 6 = 15" in panel._info.text()

    panel.show_live_unavailable("V1-5", "动画帧", "22:30:11")
    assert "小三" not in panel._hand_label.text()
    assert panel._hand_label.text() == "动画帧"


def test_situation_panel_labels_settlement_as_passive_state(app) -> None:
    panel = SituationPanel()
    panel.show_live_unavailable(
        "V1-5", "本局结算已显示，请确认继续", "22:30:11",
    )
    assert "本局结算中" in panel._info.text()
    assert "当前手牌不可用于策略" not in panel._info.text()


def test_live_window_never_seeds_panels_with_empty_demo_state(
    app, monkeypatch,
) -> None:
    monkeypatch.setattr(MainWindow, "_poll_live_state", lambda _self: None)
    window = MainWindow(GameState.fresh())
    try:
        assert "99 向听" not in window.situation_panel._info.text()
        assert "等待首次有效决策帧" in window.situation_panel._hand_label.text()
        assert "等待首次有效决策帧" in window.counter_panel._status.text()
    finally:
        window.close()


def test_observing_state_clears_previous_decision_modules(
    app, tmp_path,
) -> None:
    state_path = tmp_path / "live.json"
    state = valid_discard_state()
    state.update({
        "target_device": "V1-5",
        "input": {},
        "created_at": "2026-07-23 23:00:00",
    })
    for tile in state["perception"]["hand"]["tiles"]:
        tile["confidence"] = 0.9
    state["perception"].update({
        "quality": {
            "hand_min_confidence": 0.9,
            "hand_low_confidence": False,
        },
        "meld_pile_layouts": {"self": {"columns": []}},
        "strategy_signals": {"visible_public_counts": {}},
        "discard_piles": {},
    })
    state_path.write_text(json.dumps(state), encoding="utf-8")

    window = MainWindow(GameState.fresh())
    window._live_timer.stop()
    window._live_state_path = state_path
    window._last_live_mtime_ns = 0
    try:
        window._poll_live_state()
        assert "手牌 9 + 堆牌 0 = 9" in window.situation_panel._info.text()

        observing = {
            "target_device": "V1-5",
            "created_at": "2026-07-23 23:00:01",
            "input": {},
            "perception": None,
            "multiview": None,
            "decision": {
                "status": "observing",
                "action": None,
                "reason": "controller reports a passive game animation",
            },
        }
        state_path.write_text(json.dumps(observing), encoding="utf-8")
        window._poll_live_state()

        assert window.situation_panel._hand_label.text() == "动画或发牌过渡帧"
        assert "保留上一确认状态" in window.counter_panel._status.text()
        assert "核对中" in window.analysis_panel._self_label.text()
        assert "等待有效决策画面" in window.analysis_panel._self_label.text()
    finally:
        window.close()


def test_missing_frame_reason_is_localized() -> None:
    assert SuggestionPanel._localized_reason(
        "missing synchronized frames: V1-7"
    ) == "缺少同步截图：V1-7"


def test_suggestion_panel_shows_ranked_chi_choice_groups(app) -> None:
    panel = SuggestionPanel()
    state = {
        "decision": {
            "status": "recommendation",
            "action": "choose_chi_option",
            "code": "U4",
            "option_index": 2,
            "reason": (
                "select the chi option with the best shanten and draw capacity"
            ),
            "chi_choice_decision": {
                "selected_index": 2,
                "selection_policy": (
                    "minimum_shanten_then_maximum_live_draws"
                ),
                "ranked_options": [
                    {
                        "rank": 1,
                        "selected": True,
                        "index": 2,
                        "tiles": ["U4", "U2", "U3"],
                        "support_tiles": ["U2", "U3"],
                        "resolved_hand_support_tiles": ["U2", "U3"],
                        "shanten_after": 1,
                        "post_claim_discard": "L10",
                        "post_discard_shanten": 0,
                        "improving_codes": ["L1", "U5"],
                        "improving_kind_count": 2,
                        "remaining_improving_draws": 9,
                        "draw_analysis": "complete",
                    },
                    {
                        "rank": 2,
                        "selected": False,
                        "index": 0,
                        "tiles": ["U4", "U5", "U6"],
                        "support_tiles": ["U5", "U6"],
                        "resolved_hand_support_tiles": ["U5", "U6"],
                        "shanten_after": 1,
                        "post_claim_discard": "U6",
                        "post_discard_shanten": 1,
                        "improving_codes": ["L1"],
                        "improving_kind_count": 1,
                        "remaining_improving_draws": 4,
                        "draw_analysis": "complete",
                    },
                    {
                        "rank": 3,
                        "selected": False,
                        "index": 1,
                        "tiles": ["U4", "U3", "U5"],
                        "support_tiles": ["U3", "U5"],
                        "resolved_hand_support_tiles": ["U3", "U5"],
                        "shanten_after": 2,
                        "post_claim_discard": None,
                        "post_discard_shanten": None,
                        "improving_codes": [],
                        "improving_kind_count": 0,
                        "remaining_improving_draws": 0,
                        "draw_analysis": "skipped_worse_shanten",
                    },
                ],
            },
        },
    }

    panel.update_live_state(state)

    headers = [
        panel._table.horizontalHeaderItem(column).text()
        for column in range(panel._table.columnCount())
    ]
    assert headers == [
        "#", "界面", "组合", "吃后首打", "打后", "有效进张", "结论",
    ]
    assert panel._table.rowCount() == 3
    assert panel._table.item(0, 1).text() == "第3组"
    assert panel._table.item(0, 2).text() == " ".join(
        SuggestionPanel._tile_name(code)
        for code in ("U4", "U2", "U3")
    )
    assert "占用手牌" in panel._table.item(0, 2).toolTip()
    assert panel._table.item(0, 3).text() == "小十"
    assert panel._table.item(0, 4).text() == "听牌"
    assert panel._table.item(0, 5).text() == "2种/9张"
    assert "进张牌" in panel._table.item(0, 5).toolTip()
    assert panel._table.item(0, 6).text() == "首选"
    assert "第3组" in panel._live_header.text()

    panel.update_recommendations([])
    assert panel._table.horizontalHeaderItem(2).text() == "净EV"


def test_suggestion_panel_previews_chi_group_before_popup(app) -> None:
    panel = SuggestionPanel()
    panel.update_live_state({
        "decision": {
            "status": "recommendation",
            "action": "chi",
            "code": "U4",
            "response_decision": {
                "offered_tile": "U4",
                "support_tiles": ["U2", "U3"],
                "option_evaluations": [
                    {
                        "rank": 1,
                        "selected": True,
                        "support_tiles": ["U2", "U3"],
                        "shanten_after": 1,
                        "post_claim_discard": "L10",
                        "post_discard_shanten": 0,
                        "improving_codes": ["L1", "U5"],
                        "improving_kind_count": 2,
                        "remaining_improving_draws": 9,
                        "draw_analysis": "complete",
                    },
                    {
                        "rank": 2,
                        "selected": False,
                        "support_tiles": ["U3", "U5"],
                        "shanten_after": 2,
                        "post_claim_discard": None,
                        "post_discard_shanten": None,
                        "improving_codes": [],
                        "improving_kind_count": 0,
                        "remaining_improving_draws": 0,
                        "draw_analysis": "skipped_worse_shanten",
                    },
                ],
            },
        },
    })

    assert panel._table.rowCount() == 2
    assert panel._table.item(0, 1).text() == "方案1"
    assert panel._table.item(0, 3).text() == "小十"
    assert panel._table.item(0, 6).text() == "首选"
    assert "预计组合" in panel._live_header.text()


def test_visual_hand_is_displayed_but_remains_review_only() -> None:
    state = valid_discard_state()
    perception = state["perception"]
    perception["quality"] = {
        "hand_top_occluded": False,
        "hand_low_confidence": False,
        "hand_recognition_coverage": 1.0,
        "hand_min_confidence": 0.88,
    }
    perception["meld_pile_layouts"] = {
        "self": {"columns": [{"visible_slots": 3}, {"visible_slots": 3}]}
    }

    payload = review_live_hand(perception)

    assert payload is not None
    assert payload["quality"]["visible_total"] == 15
    assert payload["quality"]["min_confidence"] == 0.88

    perception["quality"]["hand_low_confidence"] = True
    assert review_live_hand(perception) is None

    perception["quality"]["hand_low_confidence"] = False
    perception["hand"]["count_is_lower_bound"] = True
    assert review_live_hand(perception) is None
    assert review_live_hand(
        perception,
        expected_visible_total=15,
    ) is not None
    assert review_live_hand(
        perception,
        expected_visible_total=14,
    ) is None

    perception["hand"]["count_is_lower_bound"] = False
    assert review_live_hand(
        perception,
        expected_visible_total=14,
    ) is None
    assert review_live_hand(
        perception,
        expected_visible_total=15,
    ) is not None
    perception["quality"]["hand_min_confidence"] = 0.64
    assert review_live_hand(perception) is None

    perception["quality"]["hand_min_confidence"] = 0.88
    perception["hand"]["unknown_count"] = 1
    assert review_live_hand(perception) is None


def exact_counter_state() -> dict:
    return {
        "target_device": "V1-5",
        "perception": {
            "discard_piles": {
                "self": {
                    "detected_count": 1,
                    "recognized_count": 1,
                    "unknown_count": 0,
                    "tiles": [{"code": "L1", "confidence": 0.9}],
                },
                "left": {
                    "detected_count": 1,
                    "recognized_count": 1,
                    "unknown_count": 0,
                    "tiles": [{"code": "U1", "confidence": 0.9}],
                },
                "top": {
                    "detected_count": 0,
                    "recognized_count": 0,
                    "unknown_count": 0,
                    "tiles": [],
                },
                "right": {
                    "detected_count": 0,
                    "recognized_count": 0,
                    "unknown_count": 0,
                    "tiles": [],
                },
            },
            "meld_pile_layouts": {
                "self": {
                    "columns": [{
                        "visible_slots": 3,
                        "slots": [
                            {"state": "face"},
                            {"state": "back"},
                            {"state": "back"},
                        ],
                        "visible_tiles": [{
                            "code": "L2",
                            "confidence": 0.9,
                        }],
                    }],
                },
            },
        },
        "multiview": {
            "viewers": {
                "V1-5": {
                    "opponents": {
                        "left": {
                            "groups": [{
                                "type_hint": "peng",
                                "visible_slots": 3,
                                "code": "U2",
                                "confidence": 0.9,
                            }],
                        },
                        "top": {"groups": []},
                        "right": {"groups": []},
                    },
                },
            },
        },
    }


def test_live_counter_requires_and_counts_exact_public_facts() -> None:
    remaining = live_remaining_counter(
        exact_counter_state(), ["L3", "L3"],
    )

    assert remaining is not None
    assert remaining[parse("L1")] == 3
    assert remaining[parse("L2")] == 1
    assert remaining[parse("L3")] == 2
    assert remaining[parse("U2")] == 1


def test_live_counter_refuses_low_confidence_or_unknown_public_facts() -> None:
    state = exact_counter_state()
    state["perception"]["discard_piles"]["left"]["tiles"][0][
        "confidence"
    ] = 0.4
    assert live_remaining_counter(state, ["L3"]) is None

    state = exact_counter_state()
    state["multiview"]["viewers"]["V1-5"]["opponents"]["left"][
        "groups"
    ][0]["code"] = None
    assert live_remaining_counter(state, ["L3"]) is None


def test_visible_counter_returns_labeled_upper_bound() -> None:
    state = {
        "perception": {
            "strategy_signals": {
                "visible_public_counts": {"L1": 2, "U2": 1},
            },
            "discard_piles": {
                "self": {"unknown_count": 1},
                "left": {"unknown_count": 2},
            },
        },
    }

    remaining, unknown_count = visible_remaining_counter(
        state, ["L1", "L3"],
    )

    assert remaining[parse("L1")] == 1
    assert remaining[parse("L3")] == 3
    assert remaining[parse("U2")] == 3
    assert unknown_count == 3


def test_visible_counter_prefers_confirmed_round_memory() -> None:
    state = {
        "continuity": {
            "active": True,
            "public_counts": {"L1": 2, "U2": 3},
        },
        "perception": {
            "strategy_signals": {
                "visible_public_counts": {"L1": 1},
            },
            "discard_piles": {},
        },
    }

    remaining, _unknown_count = visible_remaining_counter(
        state, ["L3"],
    )

    assert remaining[parse("L1")] == 2
    assert remaining[parse("U2")] == 1


def test_ledger_is_the_durable_hand_and_counter_source() -> None:
    state = {
        "ledger": {
            "phase": "active",
            "revision": 7,
            "self_hand": {
                "confirmed": True,
                "codes": ["L1", "U2"],
                "confidence": 0.91,
            },
            "remaining_counts": {
                f"{case}{number}": (
                    3 if (case, number) == ("L", 1) else 4
                )
                for case in ("L", "U")
                for number in range(1, 11)
            },
            "unknown_public_slots": 2,
            "health": {
                "status": "verified",
                "strategy_safe": True,
                "counter_exact": False,
            },
        },
    }

    hand = ledger_live_hand(state)
    counter = ledger_remaining_counter(state)

    assert hand["codes"] == ["L1", "U2"]
    assert hand["quality"]["ledger_revision"] == 7
    assert counter[0][parse("L1")] == 3
    assert counter[2] == 2


def test_live_window_carries_stable_hand_through_response_overlay(
    app, tmp_path,
) -> None:
    state_path = tmp_path / "live.json"
    state = valid_discard_state()
    state.update({
        "target_device": "V1-5",
        "input": {},
        "created_at": "2026-07-25 02:00:00",
        "continuity": {
            "active": True,
            "round_epoch": 4,
            "public_counts": {},
        },
    })
    for tile in state["perception"]["hand"]["tiles"]:
        tile["confidence"] = 0.9
    state["perception"].update({
        "quality": {
            "hand_min_confidence": 0.9,
            "hand_low_confidence": False,
        },
        "meld_pile_layouts": {"self": {"columns": []}},
        "strategy_signals": {"visible_public_counts": {}},
        "discard_piles": {},
    })
    state_path.write_text(json.dumps(state), encoding="utf-8")

    window = MainWindow(GameState.fresh())
    window._live_timer.stop()
    window._live_state_path = state_path
    window._last_live_mtime_ns = 0
    try:
        window._poll_live_state()
        original_hand = window.situation_panel._hand_label.text()
        window._stable_live_hand_at -= 60.0

        observing = {
            "target_device": "V1-5",
            "created_at": "2026-07-25 02:00:01",
            "input": {},
            "perception": None,
            "multiview": None,
            "continuity": {
                "active": True,
                "round_epoch": 4,
                "public_counts": {},
            },
            "bridge": {"target_urgency": "response"},
            "decision": {
                "status": "observing",
                "action": None,
                "reason": "controller reports a passive game animation",
            },
        }
        state_path.write_text(json.dumps(observing), encoding="utf-8")
        window._poll_live_state()

        assert window.situation_panel._hand_label.text() == original_hand
        assert "沿用上一稳定识别" in window.situation_panel._info.text()
        assert "本局跨帧已确认牌" in window.counter_panel._status.text()
    finally:
        window.close()


def test_live_snapshot_contract_rejects_cross_revision_modules() -> None:
    state = {
        "state_revision": "1234:7",
        "input": {
            "target_frame_id": 1234,
            "display_frame_fresh": True,
        },
        "ledger": {"revision": 7},
        "decision": {
            "state_revision": "1234:7",
            "ledger_revision": 7,
        },
        "snapshot": {
            "coherent": True,
            "revision": "1234:7",
            "target_frame_id": 1234,
            "ledger_revision": 7,
            "display_frame_revision": "1234",
            "module_revisions": {
                module: "1234:7"
                for module in (
                    "capture",
                    "situation",
                    "counter",
                    "suggestion",
                    "analysis",
                )
            },
        },
    }

    assert live_snapshot_coherence(state) == (True, "coherent")
    assert live_snapshot_order(state) == (1234, 7)

    state["snapshot"]["module_revisions"]["counter"] = "1234:6"
    coherent, reason = live_snapshot_coherence(state)
    assert coherent is False
    assert "module revisions" in reason


def test_counter_round_reset_drops_previous_round_values(app) -> None:
    panel = CounterPanel()
    tile = parse("L1")
    panel.update_remaining(Counter({tile: 2}))
    assert panel._cells[tile].text().endswith("2")

    panel.reset_round()

    assert panel._has_confirmed_data is False
    assert panel._cells[tile].text().endswith("?")


def test_counter_marks_non_exact_values_as_upper_bounds(app) -> None:
    panel = CounterPanel()
    tile = parse("L1")

    panel.update_remaining(
        Counter({tile: 3}),
        status_text="still reconciling",
        trusted=False,
    )

    assert "≤3" in panel._cells[tile].text()
