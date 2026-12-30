"""Mayou 主控台主窗口（按 docs/05 布局）。

左半：屏幕区域适配 + 当前局势
右半：出牌指引 + 记牌器 + 牌局分析 + 事件日志
顶栏：暂停/恢复（Ctrl+Space）+ 设置
"""
from __future__ import annotations

import json
import random
import time
from collections import Counter
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QComboBox,
    QPushButton,
    QStatusBar,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from src.engine.defense import OpponentInfo
from src.engine.live_strategy import LIVE_STRATEGY_SIMULATIONS
from src.engine.recommend import recommend
from src.engine.shanten import shanten
from src.engine.tiles import ALL_KINDS, DECK_COUNT_PER_KIND, parse
from src.engine.win_check import waiting_tiles
from src.runtime_identity import account_context
from src.state.events import Event
from src.state.game_state import GameState
from src.state.operation_mode import read_operation_mode, set_operation_mode
from src.ui.panels.analysis import AnalysisPanel
from src.ui.panels.capture import CapturePanel
from src.ui.panels.counter import CounterPanel
from src.ui.panels.event_log import EventLogPanel
from src.ui.panels.situation import SituationPanel
from src.ui.panels.suggestion import SuggestionPanel


MIN_COUNTER_CONFIDENCE = 0.65
MIN_HAND_DISPLAY_CONFIDENCE = 0.65
COUNTER_QUAD_HINTS = {"kan", "pao", "ti", "ti_or_pao", "quad_unknown"}
COUNTER_TRIPLET_HINTS = {
    "kan",
    "kan_or_wei",
    "pao",
    "peng",
    "ti",
    "ti_or_pao",
    "triplet_occluded",
    "triplet_unknown",
    "wei",
}


def trusted_live_hand(state: dict) -> dict | None:
    """Return the exact hand payload only when the strategy gate accepted it."""
    decision = state.get("decision") or {}
    perception = state.get("perception") or {}
    quality = decision.get("hand_quality") or {}
    if not (
        decision.get("status") == "recommendation"
        and decision.get("action") == "discard"
        and decision.get("strategy_ready") is True
        and quality.get("strategy_ready") is True
    ):
        return None
    codes = [code for code in decision.get("hand_codes", []) if code]
    hand = perception.get("hand") or {}
    perceived_codes = [
        item.get("code") for item in hand.get("tiles", []) if item.get("code")
    ]
    if not codes or Counter(codes) != Counter(perceived_codes):
        return None
    if int(quality.get("closed_tile_count", -1)) != len(codes):
        return None
    if int(quality.get("unknown_count", 1)) != 0:
        return None
    return {
        "codes": codes,
        "top_codes": [
            item.get("code") for item in hand.get("top", []) if item.get("code")
        ],
        "bottom_codes": [
            item.get("code") for item in hand.get("bottom", [])
            if item.get("code")
        ],
        "quality": quality,
    }


def review_live_hand(
    perception: dict,
    *,
    expected_visible_total: int | None = None,
) -> dict | None:
    """Return a complete, confidence-gated visual hand for review only."""
    hand = perception.get("hand") or {}
    quality = perception.get("quality") or {}
    tiles = [item for item in hand.get("tiles", []) if item.get("code")]
    codes = [item["code"] for item in tiles]
    if not codes:
        return None
    detected_count = int(hand.get("count", len(codes)))
    recognized_count = int(hand.get("recognized_count", len(codes)))
    unknown_count = int(hand.get("unknown_count", 0))
    if unknown_count or detected_count != recognized_count:
        return None
    self_layout = (perception.get("meld_pile_layouts") or {}).get("self") or {}
    meld_count = sum(
        int(column.get("visible_slots", 0))
        for column in self_layout.get("columns", [])
    )
    confidences = [
        float(item.get("confidence", 0.0)) for item in tiles
    ]
    visible_total = len(codes) + meld_count
    count_is_lower_bound = bool(hand.get("count_is_lower_bound"))
    min_confidence = float(
        quality.get(
            "hand_min_confidence",
            min(confidences, default=0.0),
        )
    )
    if (
        min_confidence < MIN_HAND_DISPLAY_CONFIDENCE
        or bool(quality.get("hand_low_confidence"))
        or (
            expected_visible_total is not None
            and visible_total != expected_visible_total
        )
        or (
            count_is_lower_bound
            and visible_total != expected_visible_total
        )
    ):
        return None
    return {
        "codes": codes,
        "top_codes": [
            item.get("code") for item in hand.get("top", []) if item.get("code")
        ],
        "bottom_codes": [
            item.get("code") for item in hand.get("bottom", [])
            if item.get("code")
        ],
        "quality": {
            "closed_tile_count": len(codes),
            "meld_tile_count": meld_count,
            "visible_total": visible_total,
            "unknown_count": 0,
            "min_confidence": min_confidence,
            "count_is_lower_bound": count_is_lower_bound,
            "expected_total_confirmed": bool(
                count_is_lower_bound
                and visible_total == expected_visible_total
            ),
            "display_only": True,
        },
    }


def visible_remaining_counter(
    state: dict,
    hand_codes: list[str],
) -> tuple[Counter, int] | None:
    """Return a visible-information upper bound, explicitly not strategy-safe."""
    persistent = ledger_remaining_counter(state)
    if persistent is not None:
        remaining, _health, unknown_count = persistent
        return remaining, unknown_count
    seen = Counter()

    def add(code: str | None, count: int = 1) -> bool:
        if not code or code == "?" or count < 0:
            return False
        try:
            tile = parse(code)
        except ValueError:
            return False
        seen[tile] += count
        return seen[tile] <= DECK_COUNT_PER_KIND

    for code in hand_codes:
        if not add(code):
            return None
    continuity = state.get("continuity") or {}
    signals = (state.get("perception") or {}).get("strategy_signals") or {}
    public_counts = (
        continuity.get("public_counts")
        if continuity.get("active")
        and isinstance(continuity.get("public_counts"), dict)
        else signals.get("visible_public_counts")
    ) or {}
    for code, count in public_counts.items():
        try:
            parsed_count = int(count)
        except (TypeError, ValueError):
            return None
        if not add(code, parsed_count):
            return None

    remaining = Counter({
        tile: DECK_COUNT_PER_KIND - seen.get(tile, 0)
        for tile in ALL_KINDS
    })
    discard_piles = (state.get("perception") or {}).get("discard_piles") or {}
    unknown_count = sum(
        int((pile or {}).get("unknown_count", 0))
        for pile in discard_piles.values()
    )
    return remaining, unknown_count


def live_remaining_counter(
    state: dict,
    hand_codes: list[str],
) -> Counter | None:
    """Return an exact unseen-tile counter or refuse incomplete public facts."""
    seen = Counter()

    def add(code: str | None, count: int = 1) -> bool:
        if not code or code == "?" or count < 1:
            return False
        try:
            tile = parse(code)
        except ValueError:
            return False
        seen[tile] += count
        return seen[tile] <= DECK_COUNT_PER_KIND

    for code in hand_codes:
        if not add(code):
            return None

    perception = state.get("perception") or {}
    discard_piles = perception.get("discard_piles") or {}
    if set(discard_piles) != {"self", "left", "top", "right"}:
        return None
    for pile in discard_piles.values():
        tiles = pile.get("tiles", [])
        detected = int(pile.get("detected_count", len(tiles)))
        recognized = int(pile.get("recognized_count", len(tiles)))
        if (
            int(pile.get("unknown_count", detected - recognized)) != 0
            or detected != recognized
            or recognized != len(tiles)
        ):
            return None
        for item in tiles:
            if (
                float(item.get("confidence", 0.0)) < MIN_COUNTER_CONFIDENCE
                or not add(item.get("code"))
            ):
                return None

    self_layout = (perception.get("meld_pile_layouts") or {}).get("self")
    if not isinstance(self_layout, dict):
        return None
    for column in self_layout.get("columns", []):
        slots = [
            slot for slot in column.get("slots", [])
            if slot.get("state") != "empty"
        ]
        visible_slots = int(column.get("visible_slots", len(slots)))
        if visible_slots < 1:
            return None
        visible = column.get("visible_tiles", [])
        known = [
            item for item in visible
            if (
                item.get("code")
                and item.get("code") != "?"
                and float(item.get("confidence", 0.0))
                >= MIN_COUNTER_CONFIDENCE
            )
        ]
        all_face = slots and all(slot.get("state") == "face" for slot in slots)
        if all_face:
            if len(known) != visible_slots:
                return None
            for item in known:
                if not add(item.get("code")):
                    return None
            continue
        identities = {item.get("code") for item in known}
        if len(identities) != 1:
            return None
        if not add(next(iter(identities)), visible_slots):
            return None

    target = state.get("target_device")
    viewer = (state.get("multiview") or {}).get("viewers", {}).get(target)
    if not isinstance(viewer, dict):
        return None
    opponents = viewer.get("opponents") or {}
    if set(opponents) != {"left", "top", "right"}:
        return None
    for opponent in opponents.values():
        for group in opponent.get("groups", []):
            type_hint = group.get("type_hint", "")
            if type_hint not in COUNTER_TRIPLET_HINTS:
                return None
            confidence = float(group.get("confidence", 0.0))
            if confidence < MIN_COUNTER_CONFIDENCE:
                return None
            size = (
                4
                if (
                    type_hint in COUNTER_QUAD_HINTS
                    or int(group.get("visible_slots", 0)) >= 4
                )
                else 3
            )
            if not add(group.get("code"), size):
                return None

    return Counter({
        tile: DECK_COUNT_PER_KIND - seen[tile]
        for tile in ALL_KINDS
    })


def ledger_live_hand(state: dict) -> dict | None:
    """Return the durable confirmed hand for the current ledger round."""
    ledger = state.get("ledger") or {}
    hand = ledger.get("self_hand") or {}
    codes = [code for code in hand.get("codes", []) if code]
    if (
        ledger.get("phase") not in {"active", "settled"}
        or hand.get("confirmed") is not True
        or not codes
    ):
        return None
    try:
        for code in codes:
            parse(code)
    except ValueError:
        return None
    return {
        "codes": codes,
        "top_codes": [],
        "bottom_codes": codes,
        "quality": {
            "closed_tile_count": len(codes),
            "unknown_count": 0,
            "min_confidence": hand.get("confidence"),
            "ledger_revision": ledger.get("revision"),
            "durable": True,
        },
    }


def ledger_remaining_counter(
    state: dict,
) -> tuple[Counter, dict, int] | None:
    """Decode the persistent per-kind upper bounds from one ledger revision."""
    ledger = state.get("ledger") or {}
    raw = ledger.get("remaining_counts")
    health = ledger.get("health") or {}
    if not isinstance(raw, dict) or not raw:
        return None
    remaining = Counter()
    try:
        for code, count in raw.items():
            tile = parse(code)
            value = int(count)
            if not 0 <= value <= DECK_COUNT_PER_KIND:
                return None
            remaining[tile] = value
    except (TypeError, ValueError):
        return None
    return (
        remaining,
        health,
        max(0, int(ledger.get("unknown_public_slots", 0))),
    )


def live_snapshot_coherence(state: dict) -> tuple[bool, str]:
    """Validate the all-or-nothing contract used by the five live panels."""
    snapshot = state.get("snapshot")
    if snapshot is None:
        return True, "legacy state"
    if not isinstance(snapshot, dict):
        return False, "snapshot metadata is not an object"
    if snapshot.get("coherent") is not True:
        return False, "bridge marked the snapshot incoherent"
    revision = state.get("state_revision")
    if not revision or snapshot.get("revision") != revision:
        return False, "state revision does not match snapshot revision"
    input_state = state.get("input") or {}
    ledger = state.get("ledger") or {}
    if str(snapshot.get("target_frame_id")) != str(
        input_state.get("target_frame_id"),
    ):
        return False, "target frame revision does not match"
    if snapshot.get("ledger_revision") != ledger.get("revision"):
        return False, "ledger revision does not match"
    module_revisions = snapshot.get("module_revisions")
    required_modules = {
        "capture",
        "situation",
        "counter",
        "suggestion",
        "analysis",
    }
    if (
        not isinstance(module_revisions, dict)
        or set(module_revisions) != required_modules
        or any(
            module_revision != revision
            for module_revision in module_revisions.values()
        )
    ):
        return False, "panel module revisions do not match"
    decision = state.get("decision") or {}
    if (
        decision.get("state_revision") not in {None, revision}
        or decision.get("ledger_revision") not in {
            None,
            ledger.get("revision"),
        }
    ):
        return False, "decision revision does not match"
    if input_state.get("display_frame_fresh") and str(
        snapshot.get("display_frame_revision"),
    ) != str(input_state.get("target_frame_id")):
        return False, "display frame revision does not match"
    return True, "coherent"


def live_snapshot_order(state: dict) -> tuple[int, int] | None:
    """Return a comparable monotonic order for bridge snapshots."""
    snapshot = state.get("snapshot") or {}
    try:
        return (
            int(snapshot["target_frame_id"]),
            int(snapshot["ledger_revision"]),
        )
    except (KeyError, TypeError, ValueError):
        return None


def live_reason_text(reason: str) -> str:
    fixed = {
        "controller reports a passive game animation": "动画或发牌过渡帧",
        "controller reports idle; no local decision is required": "当前无需本账号决策",
        "controller reports navigation; no local decision is required": "当前在大厅，暂无牌局数据",
        "verified table has no local action": "稳定牌桌，当前无需本账号决策",
        "wait for the current response tile animation to settle": "等待响应牌动画稳定",
        "waiting for a stable complete remote PNG": "等待完整截图连续稳定",
        "the round transition confirmation is visible": "本局结算已显示，请确认继续",
        "the round-start ready control is visible": "准备按钮已显示，请准备下一局",
        "the completed room score is visible; return to lobby": "本轮牌局已结束，返回大厅",
    }.get(reason)
    if fixed:
        return fixed
    if reason.startswith("missing synchronized frames:"):
        devices = reason.split(":", 1)[1].strip()
        return f"缺少同步截图：{devices}"
    return reason or "等待稳定画面"


class MainWindow(QMainWindow):
    def __init__(self, game_state: GameState, demo_driver=None, *,
                 runtime_dir: Path | None = None, target: str = "V1-5") -> None:
        super().__init__()
        self.setWindowTitle("Mayou - 株洲碰胡辅助")
        self.resize(1200, 850)
        self.setMinimumSize(960, 640)
        self.gs = game_state
        self.demo = demo_driver
        runtime_dir = runtime_dir or Path(__file__).resolve().parents[2] / "runtime"
        self._operation_mode_path = runtime_dir / "operation-mode.json"
        operation_state = read_operation_mode(self._operation_mode_path)
        self._paused = bool(operation_state["actions_frozen"])
        self._operation_mode = str(operation_state["mode"])
        if self.demo is not None:
            self._paused = False
        self._rng = random.Random(20260512)
        self._last_event_idx = 0
        self._live_state_path = runtime_dir / "validation" / "live.json"
        self._preview_dir = runtime_dir / "preview"
        self._target = target
        self._last_live_mtime_ns = 0
        self._last_preview_mtime_ns = 0
        self._live_state_cache: dict | None = None
        self._displayed_live_state: dict | None = None
        self._last_live_event_sequence = None
        self._stable_live_hand: dict | None = None
        self._stable_live_hand_at = 0.0
        self._live_round_epoch = None
        self._last_live_snapshot_order: tuple[int, int] | None = None

        self._build_ui()
        self._setup_shortcuts()
        if self.demo is not None:
            self.demo.state_changed.connect(self._on_state_changed)
            self._on_state_changed()
        else:
            self.situation_panel.show_live_unavailable(
                target, "等待首次有效决策帧",
            )
            self.counter_panel.show_unavailable("等待首次有效决策帧")
            self.analysis_panel.show_unavailable()
            self._live_timer = QTimer(self)
            self._live_timer.setInterval(250)
            self._live_timer.timeout.connect(self._poll_live_state)
            self._live_timer.start()
            self._poll_live_state()
        self._set_status(
            "运行中 · 演示模式" if demo_driver else "运行中 · 等待真实数据"
        )

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(8)

        self._build_operational_header(root)

        self.capture_panel = CapturePanel()
        self.situation_panel = SituationPanel()
        self.suggestion_panel = SuggestionPanel()
        self.counter_panel = CounterPanel()
        self.analysis_panel = AnalysisPanel()
        self.event_log_panel = EventLogPanel()

        left_col = QVBoxLayout()
        left_col.addWidget(self.capture_panel, 3)
        left_col.addWidget(self.situation_panel, 2)

        right_col = QVBoxLayout()
        right_col.addWidget(self.suggestion_panel, 2)
        right_col.addWidget(self.counter_panel, 3)
        right_col.addWidget(self.analysis_panel, 2)
        right_col.addWidget(self.event_log_panel, 3)

        body = QHBoxLayout()
        body.setSpacing(8)
        body.addLayout(left_col, 5)
        body.addLayout(right_col, 4)
        root.addLayout(body, 1)

        self._build_toolbar()
        self.setStatusBar(QStatusBar())

    def _build_operational_header(self, root: QVBoxLayout) -> None:
        frame = QFrame()
        frame.setObjectName("operationalHeader")
        frame.setMinimumHeight(72)
        frame.setMaximumHeight(86)
        frame.setStyleSheet(
            "QFrame#operationalHeader {"
            "background: #20252b; border: 1px solid #3b424a; border-radius: 4px;"
            "}"
            "QLabel { color: #d8dde3; font-size: 12px; padding: 1px 6px; }"
        )
        rows = QVBoxLayout(frame)
        rows.setContentsMargins(8, 6, 8, 6)
        rows.setSpacing(2)

        primary = QHBoxLayout()
        self._identity_label = QLabel(f"Mayou · {self._target}")
        self._identity_label.setMinimumWidth(210)
        self._identity_label.setStyleSheet(
            "color: #9ccc65; font-size: 16px; font-weight: 700;"
        )
        self._room_label = QLabel("房间 -")
        self._round_label = QLabel("账本 -")
        self._revision_label = QLabel("rev -")
        primary.addWidget(self._identity_label)
        primary.addWidget(self._room_label)
        primary.addWidget(self._round_label, 1)
        primary.addWidget(self._revision_label)

        secondary = QHBoxLayout()
        self._strategy_mode_label = QLabel("策略 等待状态")
        self._quality_label = QLabel("识别 等待状态")
        self._ledger_health_label = QLabel("账本 等待状态")
        self._execution_label = QLabel("执行 尚未排队")
        self._latency_label = QLabel("延迟 -")
        secondary.addWidget(self._strategy_mode_label, 2)
        secondary.addWidget(self._quality_label, 1)
        secondary.addWidget(self._ledger_health_label, 1)
        secondary.addWidget(self._execution_label, 1)
        secondary.addWidget(self._latency_label)

        rows.addLayout(primary)
        rows.addLayout(secondary)
        root.addWidget(frame)

    def _update_operational_header(self, state: dict) -> None:
        target = str(state.get("target_device") or self._target)
        identity = state.get("account_context") or account_context(target)
        account = str(identity.get("account") or "unknown")
        verified = bool(identity.get("identity_verified"))
        self._identity_label.setText(
            f"Mayou · {account} · {target}"
        )
        self._identity_label.setStyleSheet(
            "font-size: 16px; font-weight: 700; color: "
            f"{'#9ccc65' if verified else '#ef5350'};"
        )

        room = state.get("room_context") or {}
        room_code = room.get("room_code") or "-"
        self._room_label.setText(f"房间 {room_code}")
        ledger = state.get("ledger") or {}
        round_id = str(ledger.get("round_id") or "-")
        round_suffix = round_id[-18:] if round_id != "-" else "-"
        self._round_label.setText(f"账本 {round_suffix}")
        self._revision_label.setText(
            f"rev {state.get('state_revision', '-')}"
        )

        decision = state.get("decision") or {}
        strategy = decision.get("strategy") or {}
        full = strategy.get("full") or {}
        context = full.get("strategy_context") or {}
        phase_names = {
            "early": "前期", "middle": "中盘", "late": "后盘",
        }
        mode_names = {
            "pressure": "进攻", "balanced": "均衡", "defense": "防守",
        }
        confidence_names = {
            "high": "高把握",
            "medium": "中等把握",
            "close": "接近选择",
            "single_candidate": "单一可打",
            "unavailable": "不可用",
        }
        advantage = full.get("advantage_over_second")
        advantage_text = (
            f" · 领先 {float(advantage):+.1f} EV"
            if isinstance(advantage, (int, float)) else ""
        )
        self._strategy_mode_label.setText(
            "策略 "
            f"{phase_names.get(context.get('phase'), '待定')}/"
            f"{mode_names.get(context.get('risk_mode'), '待定')} · "
            f"{confidence_names.get(full.get('decision_confidence'), '待评估')}"
            f"{advantage_text}"
        )

        quality = decision.get("hand_quality") or {}
        min_confidence = quality.get("min_confidence")
        quality_text = (
            f"{float(min_confidence) * 100:.0f}%"
            if isinstance(min_confidence, (int, float)) else "-"
        )
        self._quality_label.setText(f"识别 {quality_text}")
        health = ledger.get("health") or {}
        ledger_safe = bool(health.get("strategy_safe"))
        ledger_status = str(health.get("status") or "等待")
        self._ledger_health_label.setText(
            f"账本 {ledger_status}{' / 可用' if ledger_safe else ' / 核对中'}"
        )
        execution = state.get("execution") or {}
        stage_names = {
            "recommended": "已推荐",
            "queued": "已排队",
            "visual_confirmed": "画面确认",
            "ledger_committed": "账本落地",
            "failed": "执行失败",
        }
        self._execution_label.setText(
            "执行 "
            f"{stage_names.get(execution.get('stage'), '尚未排队')}"
        )
        latency = (state.get("latency_ms") or {}).get("total")
        self._latency_label.setText(
            f"延迟 {float(latency):.0f} ms"
            if isinstance(latency, (int, float)) else "延迟 -"
        )

    def _build_toolbar(self) -> None:
        tb = QToolBar("main")
        tb.setMovable(False)
        self.addToolBar(tb)
        self._mode_combo = QComboBox()
        self._mode_combo.addItem("观察", "observe")
        self._mode_combo.addItem("逐步确认", "step_confirm")
        self._mode_combo.addItem("自动", "auto")
        mode_index = self._mode_combo.findData(self._operation_mode)
        self._mode_combo.setCurrentIndex(max(0, mode_index))
        self._mode_combo.currentIndexChanged.connect(
            self._change_operation_mode
        )
        tb.addWidget(self._mode_combo)
        tb.addSeparator()
        self._pause_btn = QPushButton()
        self._pause_btn.clicked.connect(self._toggle_pause)
        self._sync_operation_controls()
        tb.addWidget(self._pause_btn)
        tb.addSeparator()
        self._settings_btn = QPushButton("⚙ 设置")
        self._settings_btn.clicked.connect(self._open_settings)
        tb.addWidget(self._settings_btn)

    def _setup_shortcuts(self) -> None:
        QShortcut(QKeySequence("Ctrl+Space"), self, self._toggle_pause)

    def _toggle_pause(self) -> None:
        self._paused = not self._paused
        if self.demo is not None:
            self.demo.set_paused(self._paused)
            self._pause_btn.setText(
                "继续演示" if self._paused else "暂停演示"
            )
            self._set_status("演示已暂停" if self._paused else "演示继续")
            return
        result = set_operation_mode(
            self._operation_mode,
            actions_frozen=self._paused,
            actor="main_window",
            reason="operator freeze toggle",
            path=self._operation_mode_path,
            commands_dir=self._operation_mode_path.parent / "commands",
        )
        self._paused = bool(result["actions_frozen"])
        self._sync_operation_controls()
        self._set_status("动作已冻结" if self._paused else "自动动作已启用")

    def _change_operation_mode(self, _index: int) -> None:
        self._operation_mode = str(
            self._mode_combo.currentData() or "observe"
        )
        result = set_operation_mode(
            self._operation_mode,
            actions_frozen=True,
            actor="main_window",
            reason="operator mode selection",
            path=self._operation_mode_path,
            commands_dir=self._operation_mode_path.parent / "commands",
        )
        self._paused = bool(result["actions_frozen"])
        self._sync_operation_controls()
        self._set_status("模式已切换，动作保持冻结")

    def _sync_operation_controls(self) -> None:
        if self.demo is not None:
            self._pause_btn.setText(
                "继续演示" if self._paused else "暂停演示"
            )
            self._pause_btn.setEnabled(True)
            return
        self._pause_btn.setText(
            "解除动作冻结" if self._paused else "冻结动作"
        )
        self._pause_btn.setEnabled(
            not self._paused or self._operation_mode == "auto"
        )

    def _open_settings(self) -> None:
        self._set_status("⚙ 设置面板待后续 Sprint 实现")

    def _set_status(self, text: str) -> None:
        self.statusBar().showMessage(text)

    def _poll_live_state(self) -> None:
        if self._paused and self.demo is not None:
            return
        try:
            mtime_ns = self._live_state_path.stat().st_mtime_ns
            live_changed = mtime_ns != self._last_live_mtime_ns
            if live_changed:
                self._live_state_cache = json.loads(
                    self._live_state_path.read_text(encoding="utf-8")
                )
                self._last_live_mtime_ns = mtime_ns
            state = self._live_state_cache
            if state is None or not live_changed:
                return
            target = state.get("target_device", "-")
        except (OSError, json.JSONDecodeError) as exc:
            self._set_status(f"实时状态读取失败：{exc}")
            return

        coherent, coherence_reason = live_snapshot_coherence(state)
        snapshot_order = live_snapshot_order(state)
        if not coherent:
            self._set_status(
                f"{target} | 快照核对中，保留上一完整版本 | "
                f"{coherence_reason}",
            )
            return
        if (
            snapshot_order is not None
            and self._last_live_snapshot_order is not None
            and snapshot_order < self._last_live_snapshot_order
        ):
            self._set_status(
                f"{target} | 忽略迟到快照 {state.get('state_revision', '-')}",
            )
            return
        if snapshot_order is not None:
            self._last_live_snapshot_order = snapshot_order

        self._update_operational_header(state)
        self.suggestion_panel.update_live_state(state)
        self._displayed_live_state = state
        input_state = state.get("input") or {}
        frame = (
            input_state.get("display_frame")
            or (input_state.get("frames") or {}).get(target)
            or input_state.get("frame")
        )
        frame_fresh = bool(input_state.get("display_frame_fresh", True))
        decision = state.get("decision", {})
        perception = state.get("perception")
        continuity = state.get("continuity") or {}
        ledger = state.get("ledger") or {}
        round_epoch = ledger.get("round_id") or continuity.get("round_epoch")
        if (
            self._live_round_epoch is not None
            and round_epoch is not None
            and round_epoch != self._live_round_epoch
        ):
            self._stable_live_hand = None
            self._stable_live_hand_at = 0.0
            self.counter_panel.reset_round()
            self.analysis_panel.reset_round()
        if round_epoch is not None:
            self._live_round_epoch = round_epoch
        captured_at = (
            (state.get("bridge") or {}).get("controller_captured_at")
            or state.get("created_at")
        )
        reason = live_reason_text(decision.get("reason", ""))
        hand_payload = trusted_live_hand(state)
        review_payload = (
            review_live_hand(
                perception,
                expected_visible_total=(
                    15
                    if (state.get("bridge") or {}).get("target_urgency")
                    in {"discard", "discard_confirm"}
                    else 14
                    if (state.get("bridge") or {}).get("target_urgency")
                    in {"idle", "response"}
                    else None
                ),
            )
            if isinstance(perception, dict)
            else None
        )
        if review_payload:
            ledger_payload = ledger_live_hand(state)
            if (
                ledger_payload is None
                or Counter(review_payload["codes"])
                == Counter(ledger_payload["codes"])
            ):
                self._stable_live_hand = review_payload
                self._stable_live_hand_at = time.monotonic()
        ledger_payload = ledger_live_hand(state)
        carried_review = bool(
            review_payload is None
            and self._stable_live_hand
            and (
                ledger_payload is not None
                or continuity.get("active")
            )
        )
        if (
            review_payload is not None
            and (
                ledger_payload is None
                or Counter(review_payload["codes"])
                == Counter(ledger_payload["codes"])
            )
        ):
            display_payload = review_payload
        elif (
            self._stable_live_hand is not None
            and ledger_payload is not None
            and Counter(self._stable_live_hand["codes"])
            == Counter(ledger_payload["codes"])
        ):
            display_payload = self._stable_live_hand
            carried_review = True
        elif carried_review:
            display_payload = self._stable_live_hand
        else:
            display_payload = ledger_payload

        if frame:
            mode = decision.get("decision_mode")
            if (
                hand_payload
                and isinstance(mode, str)
                and mode.startswith("strict")
            ):
                frame_status = "已通过严格策略门禁"
                frame_trusted = True
            elif hand_payload:
                frame_status = "降级识别，已通过现有门禁"
                frame_trusted = False
            elif decision.get("status") == "needs_review":
                frame_status = "仅供复核，不参与策略"
                frame_trusted = False
            else:
                frame_status = "稳定界面，非出牌决策帧"
                frame_trusted = False
            if ledger:
                frame_trusted = bool(
                    frame_trusted
                    and frame_fresh
                    and (ledger.get("health") or {}).get("strategy_safe")
                )
            self.capture_panel.update_live_frame(
                frame,
                target=target,
                captured_at=captured_at,
                status_text=frame_status,
                trusted=frame_trusted,
            )
            if not frame_fresh:
                self.capture_panel.show_live_unavailable(
                    target, reason, captured_at,
                )
        else:
            self.capture_panel.show_live_unavailable(
                target, reason, captured_at,
            )

        if display_payload:
            exact_display = bool(
                hand_payload
                and Counter(hand_payload["codes"])
                == Counter(display_payload["codes"])
                and (ledger.get("health") or {}).get("strategy_safe")
            )
            self.situation_panel.update_live_hand(
                display_payload["codes"],
                (
                    decision.get("code")
                    if exact_display
                    else None
                ),
                target,
                top_codes=display_payload["top_codes"],
                bottom_codes=display_payload["bottom_codes"],
                hand_quality=display_payload["quality"],
                captured_at=captured_at,
                state_label=(
                    "已通过策略门禁"
                    if exact_display
                    else "本局账本已确认，沿用持续状态"
                    if ledger_payload is not None
                    else "过渡帧，沿用上一稳定识别"
                    if carried_review
                    else "视觉识别，仅供核对"
                ),
            )
            if not self._update_ledger_counter(state) and (
                not exact_display
                or not self._update_live_counter(
                    state, hand_payload["codes"],
                )
            ):
                visible = visible_remaining_counter(
                    state, display_payload["codes"],
                )
                if visible is None:
                    self.counter_panel.show_unavailable("当前可见牌存在冲突")
                else:
                    remaining, unknown_count = visible
                    suffix = (
                        f"，另有 {unknown_count} 张弃牌未识别"
                        if unknown_count else ""
                    )
                    self.counter_panel.update_remaining(
                        remaining,
                        status_text=(
                            (
                                "本局跨帧已确认牌，剩余数量为上限"
                                if (
                                    ledger.get("phase") == "active"
                                    or continuity.get("active")
                                )
                                else "可见牌估算上限，不用于策略"
                            )
                            + suffix
                        ),
                        trusted=False,
                    )
        else:
            self.situation_panel.show_live_unavailable(
                target, reason, captured_at,
            )
            self.counter_panel.mark_reconciling(reason)

        if (
            decision.get("status") in {
                "recommendation", "needs_review", "terminal",
            }
            and (
                decision.get("action") != "discard"
                or hand_payload is not None
            )
        ):
            self.analysis_panel.update_live_state(state)
        else:
            self.analysis_panel.show_unavailable()
        sequence = state.get("bridge", {}).get("controller_sequence")
        if (
            sequence != self._last_live_event_sequence
            and decision.get("status") in {
                "recommendation", "needs_review", "terminal",
            }
        ):
            self.event_log_panel.append_live_state(state)
            self._last_live_event_sequence = sequence
        latency = state.get("latency_ms", {}).get("total", 0.0)
        capture_health = (state.get("bridge") or {}).get(
            "target_capture_health",
        ) or {}
        fps = capture_health.get("effective_fps_10s")
        revision = state.get("state_revision", "-")
        fps_text = f" | {fps:.1f} fps" if isinstance(fps, (int, float)) else ""
        self._set_status(
            f"{target} | {decision.get('status', 'unknown')} | "
            f"{latency:.0f} ms{fps_text} | rev {revision}"
        )

    def _load_clean_preview(self, target: str) -> dict | None:
        path = self._preview_dir / f"{target}.json"
        try:
            if time.time() - path.stat().st_mtime > 20.0:
                return None
            state = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if state.get("target_device") != target or state.get("error"):
            return None
        return state

    def _update_ledger_counter(self, state: dict) -> bool:
        payload = ledger_remaining_counter(state)
        if payload is None:
            return False
        remaining, health, unknown_count = payload
        status = health.get("status", "reconciling")
        exact = bool(health.get("counter_exact"))
        suffix = (
            "全部公开牌身份已确认"
            if exact
            else f"另有 {unknown_count} 个公开槽位或重叠关系待消歧"
            if unknown_count
            else "当前为已知信息上限"
        )
        self.counter_panel.update_remaining(
            remaining,
            status_text=f"持续记牌器：{status}；{suffix}",
            trusted=exact,
        )
        return True

    def _update_live_counter(
        self,
        state: dict,
        hand_codes: list[str],
    ) -> bool:
        remaining = live_remaining_counter(state, hand_codes)
        if remaining is None:
            return False
        continuity_remaining = visible_remaining_counter(state, hand_codes)
        used_carried_facts = False
        if continuity_remaining is not None:
            known_remaining, _unknown_count = continuity_remaining
            used_carried_facts = any(
                known_remaining[tile] < remaining[tile]
                for tile in ALL_KINDS
            )
            remaining = Counter({
                tile: min(remaining[tile], known_remaining[tile])
                for tile in ALL_KINDS
            })
        visible_count = (
            len(ALL_KINDS) * DECK_COUNT_PER_KIND - sum(remaining.values())
        )
        self.counter_panel.update_remaining(
            remaining,
            status_text=(
                f"本局跨帧已确认 {visible_count} 张牌，剩余数量为上限"
                if used_carried_facts
                else f"已核验 {visible_count} 张可见牌"
            ),
            trusted=not used_carried_facts,
        )
        return True

    def _on_state_changed(self) -> None:
        gs = self.gs
        my = gs.seats["self"]
        my_hand = my.hand

        sh = shanten(my_hand) if my_hand.closed_size() > 0 else 99
        self.situation_panel.update_info(sh, gs.deck_remaining, gs.current_turn)

        self.counter_panel.update_remaining(gs.remaining_counter())

        opponents = {
            seat: OpponentInfo(
                discards=list(s.discards),
                melds=[(m.type, m.tiles) for m in s.hand.melds],
                peng_count=s.peng_count,
                is_baojing=s.is_baojing,
                passed_tiles=list(s.passed_tiles),
            )
            for seat, s in gs.seats.items() if seat != "self"
        }

        self.analysis_panel.update_opponents(opponents)
        waits = (
            waiting_tiles(my_hand)
            if sh == 0 and my_hand.closed_size() > 0
            else []
        )

        last_event = gs.history[-1] if gs.history else None
        should_recommend = (
            last_event is not None
            and last_event.seat == "self"
            and last_event.type in ("draw", "deal")
            and not gs.finished
            and my_hand.closed_size() > 0
        )
        win_prob = 0.0
        expected = 0.0
        highlight = None
        if should_recommend:
            try:
                recs = recommend(
                    my_hand, opponents,
                    all_visible=gs.all_visible_tiles(),
                    simulations=LIVE_STRATEGY_SIMULATIONS,
                    rng=self._rng,
                )
                self.suggestion_panel.update_recommendations(recs)
                if recs:
                    win_prob = recs[0].attack.win_prob
                    expected = recs[0].attack.expected_score
                    highlight = recs[0].tile
            except Exception as e:
                self._set_status(f"推荐计算失败：{e}")
        else:
            # 非自己回合：清掉陈旧建议，避免误导
            self.suggestion_panel.update_recommendations([])

        # 手牌渲染放在推荐之后，才能高亮 #1 推荐牌
        self.situation_panel.update_hand(
            list(my_hand.closed.elements()), highlight=highlight
        )
        self.analysis_panel.update_self(sh, waits, win_prob, expected)

        new_events = gs.history[self._last_event_idx:]
        for ev in new_events:
            self.event_log_panel.append_event(ev)
        self._last_event_idx = len(gs.history)

        if gs.finished:
            winner = next(
                (s.seat for s in gs.seats.values() if s.is_winner),
                None,
            )
            if winner:
                self._set_status(f"局结束：{winner} 胡")
