"""当前局势面板：显示自己的核心数字 + 自己手牌的简要展示。"""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QVBoxLayout,
    QWidget,
)

from src.engine.tiles import Tile, parse


class SituationPanel(QGroupBox):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("当前局势", parent)
        self._info = QLabel("等待发牌...")
        self._info.setStyleSheet("color: #80cbc4; font-weight: bold;")
        self._hand_label = QLabel("")
        self._hand_label.setWordWrap(True)
        self._hand_label.setStyleSheet(
            "background: #1e1e1e; padding: 6px; "
            "font-size: 14px; letter-spacing: 4px;"
        )
        layout = QVBoxLayout(self)
        layout.addWidget(self._info)
        layout.addWidget(QLabel("我的手牌："))
        layout.addWidget(self._hand_label)
        layout.addStretch()

    def update_info(self, shanten: int, deck_remaining: int, turn: str) -> None:
        seat_name = {
            "self": "自己", "left": "上家",
            "across": "对家", "right": "下家",
        }.get(turn, turn)
        head = "听牌" if shanten == 0 else f"{shanten} 向听"
        self._info.setText(
            f"{head} | 牌墩剩 {deck_remaining} 张 | 当前轮：{seat_name}"
        )

    def update_hand(self, tiles: list[Tile], highlight: Tile | None = None) -> None:
        """渲染手牌。highlight 非 None 时，给推荐要打的那张加底色高亮 + ► 标记。"""
        sorted_tiles = sorted(tiles, key=lambda t: (t.case, t.num))
        parts = []
        for t in sorted_tiles:
            color = "#e57373" if t.is_red else "#e0e0e0"
            if highlight is not None and t == highlight:
                parts.append(
                    f'<span style="color: {color}; background-color: #4a3f1e;'
                    f' font-weight: bold;">►{t.display_name}</span>'
                )
            else:
                parts.append(
                    f'<span style="color: {color};">{t.display_name}</span>'
                )
        self._hand_label.setText("".join(parts))

    def update_live_hand(
        self,
        codes: list[str],
        highlight_code: str | None,
        target: str,
        *,
        top_codes: list[str] | None = None,
        bottom_codes: list[str] | None = None,
        hand_quality: dict | None = None,
        captured_at: str | None = None,
        decision_mode: str | None = None,
        state_label: str | None = None,
    ) -> None:
        tiles = self._parse_codes(codes)
        highlight = None
        if highlight_code:
            try:
                highlight = parse(highlight_code)
            except ValueError:
                pass
        quality = hand_quality or {}
        closed = int(quality.get("closed_tile_count", len(tiles)))
        meld = int(quality.get("meld_tile_count", 0))
        visible = int(quality.get("visible_total", closed + meld))
        min_confidence = float(quality.get("min_confidence", 0.0))
        mode = "严格门禁" if decision_mode == "strict" else "降级门禁"
        timestamp = f" | {captured_at}" if captured_at else ""
        self._info.setText(
            f"{target}{timestamp} | {state_label or f'已通过{mode}'}\n"
            f"手牌 {closed} + 堆牌 {meld} = {visible} | "
            f"最低置信度 {min_confidence:.0%}"
        )
        color = "#81c784" if state_label is None else "#80cbc4"
        self._info.setStyleSheet(f"color: {color}; font-weight: bold;")

        if top_codes is not None or bottom_codes is not None:
            top = self._parse_codes(top_codes or [])
            bottom = self._parse_codes(bottom_codes or [])
            parts = []
            if top:
                parts.append("上层：" + self._render_tiles(top, highlight))
            if bottom:
                parts.append("下层：" + self._render_tiles(bottom, highlight))
            self._hand_label.setText("<br>".join(parts))
        else:
            self._hand_label.setText(self._render_tiles(tiles, highlight))

    def show_live_unavailable(
        self,
        target: str,
        reason: str,
        captured_at: str | None = None,
    ) -> None:
        """Clear stale cards whenever the current frame is not strategy-safe."""
        timestamp = f" | {captured_at}" if captured_at else ""
        passive_status = {
            "本局结算已显示，请确认继续": "本局结算中",
            "准备按钮已显示，请准备下一局": "等待下一局准备",
            "动画或发牌过渡帧": "牌局过渡中",
        }.get(reason)
        status = passive_status or "当前手牌不可用于策略"
        color = "#80cbc4" if passive_status else "#ef9a9a"
        self._info.setText(f"{target}{timestamp} | {status}")
        self._info.setStyleSheet(f"color: {color}; font-weight: bold;")
        self._hand_label.setText(reason or "等待稳定的本账号决策画面")

    @staticmethod
    def _parse_codes(codes: list[str]) -> list[Tile]:
        tiles = []
        for code in codes:
            try:
                tiles.append(parse(code))
            except ValueError:
                continue
        return tiles

    @staticmethod
    def _render_tiles(tiles: list[Tile], highlight: Tile | None) -> str:
        parts = []
        for tile in tiles:
            color = "#e57373" if tile.is_red else "#e0e0e0"
            background = (
                " background-color: #4a3f1e; font-weight: bold;"
                if highlight is not None and tile == highlight else ""
            )
            marker = "▮" if highlight is not None and tile == highlight else ""
            parts.append(
                f'<span style="color: {color};{background}">'
                f'{marker}{tile.display_name}</span>'
            )
        return "　".join(parts)
