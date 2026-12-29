"""记牌器面板：20 字号 × 大小写 × 红黑 × 剩余张数。"""
from __future__ import annotations

from collections import Counter

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QGridLayout,
    QGroupBox,
    QLabel,
    QVBoxLayout,
    QWidget,
)

from src.engine.tiles import LOWER_NAMES, UPPER_NAMES, Tile


class CounterPanel(QGroupBox):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("记牌器", parent)
        self._cells: dict[Tile, QLabel] = {}
        self._has_confirmed_data = False
        outer = QVBoxLayout(self)
        self._status = QLabel("等待完整识别")
        self._status.setStyleSheet("color: #888; font-size: 12px;")
        outer.addWidget(self._status)
        outer.addWidget(self._make_section("小写", "L", LOWER_NAMES))
        outer.addWidget(self._make_section("大写", "U", UPPER_NAMES))
        outer.addStretch()

    def _make_section(self, title: str, case: str, names: list[str]) -> QWidget:
        wrap = QWidget()
        v = QVBoxLayout(wrap)
        v.setContentsMargins(0, 0, 0, 0)
        title_lbl = QLabel(title)
        title_lbl.setStyleSheet("color: #888;")
        v.addWidget(title_lbl)
        grid = QGridLayout()
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(2)
        v.addLayout(grid)
        for n in range(1, 11):
            tile = Tile(case, n)
            cell = QLabel(self._format(tile, 4))
            cell.setAlignment(Qt.AlignmentFlag.AlignCenter)
            cell.setStyleSheet(self._cell_style(tile, 4))
            grid.addWidget(cell, (n - 1) // 5, (n - 1) % 5)
            self._cells[tile] = cell
        return wrap

    def update_remaining(
        self,
        counter: Counter,
        *,
        status_text: str = "当前决策帧已完整核验",
        trusted: bool = True,
    ) -> None:
        self._has_confirmed_data = True
        self._status.setText(status_text)
        color = "#69f0ae" if trusted else "#ffb74d"
        self._status.setStyleSheet(f"color: {color}; font-size: 12px;")
        for tile, label in self._cells.items():
            count = counter.get(tile, 0)
            label.setText(self._format(tile, count, trusted=trusted))
            label.setStyleSheet(self._cell_style(tile, count))

    def show_unavailable(self, reason: str = "等待完整识别") -> None:
        if self._has_confirmed_data:
            self._status.setText(f"核对中：{reason}；保留上一确认状态")
            self._status.setStyleSheet(
                "color: #ffb74d; font-size: 12px;",
            )
            return
        self._status.setText(reason)
        self._status.setStyleSheet("color: #888; font-size: 12px;")
        for tile, label in self._cells.items():
            label.setText(f"{tile.display_name[1]} ?")
            label.setStyleSheet(
                "color: #757575; font-size: 13px; padding: 3px 6px;"
            )

    def mark_reconciling(self, reason: str) -> None:
        self.show_unavailable(reason)

    def reset_round(self, reason: str = "等待新一局首个确认状态") -> None:
        """Drop the previous round instead of presenting it as current data."""
        self._has_confirmed_data = False
        self._status.setText(reason)
        self._status.setStyleSheet("color: #888; font-size: 12px;")
        for tile, label in self._cells.items():
            label.setText(f"{tile.display_name[1]} ?")
            label.setStyleSheet(
                "color: #757575; font-size: 13px; padding: 3px 6px;"
            )

    @staticmethod
    def _format(tile: Tile, count: int, *, trusted: bool = True) -> str:
        red_dot = "🔴" if tile.is_red else ""
        qualifier = "" if trusted else "≤"
        return f"{tile.display_name[1]} {qualifier}{count}{red_dot}"

    @staticmethod
    def _cell_style(tile: Tile, count: int) -> str:
        if count == 0:
            color = "#9e9e9e"
        elif count == 1:
            color = "#ffd54f"
        elif tile.is_red:
            color = "#ff6b6b"
        else:
            color = "#f5f5f5"
        weight = "bold" if count <= 1 or tile.is_red else "normal"
        return (
            f"color: {color}; font-size: 13px; "
            f"font-weight: {weight}; padding: 3px 6px;"
        )
