"""屏幕区域框选工具。

启动后弹出半透明全屏遮罩，鼠标按下-拖动-松开框选一个矩形。
框选完成后弹出输入框让用户命名该区域，写入 assets/configs/redfinger.json
的 regions 字段。

支持**连续框多个区域**：每次命名保存后会自动回到遮罩，继续框下一个。
按 Esc 退出。

典型用法：
    python -m tools.region_picker
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Iterable

import mss

from PySide6.QtCore import QPoint, QRect, Qt, QTimer
from PySide6.QtGui import (
    QColor,
    QKeySequence,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QPen,
    QShortcut,
)
from PySide6.QtWidgets import (
    QApplication,
    QInputDialog,
    QMessageBox,
    QWidget,
)


CONFIG_PATH = (
    Path(__file__).resolve().parent.parent
    / "assets"
    / "configs"
    / "redfinger.json"
)


def _device_pixel_ratio(screen=None) -> float:
    screen = screen or QApplication.primaryScreen()
    if screen is None:
        return 1.0
    return float(screen.devicePixelRatio())


def _virtual_geometry(screens: Iterable | None = None) -> QRect:
    screens = list(screens if screens is not None else QApplication.screens())
    if not screens:
        return QRect(0, 0, 1, 1)
    geometry = QRect(screens[0].geometry())
    for screen in screens[1:]:
        geometry = geometry.united(screen.geometry())
    return geometry


def _screen_for_global_rect(rect: QRect, screens: Iterable | None = None):
    screens = list(screens if screens is not None else QApplication.screens())
    if not screens:
        return None
    return max(
        screens,
        key=lambda screen: (
            screen.geometry().intersected(rect).width()
            * screen.geometry().intersected(rect).height(),
            screen.geometry().contains(rect.center()),
        ),
    )


def _mss_monitors() -> list[dict]:
    with mss.MSS() as capture:
        return [dict(monitor) for monitor in capture.monitors[1:]]


def _matching_mss_monitor(screen, monitors: list[dict]) -> dict | None:
    if screen is None or not monitors:
        return None
    geometry = screen.geometry()
    ratio = _device_pixel_ratio(screen)
    expected_width = round(geometry.width() * ratio)
    expected_height = round(geometry.height() * ratio)
    is_primary = screen is QApplication.primaryScreen()

    def score(monitor: dict) -> tuple[float, float]:
        primary_penalty = 0.0
        if bool(monitor.get("is_primary", False)) != is_primary:
            primary_penalty = 10_000_000.0
        size_error = abs(int(monitor["width"]) - expected_width) + abs(
            int(monitor["height"]) - expected_height
        )
        direction_error = (
            (0 if (int(monitor["left"]) < 0) == (geometry.x() < 0) else 1)
            + (0 if (int(monitor["top"]) < 0) == (geometry.y() < 0) else 1)
        )
        return primary_penalty + size_error, float(direction_error)

    return min(monitors, key=score)


def _logical_rect_to_physical(
    rect: QRect,
    screen_geometry: QRect,
    ratio: float,
    monitor: dict,
) -> dict[str, int]:
    """Convert Qt global logical coordinates through one monitor's origin."""
    local_x = rect.x() - screen_geometry.x()
    local_y = rect.y() - screen_geometry.y()
    return {
        "x": int(monitor["left"]) + int(round(local_x * ratio)),
        "y": int(monitor["top"]) + int(round(local_y * ratio)),
        "w": int(round(rect.width() * ratio)),
        "h": int(round(rect.height() * ratio)),
    }


class RegionPicker(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setGeometry(_virtual_geometry())
        self._start: QPoint | None = None
        self._end: QPoint | None = None

        # 全局 Esc 退出（不依赖窗口焦点）
        self._esc_shortcut = QShortcut(QKeySequence(Qt.Key.Key_Escape), self)
        self._esc_shortcut.setContext(Qt.ShortcutContext.ApplicationShortcut)
        self._esc_shortcut.activated.connect(QApplication.quit)

    def showEvent(self, event):
        super().showEvent(event)
        self.activateWindow()
        self.raise_()
        self.setFocus()

    def paintEvent(self, _event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(0, 0, 0, 120))
        if self._start and self._end:
            rect = QRect(self._start, self._end).normalized()
            painter.setCompositionMode(
                QPainter.CompositionMode.CompositionMode_Clear
            )
            painter.fillRect(rect, Qt.GlobalColor.transparent)
            painter.setCompositionMode(
                QPainter.CompositionMode.CompositionMode_SourceOver
            )
            pen = QPen(QColor(255, 80, 80), 2)
            painter.setPen(pen)
            painter.drawRect(rect)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        self._start = event.position().toPoint()
        self._end = self._start
        self.update()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._start is None:
            return
        self._end = event.position().toPoint()
        self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._start is None:
            return
        self._end = event.position().toPoint()
        rect = QRect(self._start, self._end).normalized()
        if rect.width() < 5 or rect.height() < 5:
            self._start = None
            self._end = None
            self.update()
            return
        self.hide()
        QTimer.singleShot(120, lambda: self._after_pick(rect))

    def _after_pick(self, rect: QRect) -> None:
        self._save_region(rect)
        self._start = None
        self._end = None
        self.show()
        self.update()

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Escape:
            self.close()
            QApplication.quit()

    def _save_region(self, rect: QRect) -> None:
        name, ok = QInputDialog.getText(
            None,
            "区域命名",
            "请输入区域名（如 my_hand / discard_self / meld_left / baojing_indicator）。\n"
            "取消则丢弃本次框选；保存后会回到遮罩继续框下一个，按 Esc 退出。",
        )
        if not ok or not name:
            return
        # Widget-local coordinates start at the virtual desktop's top-left.
        # Resolve the selected monitor before applying its DPR; multiplying a
        # secondary monitor's global X/Y by the primary DPR causes the large
        # jumps seen on mixed-DPI desktops.
        global_rect = rect.translated(self.geometry().topLeft())
        screen = _screen_for_global_rect(global_rect)
        if screen is None:
            QMessageBox.warning(None, "保存失败", "无法确定框选区域所在屏幕")
            return
        ratio = _device_pixel_ratio(screen)
        monitor = _matching_mss_monitor(screen, _mss_monitors())
        if monitor is None:
            QMessageBox.warning(None, "保存失败", "无法匹配屏幕截图坐标系")
            return
        screen_geometry = screen.geometry()
        if not screen_geometry.contains(global_rect):
            QMessageBox.warning(
                None,
                "保存失败",
                "框选区域跨越了两个屏幕；请把区域完整放在同一屏幕内。",
            )
            return
        physical = _logical_rect_to_physical(
            global_rect,
            screen_geometry,
            ratio,
            monitor,
        )
        logical_global = {
            "x": global_rect.x(),
            "y": global_rect.y(),
            "w": global_rect.width(),
            "h": global_rect.height(),
        }
        local_logical = {
            "x": global_rect.x() - screen_geometry.x(),
            "y": global_rect.y() - screen_geometry.y(),
            "w": global_rect.width(),
            "h": global_rect.height(),
        }
        normalized = {
            "x": round(local_logical["x"] / screen_geometry.width(), 8),
            "y": round(local_logical["y"] / screen_geometry.height(), 8),
            "w": round(local_logical["w"] / screen_geometry.width(), 8),
            "h": round(local_logical["h"] / screen_geometry.height(), 8),
        }
        CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
        config: dict = {}
        if CONFIG_PATH.exists():
            try:
                config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                config = {}
        config.setdefault("platform", "redfinger")
        config.setdefault("regions", {})
        config.setdefault("region_calibrations", {})
        region_name = name.strip()
        config["coordinate_space"] = "mss_physical_global_v2"
        config["regions"][region_name] = physical
        config["region_calibrations"][region_name] = {
            "schema": "mayou.region-calibration.v2",
            "saved_at": datetime.now().astimezone().isoformat(),
            "logical_global": logical_global,
            "screen_local_logical": local_logical,
            "normalized_to_screen": normalized,
            "physical_global": physical,
            "screen": {
                "name": screen.name(),
                "device_pixel_ratio": ratio,
                "logical_geometry": {
                    "x": screen_geometry.x(),
                    "y": screen_geometry.y(),
                    "w": screen_geometry.width(),
                    "h": screen_geometry.height(),
                },
                "mss_monitor": {
                    "left": int(monitor["left"]),
                    "top": int(monitor["top"]),
                    "width": int(monitor["width"]),
                    "height": int(monitor["height"]),
                },
            },
        }
        CONFIG_PATH.write_text(
            json.dumps(config, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        QMessageBox.information(
            None,
            "已保存",
            f"区域 [{name}] 写入 {CONFIG_PATH.name}\n"
            f"物理像素 x={physical['x']} y={physical['y']} "
            f"w={physical['w']} h={physical['h']} (DPI ratio={ratio:.2f})",
        )


def main() -> int:
    app = QApplication(sys.argv)
    picker = RegionPicker()
    picker.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
