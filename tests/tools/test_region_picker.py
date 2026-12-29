from PySide6.QtCore import QRect

from tools.region_picker import (
    _logical_rect_to_physical,
    _screen_for_global_rect,
)


class _Screen:
    def __init__(self, geometry: QRect) -> None:
        self._geometry = geometry

    def geometry(self) -> QRect:
        return self._geometry


def test_screen_selection_uses_largest_intersection() -> None:
    left = _Screen(QRect(-1280, 0, 1280, 1024))
    right = _Screen(QRect(0, 0, 1920, 1080))

    assert _screen_for_global_rect(
        QRect(-100, 100, 500, 500),
        [left, right],
    ) is right


def test_mixed_dpi_conversion_uses_monitor_local_origin() -> None:
    physical = _logical_rect_to_physical(
        QRect(2020, 100, 400, 200),
        QRect(1920, 0, 1707, 960),
        1.5,
        {"left": 1920, "top": 0, "width": 2560, "height": 1440},
    )

    assert physical == {"x": 2070, "y": 150, "w": 600, "h": 300}


def test_negative_origin_conversion_does_not_scale_global_offset() -> None:
    physical = _logical_rect_to_physical(
        QRect(-1180, 50, 200, 100),
        QRect(-1280, 0, 1280, 720),
        2.0,
        {"left": -2560, "top": 0, "width": 2560, "height": 1440},
    )

    assert physical == {"x": -2360, "y": 100, "w": 400, "h": 200}
