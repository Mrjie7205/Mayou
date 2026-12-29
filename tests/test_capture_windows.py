"""capture_windows 纯函数单测(不触发 mss/pygetwindow 惰性导入)。"""
from __future__ import annotations

from tools.capture_windows import safe_title, capture_filename


def test_safe_title_sanitizes():
    assert safe_title("V1-4") == "V1-4"
    assert safe_title("V1-5 (VM033...)") == "V1-5__VM033"
    assert safe_title("   ") == "win"


def test_capture_filename_format():
    name = capture_filename("V1-4", prefix="g1", ts=0)
    assert name.startswith("g1__V1-4__")
    assert name.endswith(".png")
    # 无前缀
    assert capture_filename("V1-7", ts=0).startswith("V1-7__")
