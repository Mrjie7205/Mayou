import cv2
import numpy as np

from tools.adb.create_host_room import (
    expected_room_defaults_selected,
    page_matches,
    round_count_selected,
    room_code_is_valid,
)


def test_room_code_requires_exactly_six_digits():
    assert room_code_is_valid("264178")
    assert not room_code_is_valid("26417")
    assert not room_code_is_valid("2641788")
    assert not room_code_is_valid("264A78")


def test_page_match_uses_verified_action_flag():
    state = {"actions": {"friend_room_page": True}}

    assert page_matches(state, "friend_room_page")
    assert not page_matches(state, "game_selector_page")


def test_expected_room_defaults_require_all_three_green_radios():
    image = np.zeros((720, 1280, 3), dtype=np.uint8)
    for y1, y2 in ((300, 345), (385, 430), (465, 510)):
        image[y1:y2, 350:405] = (20, 190, 40)

    assert expected_room_defaults_selected(image)

    image[465:510, 350:405] = 0
    assert not expected_room_defaults_selected(image)


def test_eight_round_setting_uses_the_top_left_radio():
    image = np.zeros((720, 1280, 3), dtype=np.uint8)
    for y1, y2 in ((217, 262), (385, 430), (465, 510)):
        image[y1:y2, 350:405] = (20, 190, 40)

    assert round_count_selected(image, 8)
    assert expected_room_defaults_selected(image, 8)
    assert not expected_room_defaults_selected(image, 24)
