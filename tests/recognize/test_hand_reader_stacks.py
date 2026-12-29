from pathlib import Path

import cv2
import numpy as np

import src.recognize.hand_reader as hand_reader
from src.recognize.hand_reader import (
    bottom_cells,
    load_templates,
    read_hand_image,
)


ROOT = Path(__file__).resolve().parents[2]


def _card(img, x, y, w=78, h=77):
    img[y:y + h, x:x + w] = 235


def test_top_cards_follow_bottom_columns():
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    for x in (250, 332, 414):
        _card(img, x, 619, h=93)
    _card(img, 332, 540)
    _card(img, 332, 461)

    hand = read_hand_image(img, templates={})

    assert len(hand["bottom"]) == 3
    assert len(hand["top"]) == 2
    assert hand["detected_count"] == 5
    assert hand["top_occluded"] is False


def test_full_bottom_row_keeps_the_leftmost_card():
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    for x in range(167, 167 + 10 * 81, 81):
        _card(img, x, 619, w=79, h=93)

    cells = bottom_cells(img)

    assert len(cells) == 10
    assert cells[0][0] == 167


def test_false_valleys_inside_a_card_fall_back_to_even_bottom_cells():
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    img[619:712, 453:697] = 235
    img[619:712, 635:641] = 0
    img[619:712, 675:681] = 0

    cells = bottom_cells(img)

    assert len(cells) == 3
    assert [right - left for left, right, _y0, _y1 in cells] == [81, 82, 81]


def test_action_bar_marks_covered_higher_stack_as_lower_bound():
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    _card(img, 700, 619, h=93)
    _card(img, 700, 540)
    _card(img, 700, 461)

    hand = read_hand_image(img, templates={}, action_bar=True)

    assert hand["detected_count"] == 2
    assert hand["top_occluded"] is True


def test_horizontal_center_tile_is_not_a_third_hand_level():
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    for x in (534, 616):
        _card(img, x, 619, w=80, h=93)
        _card(img, x, 540, w=80)
        _card(img, x, 461, w=80)
    img[382:460, 520:780] = 235

    hand = read_hand_image(img, templates={})

    assert len(hand["bottom"]) == 2
    assert len(hand["top"]) == 4


def test_vertical_card_at_third_hand_level_is_preserved():
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    _card(img, 534, 619, w=80, h=93)
    for y in (540, 461, 382):
        _card(img, 534, y, w=80)

    hand = read_hand_image(img, templates={})

    assert len(hand["bottom"]) == 1
    assert len(hand["top"]) == 3


def test_curated_templates_replace_older_samples(tmp_path):
    kind = tmp_path / "upper_8"
    kind.mkdir()
    cv2.imwrite(str(kind / "old.png"), np.full((20, 20, 3), 40, dtype=np.uint8))
    cv2.imwrite(
        str(kind / "curated-live.png"),
        np.full((20, 20, 3), 220, dtype=np.uint8),
    )

    templates = load_templates(str(tmp_path))

    assert len(templates["upper_8"]) == 1
    assert int(templates["upper_8"][0].mean()) == 220


def test_real_stacked_lower_ten_is_not_confused_with_lower_seven():
    frame = cv2.imread(str(
        ROOT
        / "tests"
        / "cv_fixtures"
        / "20260727-recognition"
        / "stacked-l10-hand.png"
    ))
    templates = load_templates(str(
        ROOT / "assets" / "templates" / "redfinger" / "tiles"
    ))

    assert frame is not None
    hand = read_hand_image(frame, templates)
    observations = {
        item["position_key"]: item
        for item in hand["observations"]
    }

    assert [code for code, _score in hand["top"][-2:]] == ["L10", "L10"]
    assert all(score >= 0.94 for _code, score in hand["top"][-2:])
    for key in ("top:779:1", "top:779:2"):
        assert observations[key]["code"] == "L10"
        assert observations[key]["runner_up_code"] == "L7"
        assert observations[key]["margin"] >= 0.07


def test_round_start_hand_is_complete_before_pointer_occlusion():
    frame = cv2.imread(str(
        ROOT
        / "tests"
        / "cv_fixtures"
        / "20260728-recognition"
        / "round3-pointer-clear-hand.png"
    ))
    templates = load_templates(str(
        ROOT / "assets" / "templates" / "redfinger" / "tiles"
    ))

    assert frame is not None
    hand = read_hand_image(frame, templates)
    observations = {
        item["position_key"]: item
        for item in hand["observations"]
    }

    assert [code for code, _score in hand["top"]] == [
        "L4", "L5", "U7", "L7", "L9",
    ]
    assert [code for code, _score in hand["bottom"]] == [
        "U1", "L2", "U3", "U4", "U5",
        "L6", "U7", "L7", "L8", "U9",
    ]
    assert hand["detected_count"] == 15
    assert hand["hand_occluded"] is False
    assert observations["top:931:1"]["code"] == "L9"
    assert observations["top:931:1"]["confidence"] >= 0.95


def test_tenpai_badges_and_pointer_keep_exact_round_start_hand():
    frame = cv2.imread(str(
        ROOT
        / "tests"
        / "cv_fixtures"
        / "20260728-recognition"
        / "round7-tenpai-badges-pointer.png"
    ))
    templates = load_templates(str(
        ROOT / "assets" / "templates" / "redfinger" / "tiles"
    ))

    assert frame is not None
    hand = read_hand_image(frame, templates)
    observations = {
        item["position_key"]: item
        for item in hand["observations"]
    }

    assert [code for code, _score in hand["top"]] == [
        "U2", "L2", "L6", "L7", "L7", "L8", "L10",
    ]
    assert [code for code, _score in hand["bottom"]] == [
        "U2", "U4", "U5", "U6", "U7", "U8", "U9", "U10",
    ]
    assert hand["detected_count"] == 15
    assert hand["hand_occluded"] is False
    assert observations["top:289:1"]["context"] == "hand_hint"
    assert observations["top:534:1"]["context"] == "hand_hint"
    assert observations["bottom:820"]["pointer_consensus"] is True


def test_stacked_tenpai_badge_suppression_recovers_upper_six():
    frame = cv2.imread(str(
        ROOT
        / "tests"
        / "cv_fixtures"
        / "20260728-recognition"
        / "round8-tenpai-badge-stuck.png"
    ))
    templates = load_templates(str(
        ROOT / "assets" / "templates" / "redfinger" / "tiles"
    ))

    assert frame is not None
    hand = read_hand_image(frame, templates)
    observations = {
        item["position_key"]: item
        for item in hand["observations"]
    }

    assert [code for code, _score in hand["top"]] == ["U6", "U9", "L9"]
    assert [code for code, _score in hand["bottom"]] == [
        "L2", "U4", "U5", "U6", "L7", "U9",
    ]
    assert hand["detected_count"] == 9
    result = observations["top:616:1"]
    assert result["code"] == "U6"
    assert result["context"] in {"hand", "hand_hint_suppressed"}
    assert result["confidence"] >= 0.60


def test_room243804_top_upper_nine_is_distinct_from_real_lower_nine():
    templates = load_templates(str(
        ROOT / "assets" / "templates" / "redfinger" / "tiles"
    ))
    upper_frame = cv2.imread(str(
        ROOT
        / "tests"
        / "cv_fixtures"
        / "20260812-discard-u9-room243804"
        / "room243804-v1-4-discard-event888.png"
    ))
    lower_frame = cv2.imread(str(
        ROOT
        / "tests"
        / "cv_fixtures"
        / "20260728-recognition"
        / "round3-pointer-clear-hand.png"
    ))

    assert upper_frame is not None
    assert lower_frame is not None
    upper_hand = read_hand_image(upper_frame, templates)
    lower_hand = read_hand_image(lower_frame, templates)
    upper = {
        item["position_key"]: item
        for item in upper_hand["observations"]
    }["top:820:1"]
    lower = {
        item["position_key"]: item
        for item in lower_hand["observations"]
    }["top:931:1"]

    assert upper["code"] == "U9"
    assert upper["confidence"] >= 0.65
    assert upper["runner_up_code"] != "U9"
    assert lower["code"] == "L9"
    assert lower["confidence"] >= 0.95


def test_room806213_post_chi_top_upper_nine_is_scoped_to_compressed_hand():
    templates = load_templates(str(
        ROOT / "assets" / "templates" / "redfinger" / "tiles"
    ))
    frame = cv2.imread(str(
        ROOT
        / "tests"
        / "cv_fixtures"
        / "20260812-post-chi-top-u9-room806213"
        / "room806213-v1-7-post-chi-u9-event1302.png"
    ))
    x820_frame = cv2.imread(str(
        ROOT
        / "tests"
        / "cv_fixtures"
        / "20260812-discard-u9-room243804"
        / "room243804-v1-4-discard-event888.png"
    ))
    lower_frame = cv2.imread(str(
        ROOT
        / "tests"
        / "cv_fixtures"
        / "20260728-recognition"
        / "round3-pointer-clear-hand.png"
    ))

    assert frame is not None
    assert x820_frame is not None
    assert lower_frame is not None
    hand = read_hand_image(frame, templates)
    observations = {
        item["position_key"]: item
        for item in hand["observations"]
    }
    upper = observations["top:861:1"]

    assert upper["code"] == "U9"
    assert upper["confidence"] >= 0.65
    assert upper["ambiguous"] is False
    assert [code for code, _score in hand["bottom"]] == [
        "L1", "L2", "L3", "L4", "L5", "L6", "U7", "U10",
    ]

    # Position-scoped evidence must not alter the earlier x820 U9 or a real L9.
    x820 = {
        item["position_key"]: item
        for item in read_hand_image(x820_frame, templates)["observations"]
    }["top:820:1"]
    lower = {
        item["position_key"]: item
        for item in read_hand_image(lower_frame, templates)["observations"]
    }["top:931:1"]
    assert x820["code"] == "U9"
    assert x820["confidence"] >= 0.65
    assert lower["code"] == "L9"
    assert lower["confidence"] >= 0.95


def test_room377694_post_peng_top_upper_six_is_scoped_to_compact_hand():
    templates = load_templates(str(
        ROOT / "assets" / "templates" / "redfinger" / "tiles"
    ))
    frame = cv2.imread(str(
        ROOT
        / "tests"
        / "cv_fixtures"
        / "20260812-post-peng-top-u6-room377694"
        / "room377694-v1-6-post-peng-u6-event1317.png"
    ))

    assert frame is not None
    hand = read_hand_image(frame, templates)
    observations = {
        item["position_key"]: item
        for item in hand["observations"]
    }

    upper = observations["top:535:1"]
    assert upper["code"] == "U6"
    assert upper["confidence"] >= 0.65
    assert upper["ambiguous"] is False

    # The scoped U6 must not alter the real L6 above it or the bottom U6.
    assert observations["top:535:2"]["code"] == "L6"
    assert observations["top:535:2"]["confidence"] >= 0.90
    assert observations["bottom:494"]["code"] == "U6"
    assert observations["bottom:494"]["confidence"] >= 0.75
    assert [code for code, _score in hand["top"]] == ["U6", "L6"]
    assert [code for code, _score in hand["bottom"]] == [
        "L5", "U6", "U7", "U8",
    ]


def test_room243804_ting_badged_upper_four_is_scoped_to_its_stack_level():
    frame = cv2.imread(str(
        ROOT
        / "tests"
        / "cv_fixtures"
        / "20260812-discard-u4-ting-room243804"
        / "room243804-v1-4-discard-event951.png"
    ))
    templates = load_templates(str(
        ROOT / "assets" / "templates" / "redfinger" / "tiles"
    ))

    assert frame is not None
    hand = read_hand_image(frame, templates)
    observations = {
        item["position_key"]: item
        for item in hand["observations"]
    }

    upper = observations["top:575:1"]
    lower = observations["top:575:2"]
    assert upper["code"] == "U4"
    assert upper["confidence"] >= 0.65
    assert upper["runner_up_code"] != "U4"
    assert lower["code"] == "L4"
    assert lower["confidence"] >= 0.80


def test_room982402_ting_badged_upper_six_is_scoped_to_its_stack_level():
    frame = cv2.imread(str(
        ROOT
        / "tests"
        / "cv_fixtures"
        / "20260812-post-chi-top-u6-ting-room982402"
        / "room982402-v1-6-discard-event2085.png"
    ))
    templates = load_templates(str(
        ROOT / "assets" / "templates" / "redfinger" / "tiles"
    ))

    assert frame is not None
    hand = read_hand_image(frame, templates)
    observations = {
        item["position_key"]: item
        for item in hand["observations"]
    }

    upper = observations["top:575:1"]
    assert upper["code"] == "U6"
    assert upper["confidence"] >= 0.65
    assert upper["ambiguous"] is False
    assert [code for code, _score in hand["top"]] == ["U6"]
    assert [code for code, _score in hand["bottom"]] == [
        "L3", "L4", "U6", "U7", "U8",
    ]


def test_room954373_post_chi_stacked_upper_eights_are_position_scoped():
    frame = cv2.imread(str(
        ROOT
        / "tests"
        / "cv_fixtures"
        / "20260812-post-chi-stacked-u8-room954373"
        / "room954373-v1-6-discard-event2645.png"
    ))
    templates = load_templates(str(
        ROOT / "assets" / "templates" / "redfinger" / "tiles"
    ))

    assert frame is not None
    hand = read_hand_image(frame, templates)
    observations = {
        item["position_key"]: item
        for item in hand["observations"]
    }

    lower = observations["top:657:1"]
    upper = observations["top:657:2"]
    assert lower["code"] == "U8"
    assert lower["confidence"] >= 0.65
    assert lower["ambiguous"] is False
    assert upper["code"] == "U8"
    assert upper["confidence"] >= 0.65
    assert upper["ambiguous"] is False
    assert [code for code, _score in hand["top"]] == [
        "L1", "L1", "L7", "U8", "U8",
    ]
    assert [code for code, _score in hand["bottom"]] == [
        "U1", "U2", "L6", "U7", "U8", "U9", "U10",
    ]

    # The two real crops are not eligible in generic hand-top contexts.
    generic_u8 = templates.images_for_contexts(
        "upper_8", ("hand_top", "hand"),
    )
    level_one_u8 = templates.images_for_contexts(
        "upper_8", ("hand_top_x657_level1",),
    )
    level_two_u8 = templates.images_for_contexts(
        "upper_8", ("hand_top_x657_level2",),
    )
    assert len(level_one_u8) == 1
    assert len(level_two_u8) == 1
    assert not any(
        np.array_equal(level_one_u8[0], image)
        for image in generic_u8
    )
    assert not any(
        np.array_equal(level_two_u8[0], image)
        for image in generic_u8
    )


def test_room925317_post_chi_stacked_upper_eights_are_position_scoped():
    frame = cv2.imread(str(
        ROOT
        / "tests"
        / "cv_fixtures"
        / "20260812-post-chi-stacked-u8-room925317"
        / "room925317-v1-4-discard-event3996.png"
    ))
    templates = load_templates(str(
        ROOT / "assets" / "templates" / "redfinger" / "tiles"
    ))

    assert frame is not None
    hand = read_hand_image(frame, templates)
    observations = {
        item["position_key"]: item
        for item in hand["observations"]
    }

    lower = observations["top:616:1"]
    upper = observations["top:616:2"]
    assert lower["code"] == "U8"
    assert lower["confidence"] >= 0.65
    assert lower["ambiguous"] is False
    assert upper["code"] == "U8"
    assert upper["confidence"] >= 0.65
    assert upper["ambiguous"] is False
    assert [code for code, _score in hand["top"]] == ["U8", "U8"]
    assert [code for code, _score in hand["bottom"]] == [
        "U6", "L7", "U8", "L9",
    ]
    assert hand["detected_count"] == 6

    generic_u8 = templates.images_for_contexts(
        "upper_8", ("hand_top", "hand"),
    )
    level_one_u8 = templates.images_for_contexts(
        "upper_8", ("hand_top_x616_level1",),
    )
    level_two_u8 = templates.images_for_contexts(
        "upper_8", ("hand_top_x616_level2",),
    )
    assert len(level_one_u8) == 1
    assert len(level_two_u8) == 1
    assert not any(
        np.array_equal(level_one_u8[0], image)
        for image in generic_u8
    )
    assert not any(
        np.array_equal(level_two_u8[0], image)
        for image in generic_u8
    )


def test_room204440_post_chi_upper_nine_is_position_scoped():
    frame = cv2.imread(str(
        ROOT
        / "tests"
        / "cv_fixtures"
        / "20260812-post-chi-top-u9-room204440"
        / "room204440-v1-7-discard-event4211.png"
    ))
    templates = load_templates(str(
        ROOT / "assets" / "templates" / "redfinger" / "tiles"
    ))

    assert frame is not None
    hand = read_hand_image(frame, templates)
    observations = {
        item["position_key"]: item
        for item in hand["observations"]
    }

    upper_nine = observations["top:656:1"]
    assert upper_nine["code"] == "U9"
    assert upper_nine["confidence"] >= 0.65
    assert upper_nine["ambiguous"] is False
    assert [code for code, _score in hand["top"]] == [
        "L2", "L2", "L7", "U9",
    ]
    assert [code for code, _score in hand["bottom"]] == [
        "U2", "U7", "U8", "U9", "U10",
    ]

    generic_u9 = templates.images_for_contexts(
        "upper_9", ("hand_top", "hand"),
    )
    scoped_u9 = templates.images_for_contexts(
        "upper_9", ("hand_top_x656_level1",),
    )
    assert len(scoped_u9) == 1
    assert not any(
        np.array_equal(scoped_u9[0], image)
        for image in generic_u9
    )


def test_room177475_discard_upper_nine_is_position_scoped():
    frame = cv2.imread(str(
        ROOT
        / "tests"
        / "cv_fixtures"
        / "20260812-discard-top-u9-room177475"
        / "room177475-v1-5-discard-event223.png"
    ))
    templates = load_templates(str(
        ROOT / "assets" / "templates" / "redfinger" / "tiles"
    ))

    assert frame is not None
    hand = read_hand_image(frame, templates)
    observations = {
        item["position_key"]: item
        for item in hand["observations"]
    }

    upper_nine = observations["top:779:1"]
    assert upper_nine["code"] == "U9"
    assert upper_nine["confidence"] >= 0.65
    assert upper_nine["ambiguous"] is False
    assert [code for code, _score in hand["top"]] == [
        "L7", "U9", "U10", "L10",
    ]
    assert [code for code, _score in hand["bottom"]] == [
        "L1", "L3", "L5", "L6", "U7", "U8", "U9", "U10",
    ]
    assert hand["detected_count"] == 12

    generic_u9 = templates.images_for_contexts(
        "upper_9", ("hand_top", "hand"),
    )
    scoped_u9 = templates.images_for_contexts(
        "upper_9", ("hand_top_x779_level1_right_stack2",),
    )
    assert len(scoped_u9) == 1
    assert not any(
        np.array_equal(scoped_u9[0], image)
        for image in generic_u9
    )


def test_pointer_overlay_keeps_stacked_lower_ten_distinct_from_lower_seven():
    frame = cv2.imread(str(
        ROOT
        / "tests"
        / "cv_fixtures"
        / "20260728-recognition"
        / "pointer-covered-stacked-l10.png"
    ))
    templates = load_templates(str(
        ROOT / "assets" / "templates" / "redfinger" / "tiles"
    ))

    assert frame is not None
    hand = read_hand_image(frame, templates)
    observations = {
        item["position_key"]: item
        for item in hand["observations"]
    }

    assert [code for code, _score in hand["top"]] == [
        "U2", "L3", "L4", "U8", "L10",
    ]
    assert [code for code, _score in hand["bottom"]] == [
        "U1", "U2", "U3", "U4", "U5",
        "U6", "L7", "U8", "U9", "U10",
    ]
    assert hand["detected_count"] == 15
    result = observations["top:931:1"]
    assert result["code"] == "L10"
    assert result["runner_up_code"] == "L7"
    assert result["confidence"] >= 0.80
    assert result["margin"] >= 0.05


def test_high_skin_pointer_phase_keeps_visible_stacked_lower_ten():
    frame = cv2.imread(str(
        ROOT
        / "tests"
        / "cv_fixtures"
        / "20260728-recognition"
        / "pointer-covered-stacked-l10-high-skin.png"
    ))
    templates = load_templates(str(
        ROOT / "assets" / "templates" / "redfinger" / "tiles"
    ))

    assert frame is not None
    hand = read_hand_image(frame, templates)
    observations = {
        item["position_key"]: item
        for item in hand["observations"]
    }

    assert [code for code, _score in hand["top"]] == [
        "U2", "L3", "L4", "U8", "L10",
    ]
    assert hand["detected_count"] == 15
    assert hand["hand_occluded"] is True
    assert hand["bottom"][-1][0] == "?"
    assert observations["bottom:891"]["best_code"] == "U10"
    result = observations["top:931:1"]
    assert result["code"] == "L10"
    assert result["pointer_consensus"] is True
    assert result["pointer_skin_ratio"] >= 0.09
    assert result["confidence"] >= 0.72
    assert result["margin"] >= 0.035


def test_pointer_covered_top_card_is_unknown_and_occluded():
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    _card(img, 700, 619, h=93)
    _card(img, 700, 540)
    img[550:610, 715:760] = (70, 135, 220)

    hand = read_hand_image(img, templates={})

    assert hand["top"] == [("?", 0.0)]
    assert hand["top_occluded"] is True


def test_pointer_covered_bottom_card_is_unknown_and_hand_occluded():
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    _card(img, 700, 619, h=93)
    img[630:700, 715:760] = (70, 135, 220)

    hand = read_hand_image(img, templates={})

    assert hand["bottom"] == [("?", 0.0)]
    assert hand["hand_occluded"] is True


def test_red_badge_mask_can_resolve_existing_ambiguous_top_candidate(
    monkeypatch,
) -> None:
    cell = np.full((78, 72, 3), 255, dtype=np.uint8)
    cell[:40, 50:] = (60, 90, 220)
    raw = hand_reader.MatchResult(
        code="L1",
        score=0.6108,
        runner_up_code="U5",
        runner_up_score=0.6091,
        margin=0.0017,
        ambiguous=True,
        context="hand",
        candidates=(("L1", 0.6108), ("U5", 0.6091), ("L8", 0.6047)),
    )
    masked = hand_reader.MatchResult(
        code="L8",
        score=0.687,
        runner_up_code="L1",
        runner_up_score=0.6636,
        margin=0.0234,
        ambiguous=False,
        context="hand",
        candidates=(("L8", 0.687), ("L1", 0.6636), ("L9", 0.6614)),
    )
    monkeypatch.setattr(hand_reader, "rank_glyph", lambda *_a, **_k: masked)

    result = hand_reader._red_badge_masked_top_result(
        cell,
        {},
        raw,
        template_contexts=("hand_top", "hand"),
    )

    assert result.code == "L8"
    assert result.ambiguous is False
    assert result.context == "hand_top_red_badge_masked"


def test_real_top_stack_small_five_is_not_upper_five():
    frame = cv2.imread(str(
        ROOT
        / "tests"
        / "cv_fixtures"
        / "20260804-top-l5"
        / "room834977-v1-5-opening.png"
    ))
    templates = load_templates(str(
        ROOT / "assets" / "templates" / "redfinger" / "tiles"
    ))

    assert frame is not None
    hand = read_hand_image(frame, templates)
    observations = {
        item["position_key"]: item
        for item in hand["observations"]
    }

    result = observations["top:411:1"]
    assert result["code"] == "L5"
    assert result["best_code"] == "L5"
    assert result["runner_up_code"] != "U5"
    assert result["confidence"] >= 0.95
    assert result["margin"] >= 0.10


def test_real_stacked_u8_is_confirmed_by_independent_scoped_template():
    frame = cv2.imread(str(
        ROOT
        / "tests"
        / "cv_fixtures"
        / "20260804-hand-near-tie"
        / "room419407-v1-5-stacked-u8-near-tie.png"
    ))
    templates = load_templates(str(
        ROOT / "assets" / "templates" / "redfinger" / "tiles"
    ))

    assert frame is not None
    hand = read_hand_image(frame, templates)
    observations = {
        item["position_key"]: item
        for item in hand["observations"]
    }

    result = observations["top:697:1"]
    assert result["code"] == "U8"
    assert result["best_code"] == "U8"
    assert result["confidence"] >= 0.99
    assert result["margin"] >= 0.30
    assert result["ambiguous"] is False
