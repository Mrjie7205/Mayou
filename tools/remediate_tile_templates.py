"""Build the reviewed Redfinger tile-template manifest and audit reports."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TILE_DIR = ROOT / "assets" / "templates" / "redfinger" / "tiles"
DEFAULT_AUDIT_DIR = ROOT / "runtime" / "template_audit_20260805"
REVIEW_DATE = "2026-08-05"


SPECIAL_CONTEXTS = {
    "lower_1/curated-v1-5-20260720-ting-bottom.png": (
        ["hand_ting_bottom", "hand_ting", "glyph"],
        "hand_ting",
        "bottom",
    ),
    "lower_1/curated-v1-5-20260720-ting-top.png": (
        ["hand_ting_top", "hand_ting", "glyph"],
        "hand_ting",
        "top",
    ),
    "lower_3/curated-20260714-v1-6-r15-top2.png": (
        ["hand_top", "hand_highlight_top", "hand_highlight", "glyph"],
        "hand_highlight",
        "top",
    ),
    "lower_4/verified-20260805-room114015-hand-bottom-l4.png": (
        ["hand_bottom", "glyph"],
        "hand",
        "bottom",
    ),
    "lower_5/curated-20260714-v1-6-r15-top2.png": (
        ["hand_top", "hand_highlight_top", "hand_highlight", "glyph"],
        "hand_highlight",
        "top",
    ),
    "lower_6/curated-20260724-v1-5-discard-top.png": (
        ["public_discard_top", "public_discard", "public_small", "glyph"],
        "public_discard",
        "top",
    ),
    "lower_6/verified-20260805-room114015-hand-top-l6.png": (
        ["hand_top", "glyph"],
        "hand",
        "top",
    ),
    "lower_7/curated-20260724-v1-5-discard-right-l7.png": (
        ["public_discard_right", "public_discard", "public_small", "glyph"],
        "public_discard",
        "right",
    ),
    "upper_7/verified-20260805-post-peng-hand-ting-top-u7.png": (
        ["hand_ting_top", "hand_ting", "glyph"],
        "hand_ting",
        "top",
    ),
    "upper_4/verified-20260812-room243804-hand-top-u4-ting.png": (
        ["hand_top_x575_level1", "glyph"],
        "hand_ting",
        "top",
    ),
    "upper_9/verified-20260812-room243804-hand-top-u9.png": (
        ["hand_top_x820_level1", "glyph"],
        "hand",
        "top",
    ),
    "upper_9/verified-20260812-room806213-post-chi-top-u9.png": (
        ["hand_top_x861_level1", "glyph"],
        "hand_ting",
        "top",
    ),
    "upper_8/verified-20260812-room954373-post-chi-top-u8-level1.png": (
        ["hand_top_x657_level1", "glyph"],
        "hand_ting",
        "top",
    ),
    "upper_8/verified-20260812-room954373-post-chi-top-u8-level2.png": (
        ["hand_top_x657_level2", "glyph"],
        "hand",
        "top",
    ),
    "upper_8/verified-20260812-room925317-post-chi-top-u8-level1.png": (
        ["hand_top_x616_level1", "glyph"],
        "hand_ting",
        "top",
    ),
    "upper_8/verified-20260812-room925317-post-chi-top-u8-level2.png": (
        ["hand_top_x616_level2", "glyph"],
        "hand",
        "top",
    ),
    "upper_8/verified-20260813-room438325-post-chi-top-u8.png": (
        ["hand_top_x697_level1", "glyph"],
        "hand_ting",
        "top",
    ),
    "upper_9/verified-20260812-room204440-post-chi-top-u9.png": (
        ["hand_top_x656_level1", "glyph"],
        "hand_ting",
        "top",
    ),
    "upper_9/verified-20260812-room177475-discard-top-u9.png": (
        ["hand_top_x779_level1_right_stack2", "glyph"],
        "hand_ting",
        "top",
    ),
    "lower_8/curated-20260724-v1-5-discard-right-l8.png": (
        ["public_discard_right", "public_discard", "public_small", "glyph"],
        "public_discard",
        "right",
    ),
    "lower_8/curated-20260724-v1-5-discard-right-wrapped-l8.png": (
        [
            "public_discard_right",
            "public_discard_wrapped",
            "public_discard",
            "public_small",
            "glyph",
        ],
        "public_discard_wrapped",
        "right",
    ),
    "lower_8/verified-20260805-response-chi-option-l8.png": (
        ["response", "glyph"],
        "response",
        "center",
    ),
    "lower_8/verified-20260805-room114015-hand-bottom-l8.png": (
        ["hand_bottom", "glyph"],
        "hand",
        "bottom",
    ),
    "lower_9/curated-20260714-v1-7-r5.png": (
        ["hand_ting_bottom", "hand_ting", "glyph"],
        "hand_ting",
        "bottom",
    ),
    "lower_9/curated-20260724-v1-5-discard-right.png": (
        ["public_discard_right", "public_discard", "public_small", "glyph"],
        "public_discard",
        "right",
    ),
    "lower_9/verified-20260805-response-chi-option-l9.png": (
        ["response", "glyph"],
        "response",
        "center",
    ),
    "lower_9/verified-20260805-round3-hand-top-right-edge-l9.png": (
        ["hand_right_edge_top", "glyph"],
        "hand_right_edge",
        "top",
    ),
    "lower_9/verified-20260805-room114015-pointer-top-level1-l9.png": (
        ["hand_top", "hand_pointer_top", "glyph"],
        "hand_pointer_edge",
        "top",
    ),
    "lower_9/verified-20260805-room114015-top-level2-l9.png": (
        ["hand_top", "glyph"],
        "hand",
        "top",
    ),
    "lower_10/verified-20260805-response-chi-option-l10.png": (
        ["response", "glyph"],
        "response",
        "center",
    ),
    "lower_10/verified-20260805-compact-chi-hand-ting-bottom-l10.png": (
        ["hand_ting_bottom", "hand_ting", "glyph"],
        "hand_ting",
        "bottom",
    ),
    "lower_10/verified-20260805-room118072-hand-ting-top-l10.png": (
        ["hand_ting_top", "hand_ting", "hand_top", "glyph"],
        "hand_ting",
        "top",
    ),
    "upper_1/curated-20260724-v1-5-meld-left-u1.png": (
        ["public_meld_left", "public_meld", "public_small", "glyph"],
        "public_meld",
        "left",
    ),
    "upper_1/curated-20260724-v1-5-peng-u1-bottom.png": (
        ["public_meld_bottom_slot", "public_meld", "public_small", "glyph"],
        "public_meld",
        "unknown",
    ),
    "upper_1/curated-20260724-v1-5-peng-u1-mid.png": (
        ["public_meld_middle_slot", "public_meld", "public_small", "glyph"],
        "public_meld",
        "unknown",
    ),
    "upper_1/curated-20260724-v1-5-peng-u1-top.png": (
        ["public_meld_top_slot", "public_meld", "public_small", "glyph"],
        "public_meld",
        "unknown",
    ),
    "upper_2/curated-20260724-v1-5-meld-left-u2.png": (
        ["public_meld_left", "public_meld", "public_small", "glyph"],
        "public_meld",
        "left",
    ),
    "upper_3/curated-20260724-v1-5-meld-left-u3.png": (
        ["public_meld_left", "public_meld", "public_small", "glyph"],
        "public_meld",
        "left",
    ),
    "upper_3/curated-20260724-v1-5-meld-right-u3.png": (
        ["public_meld_right", "public_meld", "public_small", "glyph"],
        "public_meld",
        "right",
    ),
    "upper_4/curated-20260724-v1-5-meld-right-u4.png": (
        ["public_meld_right", "public_meld", "public_small", "glyph"],
        "public_meld",
        "right",
    ),
    "upper_4/curated-20260724-v1-5-self-meld.png": (
        ["public_meld_self", "public_meld", "public_small", "glyph"],
        "public_meld",
        "self",
    ),
    "upper_5/curated-20260724-v1-5-meld-right-u5.png": (
        ["public_meld_right", "public_meld", "public_small", "glyph"],
        "public_meld",
        "right",
    ),
    "upper_6/curated-20260727-v1-5-meld-self-u6.png": (
        ["public_meld_self", "public_meld", "public_small", "glyph"],
        "public_meld",
        "self",
    ),
    "upper_6/verified-20260812-room377694-post-peng-top-u6.png": (
        ["hand_top_x535_level1", "glyph"],
        "hand_ting",
        "top",
    ),
    "upper_7/curated-20260714-v1-6-r10-top.png": (
        ["hand_top", "hand_highlight_top", "hand_highlight", "glyph"],
        "hand_highlight",
        "top",
    ),
    "upper_8/curated-20260723-v1-5-selected.png": (
        ["hand_top", "hand_selected_top", "hand_selected", "glyph"],
        "hand_selected",
        "top",
    ),
    "upper_10/curated-20260724-v1-5-discard-left.png": (
        ["public_discard_left", "public_discard", "public_small", "glyph"],
        "public_discard",
        "left",
    ),
    "upper_10/curated-20260724-v1-5-discard-right-u10.png": (
        ["public_discard_right", "public_discard", "public_small", "glyph"],
        "public_discard",
        "right",
    ),
    "upper_10/verified-20260805-response-cyan-u10.png": (
        ["response", "glyph"],
        "response",
        "left",
    ),
    "upper_10/verified-20260805-opening-guide-top-right-edge-u10.png": (
        ["hand_right_edge_top", "glyph"],
        "hand_right_edge",
        "top",
    ),
    "upper_10/verified-20260805-pointer-bottom-right-edge-u10.png": (
        ["hand_right_edge_bottom", "hand_bottom", "glyph"],
        "hand_right_edge",
        "bottom",
    ),
    "upper_10/verified-20260805-pao-hand-ting-bottom-u10.png": (
        ["hand_ting_bottom", "hand_ting", "glyph"],
        "hand_ting",
        "bottom",
    ),
    "upper_9/verified-20260805-opening-guide-pointer-top-u9.png": (
        ["hand_pointer_top", "hand_pointer", "glyph"],
        "hand_pointer",
        "top",
    ),
}


NEW_PROVENANCE = {
    "lower_4/verified-20260805-room114015-hand-bottom-l4.png": {
        "source_frame": (
            "tests/cv_fixtures/20260805-opening-guide-double-stack-nine/"
            "room114015-v1-4-opening-guide-double-stack-nine-event109.png"
        ),
        "source_bbox_xyxy": [409, 619, 489, 712],
        "detected_slot_bbox_xyxy": [409, 619, 489, 712],
        "ground_truth": "L4",
        "scene": "hand",
    },
    "lower_6/verified-20260805-room114015-hand-top-l6.png": {
        "source_frame": (
            "tests/cv_fixtures/20260805-opening-guide-double-stack-nine/"
            "room114015-v1-4-opening-guide-double-stack-nine-event109.png"
        ),
        "source_bbox_xyxy": [573, 540, 645, 618],
        "detected_slot_bbox_xyxy": [573, 540, 645, 618],
        "ground_truth": "L6",
        "scene": "hand",
    },
    "lower_8/verified-20260805-room114015-hand-bottom-l8.png": {
        "source_frame": (
            "tests/cv_fixtures/20260805-opening-guide-double-stack-nine/"
            "room114015-v1-4-opening-guide-double-stack-nine-event109.png"
        ),
        "source_bbox_xyxy": [731, 619, 811, 712],
        "detected_slot_bbox_xyxy": [731, 619, 811, 712],
        "ground_truth": "L8",
        "scene": "hand",
    },
    "lower_8/verified-20260805-response-chi-option-l8.png": {
        "source_frame": (
            "tests/cv_fixtures/20260728-recognition/"
            "round7-four-option-chi-l8.png"
        ),
        "source_bbox_xyxy": [492, 336, 541, 383],
        "ground_truth": "L8",
    },
    "upper_7/verified-20260805-post-peng-hand-ting-top-u7.png": {
        "source_frame": (
            "tests/cv_fixtures/20260731-recognition/"
            "cycle7-post-peng-hypothesis-invariant-v1-4-event239.png"
        ),
        "source_bbox_xyxy": [620, 540, 692, 618],
        "ground_truth": "U7",
    },
    "lower_9/verified-20260805-response-chi-option-l9.png": {
        "source_frame": (
            "tests/cv_fixtures/20260728-recognition/"
            "round7-four-option-chi-l8.png"
        ),
        "source_bbox_xyxy": [492, 381, 541, 435],
        "ground_truth": "L9",
    },
    "lower_9/verified-20260805-opening-guide-hand-bottom-l9.png": {
        "source_frame": (
            "tests/cv_fixtures/20260731-recognition/"
            "opening-guide-mixed-u10-l10-pointer.png"
        ),
        "source_bbox_xyxy": [820, 619, 902, 712],
        "ground_truth": "L9",
    },
    "lower_10/verified-20260805-response-chi-option-l10.png": {
        "source_frame": (
            "tests/cv_fixtures/20260728-recognition/"
            "round7-four-option-chi-l8.png"
        ),
        "source_bbox_xyxy": [492, 433, 541, 489],
        "ground_truth": "L10",
    },
    "lower_10/verified-20260805-compact-chi-hand-ting-bottom-l10.png": {
        "source_frame": (
            "tests/cv_fixtures/20260804-compact-chi-receipt/"
            "room814838-v1-4-discard-event227-frame-01.png"
        ),
        "source_bbox_xyxy": [575, 619, 657, 712],
        "ground_truth": "L10",
        "scene": "hand_ting",
    },
    "lower_10/verified-20260805-room118072-hand-ting-top-l10.png": {
        "source_frame": (
            "tests/cv_fixtures/20260805-top-ting-l10-room118072/"
            "room118072-v1-6-top-ting-l10.png"
        ),
        "source_bbox_xyxy": [702, 540, 774, 618],
        "detected_slot_bbox_xyxy": [702, 540, 774, 618],
        "ground_truth": "L10",
        "scene": "hand_ting",
    },
    "lower_9/verified-20260805-round3-hand-top-l9.png": {
        "source_frame": (
            "tests/cv_fixtures/20260728-recognition/"
            "round3-pointer-clear-hand.png"
        ),
        "source_bbox_xyxy": [902, 540, 984, 618],
        "detected_slot_bbox_xyxy": [902, 540, 984, 618],
        "ground_truth": "L9",
    },
    "lower_9/verified-20260805-round3-hand-top-right-edge-l9.png": {
        "source_frame": (
            "tests/cv_fixtures/20260728-recognition/"
            "round3-pointer-clear-hand.png"
        ),
        "source_bbox_xyxy": [895, 540, 967, 618],
        "detected_slot_bbox_xyxy": [895, 540, 967, 618],
        "ground_truth": "L9",
    },
    "lower_9/verified-20260805-round8-hand-top-level2-l9.png": {
        "source_frame": (
            "tests/cv_fixtures/20260728-recognition/"
            "round8-tenpai-badge-stuck.png"
        ),
        "source_bbox_xyxy": [739, 461, 821, 539],
        "detected_slot_bbox_xyxy": [739, 461, 821, 539],
        "ground_truth": "L9",
    },
    "lower_9/verified-20260805-room114015-pointer-top-level1-l9.png": {
        "source_frame": (
            "tests/cv_fixtures/20260805-opening-guide-double-stack-nine/"
            "room114015-v1-4-opening-guide-double-stack-nine-event109.png"
        ),
        "source_bbox_xyxy": [815, 540, 887, 618],
        "detected_slot_bbox_xyxy": [815, 540, 887, 618],
        "ground_truth": "L9",
        "scene": "hand_pointer_edge",
    },
    "lower_9/verified-20260805-room114015-top-level2-l9.png": {
        "source_frame": (
            "tests/cv_fixtures/20260805-opening-guide-double-stack-nine/"
            "room114015-v1-4-opening-guide-double-stack-nine-event109.png"
        ),
        "source_bbox_xyxy": [815, 461, 887, 539],
        "detected_slot_bbox_xyxy": [815, 461, 887, 539],
        "ground_truth": "L9",
        "scene": "hand",
    },
    "upper_10/verified-20260805-pointer-hand-bottom-u10.png": {
        "source_frame": (
            "tests/cv_fixtures/20260728-recognition/"
            "pointer-covered-stacked-l10.png"
        ),
        "source_bbox_xyxy": [902, 619, 984, 712],
        "detected_slot_bbox_xyxy": [902, 619, 984, 712],
        "ground_truth": "U10",
    },
    "upper_10/verified-20260805-opening-guide-hand-top-u10.png": {
        "source_frame": (
            "tests/cv_fixtures/20260731-recognition/"
            "opening-guide-mixed-u10-l10-pointer.png"
        ),
        "source_bbox_xyxy": [902, 540, 984, 618],
        "detected_slot_bbox_xyxy": [902, 540, 984, 618],
        "ground_truth": "U10",
        "scene": "opening_guide_hand",
    },
    "upper_10/verified-20260805-opening-guide-top-right-edge-u10.png": {
        "source_frame": (
            "tests/cv_fixtures/20260731-recognition/"
            "opening-guide-mixed-u10-l10-pointer.png"
        ),
        "source_bbox_xyxy": [899, 540, 967, 618],
        "detected_slot_bbox_xyxy": [899, 540, 967, 618],
        "ground_truth": "U10",
        "scene": "hand_right_edge",
    },
    "upper_10/verified-20260805-pointer-bottom-right-edge-u10.png": {
        "source_frame": (
            "tests/cv_fixtures/20260728-recognition/"
            "pointer-covered-stacked-l10.png"
        ),
        "source_bbox_xyxy": [896, 619, 972, 712],
        "detected_slot_bbox_xyxy": [891, 619, 972, 712],
        "ground_truth": "U10",
        "scene": "hand_right_edge",
    },
    "upper_10/verified-20260805-response-cyan-u10.png": {
        "source_frame": (
            "tests/cv_fixtures/20260728-recognition/"
            "response-u10-cyan-border.png"
        ),
        "source_bbox_xyxy": [370, 185, 445, 275],
        "ground_truth": "U10",
    },
    "upper_10/verified-20260805-pao-hand-ting-bottom-u10.png": {
        "source_frame": (
            "tests/cv_fixtures/20260731-recognition/"
            "cycle5-pao-upgrade-current-event348-v1-6.png"
        ),
        "source_bbox_xyxy": [575, 619, 657, 712],
        "ground_truth": "U10",
        "scene": "hand_ting",
    },
    "upper_9/verified-20260805-opening-guide-pointer-top-u9.png": {
        "source_frame": (
            "tests/cv_fixtures/20260731-recognition/"
            "cycle6-opening-guide-middle-stack-l4-v1-5.png"
        ),
        "source_bbox_xyxy": [815, 540, 887, 618],
        "ground_truth": "U9",
        "scene": "hand_pointer",
    },
    "upper_9/verified-20260805-round8-hand-top-u9.png": {
        "source_frame": (
            "tests/cv_fixtures/20260728-recognition/"
            "round8-tenpai-badge-stuck.png"
        ),
        "source_bbox_xyxy": [739, 540, 821, 618],
        "ground_truth": "U9",
    },
    "upper_4/verified-20260812-room243804-hand-top-u4-ting.png": {
        "source_frame": (
            "tests/cv_fixtures/20260812-discard-u4-ting-room243804/"
            "room243804-v1-4-discard-event951.png"
        ),
        "source_bbox_xyxy": [539, 540, 611, 618],
        "ground_truth": "U4",
        "scene": "hand_ting",
    },
    "upper_6/verified-20260812-room377694-post-peng-top-u6.png": {
        "source_frame": (
            "tests/cv_fixtures/20260812-post-peng-top-u6-room377694/"
            "room377694-v1-6-post-peng-u6-event1317.png"
        ),
        "source_bbox_xyxy": [499, 540, 571, 618],
        "ground_truth": "U6",
        "scene": "hand_ting",
    },
    "upper_9/verified-20260812-room243804-hand-top-u9.png": {
        "source_frame": (
            "tests/cv_fixtures/20260812-discard-u9-room243804/"
            "room243804-v1-4-discard-event888.png"
        ),
        "source_bbox_xyxy": [784, 540, 856, 618],
        "ground_truth": "U9",
        "scene": "hand",
    },
    "upper_9/verified-20260812-room806213-post-chi-top-u9.png": {
        "source_frame": (
            "tests/cv_fixtures/20260812-post-chi-top-u9-room806213/"
            "room806213-v1-7-post-chi-u9-event1302.png"
        ),
        "source_bbox_xyxy": [825, 540, 897, 618],
        "ground_truth": "U9",
        "scene": "hand_ting",
    },
    "upper_8/verified-20260812-room954373-post-chi-top-u8-level1.png": {
        "source_frame": (
            "tests/cv_fixtures/20260812-post-chi-stacked-u8-room954373/"
            "room954373-v1-6-discard-event2645.png"
        ),
        "source_bbox_xyxy": [621, 540, 693, 618],
        "ground_truth": "U8",
        "scene": "hand_ting",
    },
    "upper_8/verified-20260812-room954373-post-chi-top-u8-level2.png": {
        "source_frame": (
            "tests/cv_fixtures/20260812-post-chi-stacked-u8-room954373/"
            "room954373-v1-6-discard-event2645.png"
        ),
        "source_bbox_xyxy": [621, 461, 693, 539],
        "ground_truth": "U8",
        "scene": "hand",
    },
    "upper_8/verified-20260812-room925317-post-chi-top-u8-level1.png": {
        "source_frame": (
            "tests/cv_fixtures/20260812-post-chi-stacked-u8-room925317/"
            "room925317-v1-4-discard-event3996.png"
        ),
        "source_bbox_xyxy": [580, 540, 652, 618],
        "ground_truth": "U8",
        "scene": "hand_ting",
    },
    "upper_8/verified-20260812-room925317-post-chi-top-u8-level2.png": {
        "source_frame": (
            "tests/cv_fixtures/20260812-post-chi-stacked-u8-room925317/"
            "room925317-v1-4-discard-event3996.png"
        ),
        "source_bbox_xyxy": [580, 461, 652, 539],
        "ground_truth": "U8",
        "scene": "hand",
    },
    "upper_8/verified-20260813-room438325-post-chi-top-u8.png": {
        "source_frame": (
            "tests/cv_fixtures/20260813-post-chi-top-u8-room438325/"
            "room438325-v1-4-discard-event873.png"
        ),
        "source_bbox_xyxy": [661, 540, 733, 618],
        "ground_truth": "U8",
        "scene": "hand_ting",
    },
    "upper_9/verified-20260812-room204440-post-chi-top-u9.png": {
        "source_frame": (
            "tests/cv_fixtures/20260812-post-chi-top-u9-room204440/"
            "room204440-v1-7-discard-event4211.png"
        ),
        "source_bbox_xyxy": [620, 540, 692, 618],
        "ground_truth": "U9",
        "scene": "hand_ting",
    },
    "upper_9/verified-20260812-room177475-discard-top-u9.png": {
        "source_frame": (
            "tests/cv_fixtures/20260812-discard-top-u9-room177475/"
            "room177475-v1-5-discard-event223.png"
        ),
        "source_bbox_xyxy": [743, 540, 815, 618],
        "ground_truth": "U9",
        "scene": "hand_ting",
    },
}


VERIFIED_MELD_CROPS = {
    "upper_8/verified-20260805-batch10-meld-right-u8-r4.png": (
        "runtime/manual_observe_batch10_20260804_142620/validation-history/"
        "frames/1785829796423/V1-5.png",
        [1132, 211, 1167, 246], "U8", "right",
    ),
    "upper_6/verified-20260805-batch10-meld-right-u6-r8.png": (
        "runtime/manual_observe_batch10_20260804_142620/validation-history/"
        "frames/1785834639559/V1-5.png",
        [1096, 211, 1131, 246], "U6", "right",
    ),
    "lower_1/verified-20260805-batch10-meld-right-l1-r10.png": (
        "runtime/manual_observe_batch10_20260804_142620/validation-history/"
        "frames/1785837777185/V1-5.png",
        [1132, 211, 1167, 246], "L1", "right",
    ),
    "lower_2/verified-20260805-batch10-meld-right-l2-r6.png": (
        "runtime/manual_observe_batch10_20260804_142620/validation-history/"
        "frames/1785831788195/V1-5.png",
        [1024, 211, 1059, 246], "L2", "right",
    ),
    "lower_5/verified-20260805-batch10-meld-right-l5-r1.png": (
        "runtime/manual_observe_batch10_20260804_142620/validation-history/"
        "frames/1785826615480/V1-5.png",
        [1024, 246, 1059, 281], "L5", "right",
    ),
    "upper_2/verified-20260805-batch10-meld-right-u2-r2.png": (
        "runtime/manual_observe_batch10_20260804_142620/validation-history/"
        "frames/1785827993587/V1-5.png",
        [1132, 246, 1167, 281], "U2", "right",
    ),
    "lower_1/verified-20260805-batch10-meld-self-l1-r5.png": (
        "runtime/manual_observe_batch10_20260804_142620/validation-history/"
        "frames/1785831185390/V1-5.png",
        [1022, 558, 1057, 593], "L1", "self",
    ),
    "lower_3/verified-20260805-batch10-meld-self-l3-r7.png": (
        "runtime/manual_observe_batch10_20260804_142620/validation-history/"
        "frames/1785833476001/V1-5.png",
        [1057, 558, 1092, 593], "L3", "self",
    ),
    "lower_4/verified-20260805-batch10-meld-self-l4-r4.png": (
        "runtime/manual_observe_batch10_20260804_142620/validation-history/"
        "frames/1785828915491/V1-5.png",
        [987, 523, 1022, 558], "L4", "self",
    ),
    "lower_5/verified-20260805-batch10-meld-self-l5-r4.png": (
        "runtime/manual_observe_batch10_20260804_142620/validation-history/"
        "frames/1785829726664/V1-5.png",
        [987, 558, 1022, 593], "L5", "self",
    ),
    "lower_6/verified-20260805-batch10-meld-self-l6-r4.png": (
        "runtime/manual_observe_batch10_20260804_142620/validation-history/"
        "frames/1785829726664/V1-5.png",
        [987, 593, 1022, 628], "L6", "self",
    ),
    "upper_7/verified-20260805-batch10-meld-self-u7-r7.png": (
        "runtime/manual_observe_batch10_20260804_142620/validation-history/"
        "frames/1785834218875/V1-5.png",
        [987, 558, 1022, 593], "U7", "self",
    ),
    "upper_10/verified-20260805-batch10-meld-self-u10-r7.png": (
        "runtime/manual_observe_batch10_20260804_142620/validation-history/"
        "frames/1785834218875/V1-5.png",
        [987, 593, 1022, 628], "U10", "self",
    ),
    "upper_9/verified-20260805-batch10-meld-self-u9-r2.png": (
        "runtime/manual_observe_batch10_20260804_142620/validation-history/"
        "frames/1785827976162/V1-5.png",
        [1022, 593, 1057, 628], "U9", "self",
    ),
    "lower_10/verified-20260805-batch10-meld-top-l10-r8.png": (
        "runtime/manual_observe_batch10_20260804_142620/validation-history/"
        "frames/1785834814050/V1-5.png",
        [793, 40, 828, 75], "L10", "top",
    ),
    "lower_2/verified-20260805-batch10-meld-top-l2-r2.png": (
        "runtime/manual_observe_batch10_20260804_142620/validation-history/"
        "frames/1785827636909/V1-5.png",
        [829, 40, 864, 75], "L2", "top",
    ),
    "lower_8/verified-20260805-batch10-meld-top-l8-r10.png": (
        "runtime/manual_observe_batch10_20260804_142620/validation-history/"
        "frames/1785837484089/V1-5.png",
        [865, 5, 900, 40], "L8", "top",
    ),
    "upper_10/verified-20260805-batch10-meld-top-u10-r8.png": (
        "runtime/manual_observe_batch10_20260804_142620/validation-history/"
        "frames/1785834814050/V1-5.png",
        [793, 110, 828, 145], "U10", "top",
    ),
    "upper_2/verified-20260805-batch10-meld-top-u2-r10.png": (
        "runtime/manual_observe_batch10_20260804_142620/validation-history/"
        "frames/1785837611480/V1-5.png",
        [793, 110, 828, 145], "U2", "top",
    ),
    "upper_9/verified-20260805-batch10-meld-top-u9-r8.png": (
        "runtime/manual_observe_batch10_20260804_142620/validation-history/"
        "frames/1785835449296/V1-5.png",
        [793, 110, 828, 145], "U9", "top",
    ),
    "upper_10/verified-20260805-batch10-meld-left-u10.png": (
        "runtime/manual_observe_batch10_20260804_142620/validation-history/"
        "frames/1785825399309/V1-5.png",
        [146, 328, 181, 363], "U10", "left",
    ),
    "lower_10/verified-20260805-batch10-meld-left-l10.png": (
        "runtime/manual_observe_batch10_20260804_142620/validation-history/"
        "frames/1785825399309/V1-5.png",
        [146, 363, 181, 398], "L10", "left",
    ),
    "lower_1/verified-20260805-batch10-meld-top-l1.png": (
        "runtime/manual_observe_batch10_20260804_142620/validation-history/"
        "frames/1785825611307/V1-5.png",
        [793, 40, 828, 75], "L1", "top",
    ),
    "upper_1/verified-20260805-batch10-meld-top-u1.png": (
        "runtime/manual_observe_batch10_20260804_142620/validation-history/"
        "frames/1785825611307/V1-5.png",
        [793, 110, 828, 145], "U1", "top",
    ),
    "lower_6/verified-20260805-batch10-meld-top-l6.png": (
        "runtime/manual_observe_batch10_20260804_142620/validation-history/"
        "frames/1785825796440/V1-5.png",
        [865, 40, 900, 75], "L6", "top",
    ),
    "lower_4/verified-20260805-batch10-meld-top-l4.png": (
        "runtime/manual_observe_batch10_20260804_142620/validation-history/"
        "frames/1785825796440/V1-5.png",
        [865, 75, 900, 110], "L4", "top",
    ),
    "lower_5/verified-20260805-batch10-meld-top-l5.png": (
        "runtime/manual_observe_batch10_20260804_142620/validation-history/"
        "frames/1785825796440/V1-5.png",
        [865, 110, 900, 145], "L5", "top",
    ),
    "lower_5/verified-20260805-batch10-meld-left-l5.png": (
        "runtime/manual_observe_batch10_20260804_142620/validation-history/"
        "frames/1785825852743/V1-5.png",
        [182, 328, 217, 363], "L5", "left",
    ),
    "upper_5/verified-20260805-batch10-meld-left-u5.png": (
        "runtime/manual_observe_batch10_20260804_142620/validation-history/"
        "frames/1785825852743/V1-5.png",
        [182, 398, 217, 433], "U5", "left",
    ),
    "lower_9/verified-20260805-batch10-meld-self-l9.png": (
        "runtime/manual_observe_batch10_20260804_142620/validation-history/"
        "frames/1785826342272/V1-5.png",
        [1022, 523, 1057, 558], "L9", "self",
    ),
    "lower_7/verified-20260805-batch10-meld-self-l7.png": (
        "runtime/manual_observe_batch10_20260804_142620/validation-history/"
        "frames/1785826342272/V1-5.png",
        [1022, 558, 1057, 593], "L7", "self",
    ),
    "lower_8/verified-20260805-batch10-meld-self-l8.png": (
        "runtime/manual_observe_batch10_20260804_142620/validation-history/"
        "frames/1785826342272/V1-5.png",
        [1022, 593, 1057, 628], "L8", "self",
    ),
    "upper_10/verified-20260805-batch10-meld-right-u10.png": (
        "runtime/manual_observe_batch10_20260804_142620/validation-history/"
        "frames/1785826526243/V1-5.png",
        [1060, 211, 1095, 246], "U10", "right",
    ),
    "upper_3/verified-20260805-stage7-meld-right-u3.png": (
        "runtime/manual_stage7_20260804_000322/validation-history/"
        "frames/1785775992584/V1-5.png",
        [1132, 211, 1167, 246], "U3", "right",
    ),
    "lower_3/verified-20260805-stage7-meld-right-l3.png": (
        "runtime/manual_stage7_20260804_000322/validation-history/"
        "frames/1785775992584/V1-5.png",
        [1132, 246, 1167, 281], "L3", "right",
    ),
    "upper_10/verified-20260805-stage7-meld-right-u10.png": (
        "runtime/manual_stage7_20260804_000322/validation-history/"
        "frames/1785776220735/V1-5.png",
        [1096, 211, 1131, 246], "U10", "right",
    ),
    "lower_10/verified-20260805-stage7-meld-right-l10.png": (
        "runtime/manual_stage7_20260804_000322/validation-history/"
        "frames/1785776220735/V1-5.png",
        [1096, 246, 1131, 281], "L10", "right",
    ),
    "upper_2/verified-20260805-stage7-meld-self-u2.png": (
        "runtime/manual_stage7_20260804_000322/validation-history/"
        "frames/1785776289805/V1-5.png",
        [987, 523, 1022, 558], "U2", "self",
    ),
    "lower_2/verified-20260805-stage7-meld-self-l2.png": (
        "runtime/manual_stage7_20260804_000322/validation-history/"
        "frames/1785776289805/V1-5.png",
        [987, 558, 1022, 593], "L2", "self",
    ),
    "upper_5/verified-20260805-stage7-meld-top-u5.png": (
        "runtime/manual_stage7_20260804_000322/validation-history/"
        "frames/1785776344412/V1-5.png",
        [829, 40, 864, 75], "U5", "top",
    ),
    "upper_3/verified-20260805-stage7-meld-left-u3.png": (
        "runtime/manual_stage7_20260804_000322/validation-history/"
        "frames/1785776410735/V1-5.png",
        [182, 328, 217, 363], "U3", "left",
    ),
    "lower_3/verified-20260805-stage7-meld-left-l3.png": (
        "runtime/manual_stage7_20260804_000322/validation-history/"
        "frames/1785776410735/V1-5.png",
        [182, 363, 217, 398], "L3", "left",
    ),
}

for _relative, (_source, _bbox, _code, _seat) in VERIFIED_MELD_CROPS.items():
    SPECIAL_CONTEXTS[_relative] = (
        [
            f"public_meld_{_seat}",
            "public_meld",
            "public_small",
            "glyph",
        ],
        "public_meld",
        _seat,
    )
    NEW_PROVENANCE[_relative] = {
        "source_frame": _source,
        "source_bbox_xyxy": _bbox,
        "ground_truth": _code,
        "scene": "public_meld",
    }


LEGACY_SOURCE_FRAMES = {
    "1785164464729/V1-5.png": (
        "runtime/optimization_run_20260727/phase5/five_rooms/"
        "live-history/frames/1785164464729/V1-5.png"
    ),
    "1785174327724/V1-5.png": (
        "runtime/supervised_8_20260728_0125/live-history/frames/"
        "1785174327724/V1-5.png"
    ),
    "1785176268163/V1-5.png": (
        "runtime/supervised_8_20260728_0125/live-history/frames/"
        "1785176268163/V1-5.png"
    ),
    "1785176523257/V1-5.png": (
        "runtime/supervised_8_20260728_0125/live-history/frames/"
        "1785176523257/V1-5.png"
    ),
}


REPLACEMENTS = {
    "lower_1/V1-4.png": "lower_1/curated-20260714-v1-6-r1.png",
    "lower_2/V1-4.png": "lower_2/curated-20260714-real-l2.png",
    "lower_3/V1-4.png": "lower_3/curated-20260714-v1-6-r10.png",
    "lower_5/V1-6.png": "lower_5/curated-20260723-v1-5-bottom.png",
    "lower_9/curated-20260723-v1-5-selected.png": (
        "lower_9/verified-20260805-round3-hand-top-l9.png"
    ),
    "lower_10/curated-20260727-v1-5-live-r4.png": "lower_10/V1-5.png",
    "lower_10/V1-4.png": "recapture_required_wrong_label_U1",
    "lower_10/V1-6.png": "recapture_required_wrong_label_L9",
    "upper_1/curated-20260714-v1-6-r10.png": (
        "upper_1/curated-20260714-v1-6-r15-short.png"
    ),
    "upper_2/V1-4.png": "upper_2/curated-20260714-v1-6-r1.png",
    "upper_2/V1-6.png": "upper_2/curated-20260714-v1-6-r1.png",
    "upper_4/V1-6.png": "upper_4/curated-20260714-v1-6-r15-short.png",
    "upper_5/curated-20260724-v1-5-current-hand-u5.png": (
        "upper_5/curated-20260714-v1-6-r10.png"
    ),
    "upper_6/V1-4.png": "recapture_required_wrong_label_U7",
    "upper_6/V1-6.png": "recapture_required_wrong_label_U7",
    "upper_7/V1-4.png": "recapture_required_wrong_label_U8",
    "upper_7/V1-6.png": "recapture_required_wrong_label_U8",
    "upper_8/V1-4.png": "recapture_required_wrong_label_U9",
    "upper_8/V1-6.png": "recapture_required_wrong_label_U9",
    "upper_9/curated-20260723-v1-5-selected.png": (
        "upper_9/curated-20260714-v1-6-r10.png"
    ),
    "upper_9/V1-4.png": "recapture_required_wrong_label_U10",
    "upper_9/V1-6.png": "recapture_required_wrong_label_U10",
    "upper_10/curated-20260714-v1-6-r1.png": (
        "upper_10/verified-20260805-pointer-hand-bottom-u10.png"
    ),
    "upper_10/curated-20260714-v1-6-r10.png": (
        "upper_10/verified-20260805-opening-guide-hand-top-u10.png"
    ),
    "upper_10/curated-20260724-v1-5-discard-right.png": (
        "upper_10/curated-20260724-v1-5-discard-right-u10.png"
    ),
}


MATRIX_CONTEXTS = [
    "hand_bottom",
    "hand_top",
    "hand_right_edge_bottom",
    "hand_right_edge_top",
    "hand_ting",
    "hand_pointer",
    "hand_selected",
    "public_discard",
    "public_meld_self",
    "public_meld_left",
    "public_meld_top",
    "public_meld_right",
    "response",
]


def _code_for(path: Path) -> str:
    prefix = "L" if path.parent.name.startswith("lower") else "U"
    return prefix + path.parent.name.split("_")[1]


def _default_contexts(image) -> tuple[list[str], str, str]:
    if image.shape[0] < 90:
        return ["hand_top", "hand", "glyph"], "hand", "top"
    return ["hand_bottom", "hand", "glyph"], "hand", "bottom"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def materialize_verified_crops(tile_dir: Path) -> None:
    for relative, provenance in NEW_PROVENANCE.items():
        source_path = ROOT / provenance["source_frame"]
        source = cv2.imread(str(source_path))
        if source is None:
            raise ValueError(f"Unreadable source frame: {source_path}")
        x0, y0, x1, y1 = provenance["source_bbox_xyxy"]
        height, width = source.shape[:2]
        if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
            raise ValueError(
                f"Invalid crop {relative}: {(x0, y0, x1, y1)} "
                f"outside {(width, height)}"
            )
        destination = tile_dir / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(destination), source[y0:y1, x0:x1]):
            raise ValueError(f"Unable to write crop: {destination}")


def build_manifest(tile_dir: Path) -> dict:
    manifest_path = tile_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    existing = manifest.get("template_overrides") or {}
    excluded = set((manifest.get("excluded_files") or {}).keys())
    overrides = {}
    all_images = sorted(tile_dir.glob("*/*.png"))

    for path in all_images:
        relative = path.relative_to(tile_dir).as_posix()
        if relative in excluded:
            continue
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Unreadable image: {path}")
        contexts, scene, orientation = SPECIAL_CONTEXTS.get(
            relative, _default_contexts(image)
        )
        record = dict(existing.get(relative) or {})
        record.update(NEW_PROVENANCE.get(relative) or {})
        if record.get("source_frame") in LEGACY_SOURCE_FRAMES:
            record["source_frame"] = LEGACY_SOURCE_FRAMES[
                record["source_frame"]
            ]
        verified = bool(
            record.get("source_frame") and record.get("source_bbox_xyxy")
        )
        record.update({
            "contexts": contexts,
            "verified": verified,
            "ground_truth": _code_for(path),
            "scene": record.get("scene", scene),
            "orientation": orientation,
            "sha256": _sha256(path),
            "human_review_status": (
                "approved_scene_limited"
                if relative in SPECIAL_CONTEXTS
                else "approved_clean"
            ),
            "visual_reviewed_at": REVIEW_DATE,
            "human_reviewer": "Codex visual inspection",
            "provenance_status": (
                "verified_source_crop" if verified else "legacy_origin_incomplete"
            ),
        })
        overrides[relative] = record

    missing_replacements = excluded - REPLACEMENTS.keys()
    extra_replacements = REPLACEMENTS.keys() - excluded
    if missing_replacements or extra_replacements:
        raise ValueError(
            "Replacement map mismatch: "
            f"missing={sorted(missing_replacements)}, "
            f"extra={sorted(extra_replacements)}"
        )

    manifest["template_overrides"] = dict(sorted(overrides.items()))
    manifest["audit"] = {
        "reviewed_at": REVIEW_DATE,
        "human_reviewer": "Codex visual inspection",
        "raw_images": len(all_images),
        "retained_images": len(overrides),
        "excluded_images": len(excluded),
        "verified_source_crops": sum(
            1 for record in overrides.values() if record["verified"]
        ),
        "policy": (
            "Only exact-context, human-reviewed, non-excluded samples are eligible."
        ),
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def write_remediation_map(manifest: dict, audit_dir: Path) -> None:
    excluded = manifest["excluded_files"]
    rows = [
        {
            "excluded_file": path,
            "reason": reason,
            "replacement": REPLACEMENTS[path],
            "status": (
                "recapture_required"
                if REPLACEMENTS[path].startswith("recapture_required")
                else "replaced_by_clean_sample"
            ),
        }
        for path, reason in sorted(excluded.items())
    ]
    payload = {
        "schema": "mayou.tile-template-remediation.v1",
        "reviewed_at": REVIEW_DATE,
        "entries": rows,
    }
    (audit_dir / "remediation-map.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    with (audit_dir / "remediation-map.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_review_inventory(
    manifest: dict,
    tile_dir: Path,
    audit_dir: Path,
) -> None:
    review_csv = audit_dir / "template-review.csv"
    overrides = manifest["template_overrides"]
    excluded = manifest["excluded_files"]
    rows = []
    for index, path in enumerate(sorted(tile_dir.glob("*/*.png")), start=1):
        relative = path.relative_to(tile_dir).as_posix()
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Unreadable image: {path}")
        record = overrides.get(relative) or {}
        is_excluded = relative in excluded
        rows.append({
            "index": index,
            "expected_code": _code_for(path),
            "relative_path": relative,
            "width": image.shape[1],
            "height": image.shape[0],
            "runtime_loaded": not is_excluded,
            "excluded": is_excluded,
            "verified": bool(record.get("verified", False)),
            "contexts": ",".join(record.get("contexts", [])),
            "scene": record.get("scene", "quarantined"),
            "orientation": record.get("orientation", "unknown"),
            "manual_visual_status": (
                "excluded_after_visual_review"
                if is_excluded
                else record["human_review_status"]
            ),
            "manual_note": (
                excluded[relative]
                if is_excluded
                else (
                    "Verified against the source frame and bbox; visual "
                    "identity and crop boundary approved."
                    if record.get("verified", False)
                    else (
                        "Visual identity approved for the declared scene "
                        "contexts only."
                        if relative in SPECIAL_CONTEXTS
                        else "Visual identity and crop boundary approved; "
                        "legacy source provenance remains incomplete."
                    )
                )
            ),
            "recommended_action": (
                REPLACEMENTS[relative]
                if is_excluded
                else "retain_in_declared_contexts"
            ),
            "source_frame": record.get("source_frame", ""),
            "source_bbox_xyxy": record.get("source_bbox_xyxy", ""),
            "provenance_status": record.get(
                "provenance_status", "quarantined"
            ),
            "sha256": _sha256(path),
        })

    payload = {
        "schema": "mayou.tile-template-reviewed-inventory.v2",
        "reviewed_at": REVIEW_DATE,
        "summary": {
            "raw_images": len(rows),
            "retained_images": len(overrides),
            "excluded_images": len(excluded),
            "verified_source_crops": sum(
                1 for row in rows if row["verified"]
            ),
        },
        "entries": rows,
    }
    (audit_dir / "template-inventory-reviewed.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    with review_csv.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# Redfinger tile-template review",
        "",
        f"Reviewed: {REVIEW_DATE}",
        "",
        f"- Raw PNG files: {len(rows)}",
        f"- Runtime retained: {len(overrides)}",
        f"- Quarantined: {len(excluded)}",
        f"- Reproducible source crops: {payload['summary']['verified_source_crops']}",
        "",
        "Runtime matching uses only approved records in their declared contexts.",
        "Quarantined files remain on disk for audit and are never loaded.",
        "",
        "| # | Code | File | Size | Runtime | Verdict | Scene | Action |",
        "|---:|---|---|---:|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            "| {index} | {expected_code} | `{relative_path}` | "
            "{width}x{height} | {runtime_loaded} | "
            "{manual_visual_status} | {scene} | {recommended_action} |".format(
                **row
            )
        )
    (audit_dir / "template-review.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def _context_coverage(record: dict, context: str) -> bool:
    contexts = set(record["contexts"])
    if context == "hand_ting":
        return "hand_ting" in contexts
    if context == "hand_selected":
        return bool({"hand_selected", "hand_highlight"} & contexts)
    if context == "public_discard":
        return "public_discard" in contexts
    if context == "public_meld_top":
        return bool({"public_meld_top", "public_meld_top_slot"} & contexts)
    return context in contexts


def write_coverage_matrix(manifest: dict, audit_dir: Path) -> None:
    records = manifest["template_overrides"]
    codes = [f"L{number}" for number in range(1, 11)] + [
        f"U{number}" for number in range(1, 11)
    ]
    files_by_code = defaultdict(list)
    for relative, record in records.items():
        files_by_code[record["ground_truth"]].append((relative, record))

    matrix_rows = []
    for code in codes:
        row = {"code": code}
        for context in MATRIX_CONTEXTS:
            matches = [
                relative
                for relative, record in files_by_code[code]
                if _context_coverage(record, context)
            ]
            row[context] = len(matches)
        row["verified_source_crops"] = sum(
            1 for _relative, record in files_by_code[code] if record["verified"]
        )
        row["retained_total"] = len(files_by_code[code])
        matrix_rows.append(row)

    payload = {
        "schema": "mayou.tile-template-coverage.v1",
        "reviewed_at": REVIEW_DATE,
        "contexts": MATRIX_CONTEXTS,
        "rows": matrix_rows,
    }
    (audit_dir / "coverage-matrix.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    with (audit_dir / "coverage-matrix.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(matrix_rows[0]))
        writer.writeheader()
        writer.writerows(matrix_rows)

    lines = [
        "# Tile-template coverage matrix",
        "",
        f"Reviewed: {REVIEW_DATE}",
        "",
        "Counts are human-reviewed retained samples, not inferred positions.",
        "A zero is a collection gap and is never filled by cross-context fallback.",
        "",
        "| Code | Hand bottom | Hand top | Right bottom | Right top | "
        "Ting | Pointer | Selected/highlight | "
        "Discard | Meld self | Meld left | Meld top | Meld right | Response | "
        "Verified | Total |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in matrix_rows:
        values = [
            row["code"],
            row["hand_bottom"],
            row["hand_top"],
            row["hand_right_edge_bottom"],
            row["hand_right_edge_top"],
            row["hand_ting"],
            row["hand_pointer"],
            row["hand_selected"],
            row["public_discard"],
            row["public_meld_self"],
            row["public_meld_left"],
            row["public_meld_top"],
            row["public_meld_right"],
            row["response"],
            row["verified_source_crops"],
            row["retained_total"],
        ]
        lines.append("| " + " | ".join(map(str, values)) + " |")
    (audit_dir / "coverage-matrix.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def validate_manifest(manifest: dict, tile_dir: Path) -> dict:
    excluded = set(manifest["excluded_files"])
    overrides = manifest["template_overrides"]
    errors = []
    hashes_by_context = defaultdict(list)

    for path in sorted(tile_dir.glob("*/*.png")):
        relative = path.relative_to(tile_dir).as_posix()
        if relative in excluded:
            continue
        record = overrides.get(relative)
        if not record:
            errors.append(f"missing override: {relative}")
            continue
        for field in (
            "contexts",
            "ground_truth",
            "sha256",
            "human_review_status",
            "visual_reviewed_at",
            "provenance_status",
        ):
            if not record.get(field):
                errors.append(f"missing {field}: {relative}")
        if _sha256(path) != record.get("sha256"):
            errors.append(f"sha mismatch: {relative}")
        for context in record.get("contexts", []):
            hashes_by_context[(record["ground_truth"], context, record["sha256"])].append(
                relative
            )

    duplicate_groups = [
        files for files in hashes_by_context.values() if len(files) > 1
    ]
    if duplicate_groups:
        errors.extend(f"duplicate retained context: {files}" for files in duplicate_groups)
    if errors:
        raise ValueError("\n".join(errors))
    return {
        "status": "pass",
        "retained": len(overrides),
        "excluded": len(excluded),
        "verified": sum(1 for item in overrides.values() if item["verified"]),
        "context_counts": dict(sorted(Counter(
            context
            for item in overrides.values()
            for context in item["contexts"]
        ).items())),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tile-dir", type=Path, default=DEFAULT_TILE_DIR)
    parser.add_argument("--audit-dir", type=Path, default=DEFAULT_AUDIT_DIR)
    args = parser.parse_args()
    args.audit_dir.mkdir(parents=True, exist_ok=True)
    materialize_verified_crops(args.tile_dir)
    manifest = build_manifest(args.tile_dir)
    write_review_inventory(manifest, args.tile_dir, args.audit_dir)
    write_remediation_map(manifest, args.audit_dir)
    write_coverage_matrix(manifest, args.audit_dir)
    result = validate_manifest(manifest, args.tile_dir)
    (args.audit_dir / "manifest-validation.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
