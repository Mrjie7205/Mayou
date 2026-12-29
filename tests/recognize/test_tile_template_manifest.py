from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.recognize.hand_reader import (
    TemplateLibrary,
    load_templates,
    rank_cell,
    rank_glyph,
)


ROOT = Path(__file__).resolve().parents[2]
TILE_DIR = ROOT / "assets" / "templates" / "redfinger" / "tiles"
MANIFEST_PATH = TILE_DIR / "manifest.json"


def _manifest() -> dict:
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def _code_for(relative: str) -> str:
    kind = Path(relative).parent.name
    prefix = "L" if kind.startswith("lower") else "U"
    return prefix + kind.split("_")[1]


def _library_without_source(source_frame: str) -> TemplateLibrary:
    manifest = _manifest()
    library = load_templates(str(TILE_DIR))
    records = {}
    images = {}
    for kind, samples in library.records.items():
        kept = [
            sample for sample in samples
            if manifest["template_overrides"][sample.path].get(
                "source_frame"
            ) != source_frame
        ]
        if kept:
            records[kind] = kept
            images[kind] = [sample.image for sample in kept]
    return TemplateLibrary(images, records)


def _source_crop(source_frame: str, bbox: tuple[int, int, int, int]):
    frame = cv2.imread(str(ROOT / source_frame))
    assert frame is not None
    x0, y0, x1, y1 = bbox
    return frame[y0:y1, x0:x1]


def test_manifest_partitions_and_authenticates_every_template():
    manifest = _manifest()
    excluded = set(manifest["excluded_files"])
    retained = manifest["template_overrides"]
    all_images = {
        path.relative_to(TILE_DIR).as_posix()
        for path in TILE_DIR.glob("*/*.png")
    }

    assert excluded.isdisjoint(retained)
    assert excluded | set(retained) == all_images
    for relative, record in retained.items():
        path = TILE_DIR / relative
        image = cv2.imread(str(path))
        assert image is not None
        assert max(image.shape[:2]) <= 128
        assert record["ground_truth"] == _code_for(relative)
        assert record["human_review_status"].startswith("approved_")
        assert record["contexts"]
        assert "glyph" in record["contexts"]
        assert hashlib.sha256(path.read_bytes()).hexdigest().upper() == (
            record["sha256"]
        )


def test_verified_templates_are_exact_reproducible_source_crops():
    records = _manifest()["template_overrides"]
    verified = 0
    for relative, record in records.items():
        if not record["verified"]:
            continue
        verified += 1
        actual = cv2.imread(str(TILE_DIR / relative))
        expected = _source_crop(
            record["source_frame"], tuple(record["source_bbox_xyxy"]),
        )
        assert actual is not None
        assert actual.shape == expected.shape
        assert np.array_equal(actual, expected)
    assert verified == _manifest()["audit"]["verified_source_crops"]


def test_context_lookup_is_exact_and_deduplicated():
    library = load_templates(str(TILE_DIR))

    assert library.images_for("lower_1", "response") == []
    assert library.images_for("lower_8", "response")
    assert library.images_for("lower_9", "hand_right_edge_top")
    for kind in library:
        contexts = {
            context
            for sample in library.records[kind]
            for context in sample.contexts
        }
        for context in contexts:
            images = library.images_for(kind, context)
            identities = {
                (
                    image.shape,
                    image.dtype.str,
                    hashlib.sha256(image.tobytes()).digest(),
                )
                for image in images
            }
            assert len(images) == len(identities)


def test_scene_limited_templates_do_not_leak_into_generic_hand_context():
    library = load_templates(str(TILE_DIR))
    records = {
        sample.path: sample
        for samples in library.records.values()
        for sample in samples
    }

    ting = records["lower_1/curated-v1-5-20260720-ting-top.png"]
    response = records[
        "lower_8/verified-20260805-response-chi-option-l8.png"
    ]
    right_edge = records[
        "lower_9/verified-20260805-round3-hand-top-right-edge-l9.png"
    ]
    top_ting = records[
        "lower_10/verified-20260805-room118072-hand-ting-top-l10.png"
    ]
    assert "hand" not in ting.contexts
    assert "hand" not in response.contexts
    assert "hand" not in right_edge.contexts
    assert "hand" not in top_ting.contexts
    assert "hand_top" in top_ting.contexts
    assert "hand_ting_top" in top_ting.contexts


def test_every_tile_code_has_generic_hand_coverage():
    library = load_templates(str(TILE_DIR))
    expected = {
        f"lower_{number}" for number in range(1, 11)
    } | {
        f"upper_{number}" for number in range(1, 11)
    }

    assert set(library) == expected
    for kind in expected:
        assert library.images_for(kind, "hand"), kind


@pytest.mark.parametrize(
    ("source_frame", "bbox", "expected"),
    [
        (
            "tests/cv_fixtures/20260728-recognition/"
            "round7-four-option-chi-l8.png",
            (492, 336, 541, 383),
            "L8",
        ),
        (
            "tests/cv_fixtures/20260728-recognition/"
            "round7-four-option-chi-l8.png",
            (492, 381, 541, 435),
            "L9",
        ),
        (
            "tests/cv_fixtures/20260728-recognition/"
            "round7-four-option-chi-l8.png",
            (492, 433, 541, 489),
            "L10",
        ),
        (
            "tests/cv_fixtures/20260728-recognition/"
            "response-u10-cyan-border.png",
            (370, 185, 445, 275),
            "U10",
        ),
    ],
)
def test_response_glyphs_survive_leave_one_source_out(
    source_frame: str,
    bbox: tuple[int, int, int, int],
    expected: str,
):
    cell = _source_crop(source_frame, bbox)
    result = rank_glyph(
        cell,
        _library_without_source(source_frame),
        context="response",
        template_contexts=("response", "public_small", "hand"),
    )

    assert result.accepted_code == expected
    assert result.margin >= 0.08


def test_independent_upper_layer_l9_survives_leave_one_source_out():
    source_frame = (
        "tests/cv_fixtures/20260728-recognition/"
        "round8-tenpai-badge-stuck.png"
    )
    cell = _source_crop(source_frame, (743, 461, 815, 539))
    result = rank_cell(
        cell,
        _library_without_source(source_frame),
        template_contexts=("hand_top", "hand"),
    )

    assert result.accepted_code == "L9"
    assert result.score >= 0.70
    assert result.margin >= 0.30


def test_clipped_right_edge_l9_survives_independent_top_source():
    source_frame = (
        "tests/cv_fixtures/20260728-recognition/"
        "round3-pointer-clear-hand.png"
    )
    cell = _source_crop(source_frame, (895, 540, 967, 618))
    library = _library_without_source(source_frame)
    glyph = rank_glyph(
        cell,
        library,
        context="hand",
        template_contexts=("hand_right_edge_top", "hand_top", "hand"),
    )
    full_cell = rank_cell(
        cell,
        library,
        template_contexts=("hand_right_edge_top", "hand_top", "hand"),
    )

    assert glyph.accepted_code == "L9"
    assert full_cell.accepted_code == "L9"
    assert glyph.score >= 0.75
    assert full_cell.score >= 0.75
