from pathlib import Path

import cv2

from tools.audit_cv_fixtures import metadata_entries, sha256


ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "tests" / "cv_fixtures"


def test_every_real_frame_fixture_is_registered_and_decodable():
    images = sorted(FIXTURES.rglob("*.png"))

    assert images
    for image in images:
        metadata, entries = metadata_entries(image.parent)
        assert metadata, f"missing metadata.json for {image}"
        assert image.name in entries, f"missing metadata entry for {image}"
        assert image.stat().st_size > 0
        assert cv2.imread(str(image), cv2.IMREAD_COLOR) is not None


def test_declared_real_frame_hashes_match_files():
    for image in sorted(FIXTURES.rglob("*.png")):
        metadata, entries = metadata_entries(image.parent)
        entry = entries[image.name]
        declared = None
        if isinstance(entry, str) and len(entry) == 64:
            declared = entry
        elif isinstance(entry, dict):
            declared = entry.get("sha256")
        if declared is None and len(list(image.parent.glob("*.png"))) == 1:
            declared = metadata.get("sha256")
        if declared:
            assert sha256(image) == str(declared).upper()
