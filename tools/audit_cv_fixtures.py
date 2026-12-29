#!/usr/bin/env python3
"""Inventory real-frame CV fixtures and render compact human-review sheets."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FIXTURES = ROOT / "tests" / "cv_fixtures"
DEFAULT_OUTPUT = ROOT / "runtime" / "fixture_audit_20260804"
TILE_CODES = {f"{family}{rank}" for family in "LU" for rank in range(1, 11)}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def metadata_entries(directory: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    path = directory / "metadata.json"
    try:
        metadata = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return {}, {}
    entries: dict[str, Any] = {}
    for key in ("fixtures", "files"):
        value = metadata.get(key)
        if isinstance(value, dict):
            entries.update(value)
    images = sorted(directory.glob("*.png"))
    if len(images) == 1 and images[0].name not in entries:
        entries[images[0].name] = metadata
    return metadata, entries


def collect_strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        result: list[str] = []
        for key, child in value.items():
            result.append(str(key))
            result.extend(collect_strings(child))
        return result
    if isinstance(value, list):
        result = []
        for child in value:
            result.extend(collect_strings(child))
        return result
    return []


def test_references(fixtures: Path) -> dict[str, list[str]]:
    references: dict[str, list[str]] = {}
    for test in sorted((ROOT / "tests").rglob("*.py")):
        text = test.read_text(encoding="utf-8", errors="replace")
        for image in fixtures.rglob("*.png"):
            if image.name in text:
                references.setdefault(str(image.resolve()), []).append(
                    str(test.relative_to(ROOT)).replace("\\", "/")
                )
    return references


def image_dimensions(path: Path) -> tuple[int | None, int | None]:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        return None, None
    return int(image.shape[1]), int(image.shape[0])


def inventory(fixtures: Path) -> list[dict[str, Any]]:
    references = test_references(fixtures)
    metadata_cache: dict[Path, tuple[dict[str, Any], dict[str, Any]]] = {}
    rows = []
    for index, image in enumerate(sorted(fixtures.rglob("*.png")), start=1):
        metadata, entries = metadata_cache.setdefault(
            image.parent,
            metadata_entries(image.parent),
        )
        entry = entries.get(image.name)
        strings = collect_strings(entry) if entry is not None else []
        declared_codes = sorted({item for item in strings if item in TILE_CODES})
        positions = sorted({
            item for item in strings
            if item.startswith(("top:", "bottom:", "left:", "right:", "self:"))
        })
        width, height = image_dimensions(image)
        explicit_review = None
        if isinstance(entry, dict):
            explicit_review = entry.get("human_review_status")
        metadata_present = bool(metadata)
        metadata_entry = entry is not None
        if explicit_review:
            review_status = str(explicit_review)
        elif not metadata_present:
            review_status = "missing_metadata"
        elif not metadata_entry:
            review_status = "missing_image_entry"
        else:
            review_status = "labeled_not_reconfirmed"
        rows.append({
            "index": index,
            "path": str(image.resolve()),
            "relative_path": str(image.relative_to(ROOT)).replace("\\", "/"),
            "sha256": sha256(image),
            "width": width,
            "height": height,
            "metadata_path": (
                str((image.parent / "metadata.json").resolve())
                if metadata_present else None
            ),
            "metadata_entry": metadata_entry,
            "declared_tile_codes": declared_codes,
            "declared_positions": positions,
            "test_references": references.get(str(image.resolve()), []),
            "review_status": review_status,
        })
    return rows


def fit_image(image: np.ndarray, width: int, height: int) -> np.ndarray:
    canvas = np.full((height, width, 3), 24, dtype=np.uint8)
    scale = min(width / image.shape[1], height / image.shape[0])
    resized = cv2.resize(
        image,
        (max(1, int(image.shape[1] * scale)), max(1, int(image.shape[0] * scale))),
        interpolation=cv2.INTER_AREA,
    )
    x = (width - resized.shape[1]) // 2
    y = (height - resized.shape[0]) // 2
    canvas[y:y + resized.shape[0], x:x + resized.shape[1]] = resized
    return canvas


def render_contact_sheets(rows: list[dict[str, Any]], output: Path) -> list[Path]:
    columns, rows_per_page = 3, 2
    cell_width, image_height, label_height = 480, 270, 64
    per_page = columns * rows_per_page
    sheets = []
    for page, offset in enumerate(range(0, len(rows), per_page), start=1):
        canvas = np.full(
            (rows_per_page * (image_height + label_height), columns * cell_width, 3),
            18,
            dtype=np.uint8,
        )
        for slot, row in enumerate(rows[offset:offset + per_page]):
            image = cv2.imread(row["path"], cv2.IMREAD_COLOR)
            if image is None:
                image = np.full((image_height, cell_width, 3), 50, dtype=np.uint8)
            fitted = fit_image(image, cell_width, image_height)
            y = (slot // columns) * (image_height + label_height)
            x = (slot % columns) * cell_width
            canvas[y:y + image_height, x:x + cell_width] = fitted
            status = row["review_status"]
            color = (80, 210, 80) if status == "labeled_not_reconfirmed" else (60, 170, 245)
            cv2.rectangle(
                canvas,
                (x, y + image_height),
                (x + cell_width - 1, y + image_height + label_height - 1),
                (32, 32, 32),
                -1,
            )
            label = f"#{row['index']:02d} {Path(row['path']).name}"
            cv2.putText(
                canvas, label[:60], (x + 8, y + image_height + 23),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 235, 235), 1, cv2.LINE_AA,
            )
            detail = f"{status}  codes={','.join(row['declared_tile_codes']) or '-'}"
            cv2.putText(
                canvas, detail[:70], (x + 8, y + image_height + 49),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA,
            )
        path = output / f"contact-sheet-{page:02d}.png"
        cv2.imwrite(str(path), canvas)
        sheets.append(path)
    return sheets


def write_markdown(
    rows: list[dict[str, Any]],
    sheets: list[Path],
    output: Path,
) -> None:
    missing = [row for row in rows if row["review_status"].startswith("missing_")]
    pending = [row for row in rows if row["review_status"] == "pending_user_confirmation"]
    unreferenced = [row for row in rows if not row["test_references"]]
    lines = [
        "# Real-frame fixture review",
        "",
        f"- PNG fixtures: {len(rows)}",
        f"- Missing metadata/image entries: {len(missing)}",
        f"- Pending user confirmation: {len(pending)}",
        f"- Not directly named by a test: {len(unreferenced)}",
        "",
        "## Contact sheets",
        "",
    ]
    lines.extend(f"- `{sheet.resolve()}`" for sheet in sheets)
    lines.extend([
        "",
        "## Inventory",
        "",
        "| # | Fixture | Size | Metadata | Declared codes / positions | Tests | Review |",
        "|---:|---|---:|---|---|---|---|",
    ])
    for row in rows:
        metadata = Path(row["metadata_path"]).name if row["metadata_path"] else "MISSING"
        labels = ", ".join(row["declared_tile_codes"] + row["declared_positions"]) or "-"
        tests = "<br>".join(row["test_references"]) or "not directly named"
        lines.append(
            f"| {row['index']} | `{row['path']}` | {row['width']}x{row['height']} | "
            f"{metadata} | {labels} | {tests} | {row['review_status']} |"
        )
    (output / "fixture-review.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixtures", type=Path, default=DEFAULT_FIXTURES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    fixtures = args.fixtures.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    rows = inventory(fixtures)
    (output / "fixture-inventory.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    sheets = render_contact_sheets(rows, output)
    write_markdown(rows, sheets, output)
    print(json.dumps({
        "fixtures": len(rows),
        "output": str(output),
        "contact_sheets": len(sheets),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
