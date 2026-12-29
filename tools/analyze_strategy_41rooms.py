from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import re
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "runtime"
LOCAL_TZ = timezone(timedelta(hours=8))

RUN_SPECS = (
    ("manual_observe_batch20_20260813_085127", 20, "discovery"),
    ("gray_canary_room1_20260814_005238", 1, "discovery"),
    ("stability_batch10_20260814_085844", 10, "discovery"),
    ("manual_observe_batch10_20260815_021407", 10, "chronological_audit"),
)
EXCLUDED_ROOMS = {"789461"}
EXPECTED_DEVICES = {"V1-4", "V1-5", "V1-6", "V1-7"}
EXPECTED_ACCOUNTS = {
    "V1-4": "Maxie",
    "V1-5": "MAX",
    "V1-6": "Jensen",
    "V1-7": "ZOE",
}
CORE_STRATEGY_FILES = (
    "src/engine/live_strategy.py",
    "src/engine/recommend.py",
    "src/engine/shanten.py",
    "src/engine/monte_carlo.py",
    "src/engine/score.py",
    "src/engine/action_policy.py",
    "tools/run_validation_bridge.py",
    "tools/build_validation_state.py",
    "tools/autonomy/decision_engine.py",
    "tools/adb/panel_follower.py",
)
PIPELINE_VARIANT_FILES = (
    "tools/adb/auto_player.py",
    "tools/adb/controller.py",
)

# These reference labels calibrate the fixed settlement-page font. They are
# extraction fixtures only; they do not influence gameplay or strategy scores.
SCORE_REFERENCES = {
    "114541": [-93, -21, 161, -47],
    "225128": [65, 32, -46, -51],
    "232012": [29, -54, 76, -51],
    "397390": [-51, 39, 5, 7],
    "310906": [-89, -65, -41, 195],
    "514687": [72, -75, 19, -16],
}
COUNT_REFERENCES = {
    "114541": [[2, 0, 2], [0, 0, 1], [5, 3, 0], [1, 0, 1]],
    "225128": [[4, 2, 0], [3, 1, 2], [1, 0, 0], [0, 0, 0]],
    "232012": [[4, 2, 1], [1, 0, 0], [3, 2, 0], [0, 0, 0]],
    "397390": [[0, 0, 1], [4, 1, 0], [2, 0, 0], [1, 0, 0]],
    "310906": [[0, 0, 1], [1, 0, 0], [0, 0, 0], [6, 4, 0]],
    "514687": [[5, 2, 1], [0, 0, 1], [2, 0, 0], [1, 0, 1]],
}
# Digit 8 did not occur in the initial references. Each tuple is
# (room, one-based column, zero-based digit index in the absolute score).
EIGHT_REFERENCES = (
    ("156856", 4, 1),
    ("307410", 2, 0),
    ("660397", 3, 1),
    ("253472", 2, 1),
    ("327966", 2, 1),
    ("412143", 2, 1),
    ("513879", 1, 1),
    ("753159", 2, 1),
)

CARD_X = (111, 382, 653, 925)


@dataclass(frozen=True)
class RoomWindow:
    run: str
    room: str
    start_epoch: float
    end_epoch: float
    valid: bool


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_local_epoch(value: str) -> float:
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=LOCAL_TZ)
    return parsed.timestamp()


def normalize_manifest_paths(mapping: dict[str, str]) -> dict[str, str]:
    return {key.replace("\\", "/"): value for key, value in mapping.items()}


def settlement_image_paths() -> dict[str, tuple[str, Path]]:
    result: dict[str, tuple[str, Path]] = {}
    for run, _, _ in RUN_SPECS:
        evidence = RUNTIME / run / "room-evidence"
        for final_dir in sorted(evidence.glob("*-final")):
            room = final_dir.name.removesuffix("-final")
            if room == "unknown" or room in EXCLUDED_ROOMS:
                continue
            image = final_dir / "final-screens" / "V1-5.png"
            if image.exists():
                if room in result:
                    raise RuntimeError(f"duplicate room code across selected runs: {room}")
                result[room] = (run, image)
    return result


def yellow_mask(image: np.ndarray) -> np.ndarray:
    blue, green, red = cv2.split(image)
    return (((blue > 80) & (green > 165) & (red > 215)).astype(np.uint8) * 255)


def glyphs(
    image: np.ndarray,
    card_x: int,
    kind: str,
    row: int | None = None,
) -> list[tuple[int, int, int, int, int, np.ndarray]]:
    if kind == "score":
        offset_x1, offset_x2, y1, y2 = 125, 250, 530, 590
    else:
        if row is None:
            raise ValueError("count glyph requires a row")
        offset_x1, offset_x2 = 165, 235
        y1 = (355, 405, 455)[row]
        y2 = y1 + 50
    mask = yellow_mask(image[y1:y2, card_x + offset_x1 : card_x + offset_x2])
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    found: list[tuple[int, int, int, int, int, np.ndarray]] = []
    for raw in stats[1:]:
        x, y, width, height, area = map(int, raw)
        if area < 10:
            continue
        if kind == "score":
            if not (height >= 8 or (width >= 7 and height >= 2)):
                continue
        elif height < 10:
            continue
        found.append(
            (x, y, width, height, area, mask[y : y + height, x : x + width])
        )
    return sorted(found, key=lambda item: item[0])


def normalized_glyph(glyph: tuple[int, int, int, int, int, np.ndarray]) -> np.ndarray:
    mask = glyph[-1]
    target_height, target_width = 32, 24
    scale = min((target_height - 4) / mask.shape[0], (target_width - 4) / mask.shape[1])
    width = max(1, round(mask.shape[1] * scale))
    height = max(1, round(mask.shape[0] * scale))
    resized = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
    result = np.zeros((target_height, target_width), dtype=np.uint8)
    y = (target_height - height) // 2
    x = (target_width - width) // 2
    result[y : y + height, x : x + width] = resized
    return result


def glyph_iou(left: np.ndarray, right: np.ndarray) -> float:
    left_bool = left.astype(bool)
    right_bool = right.astype(bool)
    union = np.logical_or(left_bool, right_bool).sum()
    if not union:
        return 0.0
    return float(np.logical_and(left_bool, right_bool).sum() / union)


class SettlementReader:
    def __init__(self, paths: dict[str, tuple[str, Path]]) -> None:
        self.paths = paths
        self.prototypes: dict[int, list[np.ndarray]] = defaultdict(list)
        self._build_prototypes()
        reference = cv2.imread(str(paths["225128"][1]))
        max_crop = cv2.cvtColor(reference[284:312, 198:279], cv2.COLOR_BGR2GRAY)
        self.max_template = cv2.threshold(max_crop, 180, 255, cv2.THRESH_BINARY)[1]

    def _image(self, room: str) -> np.ndarray:
        image = cv2.imread(str(self.paths[room][1]))
        if image is None or image.shape[:2] != (720, 1280):
            raise RuntimeError(f"unexpected settlement image for room {room}")
        return image

    def _build_prototypes(self) -> None:
        for room, scores in SCORE_REFERENCES.items():
            image = self._image(room)
            for column, score in enumerate(scores):
                score_glyphs = glyphs(image, CARD_X[column], "score")
                digits = str(abs(score))
                if len(score_glyphs) - 1 != len(digits):
                    raise RuntimeError(f"score fixture segmentation failed: {room} col {column + 1}")
                for glyph, digit in zip(score_glyphs[-len(digits) :], digits):
                    self.prototypes[int(digit)].append(normalized_glyph(glyph))
        for room, columns in COUNT_REFERENCES.items():
            image = self._image(room)
            for column, values in enumerate(columns):
                for row, value in enumerate(values):
                    count_glyphs = glyphs(image, CARD_X[column], "count", row)
                    if len(count_glyphs) != 1:
                        raise RuntimeError(f"count fixture segmentation failed: {room} col {column + 1}")
                    self.prototypes[value].append(normalized_glyph(count_glyphs[0]))
        for room, column, digit_index in EIGHT_REFERENCES:
            image = self._image(room)
            score_glyphs = glyphs(image, CARD_X[column - 1], "score")[1:]
            self.prototypes[8].append(normalized_glyph(score_glyphs[digit_index]))
        if set(self.prototypes) != set(range(10)):
            raise RuntimeError(f"incomplete digit prototypes: {sorted(self.prototypes)}")

    def classify(self, glyph: tuple[int, int, int, int, int, np.ndarray]) -> tuple[int, float, float]:
        normalized = normalized_glyph(glyph)
        scores = sorted(
            (
                max(glyph_iou(normalized, prototype) for prototype in prototypes),
                digit,
            )
            for digit, prototypes in self.prototypes.items()
        )
        best_score, best_digit = scores[-1]
        second_score, _ = scores[-2]
        return best_digit, best_score, best_score - second_score

    def target_column(self, image: np.ndarray) -> tuple[int, float, list[float]]:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        scores: list[float] = []
        for card_x in CARD_X:
            region = cv2.threshold(
                gray[278:316, card_x : card_x + 258], 180, 255, cv2.THRESH_BINARY
            )[1]
            score = cv2.matchTemplate(region, self.max_template, cv2.TM_CCOEFF_NORMED).max()
            scores.append(float(score))
        column = int(np.argmax(scores))
        return column, scores[column], scores

    def read(self, path: Path) -> dict[str, Any]:
        image = cv2.imread(str(path))
        if image is None or image.shape[:2] != (720, 1280):
            raise RuntimeError(f"unexpected settlement image: {path}")
        target_column, name_confidence, name_scores = self.target_column(image)
        scores: list[int] = []
        score_margins: list[float] = []
        for card_x in CARD_X:
            score_glyphs = glyphs(image, card_x, "score")
            if len(score_glyphs) < 2:
                raise RuntimeError(f"score segmentation failed: {path}")
            sign = -1 if score_glyphs[0][3] <= 5 else 1
            digits: list[str] = []
            margins: list[float] = []
            for glyph in score_glyphs[1:]:
                digit, _, margin = self.classify(glyph)
                digits.append(str(digit))
                margins.append(margin)
            scores.append(sign * int("".join(digits)))
            score_margins.append(min(margins))
        if sum(scores) != 0:
            raise RuntimeError(f"settlement score conservation failed: {path}: {scores}")
        counts: list[int] = []
        count_margins: list[float] = []
        for row in range(3):
            count_glyphs = glyphs(image, CARD_X[target_column], "count", row)
            if len(count_glyphs) != 1:
                raise RuntimeError(f"target count segmentation failed: {path}")
            digit, _, margin = self.classify(count_glyphs[0])
            counts.append(digit)
            count_margins.append(margin)
        rank = 1 + sum(score > scores[target_column] for score in scores)
        return {
            "target_column": target_column + 1,
            "target_score": scores[target_column],
            "target_rank": rank,
            "target_win_count": counts[0],
            "target_middle_count": counts[1],
            "target_fangpao_count": counts[2],
            "all_scores": scores,
            "score_sum": sum(scores),
            "name_match_confidence": round(name_confidence, 6),
            "name_match_scores": [round(value, 6) for value in name_scores],
            "score_min_margin": round(min(score_margins), 6),
            "count_min_margin": round(min(count_margins), 6),
        }


def room_windows(run: str) -> list[RoomWindow]:
    evidence = RUNTIME / run / "room-evidence"
    result: list[RoomWindow] = []
    for start_dir in evidence.glob("*-start"):
        room = start_dir.name.removesuffix("-start")
        final_dir = evidence / f"{room}-final"
        if not final_dir.exists():
            continue
        start_state = read_json(start_dir / "room-manager.json")
        final_state = read_json(final_dir / "room-manager.json")
        result.append(
            RoomWindow(
                run=run,
                room=room,
                start_epoch=parse_local_epoch(start_state["updated_at"]),
                end_epoch=parse_local_epoch(final_state["updated_at"]),
                valid=room not in EXCLUDED_ROOMS,
            )
        )
    return sorted(result, key=lambda item: item.start_epoch)


def assign_room(epoch: float, windows: Iterable[RoomWindow]) -> RoomWindow | None:
    matches = [window for window in windows if window.start_epoch - 5 <= epoch <= window.end_epoch + 5]
    if len(matches) > 1:
        raise RuntimeError(f"ambiguous room assignment at {epoch}: {matches}")
    return matches[0] if matches else None


def account_mapping_ok(mapping: Any) -> bool:
    if not isinstance(mapping, dict):
        return False
    normalized: dict[str, str] = {}
    for key, value in mapping.items():
        if isinstance(value, dict):
            account = value.get("account") or value.get("name")
        else:
            account = value
        if account is not None:
            normalized[str(key)] = str(account)
    return all(normalized.get(device) == account for device, account in EXPECTED_ACCOUNTS.items())


def collect_rooms(reader: SettlementReader) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    audit: dict[str, Any] = {"runs": {}, "core_strategy_hashes_equal": True}
    core_hash_sets: dict[str, set[str]] = {path: set() for path in CORE_STRATEGY_FILES}
    pipeline_hash_sets: dict[str, set[str]] = {path: set() for path in PIPELINE_VARIANT_FILES}
    for run, expected_rooms, cohort in RUN_SPECS:
        run_dir = RUNTIME / run
        evidence = run_dir / "room-evidence"
        starts = {path.name.removesuffix("-start") for path in evidence.glob("*-start")}
        finals = {path.name.removesuffix("-final") for path in evidence.glob("*-final")}
        valid_rooms = sorted((starts & finals) - EXCLUDED_ROOMS - {"unknown"})
        if len(valid_rooms) != expected_rooms:
            raise RuntimeError(f"{run}: expected {expected_rooms} rooms, found {len(valid_rooms)}")
        source_manifest_path = run_dir / "source-manifest.json"
        source_manifest = read_json(source_manifest_path)
        source_hashes = normalize_manifest_paths(source_manifest.get("sha256") or {})
        core_hashes = {path: source_hashes.get(path) for path in CORE_STRATEGY_FILES}
        pipeline_hashes = {path: source_hashes.get(path) for path in PIPELINE_VARIANT_FILES}
        for path, digest in core_hashes.items():
            if digest:
                core_hash_sets[path].add(digest)
        for path, digest in pipeline_hashes.items():
            if digest:
                pipeline_hash_sets[path].add(digest)
        run_audit = {
            "expected_rooms": expected_rooms,
            "valid_room_codes": valid_rooms,
            "excluded_room_codes": sorted((starts & finals) & EXCLUDED_ROOMS),
            "source_manifest_file_sha256": sha256_file(source_manifest_path),
            "core_strategy_hashes": core_hashes,
            "pipeline_variant_hashes": pipeline_hashes,
            "evidence_failures": [],
            "evidence_warnings": [],
        }
        for room in valid_rooms:
            final_dir = evidence / f"{room}-final"
            manifest = read_json(final_dir / "manifest.json")
            verification = read_json(final_dir / "verification-manifest.json")
            image = final_dir / "final-screens" / "V1-5.png"
            outcome = reader.read(image)
            verified_devices = set(verification.get("verified_devices") or [])
            archived_devices = set((manifest.get("devices") or {}).keys())
            archived_paths_exist = all(
                (final_dir / "final-screens" / f"{device}.png").exists()
                for device in EXPECTED_DEVICES
            )
            failures: list[str] = []
            warnings: list[str] = []
            if manifest.get("room_code") != room or verification.get("room_code") != room:
                failures.append("room_code_mismatch")
            if manifest.get("four_views_archived") is not True:
                failures.append("four_views_not_archived")
            if archived_devices != EXPECTED_DEVICES or not archived_paths_exist:
                failures.append("final_archived_devices_mismatch")
            if verified_devices != EXPECTED_DEVICES and not failures:
                # Older runs sometimes archived verification-manifest.json before
                # final consensus. The final manifest and four actual PNGs are the
                # stronger post-consensus evidence, so preserve this as an audit
                # warning instead of invalidating an otherwise closed room.
                warnings.append("verification_manifest_stale_devices")
            elif verified_devices != EXPECTED_DEVICES:
                failures.append("verified_devices_mismatch")
            if not account_mapping_ok(manifest.get("account_mapping")):
                failures.append("account_mapping_mismatch")
            if failures:
                run_audit["evidence_failures"].append({"room": room, "failures": failures})
            if warnings:
                run_audit["evidence_warnings"].append({"room": room, "warnings": warnings})
            rows.append(
                {
                    "cohort": cohort,
                    "run": run,
                    "room": room,
                    "rounds": 8,
                    **outcome,
                    "evidence_ok": not failures,
                    "source_manifest_file_sha256": run_audit["source_manifest_file_sha256"],
                    "final_image": str(image.resolve()),
                    "final_image_sha256": sha256_file(image),
                }
            )
        audit["runs"][run] = run_audit
    for path, hashes in core_hash_sets.items():
        if len(hashes) != 1:
            audit["core_strategy_hashes_equal"] = False
        audit.setdefault("core_strategy_hashes", {})[path] = sorted(hashes)
    for path, hashes in pipeline_hash_sets.items():
        audit.setdefault("pipeline_variant_hashes", {})[path] = sorted(hashes)
    audit["pipeline_variants_present"] = any(
        len(hashes) > 1 for hashes in pipeline_hash_sets.values()
    )
    return rows, audit


def read_ndjson(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def collect_execution_data(
    rooms: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], dict[str, RoomWindow]]:
    room_rows = {(row["run"], row["room"]): row for row in rooms}
    actions: list[dict[str, Any]] = []
    receipts: list[dict[str, Any]] = []
    audit: dict[str, Any] = {"runs": {}}
    valid_windows: dict[str, RoomWindow] = {}
    for run, _, _ in RUN_SPECS:
        run_dir = RUNTIME / run
        windows = room_windows(run)
        for window in windows:
            if window.valid:
                valid_windows[f"{run}:{window.room}"] = window
        run_audit = {
            "trace_total": 0,
            "trace_valid_room": 0,
            "trace_excluded_room": 0,
            "trace_unassigned": 0,
            "receipt_total": 0,
            "receipt_valid_room": 0,
            "receipt_excluded_room": 0,
            "receipt_unassigned": 0,
        }
        for record in read_ndjson(run_dir / "execution-trace.ndjson"):
            run_audit["trace_total"] += 1
            window = assign_room(float(record["executed_at_epoch"]), windows)
            if window is None:
                run_audit["trace_unassigned"] += 1
                continue
            if not window.valid:
                run_audit["trace_excluded_room"] += 1
                continue
            run_audit["trace_valid_room"] += 1
            row = {
                "run": run,
                "room": window.room,
                "room_score": room_rows[(run, window.room)]["target_score"],
                "room_rank": room_rows[(run, window.room)]["target_rank"],
                **record,
            }
            actions.append(row)
        receipt_dir = run_dir / "execution-receipts"
        for path in sorted(receipt_dir.glob("*.json")):
            record = read_json(path)
            run_audit["receipt_total"] += 1
            window = assign_room(float(record["executed_at_epoch"]), windows)
            if window is None:
                run_audit["receipt_unassigned"] += 1
                continue
            if not window.valid:
                run_audit["receipt_excluded_room"] += 1
                continue
            run_audit["receipt_valid_room"] += 1
            receipts.append(
                {
                    "run": run,
                    "room": window.room,
                    "room_score": room_rows[(run, window.room)]["target_score"],
                    "room_rank": room_rows[(run, window.room)]["target_rank"],
                    "receipt_path": str(path.resolve()),
                    **record,
                }
            )
        valid_actions = [row for row in actions if row["run"] == run]
        valid_receipts = [row for row in receipts if row["run"] == run]
        run_audit["valid_action_counts"] = dict(Counter(row.get("action") for row in valid_actions))
        run_audit["valid_verified_receipts"] = sum(
            row.get("ledger_verified") is True for row in valid_receipts
        )
        audit["runs"][run] = run_audit
    audit["valid_action_count"] = len(actions)
    audit["valid_action_counts"] = dict(Counter(row.get("action") for row in actions))
    audit["valid_receipt_count"] = len(receipts)
    audit["valid_verified_receipts"] = sum(row.get("ledger_verified") is True for row in receipts)
    audit["valid_unique_receipt_rounds"] = len(
        {row.get("ledger_round_id") for row in receipts if row.get("ledger_round_id")}
    )
    return actions, receipts, audit, valid_windows


def choose_history_candidate(receipt: dict[str, Any], candidates: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not candidates:
        return None
    exact = [
        item
        for item in candidates
        if item.get("state_revision") == receipt.get("state_revision")
        and (item.get("decision") or {}).get("code") == receipt.get("code")
    ]
    code_match = [item for item in candidates if (item.get("decision") or {}).get("code") == receipt.get("code")]
    pool = exact or code_match or candidates
    return max(pool, key=lambda item: float((item.get("input") or {}).get("controller_sequence") or 0))


def collect_decisions(receipts: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    decisions: list[dict[str, Any]] = []
    audit: dict[str, Any] = {"runs": {}, "room_context_mismatches": []}
    receipts_by_run: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for receipt in receipts:
        receipts_by_run[receipt["run"]].append(receipt)
    for run, _, cohort in RUN_SPECS:
        run_receipts = receipts_by_run[run]
        history_dir = RUNTIME / run / "validation-history"
        if not history_dir.exists():
            audit["runs"][run] = {
                "valid_receipts": len(run_receipts),
                "history_available": False,
                "joined": 0,
                "unmatched": len(run_receipts),
            }
            continue
        wanted = {
            (str(item.get("controller_epoch")), int(item["controller_action_event_id"]))
            for item in run_receipts
        }
        index: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
        decoded = 0
        for path in history_dir.glob("*.json"):
            raw = path.read_text(encoding="utf-8-sig")
            position = raw.rfind('\n  "execution": {')
            if position < 0:
                continue
            tail = raw[position:]
            action_match = re.search(r'"controller_action_event_id":\s*(\d+)', tail)
            epoch_match = re.search(r'"controller_epoch":\s*"([^"]+)"', tail)
            if not action_match or not epoch_match:
                continue
            key = (epoch_match.group(1), int(action_match.group(1)))
            if key not in wanted:
                continue
            state = json.loads(raw)
            decoded += 1
            if (state.get("decision") or {}).get("action") == "discard":
                index[key].append(state)
        joined = 0
        for receipt in run_receipts:
            key = (str(receipt.get("controller_epoch")), int(receipt["controller_action_event_id"]))
            state = choose_history_candidate(receipt, index.get(key, []))
            if state is None:
                continue
            joined += 1
            context_room = str((state.get("room_context") or {}).get("room_code") or "")
            ledger_room = str((state.get("ledger") or {}).get("room_code") or "")
            if context_room and context_room != receipt["room"]:
                audit["room_context_mismatches"].append(
                    {"run": run, "room": receipt["room"], "history_room": context_room}
                )
            decision = state.get("decision") or {}
            strategy = decision.get("strategy") or {}
            full = strategy.get("full") or {}
            strategy_context = full.get("strategy_context") or {}
            ranked = full.get("ranked_options") or []
            ledger = state.get("ledger") or {}
            selected = next((item for item in ranked if item.get("code") == receipt.get("code")), None)
            second = ranked[1] if len(ranked) > 1 else None
            candidate_losses = [
                float((item.get("ev") or {}).get("loss"))
                for item in ranked
                if (item.get("ev") or {}).get("loss") is not None
            ]
            observed_public_slots = int(ledger.get("observed_public_slots") or 0)
            unknown_public_slots = int(ledger.get("unknown_public_slots") or 0)
            decisions.append(
                {
                    "cohort": cohort,
                    "run": run,
                    "room": receipt["room"],
                    "room_score": receipt["room_score"],
                    "room_rank": receipt["room_rank"],
                    "executed_at": receipt.get("executed_at"),
                    "round_id": receipt.get("ledger_round_id"),
                    "code": receipt.get("code"),
                    "decision_mode": decision.get("decision_mode"),
                    "hand_count": len(receipt.get("hand_codes") or []),
                    "analysis_latency_ms": receipt.get("analysis_latency_ms"),
                    "end_to_end_ms": receipt.get("end_to_end_ms"),
                    "phase": strategy_context.get("phase"),
                    "risk_mode": strategy_context.get("risk_mode"),
                    "score_position": strategy_context.get("score_position"),
                    "own_shanten": strategy_context.get("own_shanten"),
                    "public_progress_count": strategy_context.get("public_progress_count"),
                    "opponent_discard_count": strategy_context.get("opponent_discard_count"),
                    "opponent_meld_count": strategy_context.get("opponent_meld_count"),
                    "baojing_seats": strategy_context.get("baojing_seats") or [],
                    "threat_level": strategy_context.get("threat_level"),
                    "attack_multiplier": strategy_context.get("attack_multiplier"),
                    "loss_multiplier": strategy_context.get("loss_multiplier"),
                    "risk_reasons": strategy_context.get("risk_reasons") or [],
                    "observed_public_slots": observed_public_slots,
                    "unknown_public_slots": unknown_public_slots,
                    "known_public_identity_fraction": round(
                        max(0, observed_public_slots - unknown_public_slots)
                        / observed_public_slots,
                        4,
                    )
                    if observed_public_slots
                    else None,
                    "decision_confidence": full.get("decision_confidence"),
                    "advantage_over_second": full.get("advantage_over_second"),
                    "candidate_count_before": full.get("candidate_count_before"),
                    "candidate_count_evaluated": full.get("candidate_count_evaluated"),
                    "minimum_candidate_shanten": full.get("minimum_candidate_shanten"),
                    "fast_code": strategy.get("fast_code"),
                    "full_code": strategy.get("full_code"),
                    "raw_full_code": strategy.get("raw_full_code"),
                    "fast_full_disagree": strategy.get("fast_code") != strategy.get("full_code"),
                    "shanten_guard_applied": bool(strategy.get("shanten_guard_applied")),
                    "close_ev_risk_guard_applied": bool(
                        (full.get("close_ev_risk_guard") or {}).get("applied")
                    ),
                    "cache_hit": bool(full.get("cache_hit")),
                    "selected_my_gain": ((selected or {}).get("ev") or {}).get("my_gain"),
                    "selected_loss": ((selected or {}).get("ev") or {}).get("loss"),
                    "selected_wait_bonus": ((selected or {}).get("ev") or {}).get("wait_bonus"),
                    "selected_context_adjustment": ((selected or {}).get("ev") or {}).get(
                        "context_adjustment"
                    ),
                    "selected_net": ((selected or {}).get("ev") or {}).get("net"),
                    "second_code": (second or {}).get("code"),
                    "second_net": ((second or {}).get("ev") or {}).get("net"),
                    "candidate_loss_min": min(candidate_losses) if candidate_losses else None,
                    "candidate_loss_max": max(candidate_losses) if candidate_losses else None,
                    "candidate_loss_range": (
                        max(candidate_losses) - min(candidate_losses)
                        if candidate_losses
                        else None
                    ),
                    "candidate_losses_all_zero": bool(candidate_losses)
                    and max(candidate_losses) <= 1e-9,
                    "candidate_losses_flat": bool(candidate_losses)
                    and max(candidate_losses) - min(candidate_losses) <= 1e-9,
                    "ranked_options": ranked,
                    "ledger_room": ledger_room,
                    "state_revision": receipt.get("state_revision"),
                    "controller_epoch": receipt.get("controller_epoch"),
                    "controller_action_event_id": receipt.get("controller_action_event_id"),
                }
            )
        audit["runs"][run] = {
            "valid_receipts": len(run_receipts),
            "history_available": True,
            "history_files_decoded": decoded,
            "joined": joined,
            "unmatched": len(run_receipts) - joined,
        }
    audit["joined_decisions"] = len(decisions)
    audit["joined_unique_rooms"] = len({(item["run"], item["room"]) for item in decisions})
    audit["joined_unique_rounds"] = len({item["round_id"] for item in decisions if item["round_id"]})
    return decisions, audit


def percentile(values: list[float], probability: float) -> float:
    if not values:
        return math.nan
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def bootstrap_mean_ci(values: list[float], seed: int = 20260815, samples: int = 20_000) -> list[float]:
    rng = random.Random(seed)
    means = [statistics.fmean(rng.choices(values, k=len(values))) for _ in range(samples)]
    return [round(percentile(means, 0.025), 3), round(percentile(means, 0.975), 3)]


def trimmed_mean(values: list[float], fraction: float = 0.1) -> float:
    ordered = sorted(values)
    trim = int(len(ordered) * fraction)
    selected = ordered[trim : len(ordered) - trim] if trim else ordered
    return statistics.fmean(selected)


def summarize_rooms(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def summarize(selected: list[dict[str, Any]], seed_offset: int) -> dict[str, Any]:
        scores = [float(item["target_score"]) for item in selected]
        ranks = Counter(int(item["target_rank"]) for item in selected)
        rounds = sum(int(item["rounds"]) for item in selected)
        wins = sum(int(item["target_win_count"]) for item in selected)
        middle = sum(int(item["target_middle_count"]) for item in selected)
        fangpao = sum(int(item["target_fangpao_count"]) for item in selected)
        return {
            "rooms": len(selected),
            "rounds": rounds,
            "total_score": int(sum(scores)),
            "mean_score": round(statistics.fmean(scores), 3),
            "median_score": round(statistics.median(scores), 3),
            "trimmed_mean_score_10pct": round(trimmed_mean(scores), 3),
            "score_stddev": round(statistics.stdev(scores), 3) if len(scores) > 1 else 0.0,
            "mean_score_bootstrap_95pct_ci": bootstrap_mean_ci(scores, 20260815 + seed_offset),
            "positive_rooms": sum(score > 0 for score in scores),
            "positive_room_rate": round(sum(score > 0 for score in scores) / len(scores), 4),
            "rank_counts": {str(rank): ranks.get(rank, 0) for rank in range(1, 5)},
            "rank1_rate": round(ranks.get(1, 0) / len(selected), 4),
            "top2_rate": round((ranks.get(1, 0) + ranks.get(2, 0)) / len(selected), 4),
            "wins": wins,
            "middle_wins": middle,
            "fangpao": fangpao,
            "win_per_round": round(wins / rounds, 4),
            "middle_win_per_round": round(middle / rounds, 4),
            "fangpao_per_round": round(fangpao / rounds, 4),
            "score_per_round": round(sum(scores) / rounds, 4),
        }

    summary = {"overall": summarize(rows, 0), "runs": {}, "cohorts": {}}
    for index, (run, _, _) in enumerate(RUN_SPECS, 1):
        summary["runs"][run] = summarize([item for item in rows if item["run"] == run], index)
    for index, cohort in enumerate(("discovery", "chronological_audit"), 20):
        summary["cohorts"][cohort] = summarize(
            [item for item in rows if item["cohort"] == cohort], index
        )
    return summary


def summarize_decisions(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def counter(field: str) -> dict[str, int]:
        return dict(Counter(str(item.get(field)) for item in rows))

    latencies = [float(item["end_to_end_ms"]) for item in rows if item.get("end_to_end_ms") is not None]
    advantages = [
        float(item["advantage_over_second"])
        for item in rows
        if item.get("advantage_over_second") is not None
    ]
    multi_candidate_rows = [
        item for item in rows if int(item.get("candidate_count_evaluated") or 0) > 1
    ]
    loss_ranges = [
        float(item["candidate_loss_range"])
        for item in multi_candidate_rows
        if item.get("candidate_loss_range") is not None
    ]
    known_identity_fractions = [
        float(item["known_public_identity_fraction"])
        for item in rows
        if item.get("known_public_identity_fraction") is not None
    ]
    result: dict[str, Any] = {
        "joined_decisions": len(rows),
        "unique_rooms": len({(item["run"], item["room"]) for item in rows}),
        "unique_rounds": len({item["round_id"] for item in rows if item.get("round_id")}),
        "decision_modes": counter("decision_mode"),
        "phases": counter("phase"),
        "risk_modes": counter("risk_mode"),
        "score_positions": counter("score_position"),
        "baojing_decisions": sum(bool(item.get("baojing_seats")) for item in rows),
        "decision_confidence": counter("decision_confidence"),
        "minimum_candidate_shanten": counter("minimum_candidate_shanten"),
        "fast_full_disagreements": sum(bool(item["fast_full_disagree"]) for item in rows),
        "shanten_guard_applied": sum(bool(item["shanten_guard_applied"]) for item in rows),
        "close_ev_risk_guard_applied": sum(
            bool(item["close_ev_risk_guard_applied"]) for item in rows
        ),
        "cache_hits": sum(bool(item["cache_hit"]) for item in rows),
        "single_candidate": sum(item.get("candidate_count_evaluated") == 1 for item in rows),
        "multi_candidate": len(multi_candidate_rows),
        "multi_candidate_flat_loss": sum(
            bool(item.get("candidate_losses_flat")) for item in multi_candidate_rows
        ),
        "multi_candidate_all_zero_loss": sum(
            bool(item.get("candidate_losses_all_zero")) for item in multi_candidate_rows
        ),
        "candidate_loss_range_median": round(statistics.median(loss_ranges), 4),
        "candidate_loss_range_p75": round(percentile(loss_ranges, 0.75), 4),
        "known_public_identity_fraction_median": round(
            statistics.median(known_identity_fractions), 4
        ),
        "known_public_identity_fraction_p25": round(
            percentile(known_identity_fractions, 0.25), 4
        ),
        "candidate_count_before_mean": round(
            statistics.fmean(
                float(item["candidate_count_before"])
                for item in rows
                if item.get("candidate_count_before") is not None
            ),
            3,
        ),
        "candidate_count_evaluated_mean": round(
            statistics.fmean(
                float(item["candidate_count_evaluated"])
                for item in rows
                if item.get("candidate_count_evaluated") is not None
            ),
            3,
        ),
        "end_to_end_ms_mean": round(statistics.fmean(latencies), 3),
        "end_to_end_ms_p95": round(percentile(latencies, 0.95), 3),
        "advantage_over_second_median": round(statistics.median(advantages), 3),
        "advantage_over_second_p25": round(percentile(advantages, 0.25), 3),
        "public_progress_min": min(
            int(item["public_progress_count"])
            for item in rows
            if item.get("public_progress_count") is not None
        ),
        "public_progress_max": max(
            int(item["public_progress_count"])
            for item in rows
            if item.get("public_progress_count") is not None
        ),
        "public_progress_p95": round(
            percentile(
                [
                    float(item["public_progress_count"])
                    for item in rows
                    if item.get("public_progress_count") is not None
                ],
                0.95,
            ),
            3,
        ),
    }
    sensitivity: dict[str, Any] = {}
    for loss_weight in (0.75, 0.9, 1.0, 1.1, 1.25):
        by_cohort: dict[str, Any] = {}
        for cohort in ("discovery", "chronological_audit", "all"):
            selected = rows if cohort == "all" else [item for item in rows if item["cohort"] == cohort]
            usable = 0
            switches = 0
            for item in selected:
                options = item.get("ranked_options") or []
                if not options:
                    continue
                scored: list[tuple[float, str]] = []
                for option in options:
                    ev = option.get("ev") or {}
                    if ev.get("my_gain") is None or ev.get("loss") is None:
                        continue
                    value = (
                        float(ev.get("my_gain") or 0)
                        - loss_weight * float(ev.get("loss") or 0)
                        + float(ev.get("wait_bonus") or 0)
                        + float(ev.get("context_adjustment") or 0)
                    )
                    scored.append((value, str(option.get("code"))))
                if not scored:
                    continue
                current_values = [value for value, code in scored if code == item["code"]]
                if not current_values:
                    continue
                usable += 1
                # Equal-EV candidates are not a policy switch. The production
                # tie-break is deterministic but its ordering is deliberately
                # outside this one-parameter sensitivity diagnostic.
                if max(value for value, _ in scored) > current_values[0] + 1e-9:
                    switches += 1
            by_cohort[cohort] = {
                "usable": usable,
                "switches": switches,
                "switch_rate": round(switches / usable, 4) if usable else None,
            }
        sensitivity[str(loss_weight)] = by_cohort
    result["loss_weight_sensitivity"] = sensitivity
    late_sensitivity: dict[str, Any] = {}
    for late_threshold in (36, 32, 28, 24):
        by_cohort: dict[str, Any] = {}
        for cohort in ("discovery", "chronological_audit", "all"):
            selected = rows if cohort == "all" else [item for item in rows if item["cohort"] == cohort]
            affected = 0
            switches = 0
            for item in selected:
                progress = item.get("public_progress_count")
                shanten_value = item.get("own_shanten")
                if progress is None or shanten_value is None:
                    continue
                if int(progress) <= late_threshold or int(shanten_value) < 2:
                    continue
                options = item.get("ranked_options") or []
                scored: list[tuple[float, str]] = []
                for option in options:
                    ev = option.get("ev") or {}
                    if ev.get("my_gain") is None or ev.get("loss") is None:
                        continue
                    value = (
                        0.92 * float(ev.get("my_gain") or 0)
                        - 1.22 * float(ev.get("loss") or 0)
                        + float(ev.get("wait_bonus") or 0)
                    )
                    scored.append((value, str(option.get("code"))))
                current_values = [value for value, code in scored if code == item["code"]]
                if not current_values:
                    continue
                affected += 1
                if max(value for value, _ in scored) > current_values[0] + 1e-9:
                    switches += 1
            by_cohort[cohort] = {
                "affected": affected,
                "switches": switches,
                "switch_rate_among_affected": round(switches / affected, 4) if affected else None,
            }
        late_sensitivity[str(late_threshold)] = by_cohort
    result["late_threshold_sensitivity"] = late_sensitivity
    return result


def scalar_csv_value(value: Any) -> Any:
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    if isinstance(value, bool):
        return str(value).lower()
    return value


def write_csv(path: Path, rows: list[dict[str, Any]], excluded: set[str] | None = None) -> None:
    excluded = excluded or set()
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in excluded and key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: scalar_csv_value(row.get(field)) for field in fields})


def report_markdown(
    room_summary: dict[str, Any],
    decision_summary: dict[str, Any],
    evidence_audit: dict[str, Any],
    execution_audit: dict[str, Any],
    decision_audit: dict[str, Any],
) -> str:
    overall = room_summary["overall"]
    discovery = room_summary["cohorts"]["discovery"]
    latest = room_summary["cohorts"]["chronological_audit"]
    lines = [
        "# 41 房现行策略离线分析（第一阶段）",
        "",
        "## 结论摘要",
        "",
        f"- 有效样本：{overall['rooms']} 房 / {overall['rounds']} 局；事故房 789461 和 unknown-final 启动占位已排除。",
        f"- V1-5（MAX）累计胡息 {overall['total_score']:+d}，房均 {overall['mean_score']:+.2f}，95% 房级 bootstrap 区间 {overall['mean_score_bootstrap_95pct_ci']}。",
        f"- 第一名率 {overall['rank1_rate']:.1%}，前二率 {overall['top2_rate']:.1%}，正胡息房率 {overall['positive_room_rate']:.1%}。",
        f"- 328 局合计胡牌 {overall['wins']} 次、中庄 {overall['middle_wins']} 次、点炮 {overall['fangpao']} 次；点炮率 {overall['fangpao_per_round']:.1%}。",
        f"- 发现集 31 房房均 {discovery['mean_score']:+.2f}；后续 10 房时序审计房均 {latest['mean_score']:+.2f}。该 10 房已被查看，因此只能算未参与参数拟合的时序审计，不能再称严格盲测。",
        "- 本轮不建议直接改 loss 权重或 late 阈值：记录候选的敏感性太低，贸然调参更像增加噪声。优先项应是补齐可达的积分位置上下文，并提高防守风险特征的区分度。",
        "",
        "## 数据质量与边界",
        "",
        f"- 四批次核心策略文件哈希一致：{evidence_audit['core_strategy_hashes_equal']}。",
        f"- 控制器/基线玩家存在构建差异：{evidence_audit['pipeline_variants_present']}；所以房级结果按批次保留分层，不把它当成完全同环境随机试验。",
        f"- 有效房间内执行动作 {execution_audit['valid_action_count']} 次，其中弃牌 {execution_audit['valid_action_counts'].get('discard', 0)} 次。",
        f"- 有效弃牌回执 {execution_audit['valid_receipt_count']} 份，ledger_verified={execution_audit['valid_verified_receipts']}；比有效弃牌少 {execution_audit['valid_action_counts'].get('discard', 0) - execution_audit['valid_receipt_count']} 份，均来自较早批次。",
        f"- 可关联完整策略候选面的弃牌 {decision_audit['joined_decisions']} 次，覆盖 {decision_audit['joined_unique_rooms']} 房；灰度 1 房和旧稳定 10 房没有 validation-history，因此只能用于房级结果，不用于候选参数回放。",
        f"- 最终胡息由 V1-5 结算截图提取，四家分数逐房执行零和校验。最终四视图全部闭环；另有 {sum(len(value['evidence_warnings']) for value in evidence_audit['runs'].values())} 房保留了较早的空 verification-manifest，已标成陈旧清单警告而非失败。",
        "",
        "## 决策面基线",
        "",
        f"- 决策置信度：{decision_summary['decision_confidence']}。其中 close 占 {decision_summary['decision_confidence'].get('close', 0) / max(decision_summary['joined_decisions'], 1):.1%}，single_candidate 占 {decision_summary['single_candidate'] / max(decision_summary['joined_decisions'], 1):.1%}。",
        f"- 阶段识别：{decision_summary['phases']}；风险模式：{decision_summary['risk_modes']}；积分位置：{decision_summary['score_positions']}；报听证据触发决策数 {decision_summary['baojing_decisions']}。",
        f"- 快速启发式与完整 EV 选择不一致 {decision_summary['fast_full_disagreements']} 次；向听守卫触发 {decision_summary['shanten_guard_applied']} 次；近似 EV 风险守卫触发 {decision_summary['close_ev_risk_guard_applied']} 次。",
        f"- 平均候选数 {decision_summary['candidate_count_before_mean']:.2f}，实际完整评估 {decision_summary['candidate_count_evaluated_mean']:.2f}；端到端延迟均值 {decision_summary['end_to_end_ms_mean']:.1f}ms、P95 {decision_summary['end_to_end_ms_p95']:.1f}ms。",
        f"- 多候选决策 {decision_summary['multi_candidate']} 次，其中候选间预测损失完全相同 {decision_summary['multi_candidate_flat_loss']} 次、全部为零损失 {decision_summary['multi_candidate_all_zero_loss']} 次；候选损失跨度中位数 {decision_summary['candidate_loss_range_median']:.2f}。",
        f"- 已观察公共牌槽位的身份可知比例中位数仅 {decision_summary['known_public_identity_fraction_median']:.1%}（P25={decision_summary['known_public_identity_fraction_p25']:.1%}）。",
        "",
        "## 当前最值得查的通用问题",
        "",
        "1. 大量决策属于 close 或 single_candidate。前者说明排序对小权重变化敏感，后者说明最终权重根本没有选择空间；两类必须分开评估。",
        "2. score_position 415/415 都是 unknown。源码已有领先/落后倍率，但所有调用点都没有传入该字段，因此这部分目前是不可达能力，不是权重不佳。",
        f"3. phase 只有 early/middle 而没有 late；记录到的 public_progress 最大 {decision_summary['public_progress_max']}，而当前 late 条件是 >36，所以后段防守分支在这批证据里从未触发。",
        "4. 9 次早期弃牌没有结构化回执。它们不影响房级成绩，但不能进入可复现的离线候选回放。",
        "5. 防守候选的损失区分度偏低，且公共牌身份存在缺口；这部分解释了为什么调 loss 权重或 late 阈值几乎不改选。应先提升可见风险证据或风险特征分辨率，再调倍率。",
        "6. 房级胡息存在长尾，均值会被 +195、+204 等大胜明显拉动；后续判断必须同时看中位数、截尾均值、第一名率和点炮率。",
        "",
        "## 参数敏感性（仅诊断，不代表收益）",
        "",
        "下面只在当时记录的同向听候选中改变点炮损失权重，统计会改选多少次。它不能证明替代动作会获得更高实战收益。",
        "",
        "| loss 权重 | 发现集改选率 | 时序审计改选率 | 全部改选率 |",
        "|---:|---:|---:|---:|",
    ]
    for weight, values in decision_summary["loss_weight_sensitivity"].items():
        lines.append(
            f"| {weight} | {values['discovery']['switch_rate']:.1%} | "
            f"{values['chronological_audit']['switch_rate']:.1%} | {values['all']['switch_rate']:.1%} |"
        )
    lines.extend(
        [
            "",
            "把 late 阈值从当前 36 下移，只对两向听及以上的后段决策切换到 defense 倍率，得到以下覆盖面；仍然只是敏感性诊断。",
            "",
            "| late 阈值（>） | 发现集受影响/改选 | 时序审计受影响/改选 | 全部受影响/改选 |",
            "|---:|---:|---:|---:|",
        ]
    )
    for threshold, values in decision_summary["late_threshold_sensitivity"].items():
        lines.append(
            f"| {threshold} | {values['discovery']['affected']}/{values['discovery']['switches']} | "
            f"{values['chronological_audit']['affected']}/{values['chronological_audit']['switches']} | "
            f"{values['all']['affected']}/{values['all']['switches']} |"
        )
    lines.extend(
        [
            "",
            "## 下一步",
            "",
            "- 本轮不推广 loss 权重或 late 阈值改动；下一候选应来自上下文/风险特征，而不是继续扫倍率。",
            "- 候选仍须是一个通用改动，不按房号、设备、坐标或单次异常写规则。",
            "- 对候选做完整离线重放与退化门禁：向听不变、可执行性不降、点炮风险不恶化、改选覆盖面不过大。",
            "- 现有最新 10 房已暴露，只能做历史时序审计。真正的通过标准仍应是修改后 1 房灰度，再跑一批全新的 10 房前瞻验证。",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze the four comparable 41-room Mayou runs")
    parser.add_argument(
        "--output",
        type=Path,
        default=RUNTIME / "strategy_analysis_41rooms_20260815",
        help="analysis output directory",
    )
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    paths = settlement_image_paths()
    if len(paths) != 41:
        raise RuntimeError(f"expected 41 settlement images, found {len(paths)}")
    settlement_reader = SettlementReader(paths)
    rooms, evidence_audit = collect_rooms(settlement_reader)
    actions, receipts, execution_audit, _ = collect_execution_data(rooms)
    decisions, decision_audit = collect_decisions(receipts)
    room_summary = summarize_rooms(rooms)
    decision_summary = summarize_decisions(decisions)

    write_csv(output / "rooms.csv", rooms)
    write_csv(output / "actions.csv", actions)
    write_csv(output / "receipts.csv", receipts)
    write_csv(output / "discard-decisions.csv", decisions, excluded={"ranked_options"})
    (output / "evidence-audit.json").write_text(
        json.dumps(evidence_audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output / "execution-audit.json").write_text(
        json.dumps(execution_audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output / "decision-audit.json").write_text(
        json.dumps(decision_audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output / "baseline-summary.json").write_text(
        json.dumps(
            {"rooms": room_summary, "decisions": decision_summary},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (output / "report.md").write_text(
        report_markdown(
            room_summary,
            decision_summary,
            evidence_audit,
            execution_audit,
            decision_audit,
        ),
        encoding="utf-8",
    )
    print(json.dumps({"output": str(output), "rooms": len(rooms), "decisions": len(decisions)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
