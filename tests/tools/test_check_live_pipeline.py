from __future__ import annotations

import json
from pathlib import Path
import time

from tools.check_live_pipeline import (
    check_pipeline_files,
    evaluate_pipeline,
)


def healthy_states() -> tuple[dict, dict, dict]:
    ledger = {
        "schema": "mayou.round-ledger.v1",
        "source_mode": "production_single_view",
        "target_device": "V1-5",
        "phase": "active",
        "revision": 7,
        "health": {"strategy_safe": True},
        "invariants": {"conservation_ok": True, "conflicts": {}},
    }
    provenance = {
        "mode": "production_single_view",
        "target_device": "V1-5",
        "strategy_input_devices": ["V1-5"],
        "strategy_eligible": True,
    }
    controller = {
        "schema": "mayou.live-state.v2",
        "provenance": provenance,
        "capture": {"backend": "persistent_h264_pyav"},
        "devices": {
            "V1-5": {
                "strategy_eligible": True,
                "capture": {
                    "published_frames": 50,
                    "effective_fps_10s": 8.0,
                    "frame_age_seconds": 0.08,
                    "p95_gap_ms": 150.0,
                },
            },
        },
    }
    validation = {
        "target_device": "V1-5",
        "provenance": provenance,
        "input": {"target_frame_id": 1234},
        "state_revision": "1234:7",
        "ledger": ledger,
        "decision": {"status": "recommendation"},
    }
    return controller, validation, ledger


def test_healthy_pipeline_passes_all_hard_gates() -> None:
    controller, validation, ledger = healthy_states()

    report = evaluate_pipeline(controller, validation, ledger)

    assert report["status"] == "healthy"
    assert all(item["status"] == "pass" for item in report["checks"])


def test_cross_view_or_revision_mismatch_is_unhealthy() -> None:
    controller, validation, ledger = healthy_states()
    validation["provenance"]["mode"] = "development_cross_view"
    validation["state_revision"] = "1234:6"

    report = evaluate_pipeline(controller, validation, ledger)

    assert report["status"] == "unhealthy"
    failed = {
        item["name"]
        for item in report["checks"]
        if item["status"] == "error"
    }
    assert {"validation_provenance", "state_revision"} <= failed


def test_recommendation_cannot_escape_unsafe_ledger() -> None:
    controller, validation, ledger = healthy_states()
    ledger["health"]["strategy_safe"] = False
    validation["ledger"]["health"]["strategy_safe"] = False
    validation["decision"]["action"] = "discard"

    report = evaluate_pipeline(controller, validation, ledger)

    assert report["status"] == "unhealthy"
    assert any(
        item["name"] == "strategy_gate" and item["status"] == "error"
        for item in report["checks"]
    )


def test_non_strategic_settlement_action_does_not_require_live_ledger() -> None:
    controller, validation, ledger = healthy_states()
    ledger["phase"] = "settled"
    ledger["health"]["strategy_safe"] = False
    validation["ledger"]["phase"] = "settled"
    validation["ledger"]["health"]["strategy_safe"] = False
    validation["decision"]["action"] = "confirm"

    report = evaluate_pipeline(controller, validation, ledger)

    assert report["status"] == "healthy"
    assert any(
        item["name"] == "strategy_gate" and item["status"] == "pass"
        for item in report["checks"]
    )


def test_active_reconciliation_without_recommendation_is_degraded() -> None:
    controller, validation, ledger = healthy_states()
    ledger["health"]["strategy_safe"] = False
    validation["ledger"]["health"]["strategy_safe"] = False
    validation["decision"]["status"] = "needs_review"

    report = evaluate_pipeline(controller, validation, ledger)

    assert report["status"] == "degraded"
    assert any(
        item["name"] == "strategy_gate" and item["status"] == "warning"
        for item in report["checks"]
    )


def test_missing_files_return_machine_readable_failure(
    tmp_path: Path,
) -> None:
    report = check_pipeline_files(tmp_path)

    assert report["status"] == "unhealthy"
    assert len(report["checks"]) == 3
    assert all(item["status"] == "error" for item in report["checks"])


def test_file_checker_reads_atomic_runtime_contract(tmp_path: Path) -> None:
    controller, validation, ledger = healthy_states()
    paths = {
        tmp_path / "runtime" / "live_state.json": controller,
        tmp_path / "runtime" / "validation" / "live.json": validation,
        tmp_path / "runtime" / "ledger" / "V1-5" / "live.json": ledger,
    }
    for path, payload in paths.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload), encoding="utf-8")
    now = time.time()

    report = check_pipeline_files(tmp_path, now=now)

    assert report["status"] == "healthy"
    assert report["checks"][0]["name"] == "controller_file"
