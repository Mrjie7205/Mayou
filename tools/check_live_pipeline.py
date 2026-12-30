"""Check the live single-view capture, ledger, strategy, and UI contract."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any


SCHEMA = "mayou.pipeline-health.v1"
SOURCE_MODE = "production_single_view"
STRATEGIC_ACTIONS = {
    "chi",
    "choose_bi_option",
    "choose_chi_option",
    "discard",
    "peng",
}


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("top-level JSON value is not an object")
    return payload


def _add(
    checks: list[dict[str, str]],
    name: str,
    status: str,
    detail: str,
) -> None:
    checks.append({"name": name, "status": status, "detail": detail})


def _file_age(path: Path, now: float) -> float:
    return max(0.0, now - path.stat().st_mtime)


def _provenance_error(
    payload: dict[str, Any],
    *,
    target: str,
) -> str | None:
    provenance = payload.get("provenance") or {}
    if provenance.get("mode") != SOURCE_MODE:
        return "mode must be production_single_view"
    if provenance.get("target_device") != target:
        return f"target_device must be {target}"
    if provenance.get("strategy_input_devices") != [target]:
        return "strategy_input_devices must contain only the target"
    return None


def _revision_parts(value: Any) -> tuple[str, int] | None:
    text = str(value or "")
    frame, separator, revision = text.rpartition(":")
    if not separator or not frame:
        return None
    try:
        return frame, int(revision)
    except ValueError:
        return None


def evaluate_pipeline(
    controller: dict[str, Any],
    validation: dict[str, Any],
    ledger: dict[str, Any],
    *,
    target: str = "V1-5",
    controller_age_seconds: float = 0.0,
    validation_age_seconds: float = 0.0,
    max_controller_age: float = 3.0,
    max_validation_age: float = 5.0,
    min_target_fps: float = 4.0,
    max_frame_age: float = 1.5,
    max_p95_gap_ms: float = 750.0,
) -> dict[str, Any]:
    """Return a machine-readable health report for already loaded states."""
    checks: list[dict[str, str]] = []
    metrics: dict[str, Any] = {
        "controller_age_seconds": round(controller_age_seconds, 3),
        "validation_age_seconds": round(validation_age_seconds, 3),
    }

    if controller.get("schema") != "mayou.live-state.v2":
        _add(
            checks,
            "controller_schema",
            "error",
            "controller must publish mayou.live-state.v2",
        )
    else:
        _add(checks, "controller_schema", "pass", "v2 stream state")

    if controller_age_seconds > max_controller_age:
        _add(
            checks,
            "controller_freshness",
            "error",
            f"controller state is {controller_age_seconds:.2f}s old",
        )
    else:
        _add(checks, "controller_freshness", "pass", "state is fresh")

    provenance_error = _provenance_error(controller, target=target)
    _add(
        checks,
        "controller_provenance",
        "error" if provenance_error else "pass",
        provenance_error or "single target is the only strategy input",
    )

    capture = controller.get("capture") or {}
    if capture.get("backend") != "persistent_h264_pyav":
        _add(
            checks,
            "capture_backend",
            "error",
            "persistent_h264_pyav is not active",
        )
    else:
        _add(checks, "capture_backend", "pass", "persistent H.264 stream")

    target_state = (controller.get("devices") or {}).get(target) or {}
    capture_health = (
        target_state.get("capture")
        or (capture.get("devices") or {}).get(target)
        or {}
    )
    fps = float(capture_health.get("effective_fps_10s") or 0.0)
    frame_age = capture_health.get("frame_age_seconds")
    p95_gap = capture_health.get("p95_gap_ms")
    published_frames = int(capture_health.get("published_frames") or 0)
    metrics.update({
        "target_effective_fps_10s": fps,
        "target_frame_age_seconds": frame_age,
        "target_p95_gap_ms": p95_gap,
        "target_published_frames": published_frames,
    })
    if bool(target_state.get("strategy_eligible")) is not True:
        _add(
            checks,
            "target_eligibility",
            "error",
            "target frame is stale, unavailable, or not strategy eligible",
        )
    else:
        _add(checks, "target_eligibility", "pass", "target is eligible")

    warming_up = published_frames < 3
    if warming_up:
        _add(
            checks,
            "capture_rate",
            "warning",
            "waiting for at least three published target frames",
        )
    elif fps < min_target_fps:
        _add(
            checks,
            "capture_rate",
            "error",
            f"target FPS {fps:.2f} is below {min_target_fps:.2f}",
        )
    else:
        _add(checks, "capture_rate", "pass", f"target FPS {fps:.2f}")

    if frame_age is None or float(frame_age) > max_frame_age:
        _add(
            checks,
            "target_frame_age",
            "error",
            f"target frame age is {frame_age!r}",
        )
    else:
        _add(
            checks,
            "target_frame_age",
            "pass",
            f"latest frame is {float(frame_age):.3f}s old",
        )

    if p95_gap is None and not warming_up:
        _add(checks, "capture_gap", "warning", "P95 gap is not available")
    elif p95_gap is not None and float(p95_gap) > max_p95_gap_ms:
        _add(
            checks,
            "capture_gap",
            "error",
            f"P95 frame gap {float(p95_gap):.1f}ms exceeds limit",
        )
    else:
        _add(
            checks,
            "capture_gap",
            "pass" if p95_gap is not None else "warning",
            (
                f"P95 frame gap {float(p95_gap):.1f}ms"
                if p95_gap is not None
                else "capture is warming up"
            ),
        )

    if validation_age_seconds > max_validation_age:
        _add(
            checks,
            "validation_freshness",
            "error",
            f"validation state is {validation_age_seconds:.2f}s old",
        )
    else:
        _add(checks, "validation_freshness", "pass", "state is fresh")

    validation_error = _provenance_error(validation, target=target)
    _add(
        checks,
        "validation_provenance",
        "error" if validation_error else "pass",
        validation_error or "formal decision uses one target view",
    )
    if validation.get("target_device") != target:
        _add(
            checks,
            "validation_target",
            "error",
            f"validation target is {validation.get('target_device')!r}",
        )
    else:
        _add(checks, "validation_target", "pass", target)

    if (
        ledger.get("schema") != "mayou.round-ledger.v1"
        or ledger.get("source_mode") != SOURCE_MODE
        or ledger.get("target_device") != target
    ):
        _add(
            checks,
            "ledger_identity",
            "error",
            "ledger schema, source mode, or target is invalid",
        )
    else:
        _add(checks, "ledger_identity", "pass", "durable single-view ledger")

    embedded = validation.get("ledger") or {}
    ledger_revision = int(ledger.get("revision") or 0)
    embedded_revision = int(embedded.get("revision") or -1)
    revision_parts = _revision_parts(validation.get("state_revision"))
    revision_matches = bool(
        revision_parts
        and revision_parts[1] == ledger_revision
        and embedded_revision == ledger_revision
        and str((validation.get("input") or {}).get("target_frame_id"))
        == revision_parts[0]
    )
    if revision_matches:
        _add(
            checks,
            "state_revision",
            "pass",
            f"frame and ledger revision {ledger_revision} agree",
        )
    else:
        _add(
            checks,
            "state_revision",
            "error",
            "frontend state, input frame, and persisted ledger disagree",
        )

    invariants = ledger.get("invariants") or {}
    if invariants.get("conservation_ok") is not True:
        _add(
            checks,
            "tile_conservation",
            "error",
            f"conflicts: {invariants.get('conflicts') or {}}",
        )
    else:
        _add(checks, "tile_conservation", "pass", "known tile counts <= 4")

    health = ledger.get("health") or {}
    strategy_safe = bool(health.get("strategy_safe"))
    decision = validation.get("decision") or {}
    strategic_recommendation = bool(
        decision.get("status") == "recommendation"
        and decision.get("action") in STRATEGIC_ACTIONS
    )
    if strategic_recommendation and not strategy_safe:
        _add(
            checks,
            "strategy_gate",
            "error",
            "a strategic recommendation escaped while the ledger is unsafe",
        )
    elif ledger.get("phase") == "active" and not strategy_safe:
        _add(
            checks,
            "strategy_gate",
            "warning",
            "active round is reconciling; recommendations are blocked",
        )
    else:
        _add(
            checks,
            "strategy_gate",
            "pass",
            (
                "recommendation is ledger-gated"
                if strategy_safe
                else (
                    f"non-strategic action in {ledger.get('phase')} phase"
                    if decision.get("status") == "recommendation"
                    else f"non-actionable phase: {ledger.get('phase')}"
                )
            ),
        )

    statuses = {item["status"] for item in checks}
    status = (
        "unhealthy"
        if "error" in statuses
        else "degraded"
        if "warning" in statuses
        else "healthy"
    )
    return {
        "schema": SCHEMA,
        "status": status,
        "target_device": target,
        "metrics": metrics,
        "checks": checks,
    }


def check_pipeline_files(
    root: str | Path,
    *,
    target: str = "V1-5",
    now: float | None = None,
    session_dir: str | Path | None = None,
    **thresholds: Any,
) -> dict[str, Any]:
    runtime = Path(session_dir) if session_dir else Path(root) / "runtime"
    now = time.time() if now is None else float(now)
    paths = {
        "controller": runtime / "live_state.json",
        "validation": runtime / "validation" / "live.json",
        "ledger": runtime / "ledger" / target / "live.json",
    }
    payloads: dict[str, dict[str, Any]] = {}
    read_checks: list[dict[str, str]] = []
    for name, path in paths.items():
        try:
            payloads[name] = _read_json(path)
            _add(read_checks, f"{name}_file", "pass", str(path))
        except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
            _add(read_checks, f"{name}_file", "error", str(exc))
    if len(payloads) != len(paths):
        return {
            "schema": SCHEMA,
            "status": "unhealthy",
            "target_device": target,
            "metrics": {},
            "checks": read_checks,
        }

    report = evaluate_pipeline(
        payloads["controller"],
        payloads["validation"],
        payloads["ledger"],
        target=target,
        controller_age_seconds=_file_age(paths["controller"], now),
        validation_age_seconds=_file_age(paths["validation"], now),
        **thresholds,
    )
    report["checks"] = read_checks + report["checks"]
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate the Mayou live single-view pipeline.",
    )
    parser.add_argument("--root", default=".")
    parser.add_argument("--session-dir", help="Single-account session directory")
    parser.add_argument("--target", default="V1-5")
    parser.add_argument("--max-controller-age", type=float, default=3.0)
    parser.add_argument("--max-validation-age", type=float, default=5.0)
    parser.add_argument("--min-target-fps", type=float, default=4.0)
    parser.add_argument("--max-frame-age", type=float, default=1.5)
    parser.add_argument("--max-p95-gap-ms", type=float, default=750.0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = check_pipeline_files(
        args.root,
        session_dir=args.session_dir,
        target=args.target,
        max_controller_age=args.max_controller_age,
        max_validation_age=args.max_validation_age,
        min_target_fps=args.min_target_fps,
        max_frame_age=args.max_frame_age,
        max_p95_gap_ms=args.max_p95_gap_ms,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["status"] == "healthy" else 2


if __name__ == "__main__":
    raise SystemExit(main())
