import json

import tools.adb.long_run_watchdog as watchdog
from tools.adb.long_run_watchdog import (
    REQUIRED_SERVICES,
    WatchMemory,
    atomic_write,
    detect_anomalies,
    discover_services,
    read_json_or_empty,
    save_incident,
    update_anomaly_memory,
)


def test_read_json_retries_atomic_replace_gap(monkeypatch, tmp_path):
    path = tmp_path / "state.json"
    path.write_text('{"stage": "monitoring"}', encoding="utf-8")
    original_read_text = type(path).read_text
    attempts = 0

    def flaky_read_text(self, *args, **kwargs):
        nonlocal attempts
        if self == path and attempts < 2:
            attempts += 1
            raise FileNotFoundError(path)
        return original_read_text(self, *args, **kwargs)

    monkeypatch.setattr(type(path), "read_text", flaky_read_text)
    monkeypatch.setattr(watchdog.time, "sleep", lambda _seconds: None)

    assert read_json_or_empty(path) == {"stage": "monitoring"}
    assert attempts == 2


def test_read_json_accepts_utf8_bom(tmp_path):
    path = tmp_path / "state.json"
    path.write_text('{"stage": "monitoring"}', encoding="utf-8-sig")

    assert read_json_or_empty(path) == {"stage": "monitoring"}


def test_discover_services_uses_only_run_manifest(monkeypatch, tmp_path):
    (tmp_path / "processes-started.json").write_text(
        json.dumps({
            "processes": {
                "controller": {"pid": 41},
                "room_manager": {"pid": 42},
                "validation_bridge": {"pid": 43},
                "panel_follower": {"pid": 44},
                "auto_player": {"pid": 45},
                "frontend": {"pid": 46},
            },
        }),
        encoding="utf-8",
    )
    monkeypatch.setattr(watchdog, "_pid_alive", lambda pid: pid != 44)
    monkeypatch.setattr(
        watchdog.subprocess,
        "run",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("watchdog must not invoke WMI/CIM"),
        ),
    )

    services, error = discover_services(tmp_path)

    assert error is None
    assert services["controller"] == [41]
    assert services["baseline_player"] == [45]
    assert services["panel_follower"] == []


def test_discover_services_requires_run_directory():
    services, error = discover_services(None)

    assert services == {name: [] for name in REQUIRED_SERVICES}
    assert error == "run directory is unavailable"


def services_up():
    return {name: [index + 1] for index, name in enumerate(REQUIRED_SERVICES)}


def healthy_live(event_id=1, action_event_id=None, **actions):
    detected_actions = {"game_table": True, **actions}
    device = {
        "active_actions": [
            name for name, value in detected_actions.items() if value
        ],
        "actions": detected_actions,
    }
    if action_event_id is not None:
        device["action_event_id"] = action_event_id
    return {
        "event_id": event_id,
        "devices": {"V1-4": device},
    }


def detect(live, memory, *, now=1.0, services=None, ages=None):
    return detect_anomalies(
        live_state=live,
        room_state={"stage": "monitoring", "room_code": "720557"},
        services=services_up() if services is None else services,
        service_error=None,
        ages={
            "live_state": 0,
            "room_state": 0,
            "validation_state": 0,
        } if ages is None else ages,
        memory=memory,
        now=now,
        stale_seconds=35,
        action_timeout=35,
        no_progress_seconds=120,
    )


def detect_stage(stage, live, memory, *, now=1.0):
    return detect_anomalies(
        live_state=live,
        room_state={"stage": stage, "room_code": "720557"},
        services=services_up(),
        service_error=None,
        ages={
            "live_state": 0,
            "room_state": 0,
            "validation_state": 0,
        },
        memory=memory,
        now=now,
        stale_seconds=35,
        action_timeout=35,
        no_progress_seconds=120,
    )


def test_healthy_snapshot_has_no_anomalies():
    memory = WatchMemory(event_changed_at=1.0)

    assert detect(healthy_live(), memory) == []


def test_missing_service_and_stale_state_are_reported():
    memory = WatchMemory(event_changed_at=1.0)
    services = services_up()
    services["room_manager"] = []

    anomalies = detect(
        healthy_live(),
        memory,
        services=services,
        ages={
            "live_state": 0,
            "room_state": 50,
            "validation_state": 0,
        },
    )

    assert "service stopped: room_manager" in anomalies
    assert "stale room_state: 50s" in anomalies


def test_stale_strategy_metrics_are_reported_when_configured():
    memory = WatchMemory(event_changed_at=1.0)

    anomalies = detect(
        healthy_live(),
        memory,
        ages={
            "live_state": 0,
            "room_state": 0,
            "validation_state": 0,
            "follower_metrics": 52,
            "baseline_metrics": 0,
        },
    )

    assert anomalies == ["stale follower_metrics: 52s"]


def test_frontend_is_a_required_long_run_service():
    memory = WatchMemory(event_changed_at=1.0)
    services = services_up()
    services["frontend"] = []

    anomalies = detect(healthy_live(), memory, services=services)

    assert anomalies == ["service stopped: frontend"]


def test_duplicate_required_service_is_not_reported_healthy():
    memory = WatchMemory(event_changed_at=1.0)
    services = services_up()
    services["validation_bridge"] = [12, 34]

    anomalies = detect(healthy_live(), memory, services=services)

    assert "duplicate service: validation_bridge (2 processes)" in anomalies


def test_complete_stage_allows_room_manager_to_exit_and_state_to_stop_updating():
    memory = WatchMemory(event_changed_at=1.0)
    services = services_up()
    services["room_manager"] = []

    anomalies = detect_anomalies(
        live_state=healthy_live(),
        room_state={"stage": "complete", "room_code": "720557"},
        services=services,
        service_error=None,
        ages={
            "live_state": 0,
            "room_state": 50,
            "validation_state": 0,
        },
        memory=memory,
        now=1.0,
        stale_seconds=35,
        action_timeout=35,
        no_progress_seconds=120,
    )

    assert anomalies == []


def test_room_lifecycle_stage_allows_expected_navigation_pages():
    memory = WatchMemory()
    lobby = healthy_live(game_table=False, lobby=True)

    assert detect_stage("restarting", lobby, memory, now=1.0) == []


def test_room_lifecycle_stage_still_reports_capture_failure():
    memory = WatchMemory()
    live = {
        "event_id": 2,
        "devices": {
            "V1-4": {
                "urgency": "unavailable",
                "active_actions": [],
                "actions": {},
            },
        },
    }

    assert detect_stage("joining", live, memory, now=1.0) == [
        "V1-4 capture unavailable",
    ]


def test_room_lifecycle_stage_reports_real_timeout():
    memory = WatchMemory()
    lobby = healthy_live(game_table=False, lobby=True)

    assert detect_stage("restarting", lobby, memory, now=1.0) == []
    assert detect_stage("restarting", lobby, memory, now=182.0) == [
        "room stage restarting stuck 181s",
    ]


def test_verifying_is_a_normal_bounded_room_stage():
    memory = WatchMemory()

    assert detect_stage("verifying", healthy_live(), memory, now=1.0) == []
    assert detect_stage("verifying", healthy_live(), memory, now=182.0) == [
        "room stage verifying stuck 181s",
    ]


def test_unknown_room_stage_is_reported():
    memory = WatchMemory()

    assert detect_stage("mystery", healthy_live(), memory) == [
        "unexpected room stage: mystery",
    ]


def test_wrong_page_is_immediately_visible_to_repeat_gate():
    memory = WatchMemory(event_changed_at=1.0)

    anomalies = detect(
        healthy_live(game_table=False, system_settings=True), memory,
    )

    assert "V1-4 wrong page: system_settings" in anomalies


def test_system_settings_pixel_does_not_override_confirmed_game_table():
    memory = WatchMemory(event_changed_at=1.0)

    assert detect(healthy_live(system_settings=True), memory) == []


def test_unrecognized_non_table_frame_is_not_reported_healthy():
    memory = WatchMemory(event_changed_at=1.0)

    anomalies = detect(
        healthy_live(game_table=False), memory,
    )

    assert "V1-4 unrecognized page outside game table" in anomalies


def test_wufu_baojing_is_actionable_off_table_and_retains_timeout_gate():
    memory = WatchMemory(event_changed_at=1.0)
    live = healthy_live(game_table=False, baojing_confirm=True)

    assert detect(live, memory, now=1.0) == []
    anomalies = detect(live, memory, now=37.0)
    assert "V1-4 unrecognized page outside game table" not in anomalies
    assert "V1-4 action stuck 36s: baojing_confirm" in anomalies


def test_unavailable_capture_is_reported_directly():
    memory = WatchMemory(event_changed_at=1.0)
    live = {
        "event_id": 1,
        "devices": {
            "V1-4": {
                "urgency": "unavailable",
                "active_actions": [],
                "capture_error": "device offline",
            },
        },
    }

    anomalies = detect(live, memory)

    assert "V1-4 capture unavailable" in anomalies
    assert "V1-4 unrecognized page outside game table" not in anomalies


def test_persistent_action_window_becomes_stuck():
    memory = WatchMemory(event_changed_at=1.0)
    live = healthy_live(discard_guide=True)

    assert detect(live, memory, now=1.0) == []
    anomalies = detect(live, memory, now=37.0)

    assert "V1-4 action stuck 36s: discard_guide" in anomalies


def test_persistent_bi_choice_window_becomes_stuck():
    memory = WatchMemory(event_changed_at=1.0)
    live = healthy_live(bi_choice_popup=True)

    assert detect(live, memory, now=1.0) == []
    anomalies = detect(live, memory, now=37.0)

    assert "V1-4 action stuck 36s: bi_choice_popup" in anomalies


def test_new_event_resets_same_action_window_timer():
    memory = WatchMemory(event_changed_at=1.0)

    assert detect(
        healthy_live(event_id=5, chi_button=True, pass_button=True),
        memory,
        now=1.0,
    ) == []
    assert detect(
        healthy_live(event_id=6, chi_button=True, pass_button=True),
        memory,
        now=30.0,
    ) == []
    assert detect(
        healthy_live(event_id=6, chi_button=True, pass_button=True),
        memory,
        now=60.0,
    ) == []
    anomalies = detect(
        healthy_live(event_id=6, chi_button=True, pass_button=True),
        memory,
        now=66.0,
    )

    assert "V1-4 action stuck 36s: chi_button,pass_button" in anomalies


def test_other_device_global_event_does_not_reset_local_action_timer():
    memory = WatchMemory(event_changed_at=1.0)

    assert detect(
        healthy_live(
            event_id=5,
            action_event_id=8,
            chi_button=True,
            pass_button=True,
        ),
        memory,
        now=1.0,
    ) == []
    anomalies = detect(
        healthy_live(
            event_id=6,
            action_event_id=8,
            chi_button=True,
            pass_button=True,
        ),
        memory,
        now=37.0,
    )

    assert "V1-4 action stuck 36s: chi_button,pass_button" in anomalies


def test_unchanged_event_becomes_no_progress():
    memory = WatchMemory(event_changed_at=1.0)
    live = healthy_live(event_id=5)

    assert detect(live, memory, now=1.0) == []
    anomalies = detect(live, memory, now=122.0)

    assert "no game-state progress for 121s" in anomalies


def test_pending_execution_becomes_stuck_after_timeout():
    memory = WatchMemory(event_changed_at=1.0)

    anomalies = detect_anomalies(
        live_state=healthy_live(event_id=5),
        room_state={"stage": "monitoring", "room_code": "720557"},
        services=services_up(),
        service_error=None,
        ages={
            "live_state": 0,
            "room_state": 0,
            "validation_state": 0,
        },
        memory=memory,
        now=50.0,
        stale_seconds=35,
        action_timeout=35,
        no_progress_seconds=120,
        execution_state={
            "stage": "visual_confirmed",
            "action": "discard",
            "updated_at_epoch": 10.0,
        },
        execution_timeout=35,
    )

    assert "execution visual_confirmed stuck 40s: discard" in anomalies


def test_failed_execution_is_reported_immediately():
    memory = WatchMemory(event_changed_at=1.0)

    anomalies = detect_anomalies(
        live_state=healthy_live(),
        room_state={"stage": "monitoring", "room_code": "720557"},
        services=services_up(),
        service_error=None,
        ages={
            "live_state": 0,
            "room_state": 0,
            "validation_state": 0,
        },
        memory=memory,
        now=2.0,
        stale_seconds=35,
        action_timeout=35,
        no_progress_seconds=120,
        execution_state={
            "stage": "failed",
            "failure_reason": "controller epoch changed before confirmation",
        },
    )

    assert anomalies == [
        "execution failed: controller epoch changed before confirmation",
    ]


def test_recurring_stuck_action_accumulates_across_brief_healthy_gaps():
    memory = WatchMemory()

    first = update_anomaly_memory(
        memory,
        ["V1-5 action stuck 43s: discard_guide"],
        now=10.0,
        reset_seconds=600.0,
    )
    update_anomaly_memory(memory, [], now=20.0, reset_seconds=600.0)
    second = update_anomaly_memory(
        memory,
        ["V1-5 action stuck 86s: discard_guide"],
        now=100.0,
        reset_seconds=600.0,
    )

    assert first == second
    assert memory.anomaly_count == 2


def test_recurring_anomaly_memory_expires_after_cooldown():
    memory = WatchMemory(
        incident_signature=("stuck",), incident_dir="runtime/incident",
    )
    update_anomaly_memory(
        memory,
        ["V1-5 action stuck 43s: discard_guide"],
        now=10.0,
        reset_seconds=60.0,
    )

    update_anomaly_memory(memory, [], now=71.0, reset_seconds=60.0)

    assert memory.anomaly_signature == ()
    assert memory.anomaly_count == 0
    assert memory.incident_dir is None


def test_atomic_write_retries_transient_windows_file_lock(
    monkeypatch, tmp_path,
):
    import os

    path = tmp_path / "watchdog.json"
    real_replace = os.replace
    attempts = []

    def flaky_replace(source, destination):
        attempts.append((source, destination))
        if len(attempts) < 3:
            raise PermissionError("temporarily locked")
        real_replace(source, destination)

    monkeypatch.setattr(
        "tools.adb.long_run_watchdog.os.replace", flaky_replace,
    )
    monkeypatch.setattr(
        "tools.adb.long_run_watchdog.time.sleep", lambda _seconds: None,
    )

    atomic_write(path, {"status": "healthy"})

    assert len(attempts) == 3
    assert '"healthy"' in path.read_text(encoding="utf-8")


def test_save_incident_skips_command_directories_and_copies_run_logs(
    monkeypatch, tmp_path,
):
    from tools.adb import long_run_watchdog as watchdog

    commands = tmp_path / "commands"
    done = commands / "done"
    done.mkdir(parents=True)
    for index in range(1, 31):
        (done / f"{index:04d}-old.cmd").write_text(
            f"tapfast V1-4 {index} 1\n",
            encoding="utf-8",
        )
    (commands / "0032-pending.cmd").write_text(
        "tapfast V1-4 1 1\n",
        encoding="utf-8",
    )
    (done / "0031-finished.cmd.out").write_text("ok\n", encoding="utf-8")
    run_dir = tmp_path / "run"
    logs = run_dir / "logs"
    logs.mkdir(parents=True)
    (logs / "service.log").write_text("healthy\n", encoding="utf-8")

    live = tmp_path / "live.json"
    room = tmp_path / "room.json"
    validation = tmp_path / "validation.json"
    for path in (live, room, validation):
        path.write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(watchdog, "COMMANDS", commands)
    monkeypatch.setattr(watchdog, "INCIDENTS", tmp_path / "incidents")
    monkeypatch.setattr(watchdog, "LIVE_STATE", live)
    monkeypatch.setattr(watchdog, "ROOM_STATE", room)
    monkeypatch.setattr(watchdog, "VALIDATION_STATE", validation)

    target = save_incident(
        live_state={"devices": {"V1-4": {"frame": ""}}},
        anomalies=["service stopped: baseline_player"],
        payload={"status": "needs_ai"},
        state_snapshots={"live_state.json": {"event_id": 42}},
        run_dir=run_dir,
    )

    assert (target / "commands" / "commands" / "0032-pending.cmd").is_file()
    assert (target / "commands" / "done" / "0031-finished.cmd.out").is_file()
    assert not (target / "commands" / "done" / "0001-old.cmd").exists()
    assert (target / "logs" / "service.log").read_text(
        encoding="utf-8",
    ) == "healthy\n"
    assert json.loads(
        (target / "live_state.json").read_text(encoding="utf-8"),
    ) == {"event_id": 42}
    incident = json.loads(
        (target / "incident.json").read_text(encoding="utf-8"),
    )
    assert incident["evidence"]["command_files_copied"] == 24
    assert incident["evidence"]["state_snapshot_names"] == ["live_state.json"]
