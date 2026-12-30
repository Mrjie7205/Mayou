"""Single phone acceptance tests. All clocks, frames and input are local fakes."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from tools.adb import controller, device_config
from src.state.operation_mode import set_operation_mode

TARGET = "V1-6"
SERIAL = "127.0.0.1:61920"
HAND = "L1 L2 L3 L4 L5 L6 L7 L8 U1 U2 U3 U4 U5 U6 U9".split()


def test_only_explicit_endpoint_can_connect(tmp_path, monkeypatch):
    config = tmp_path / "devices.json"
    with pytest.raises(ValueError):
        device_config.load_target(TARGET, path=config)
    config.write_text(json.dumps({"devices": {TARGET: SERIAL}}))
    assert device_config.load_target(TARGET, path=config) == {TARGET: SERIAL}
    with pytest.raises(ValueError):
        device_config.load_target("V1-5", path=config)
    config.write_text(json.dumps(device_config.DEFAULT_DEVICES))
    assert list(device_config.load_target(TARGET, path=config)) == [TARGET]
    for bad in ("", "99999", "0", "127.0.0.2:32100", "32100; exit"):
        with pytest.raises(ValueError):
            device_config.load_target(TARGET, bad, path=config)
    calls = []
    monkeypatch.setattr(
        controller, "run", lambda args, **kw: calls.append(args) or (0, "ok", "")
    )
    monkeypatch.setattr(
        controller, "DEVICES", device_config.load_target(TARGET, "61920")
    )
    controller.connect_all()
    assert calls == [["connect", SERIAL]]


def test_adaptive_sampling_prioritizes_actions():
    assert controller.analysis_rate("idle") <= 4
    assert controller.analysis_rate("response") > controller.analysis_rate("idle")
    assert controller.analysis_rate("discard") >= 8
    assert controller.analysis_rate("idle", pending=True) >= 8


def test_single_panel_does_not_load_other_player(tmp_path):
    import subprocess
    import sys

    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import tools.adb.panel_follower; assert 'tools.adb.auto_player' not in sys.modules",
        ],
        check=True,
    )


def snapshots(i, action="discard", event=5, *, now=100.0):
    flags = {
        "discard": "discard_guide",
        "pass": "pass_button",
        "peng": "peng_button",
        "chi": "chi_button",
        "hu": "hu_button",
        "choose_chi_option": "chi_choice_popup",
    }
    urgency = {
        "discard": "discard",
        "choose_chi_option": "claim_choice",
        None: "idle",
    }.get(action, "response")
    prov = dict(
        mode="production_single_view",
        target_device=TARGET,
        strategy_input_devices=[TARGET],
        strategy_eligible=True,
    )
    device = dict(
        urgency=urgency,
        stream_frame_id=i,
        frame_captured_at_epoch=now,
        action_event_id=event,
        strategy_eligible=True,
        capture=dict(stale=False, available=True),
        actions={flags[action]: True} if action else {},
    )
    live = dict(
        controller_epoch="session",
        devices={TARGET: device},
        event_id=event,
        provenance=prov.copy(),
        target_frame_id=i,
    )
    ledger = dict(
        phase="active",
        target_device=TARGET,
        source_mode="production_single_view",
        round_id="round-1",
        revision=i,
        events=[],
        health={"strategy_safe": True},
        self_hand={"codes": HAND[:], "confirmed": True},
    )
    state = dict(
        target_device=TARGET,
        provenance=prov.copy(),
        state_revision=f"{i}:{i}",
        ledger=ledger,
        bridge=dict(
            controller_epoch="session",
            controller_event_id=event,
            target_action_event_id=event,
            frame_captured_at_epoch=now,
        ),
        input=dict(target_frame_id=i),
        perception=dict(
            hand=dict(
                bottom=[dict(code="U9", confidence=0.99, x=600, y=620, w=80, h=90)]
            )
        ),
        decision=dict(
            action=action,
            status="recommendation" if action else "observing",
            code="U9",
            point=[640, 665],
            hand_codes=HAND[:],
            bottom_index=0,
            strategy_ready=True,
            hand_quality={"strategy_ready": True},
        ),
    )
    return state, live


@pytest.fixture
def runner(tmp_path):
    from tools.adb.single_control import SingleControl

    r = SimpleNamespace(now=100.0, calls=[], accepted=True)

    def send(line):
        r.calls.append(line)
        return "rc=0" if r.accepted else "rc=1"

    r.mode = lambda mode, paused=False: set_operation_mode(
        mode,
        actions_frozen=paused,
        actor="test",
        reason="test",
        path=tmp_path / "operation-mode.json",
        commands_dir=tmp_path / "commands",
    )
    r.mode("auto")
    r.control = SingleControl(TARGET, tmp_path, send, clock=lambda: r.now)

    def feed(i, action="discard", event=5):
        r.control.tick(*snapshots(i, action, event, now=r.now))

    r.feed = feed
    return r


def test_exactly_once_then_visual_and_ledger(runner, tmp_path):
    r = runner
    r.feed(1)
    r.feed(1)
    assert not r.calls
    r.feed(2)
    r.feed(3)
    assert r.calls == ["swipeactionfast V1-6 discard_guide 5 640 665 640 350 450"]
    assert (
        len(list((tmp_path / "validation" / "execution-receipts").glob("*.json"))) == 1
    )
    r.feed(4, None, 6)
    assert r.control.execution["stage"] == "visual_confirmed"
    s, v = snapshots(5, None, 6)
    s["ledger"]["events"] = [
        dict(type="self_discard_applied", controller_event_id=5, code="U9")
    ]
    s["ledger"]["self_hand"]["codes"].pop()
    r.control.tick(s, v)
    assert r.control.execution["stage"] == "ledger_committed"
    r.feed(6)
    r.feed(7)
    assert len(r.calls) == 1


@pytest.mark.parametrize(
    "mutation",
    [
        lambda s, v: s["provenance"].update(strategy_input_devices=["V1-4", TARGET]),
        lambda s, v: v["devices"].update({"V1-4": {}}),
        lambda s, v: v.update(controller_epoch="restart"),
        lambda s, v: v["devices"][TARGET].update(action_event_id=6),
        lambda s, v: v["devices"][TARGET]["capture"].update(stale=True),
        lambda s, v: s["bridge"].update(frame_captured_at_epoch=92.0),
        lambda s, v: s.update(state_revision="1:1"),
        lambda s, v: s["ledger"]["health"].update(strategy_safe=False),
        lambda s, v: s["ledger"]["self_hand"]["codes"].pop(),
        lambda s, v: s["perception"]["hand"]["bottom"][0].update(code="L3"),
        lambda s, v: s["decision"].update(point=[829, 665]),
        lambda s, v: s["decision"].update(status="needs_review"),
    ],
)
def test_bad_evidence_cannot_dispatch(runner, mutation):
    for i in (1, 2, 3):
        s, v = snapshots(i)
        mutation(s, v)
        runner.control.tick(s, v)
    assert not runner.calls


def test_observe_pause_and_single_step_approval(runner):
    r = runner
    r.mode("observe")
    r.feed(1)
    r.feed(2)
    r.mode("step_confirm")
    r.feed(3)
    r.feed(4)
    assert not r.calls
    r.control.approve(snapshots(4)[0])
    r.feed(5)
    r.feed(6)
    assert len(r.calls) == 1
    r.mode("auto", True)
    r.feed(7, None, 6)
    assert r.control.execution["stage"] == "visual_confirmed"


def test_step_approval_cannot_follow_changed_decision(runner):
    r = runner
    r.mode("step_confirm")
    r.control.approve(snapshots(1, "pass")[0])
    r.feed(2, "peng")
    r.feed(3, "peng")
    assert not r.calls


def test_rejection_never_generates_ledger_receipt_or_retry(runner, tmp_path):
    r = runner
    r.accepted = False
    r.feed(1)
    r.feed(2)
    r.feed(3)
    assert len(r.calls) == 1
    assert r.control.execution["stage"] == "failed"
    assert not list((tmp_path / "validation" / "execution-receipts").glob("*"))


def test_timeout_blocks_next_event_even_when_no_new_frame(runner):
    r = runner
    r.feed(1)
    r.feed(2)
    r.now += 11
    r.control.tick({}, {})
    assert r.control.execution["stage"] == "failed"
    r.feed(3, "pass", 6)
    r.feed(4, "pass", 6)
    assert len(r.calls) == 1


def test_hu_response_has_priority_over_repeat_in_same_window(runner):
    r = runner
    r.feed(1, "hu")
    r.feed(2, "hu")
    r.feed(3, "pass")
    r.feed(4, "pass")
    assert r.calls == ["tapactioneventfast V1-6 hu_button 5 1005 431"]


def test_ui_entry_has_no_default_port_or_auto_activation(tmp_path):
    from PySide6.QtWidgets import QApplication
    from tools.run_single import ConnectionDialog

    _app = QApplication.instance() or QApplication([])
    dialog = ConnectionDialog()
    assert dialog.endpoint() is None
    dialog.port.setText("61920")
    assert dialog.endpoint() == ("V1-5", "127.0.0.1:61920")
    dialog.close()


def test_discard_receipt_requires_independent_visible_evidence(runner, tmp_path):
    from tools.run_validation_bridge import apply_confirmed_discard_receipts

    r = runner
    r.feed(1)
    r.feed(2)
    receipt_dir = tmp_path / "validation" / "execution-receipts"
    applied = []
    ledger = SimpleNamespace(
        target=TARGET,
        snapshot=lambda: {"round_id": "round-1"},
        apply_confirmed_discard=lambda code, **kwargs: applied.append(code) or True,
    )
    s, v = snapshots(3, None, 6, now=100.5)
    assert not apply_confirmed_discard_receipts(ledger, receipt_dir, s)
    hand = s["perception"]["hand"]
    hand["tiles"] = [{"code": c, "confidence": 0.98} for c in HAND[1:]]
    assert not apply_confirmed_discard_receipts(ledger, receipt_dir, s)
    hand["tiles"] = [{"code": c, "confidence": 0.98} for c in HAND[:-1]]
    hand["temporal_carried"] = True
    assert not apply_confirmed_discard_receipts(ledger, receipt_dir, s)
    hand["temporal_carried"] = False
    assert apply_confirmed_discard_receipts(ledger, receipt_dir, s) == 1
    assert applied == ["U9"]


def test_bad_evidence_breaks_consensus(runner):
    r = runner
    r.feed(1)
    s, v = snapshots(2)
    v["devices"][TARGET]["capture"]["stale"] = True
    r.control.tick(s, v)
    r.feed(3)
    assert not r.calls
    r.feed(4)
    assert len(r.calls) == 1


def test_step_approval_dies_when_action_is_replaced_then_returns(runner):
    r = runner
    r.mode("step_confirm")
    r.feed(1, "pass")
    r.control.approve(snapshots(1, "pass")[0])
    r.feed(2, "peng")
    r.feed(3, "pass")
    r.feed(4, "pass")
    assert not r.calls


def test_hu_button_blocks_other_claim(runner):
    for i in (1, 2):
        s, v = snapshots(i, "peng")
        v["devices"][TARGET]["actions"]["hu_button"] = True
        runner.control.tick(s, v)
    assert not runner.calls


def test_duplicate_strategy_implementations_are_gone():
    import ast
    import inspect
    from tools.adb import auto_player

    source = ast.parse(inspect.getsource(auto_player))
    delegated = {
        node.targets[0].id
        for node in source.body
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and ast.unparse(node.value).startswith("_action_policy.")
    }
    assert not any(
        isinstance(node, ast.FunctionDef) and node.name in delegated
        for node in source.body
    )


def test_eat_then_followup_is_a_separate_event(runner):
    r = runner
    r.feed(1, "chi")
    r.feed(2, "chi")
    assert len(r.calls) == 1
    s, v = snapshots(3, "choose_chi_option", 6)
    s["decision"]["point"] = [480, 210]
    r.control.tick(s, v)
    assert r.calls[-1] == "tapchoiceeventfast V1-6 chi_choice_popup 6 480 210"
    r.feed(4, None, 7)
    assert not r.control.pending
    assert len(r.calls) == 2


def test_peng_waits_for_matching_ledger_even_after_window_closes(runner):
    r = runner
    r.feed(1, "peng")
    r.feed(2, "peng")
    r.feed(3, None, 6)
    assert r.control.pending
    s, v = snapshots(4, None, 6)
    s["ledger"]["events"] = [
        dict(
            type="self_claim_applied",
            action="peng",
            code="U9",
            controller_action_event_id=4,
        )
    ]
    r.control.tick(s, v)
    assert r.control.pending
    s["ledger"]["events"][0]["controller_action_event_id"] = 5
    r.control.tick(s, v)
    assert r.control.execution["stage"] == "ledger_committed"


def test_mode_change_during_action_prevents_another_dispatch(runner):
    r = runner
    r.feed(1, "pass")
    r.feed(2, "pass")
    r.mode("auto", True)
    r.feed(3, None, 6)
    r.feed(4, "pass", 7)
    r.feed(5, "pass", 7)
    assert not r.control.pending and len(r.calls) == 1


def test_controller_uses_bounded_input_timeout_in_single_mode(monkeypatch):
    monkeypatch.setattr(controller, "SINGLE_MODE", True)
    monkeypatch.setattr(controller, "DEVICES", {TARGET: SERIAL})
    monkeypatch.setattr(controller, "run", lambda _args, **kwargs: kwargs)
    options = controller.adb_dev(TARGET, ["shell", "input", "mouse", "tap", "1", "2"])
    assert 0 < options["timeout"] < 8


def test_health_check_uses_isolated_session_root(tmp_path):
    from tools.check_live_pipeline import check_pipeline_files

    root = tmp_path / "single-session"
    root.mkdir()
    (root / "live_state.json").write_text("{}")
    report = check_pipeline_files(tmp_path, session_dir=root, target=TARGET)
    assert report["checks"][0]["detail"] == str(root / "live_state.json")
    assert "single-session" in report["checks"][1]["detail"]
