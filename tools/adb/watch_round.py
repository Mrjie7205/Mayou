"""Opt-in single-round field harness. All private evidence stays in runtime/."""

import argparse
import json
import os
import re
import subprocess
import time

import cv2

from src.state.operation_mode import set_operation_mode
from tools.adb import controller, stream_capture
from tools.adb.device_config import ROOT, load_target
from tools.adb.single_session import SingleSession, _read


def check_round(batch, number):
    if not 1 <= number <= 3 or (batch / f"{number:02d}").exists():
        raise ValueError("局号限 1 到 3，不能复用已存在的目录")
    if number == 1:
        return
    previous = batch / f"{number - 1:02d}"
    try:
        settled, result = (
            json.loads((previous / file).read_text(encoding="utf-8-sig"))
            for file in ("settled.json", "result.json")
        )
        if (
            settled["round"] == result["round"] == number - 1
            and type(result["balance_after"]) is int
            and result["balance_after"] >= 2000
        ):
            return
    except (OSError, ValueError, KeyError, TypeError):
        pass
    raise ValueError("上一局结算记录不完整或余额低于 2000")


def read_reference(path):
    frame = cv2.imread(str(path)) if path.is_file() else None
    if frame is None or frame.shape != (720, 1280, 3):
        raise ValueError(f"请先准备 1280×720 的本机参考图 {path.name}")
    return frame


class TestStream(stream_capture.PersistentH264Capture):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, bit_rate=1000000, **kwargs)


def report(*msg):
    print(time.strftime("%H:%M:%S"), *msg, flush=True)


def save(path, img):
    buf = cv2.imencode(".png", img, [cv2.IMWRITE_PNG_COMPRESSION, 2])[1]
    tmp = path.with_suffix(".writing")
    tmp.write_bytes(buf.tobytes())
    try:
        os.replace(tmp, path)
    except PermissionError:
        pass


def difference(image, reference, regions):
    return max(
        cv2.absdiff(image[y:b, x:r], reference[y:b, x:r]).mean()
        for x, y, r, b in regions
    )


def settlement_header(image, actions, settlement):
    return (
        settlement is not None
        and "round_settlement" in actions
        and difference(
            image,
            settlement,
            [(501, 25, 780, 96), (1116, 10, 1250, 52), (20, 14, 194, 60)],
        )
        < 15
    )


def entry_point(image, actions, lobby, settlement):
    if image.shape != lobby.shape:
        return None
    lobby_regions = [
        (38, 121, 198, 222),
        (300, 142, 533, 279),
        (225, 625, 530, 682),
        (165, 9, 320, 55),
        (600, 245, 725, 310),
        (380, 605, 545, 670),
    ]
    settle_regions = [
        (501, 25, 780, 96),
        (766, 642, 909, 685),
        (1116, 10, 1250, 52),
        (20, 14, 194, 60),
    ]
    if (
        settlement_header(image, actions, settlement)
        and difference(image, settlement, settle_regions) < 15
    ):
        return (834, 661)
    if (
        "round_settlement" not in actions
        and "game_table" not in actions
        and difference(image, lobby, lobby_regions) < 14
    ):
        return (415, 224)
    return None


def main():
    parser = argparse.ArgumentParser(
        description="记录 V1-9 初级场单局。启动时观察，收到本局 PLAY 文件后才尝试进入。"
    )
    parser.add_argument(
        "--batch", required=True, help="本地批次名，存放在 runtime/field 下"
    )
    parser.add_argument("--port", required=True, help="红手指当前本地 ADB 端口")
    parser.add_argument("--round", type=int, required=True, choices=(1, 2, 3))
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", args.batch):
        parser.error("批次名只能使用英文字母、数字、下划线和短横线")
    batch = ROOT / "runtime" / "field" / args.batch
    number = args.round
    target = "V1-9"
    try:
        serial = load_target(target, args.port)[target]
        check_round(batch, number)
        lobby = read_reference(batch / "readyLobby.png")
        previous_screen = batch / "readySettlement.png"
        settlement = (
            read_reference(previous_screen) if previous_screen.exists() else None
        )
    except ValueError as error:
        parser.error(str(error))
    folder = batch / f"{number:02d}"
    folder.mkdir(exist_ok=False)
    (folder / "shots").mkdir()
    session = SingleSession(target, serial, root=folder)
    # Keep the field trial's 1 Mbps encoder setting local to this process.
    original = stream_capture.PersistentH264Capture
    stream_capture.PersistentH264Capture = TestStream
    try:
        watch(session, number, lobby, settlement)
    finally:
        stream_capture.PersistentH264Capture = original


def watch(session, number, lobby, settlement):
    folder = session.root
    target = session.target
    serial = session.serial
    since = time.monotonic()
    last = snap = progress = 0
    started = active = False
    prev = None
    entry_id = None
    command_seen = None
    response_seen = set()
    last_reconnects = 0
    log = (folder / "events.jsonl").open("w", encoding="utf8")
    try:
        session.start()
        while (
            not session.stopped.wait(0.069)
            and time.monotonic() - since < 800
            and not (folder / "STOP").exists()
        ):
            manager = controller._ACTIVE_STREAM_MANAGER
            frame = manager.latest(target) if manager else None
            now = time.monotonic()
            if session.error or (folder / "FREEZE").exists():
                report("frozen", session.error)
                break
            if frame is None:
                if now - progress > 6:
                    report(
                        "waiting",
                        session.error,
                        manager.health() if manager else "starting",
                    )
                    progress = now
                continue
            if not 0 <= time.time() - frame.wall_time < 1.5:
                if now - progress > 4:
                    report("stale frame", time.time() - frame.wall_time)
                    progress = now
                if started and now - since > 360:
                    break
            if frame.frame_id != last and now - snap > 0.36:
                last = frame.frame_id
                snap = now
                save(folder / "view.png", frame.image)
                if started:
                    cv2.imwrite(
                        str(folder / "shots" / f"{last:06d}.jpg"),
                        frame.image,
                        [cv2.IMWRITE_JPEG_QUALITY, 93],
                    )
            live = _read(folder / "live_state.json")
            state = _read(folder / "validation" / "live.json")
            device = (live.get("devices") or {}).get(target) or {}
            actions = [name for name, on in (device.get("actions") or {}).items() if on]
            capture = device.get("capture") or {}
            decision = state.get("decision") or {}
            ledger = state.get("ledger") or {}
            execution = session.control.execution
            frame_age = time.time() - frame.wall_time
            if capture.get("reconnects", 0) != last_reconnects:
                last_reconnects = capture.get("reconnects", 0)
                report("capture reconnect", last_reconnects)
            if "peng_button" in actions and device.get("action_event_id") is not None:
                event = device["action_event_id"]
                decision_event = (state.get("bridge") or {}).get(
                    "target_action_event_id"
                )
                action = decision.get("action") if event == decision_event else None
                key = (event, action)
                if key not in response_seen:
                    with (folder / "peng-events.ndjson").open(
                        "a", encoding="utf-8"
                    ) as fp:
                        fp.write(
                            json.dumps(
                                {
                                    "event": event,
                                    "frame": frame.frame_id,
                                    "decision": action,
                                    "code": decision.get("code") if action else None,
                                }
                            )
                            + "\n"
                        )
                    response_seen.add(key)
            execution_key = (execution.get("command"), execution.get("stage"))
            if execution_key != command_seen and execution.get("stage"):
                with (folder / "execution-stages.ndjson").open(
                    "a", encoding="utf-8"
                ) as fp:
                    fp.write(json.dumps(execution, ensure_ascii=False) + "\n")
                command_seen = execution_key
            brief = [
                device.get("urgency"),
                actions,
                ledger.get("phase"),
                ledger.get("round_id"),
                (ledger.get("health") or {}).get("strategy_safe"),
                decision.get("action"),
                decision.get("code"),
                decision.get("reason"),
                execution.get("action"),
                execution.get("stage"),
                session.error,
                (state.get("bridge") or {}).get("error"),
            ]
            if prev != brief or now - progress > 4:
                line = [
                    time.strftime("%H:%M:%S"),
                    frame.frame_id,
                    round(time.time() - frame.wall_time, 2),
                    capture.get("effective_fps_10s"),
                    *brief,
                ]
                log.write(json.dumps(line, ensure_ascii=False, default=str) + "\n")
                log.flush()
                if prev != brief and started:
                    save(folder / "shots" / f"{frame.frame_id:06d}.png", frame.image)
                prev = brief
                progress = now
                if not started:
                    report("preflight", line)
            if not started and (folder / "PLAY").exists() and not session.error:
                if (
                    not 0 <= frame_age < 0.9
                    or capture.get("stale")
                    or not capture.get("available")
                ):
                    continue
                point = entry_point(frame.image, actions, lobby, settlement)
                if point is None:
                    report("entry blocked: unverified screen")
                    break
                if set(live.get("devices", {})) != {target} or controller.DEVICES != {
                    target: serial
                }:
                    raise RuntimeError("单设备绑定发生变化")
                if (
                    not device.get("strategy_eligible")
                    or not state.get("bridge")
                    or state["bridge"].get("error")
                ):
                    continue
                with (folder / "one-entry.lock").open("x", encoding="utf-8") as lock:
                    lock.write(
                        json.dumps(
                            {"number": number, "frame": frame.frame_id, "point": point}
                        )
                    )
                save(folder / "before.png", frame.image)
                entry_id = frame.frame_id
                started = True
                report("one entry", frame.frame_id, frame_age, point)
                subprocess.run(
                    [
                        controller.ADB,
                        "-s",
                        serial,
                        "shell",
                        "input",
                        "tap",
                        *map(str, point),
                    ],
                    timeout=7,
                    check=True,
                )
                since = time.monotonic()
            if started:
                verified_end = (
                    active
                    and frame.frame_id > entry_id
                    and 0 <= frame_age < 1.2
                    and (
                        "round_settlement" in actions
                        and (
                            settlement is None
                            or settlement_header(frame.image, actions, settlement)
                        )
                    )
                )
                if (
                    (active and "round_settlement" in actions)
                    or now - since > 360
                    or (not active and now - since > 45)
                ):
                    session._freeze("stop after one game")
                    save(folder / "end.png", frame.image)
                    if verified_end:
                        (folder / "settled.json").write_text(
                            json.dumps(
                                {
                                    "round": number,
                                    "frame": frame.frame_id,
                                    "elapsed_seconds": round(now - since, 1),
                                    "round_id": ledger.get("round_id"),
                                    "capture_reconnects": last_reconnects,
                                }
                            ),
                            encoding="utf-8",
                        )
                    report("frozen", verified_end, brief)
                    break
                elif (
                    not active
                    and 0 <= frame_age < 1.2
                    and frame.frame_id > entry_id
                    and "game_table" in actions
                    and "round_settlement" not in actions
                    and not session.error
                ):
                    active = True
                    save(folder / "table.png", frame.image)
                    report("game table detected", frame.frame_id)
                    set_operation_mode(
                        "auto",
                        actions_frozen=False,
                        actor="one_round",
                        reason="single regular game V1-9",
                        path=session.control.mode_path,
                        commands_dir=folder / "commands",
                    )
    finally:
        session.stop()
        log.close()
        report("stop", session.error, session.control.message)


if __name__ == "__main__":
    main()
