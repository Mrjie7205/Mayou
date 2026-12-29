"""Persistent single-view round ledger for live recognition.

The ledger is the durable source of truth between video frames.  Perception may
temporarily disappear behind an animation or popup; confirmed facts must not.
Only observations explicitly marked as production single-view may mutate it.
Development cross-view data is therefore unable to leak into live strategy.
"""
from __future__ import annotations

from collections import Counter
import copy
import json
import os
from pathlib import Path
import time
from typing import Any

from src.engine.tiles import ALL_KINDS, DECK_COUNT_PER_KIND, parse


SCHEMA = "mayou.round-ledger.v1"
SOURCE_MODE = "production_single_view"
MIN_DEGRADED_ROUND_START_CONFIDENCE = 0.40
LOW_CONFIDENCE_ROUND_START_CUTOFF = 0.60
DEGRADED_ROUND_START_HITS = 3
LOW_CONFIDENCE_ROUND_START_HITS = 5
TERMINAL_ACTIONS = {
    "final_score",
    "room_released",
    "round_settlement",
    "round_reveal_confirm",
}
TRANSIENT_DETOURS = {
    "android_home",
    "player_info_popup",
    "system_settings",
}
ACTIVE_ROOM_STAGES = {"joining", "monitoring"}


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    for attempt in range(20):
        try:
            os.replace(temporary, path)
            return
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(0.05 * (attempt + 1))


def _clean_counts(raw: Any) -> dict[str, int]:
    result: dict[str, int] = {}
    if not isinstance(raw, dict):
        return result
    for code, value in raw.items():
        try:
            count = int(value)
            parse(str(code))
        except (TypeError, ValueError):
            continue
        if 0 < count <= DECK_COUNT_PER_KIND:
            result[str(code)] = count
    return result


def _actions(state: dict[str, Any]) -> dict[str, bool]:
    perception = state.get("perception") or {}
    actions = perception.get("actions") or {}
    if isinstance(actions, dict):
        return actions
    return {}


def _source_key(state: dict[str, Any]) -> str:
    bridge = state.get("bridge") or {}
    input_state = state.get("input") or {}
    value = (
        bridge.get("decision_sequence")
        or input_state.get("target_frame_id")
        or bridge.get("controller_sequence")
        or input_state.get("controller_sequence")
        or state.get("created_at")
        or time.time_ns()
    )
    return str(value)


def validate_provenance(
    state: dict[str, Any],
    *,
    target: str,
) -> tuple[bool, str]:
    provenance = state.get("provenance") or {}
    if provenance.get("mode") != SOURCE_MODE:
        return False, "observation is not production_single_view"
    if provenance.get("target_device") != target:
        return False, "observation target does not match ledger target"
    inputs = provenance.get("strategy_input_devices")
    if inputs != [target]:
        return False, "strategy input must contain only the target device"
    if provenance.get("strategy_eligible") is False:
        return False, "target frame is not strategy eligible"
    return True, "ok"


class RoundLedger:
    """Accumulate confirmed public facts and persist them after every frame."""

    def __init__(
        self,
        *,
        target: str,
        root: str | Path,
        confirmation_hits: int = 2,
        min_hand_confidence: float = 0.65,
    ) -> None:
        self.target = target
        self.root = Path(root)
        self.confirmation_hits = max(1, int(confirmation_hits))
        self.min_hand_confidence = float(min_hand_confidence)
        self._hand_candidate: tuple[str, ...] | None = None
        self._hand_candidate_hits = 0
        self._public_candidates: dict[str, tuple[int, int]] = {}
        self._last_source_key: str | None = None
        self._round_serial = 0
        self._state = self._load_existing() or self._empty_state()
        self._last_source_key = self._state.get("source_revision")
        round_id = str(self._state.get("round_id") or "")
        try:
            self._round_serial = int(round_id.rsplit("-", 1)[-1])
        except ValueError:
            self._round_serial = 0
        completed = self._load_last_completed()
        self._round_serial = max(
            self._round_serial,
            self._round_serial_for(completed),
        )

    @staticmethod
    def _round_serial_for(state: dict[str, Any] | None) -> int:
        round_id = str((state or {}).get("round_id") or "")
        try:
            return max(0, int(round_id.rsplit("-", 1)[-1]))
        except ValueError:
            return 0

    def _load_last_completed(self) -> dict[str, Any] | None:
        path = self.root / self.target / "last_completed.json"
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            return None
        if (
            payload.get("schema") != SCHEMA
            or payload.get("target_device") != self.target
            or payload.get("phase") != "settled"
        ):
            return None
        return payload

    def _persist_last_completed(self, target_root: Path) -> None:
        if self._state.get("phase") != "settled":
            return
        previous = self._load_last_completed()
        candidate_order = (
            self._round_serial_for(self._state),
            int(self._state.get("revision") or 0),
        )
        previous_order = (
            self._round_serial_for(previous),
            int((previous or {}).get("revision") or 0),
        )
        if previous is not None and previous_order > candidate_order:
            return
        atomic_write_json(target_root / "last_completed.json", self._state)

    def _empty_state(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "source_mode": SOURCE_MODE,
            "target_device": self.target,
            "room_code": None,
            "room_stage": None,
            "round_id": None,
            "phase": "waiting",
            "awaiting_next_round": False,
            "revision": 0,
            "source_revision": None,
            "updated_at": None,
            "self_hand": {
                "confirmed": False,
                "codes": [],
                "count": 0,
                "confidence": None,
            },
            "public_counts": {},
            "visual_public_counts": {},
            "public_count_ranges": {},
            "public_overlap_slots": 0,
            "public_groups": {},
            "rejected_public_counts": {},
            "observed_public_slots": 0,
            "remaining_counts": {
                tile.code: DECK_COUNT_PER_KIND for tile in ALL_KINDS
            },
            "remaining_ranges": {
                tile.code: {
                    "min": DECK_COUNT_PER_KIND,
                    "max": DECK_COUNT_PER_KIND,
                }
                for tile in ALL_KINDS
            },
            "unknown_public_slots": 0,
            "visual_identity_unknown_slots": 0,
            "public_overlap_ambiguity_slots": 0,
            "conservation_conflict_unknown_slots": 0,
            "events": [],
            "health": {
                "status": "waiting",
                "strategy_safe": False,
                "counter_exact": False,
                "reasons": ["waiting for a stable round"],
            },
            "invariants": {
                "conservation_ok": True,
                "conflicts": {},
            },
        }

    def _load_existing(self) -> dict[str, Any] | None:
        path = self.root / self.target / "live.json"
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            return None
        if (
            payload.get("schema") != SCHEMA
            or payload.get("source_mode") != SOURCE_MODE
            or payload.get("target_device") != self.target
            or payload.get("phase") not in {"waiting", "active", "settled"}
            or not isinstance(payload.get("events"), list)
            or not isinstance(payload.get("public_counts"), dict)
        ):
            return None
        payload.setdefault("rejected_public_counts", {})
        payload.setdefault("visual_public_counts", {})
        payload.setdefault("public_count_ranges", {})
        payload.setdefault("public_overlap_slots", 0)
        payload.setdefault("public_groups", {})
        payload.setdefault("remaining_ranges", {
            code: {"min": int(count), "max": int(count)}
            for code, count in (
                payload.get("remaining_counts") or {}
            ).items()
        })
        payload.setdefault("room_code", None)
        payload.setdefault("room_stage", None)
        payload.setdefault("awaiting_next_round", False)
        payload.setdefault(
            "visual_identity_unknown_slots",
            max(0, int(payload.get("unknown_public_slots", 0))),
        )
        payload.setdefault("public_overlap_ambiguity_slots", 0)
        payload.setdefault(
            "conservation_conflict_unknown_slots",
            self._rejected_public_slots_for_state(payload),
        )
        payload.setdefault(
            "observed_public_slots",
            sum(_clean_counts(payload.get("public_counts")).values())
            + max(0, int(payload.get("unknown_public_slots", 0))),
        )
        return payload

    def snapshot(self) -> dict[str, Any]:
        return copy.deepcopy(self._state)

    def apply_confirmed_claim(
        self,
        claim: dict[str, Any],
        *,
        source_key: str,
        claim_key: str,
    ) -> bool:
        """Transactionally remove tiles consumed by an accepted self claim."""
        if (
            self._state.get("phase") != "active"
            or not self._state.get("self_hand", {}).get("confirmed")
        ):
            return False
        if any(
            event.get("type") == "self_claim_applied"
            and event.get("claim_key") == claim_key
            for event in self._state.get("events", [])
        ):
            return False

        action = str(claim.get("action") or "")
        raw_consumed = claim.get("consumed_codes")
        if isinstance(raw_consumed, list) and raw_consumed:
            consumed = [str(code) for code in raw_consumed]
        else:
            codes = [
                str(code) for code in claim.get("codes", [])
                if isinstance(code, str)
            ]
            if action in {"chi", "peng"}:
                consumed = codes[1:]
            elif action == "bi":
                consumed = codes
            else:
                consumed = []
        if not consumed:
            return False
        try:
            for code in consumed:
                parse(code)
        except ValueError:
            return False

        previous = list(self._state["self_hand"].get("codes") or [])
        remaining = Counter(previous)
        consumed_counts = Counter(consumed)
        if any(
            remaining[code] < count
            for code, count in consumed_counts.items()
        ):
            return False
        remaining.subtract(consumed_counts)
        updated = sorted(
            code
            for code, count in remaining.items()
            for _ in range(count)
        )
        previous_confidence = self._state["self_hand"].get("confidence")
        self._state["self_hand"] = {
            "confirmed": True,
            "codes": updated,
            "count": len(updated),
            "confidence": previous_confidence,
            "confirmed_source_revision": source_key,
            "confirmation_source": "accepted_claim_transaction",
        }
        meld_counts = Counter(
            str(code)
            for code in claim.get("codes", [])
            if isinstance(code, str)
        )
        public_delta = self._apply_confirmed_public_transition(
            Counter(consumed),
            baseline_counts=_clean_counts(
                claim.get("public_counts_before"),
            ),
            minimum_counts=meld_counts,
        )
        self._hand_candidate = tuple(updated)
        self._hand_candidate_hits = self.confirmation_hits
        self._append_event(
            "self_claim_applied",
            source_key,
            claim_key=claim_key,
            controller_event_id=(
                claim.get("origin_controller_event_id")
                if isinstance(claim.get("origin_controller_event_id"), int)
                else claim.get("confirmed_event_id")
            ),
            controller_action_event_id=claim.get(
                "controller_action_event_id",
            ),
            confirmation_controller_event_id=claim.get(
                "confirmed_event_id",
            ),
            action=action,
            code=(
                claim.get("codes", [None])[0]
                if claim.get("codes")
                else None
            ),
            meld_codes=list(claim.get("codes") or []),
            consumed_codes=consumed,
            public_delta=public_delta,
            previous_codes=previous,
            codes=updated,
        )
        self._set_health("verified", [])
        self._bump_revision()
        self._reconcile()
        self._persist()
        return True

    def record_self_claim_superseded(
        self,
        resolution: dict[str, Any],
        *,
        source_key: str,
        resolution_key: str,
    ) -> bool:
        """Record strict proof that a competing meld superseded a self claim."""
        if (
            self._state.get("phase") != "active"
            or not self._state.get("self_hand", {}).get("confirmed")
            or resolution.get("ledger_round_id") != self._state.get("round_id")
        ):
            return False
        if any(
            event.get("type") == "self_claim_superseded"
            and event.get("resolution_key") == resolution_key
            for event in self._state.get("events", [])
        ):
            return False

        action = str(resolution.get("action") or "")
        code = str(resolution.get("code") or "")
        controller_event_id = resolution.get("controller_event_id")
        controller_action_event_id = resolution.get(
            "controller_action_event_id",
        )
        confirmation_event_id = resolution.get(
            "confirmation_controller_event_id",
        )
        confirmation_action_event_id = resolution.get(
            "confirmation_action_event_id",
        )
        if (
            action not in {"chi", "peng"}
            or not isinstance(controller_event_id, int)
            or not isinstance(controller_action_event_id, int)
            or not isinstance(confirmation_event_id, int)
            or not isinstance(confirmation_action_event_id, int)
            or confirmation_event_id <= controller_event_id
            or confirmation_action_event_id <= controller_action_event_id
        ):
            return False
        try:
            parse(code)
        except ValueError:
            return False

        previous_hand = sorted(
            str(item) for item in resolution.get("hand_codes_before", [])
        )
        current_hand = sorted(
            str(item) for item in resolution.get("hand_codes", [])
        )
        ledger_hand = sorted(
            str(item)
            for item in self._state["self_hand"].get("codes", [])
        )
        if (
            not previous_hand
            or previous_hand != current_hand
            or current_hand != ledger_hand
        ):
            return False

        seats = ("self", "left", "top", "right")
        before_raw = resolution.get("before_meld_column_counts")
        current_raw = resolution.get("meld_column_counts")
        if not isinstance(before_raw, dict) or not isinstance(current_raw, dict):
            return False
        try:
            before_counts = {
                seat: int(before_raw[seat])
                for seat in seats
            }
            current_counts = {
                seat: int(current_raw[seat])
                for seat in seats
            }
        except (KeyError, TypeError, ValueError):
            return False
        if (
            any(value < 0 for value in before_counts.values())
            or any(value < 0 for value in current_counts.values())
            or current_counts["self"] != before_counts["self"]
        ):
            return False
        competing_seats = [
            seat
            for seat in seats[1:]
            if current_counts[seat] > before_counts[seat]
        ]
        if (
            not competing_seats
            or any(
                current_counts[seat] != before_counts[seat]
                for seat in seats[1:]
                if seat not in competing_seats
            )
            or sorted(resolution.get("competing_seats") or [])
            != sorted(competing_seats)
        ):
            return False
        identity_hits = resolution.get("competing_identity_hits") or {}
        if any(int(identity_hits.get(seat, 0)) < 2 for seat in competing_seats):
            return False

        try:
            public_before = int(resolution.get("public_count_before", -1))
            public_after = int(resolution.get("public_count_after", -1))
        except (TypeError, ValueError):
            return False
        ledger_public_after = int(
            (self._state.get("public_counts") or {}).get(code, 0),
        )
        if (
            public_before < 0
            or public_after <= public_before
            or public_after != ledger_public_after
        ):
            return False
        if any(
            event.get("type") == "self_claim_applied"
            and event.get("controller_event_id") == controller_event_id
            and event.get("action") == action
            and event.get("code") in {None, code}
            for event in self._state.get("events", [])
        ):
            return False

        self._append_event(
            "self_claim_superseded",
            source_key,
            resolution_key=resolution_key,
            outcome="superseded",
            controller_event_id=controller_event_id,
            controller_action_event_id=controller_action_event_id,
            confirmation_controller_event_id=confirmation_event_id,
            confirmation_action_event_id=confirmation_action_event_id,
            action=action,
            code=code,
            competing_seats=competing_seats,
            competing_identity_hits={
                seat: int(identity_hits[seat])
                for seat in competing_seats
            },
            before_meld_column_counts=before_counts,
            meld_column_counts=current_counts,
            public_count_before=public_before,
            public_count_after=public_after,
            hand_codes=current_hand,
        )
        self._bump_revision()
        self._reconcile()
        self._persist()
        return True

    def apply_confirmed_auto_meld(
        self,
        code: str,
        *,
        source_key: str,
        meld_key: str,
        controller_event_id: int | None = None,
        meld_type: str = "kan_or_wei",
        known_meld_count: int = 3,
        transaction_evidence: dict | None = None,
    ) -> bool:
        """Move an existing pair into a newly proven automatic concealed meld."""
        if (
            self._state.get("phase") != "active"
            or not self._state.get("self_hand", {}).get("confirmed")
            or known_meld_count != 3
        ):
            return False
        if any(
            event.get("type") == "self_auto_meld_applied"
            and event.get("meld_key") == meld_key
            for event in self._state.get("events", [])
        ):
            return False
        try:
            parse(code)
        except ValueError:
            return False

        previous = list(self._state["self_hand"].get("codes") or [])
        if previous.count(code) < 2:
            return False
        updated = list(previous)
        updated.remove(code)
        updated.remove(code)
        updated.sort()
        previous_confidence = self._state["self_hand"].get("confidence")
        self._state["self_hand"] = {
            "confirmed": True,
            "codes": updated,
            "count": len(updated),
            "confidence": previous_confidence,
            "confirmed_source_revision": source_key,
            "confirmation_source": "automatic_concealed_meld_transaction",
        }
        public_delta = self._apply_confirmed_public_transition(
            Counter(),
            minimum_counts=Counter({code: known_meld_count}),
        )
        self._hand_candidate = tuple(updated)
        self._hand_candidate_hits = self.confirmation_hits
        self._append_event(
            "self_auto_meld_applied",
            source_key,
            meld_key=meld_key,
            controller_event_id=controller_event_id,
            code=code,
            meld_type=meld_type,
            known_meld_count=known_meld_count,
            consumed_codes=[code, code],
            transaction_evidence=(
                dict(transaction_evidence)
                if transaction_evidence is not None else None
            ),
            public_delta=public_delta,
            previous_codes=previous,
            codes=updated,
        )
        self._set_health("verified", [])
        self._bump_revision()
        self._reconcile()
        self._persist()
        return True

    def apply_confirmed_discard(
        self,
        code: str,
        *,
        source_key: str,
        discard_key: str,
        controller_event_id: int | None = None,
        evidence: str = "execution_receipt",
        public_count_before: int | None = None,
    ) -> bool:
        """Transactionally remove one tile after a confirmed self discard."""
        if (
            self._state.get("phase") != "active"
            or not self._state.get("self_hand", {}).get("confirmed")
        ):
            return False
        if any(
            event.get("type") == "self_discard_applied"
            and event.get("discard_key") == discard_key
            for event in self._state.get("events", [])
        ):
            return False
        try:
            parse(code)
        except ValueError:
            return False

        previous = list(self._state["self_hand"].get("codes") or [])
        if code not in previous:
            return False
        updated = list(previous)
        updated.remove(code)
        updated.sort()
        previous_confidence = self._state["self_hand"].get("confidence")
        self._state["self_hand"] = {
            "confirmed": True,
            "codes": updated,
            "count": len(updated),
            "confidence": previous_confidence,
            "confirmed_source_revision": source_key,
            "confirmation_source": "confirmed_discard_transaction",
        }
        baseline_counts = None
        if public_count_before is not None:
            baseline_counts = {code: max(0, int(public_count_before))}
        public_delta = self._apply_confirmed_public_transition(
            Counter({code: 1}),
            baseline_counts=baseline_counts,
        )
        self._hand_candidate = tuple(updated)
        self._hand_candidate_hits = self.confirmation_hits
        self._append_event(
            "self_discard_applied",
            source_key,
            discard_key=discard_key,
            controller_event_id=controller_event_id,
            code=code,
            evidence=evidence,
            public_delta=public_delta,
            previous_codes=previous,
            codes=updated,
        )
        self._set_health("verified", [])
        self._bump_revision()
        self._reconcile()
        self._persist()
        return True

    def apply_conservation_hand_replacement(
        self,
        stale_code: str,
        replacement_code: str,
        *,
        source_key: str,
        reconciliation_key: str,
        controller_event_id: int | None = None,
        replacement_confidence: float,
        proven_public_count: int,
    ) -> bool:
        """Replace one impossible hand tile using explicit four-copy proof."""
        if (
            self._state.get("phase") != "active"
            or not self._state.get("self_hand", {}).get("confirmed")
            or not 1 <= proven_public_count <= DECK_COUNT_PER_KIND
        ):
            return False
        if any(
            event.get("type") == "self_hand_conservation_reconciled"
            and event.get("reconciliation_key") == reconciliation_key
            for event in self._state.get("events", [])
        ):
            return False
        try:
            parse(stale_code)
            parse(replacement_code)
        except ValueError:
            return False
        if stale_code == replacement_code:
            return False

        previous = list(self._state["self_hand"].get("codes") or [])
        if (
            stale_code not in previous
            or previous.count(stale_code) + proven_public_count
            <= DECK_COUNT_PER_KIND
        ):
            return False
        updated = list(previous)
        updated.remove(stale_code)
        updated.append(replacement_code)
        updated.sort()
        previous_confidence = self._state["self_hand"].get("confidence")
        confidence = min(
            float(previous_confidence)
            if previous_confidence is not None else replacement_confidence,
            replacement_confidence,
        )
        self._state["self_hand"] = {
            "confirmed": True,
            "codes": updated,
            "count": len(updated),
            "confidence": round(confidence, 3),
            "confirmed_source_revision": source_key,
            "confirmation_source": "public_conservation_transaction",
        }
        public_counts = self._state.setdefault("public_counts", {})
        public_counts[stale_code] = max(
            int(public_counts.get(stale_code, 0)),
            proven_public_count,
        )
        rejected = self._state.setdefault("rejected_public_counts", {})
        if int(rejected.get(stale_code, 0)) <= proven_public_count:
            rejected.pop(stale_code, None)
        self._state["public_counts"] = dict(sorted(public_counts.items()))
        self._state["rejected_public_counts"] = dict(sorted(rejected.items()))
        self._refresh_unknown_public_slots()
        self._hand_candidate = tuple(updated)
        self._hand_candidate_hits = self.confirmation_hits
        self._append_event(
            "self_hand_conservation_reconciled",
            source_key,
            reconciliation_key=reconciliation_key,
            controller_event_id=controller_event_id,
            stale_code=stale_code,
            replacement_code=replacement_code,
            replacement_confidence=round(replacement_confidence, 3),
            proven_public_count=proven_public_count,
            previous_codes=previous,
            codes=updated,
        )
        self._set_health("verified", [])
        self._bump_revision()
        self._reconcile()
        self._persist()
        return True

    def observe(self, state: dict[str, Any]) -> dict[str, Any]:
        source_key = _source_key(state)
        if source_key == self._last_source_key:
            return self.snapshot()
        self._last_source_key = source_key
        self._state["source_revision"] = source_key
        self._state["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")

        valid, provenance_reason = validate_provenance(
            state, target=self.target,
        )
        if not valid:
            self._set_health("source_rejected", [provenance_reason])
            self._bump_revision()
            self._persist()
            return self.snapshot()

        actions = _actions(state)
        decision = state.get("decision") or {}
        self._observe_room_context(state, source_key)
        terminal = bool(
            any(actions.get(name) for name in TERMINAL_ACTIONS)
            or decision.get("status") == "terminal"
        )
        if (
            actions.get("ready")
            and not terminal
            and self._state.get("phase") == "settled"
            and not self._state.get("awaiting_next_round")
        ):
            self._state["awaiting_next_round"] = True
            self._append_event("next_round_armed", source_key)
        if terminal:
            if actions.get("round_settlement") and (
                (
                    self._state.get("phase") == "waiting"
                    and self._state.get("room_code")
                )
                or (
                    self._state.get("phase") == "settled"
                    and self._state.get("awaiting_next_round")
                )
            ):
                self._start_round(
                    source_key,
                    provisional=True,
                    trigger="settlement_before_stable_hand",
                )
            self._settle(source_key)
            self._bump_revision()
            self._reconcile()
            # Settlement is itself the completion point.  Persist the pointer
            # now instead of waiting for a successor round/room; otherwise the
            # final round of a batch leaves last_completed.json one behind.
            self._persist(final=True)
            return self.snapshot()

        perception = state.get("perception")
        if not isinstance(perception, dict):
            self._mark_gap("perception is temporarily unavailable")
            self._bump_revision()
            self._reconcile()
            self._persist()
            return self.snapshot()

        if any(actions.get(name) for name in TRANSIENT_DETOURS):
            self._mark_gap("game view is temporarily covered")
            self._bump_revision()
            self._reconcile()
            self._persist()
            return self.snapshot()

        recover_response_round = bool(
            self._state.get("phase") in {"waiting", "settled"}
            and actions.get("game_table")
            and actions.get("action_bar")
            and actions.get("pass_button")
        )
        hand = self._stable_hand_candidate(
            perception,
            allow_response_round_recovery=recover_response_round,
        )
        if hand is not None:
            self._observe_hand(
                hand,
                source_key,
                allow_round_start=bool(
                    actions.get("game_table")
                    and not actions.get("ready")
                    and not actions.get("confirm_button")
                ),
            )
        self._demote_public_conflicts(source_key)

        # A settled snapshot belongs to the completed round until a stable
        # new hand starts its successor.  Opening-deal backs and tutorial
        # overlays must not mutate the previous round's public ledger.
        if self._state["phase"] != "settled":
            signals = perception.get("strategy_signals") or {}
            public_counts = _clean_counts(
                signals.get("visible_public_counts"),
            )
            self._observe_public_counts(public_counts, source_key)
            self._refresh_public_groups(perception)
            self._refresh_unknown_public_slots(perception)

        if self._state["phase"] == "active":
            self._set_health("verified", [])
        elif hand is None:
            self._set_health(
                "reconciling",
                ["waiting for two matching complete hand readings"],
            )
        self._bump_revision()
        self._reconcile()
        self._persist()
        return self.snapshot()

    def _observe_room_context(
        self,
        state: dict[str, Any],
        source_key: str,
    ) -> None:
        context = state.get("room_context") or {}
        room_code = str(context.get("room_code") or "")
        room_stage = str(context.get("stage") or "")
        if (
            room_stage not in ACTIVE_ROOM_STAGES
            or len(room_code) != 6
            or not room_code.isdigit()
        ):
            return

        previous_room = self._state.get("room_code")
        if previous_room == room_code:
            self._state["room_stage"] = room_stage
            return
        if previous_room is None and self._state.get("phase") != "settled":
            self._state["room_code"] = room_code
            self._state["room_stage"] = room_stage
            self._append_event(
                "room_bound",
                source_key,
                room_code=room_code,
            )
            return

        if self._state.get("round_id") is not None:
            self._persist(final=True)
        self._state = self._empty_state()
        self._state.update({
            "room_code": room_code,
            "room_stage": room_stage,
            "source_revision": source_key,
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        })
        self._hand_candidate = None
        self._hand_candidate_hits = 0
        self._public_candidates.clear()
        self._append_event(
            "room_changed",
            source_key,
            previous_room_code=previous_room,
            room_code=room_code,
        )

    def _stable_hand_candidate(
        self,
        perception: dict[str, Any],
        *,
        allow_response_round_recovery: bool = False,
    ) -> tuple[tuple[str, ...], float, bool, bool] | None:
        hand = perception.get("hand") or {}
        quality = perception.get("quality") or {}
        observations = hand.get("observations") or []
        tiles = [
            tile for tile in hand.get("tiles", [])
            if tile.get("code") and tile.get("code") != "?"
        ]
        codes = [str(tile["code"]) for tile in tiles]
        confidences = [
            float(tile.get("confidence", 0.0)) for tile in tiles
        ]
        best_by_code: dict[str, float] = {}
        for code, confidence in zip(codes, confidences):
            best_by_code[code] = max(
                best_by_code.get(code, 0.0),
                confidence,
            )
        unsupported_low_confidence = [
            confidence
            for code, confidence in zip(codes, confidences)
            if (
                confidence < self.min_hand_confidence
                and best_by_code.get(code, 0.0) < self.min_hand_confidence
            )
        ]
        try:
            for code in codes:
                parse(code)
        except ValueError:
            return None
        detected_count = int(hand.get("count", len(tiles)))
        recognized_count = int(hand.get("recognized_count", len(tiles)))
        if observations and (
            len(observations) != detected_count
            or any(
                observation.get("code") in {None, "?"}
                or bool(observation.get("ambiguous", False))
                for observation in observations
            )
        ):
            return None
        minimum = float(
            quality.get(
                "hand_min_confidence",
                min(confidences, default=0.0),
            )
        )
        degraded_round_start = bool(
            self._state.get("phase") in {"waiting", "settled"}
            and detected_count in {15, 16}
            and len(unsupported_low_confidence) == 1
            and min(confidences, default=0.0)
            >= MIN_DEGRADED_ROUND_START_CONFIDENCE
            and int(
                (
                    perception.get("meld_pile_layouts") or {}
                ).get("self", {}).get("column_count", 0)
            ) == 0
            and bool((perception.get("actions") or {}).get("discard_guide"))
        )
        self_layout = (
            perception.get("meld_pile_layouts") or {}
        ).get("self", {})
        meld_tile_count = sum(
            3
            if int(column.get("visible_slots", 0)) >= 2
            else max(0, int(column.get("visible_slots", 0)))
            for column in self_layout.get("columns", [])
        )
        response_round_recovery = bool(
            allow_response_round_recovery
            and hand.get("count_is_lower_bound")
            and detected_count + meld_tile_count == 14
            and not unsupported_low_confidence
        )
        if (
            not codes
            or detected_count != len(codes)
            or recognized_count != len(codes)
            or int(hand.get("unknown_count", 0)) != 0
            or (
                bool(hand.get("count_is_lower_bound"))
                and not response_round_recovery
            )
            or bool(hand.get("temporal_carried"))
            or (
                bool(unsupported_low_confidence)
                and not degraded_round_start
            )
        ):
            return None
        return (
            tuple(sorted(codes)),
            minimum,
            degraded_round_start,
            response_round_recovery,
        )

    def _observe_hand(
        self,
        candidate: tuple[tuple[str, ...], float, bool, bool],
        source_key: str,
        *,
        allow_round_start: bool,
    ) -> None:
        (
            codes,
            confidence,
            degraded_round_start,
            response_round_recovery,
        ) = candidate
        if codes == self._hand_candidate:
            self._hand_candidate_hits += 1
        else:
            self._hand_candidate = codes
            self._hand_candidate_hits = 1
        required_hits = (
            max(
                self.confirmation_hits,
                (
                    LOW_CONFIDENCE_ROUND_START_HITS
                    if confidence < LOW_CONFIDENCE_ROUND_START_CUTOFF
                    else DEGRADED_ROUND_START_HITS
                ),
            )
            if degraded_round_start
            else self.confirmation_hits
        )
        if self._hand_candidate_hits < required_hits:
            return

        previous = tuple(self._state["self_hand"].get("codes") or ())
        if (
            self._state["phase"] in {"waiting", "settled"}
            and not allow_round_start
        ):
            return
        if self._state["phase"] in {"waiting", "settled"}:
            self._start_round(source_key)
            previous = ()
        if previous == codes:
            return
        self._state["self_hand"] = {
            "confirmed": True,
            "codes": list(codes),
            "count": len(codes),
            "confidence": round(confidence, 3),
            "confirmed_source_revision": source_key,
            "confirmation_source": (
                "repeated_degraded_round_start"
                if degraded_round_start
                else (
                    "stable_in_progress_response"
                    if response_round_recovery
                    else "stable_visual_hand"
                )
            ),
        }
        self._append_event(
            "hand_confirmed" if not previous else "hand_updated",
            source_key,
            codes=list(codes),
            previous_codes=list(previous),
        )

    def _observe_public_counts(
        self,
        observed: dict[str, int],
        source_key: str,
    ) -> None:
        confirmed = self._state["public_counts"]
        rejected = self._state.setdefault("rejected_public_counts", {})
        hand_counts = Counter(self._state["self_hand"].get("codes") or [])
        for code, count in observed.items():
            previous = int(confirmed.get(code, 0))
            max_public = max(0, DECK_COUNT_PER_KIND - hand_counts[code])
            if count > max_public:
                rejected[code] = max(int(rejected.get(code, 0)), count)
                self._public_candidates.pop(code, None)
                continue
            if count <= previous:
                rejected.pop(code, None)
                self._public_candidates.pop(code, None)
                continue
            candidate_count, hits = self._public_candidates.get(
                code, (count, 0),
            )
            hits = hits + 1 if candidate_count == count else 1
            if hits < self.confirmation_hits:
                self._public_candidates[code] = (count, hits)
                continue
            confirmed[code] = count
            rejected.pop(code, None)
            self._public_candidates.pop(code, None)
            self._append_event(
                "public_tiles_confirmed",
                source_key,
                code=code,
                previous_count=previous,
                count=count,
                delta=count - previous,
            )
        for code in list(self._public_candidates):
            if code not in observed:
                self._public_candidates.pop(code, None)
        self._state["public_counts"] = dict(sorted(confirmed.items()))
        self._state["rejected_public_counts"] = dict(sorted(rejected.items()))

    def _apply_confirmed_public_transition(
        self,
        additions: Counter[str],
        *,
        baseline_counts: dict[str, int] | None = None,
        minimum_counts: Counter[str] | None = None,
    ) -> dict[str, int]:
        """Raise public facts to action-derived floors without double counting."""
        baselines = baseline_counts or {}
        minimums = minimum_counts or Counter()
        confirmed = self._state.setdefault("public_counts", {})
        rejected = self._state.setdefault("rejected_public_counts", {})
        hand_counts = Counter(self._state["self_hand"].get("codes") or [])
        applied: dict[str, int] = {}
        for code in set(additions) | set(minimums):
            try:
                parse(code)
            except ValueError:
                continue
            previous = int(confirmed.get(code, 0))
            baseline = int(baselines.get(code, previous))
            requested = max(
                previous,
                baseline + int(additions.get(code, 0)),
                int(minimums.get(code, 0)),
            )
            max_public = max(0, DECK_COUNT_PER_KIND - hand_counts[code])
            accepted = min(requested, max_public)
            if accepted > previous:
                confirmed[code] = accepted
                applied[code] = accepted - previous
            if requested > max_public:
                rejected[code] = max(
                    int(rejected.get(code, 0)),
                    requested,
                )
            elif int(rejected.get(code, 0)) <= accepted:
                rejected.pop(code, None)
        self._state["public_counts"] = dict(sorted(confirmed.items()))
        self._state["rejected_public_counts"] = dict(sorted(rejected.items()))
        self._state["observed_public_slots"] = max(
            int(self._state.get("observed_public_slots", 0)),
            sum(confirmed.values()),
        )
        self._refresh_unknown_public_slots()
        return dict(sorted(applied.items()))

    def _demote_public_conflicts(self, source_key: str) -> None:
        confirmed = self._state["public_counts"]
        rejected = self._state.setdefault("rejected_public_counts", {})
        hand_counts = Counter(self._state["self_hand"].get("codes") or [])
        for code, count in list(confirmed.items()):
            max_public = max(0, DECK_COUNT_PER_KIND - hand_counts[code])
            if count <= max_public:
                continue
            rejected[code] = max(int(rejected.get(code, 0)), int(count))
            if max_public:
                confirmed[code] = max_public
            else:
                confirmed.pop(code, None)
            self._public_candidates.pop(code, None)
            self._append_event(
                "public_identity_demoted",
                source_key,
                code=code,
                previous_count=count,
                count=max_public,
                unknown_delta=count - max_public,
                reason="tile conservation conflict",
            )
        self._state["public_counts"] = dict(sorted(confirmed.items()))
        self._state["rejected_public_counts"] = dict(sorted(rejected.items()))

    def _rejected_public_slots(self) -> int:
        return self._rejected_public_slots_for_state(self._state)

    @staticmethod
    def _rejected_public_slots_for_state(
        state: dict[str, Any],
    ) -> int:
        hand_counts = Counter((state.get("self_hand") or {}).get("codes") or [])
        confirmed = state.get("public_counts") or {}
        rejected = state.get("rejected_public_counts") or {}
        return sum(
            max(
                0,
                int(count)
                - min(
                    int(count),
                    DECK_COUNT_PER_KIND - hand_counts[code],
                    int(confirmed.get(code, 0)),
                ),
            )
            for code, count in rejected.items()
        )

    def _refresh_unknown_public_slots(
        self,
        perception: dict[str, Any] | None = None,
    ) -> None:
        confirmed_slots = sum(
            int(count)
            for count in (self._state.get("public_counts") or {}).values()
        )
        rejected_slots = self._rejected_public_slots()
        observed_slots = int(self._state.get("observed_public_slots", 0))
        if perception is not None:
            observed_slots = max(
                observed_slots,
                self._observed_public_slot_count(perception),
            )
            visual_identity_unknown = self._unknown_public_slots(perception)
        else:
            visual_identity_unknown = max(
                0,
                int(
                    self._state.get(
                        "visual_identity_unknown_slots", 0,
                    )
                ),
            )
        observed_slots = max(
            observed_slots,
            confirmed_slots + rejected_slots,
        )
        physical_unknown = max(0, observed_slots - confirmed_slots)
        conservative_unknown = max(rejected_slots, physical_unknown)
        self._state["observed_public_slots"] = observed_slots
        self._state["visual_identity_unknown_slots"] = (
            visual_identity_unknown
        )
        self._state["public_overlap_ambiguity_slots"] = max(
            0,
            physical_unknown
            - visual_identity_unknown
            - rejected_slots,
        )
        self._state["conservation_conflict_unknown_slots"] = rejected_slots
        self._state["unknown_public_slots"] = conservative_unknown

    def _refresh_public_groups(
        self,
        perception: dict[str, Any],
    ) -> None:
        signals = perception.get("strategy_signals") or {}
        self._state["visual_public_counts"] = dict(sorted(
            _clean_counts(
                signals.get("visual_public_counts")
                or signals.get("visible_public_counts"),
            ).items(),
        ))
        physical = _clean_counts(
            signals.get("physical_public_lower_bounds")
            or signals.get("visible_public_counts"),
        )
        visual = _clean_counts(
            signals.get("visual_public_counts")
            or signals.get("visible_public_counts"),
        )
        public_ranges = self._state.setdefault(
            "public_count_ranges", {},
        )
        for code in set(physical) | set(visual):
            lower = int(physical.get(code, 0))
            upper = max(lower, int(visual.get(code, lower)))
            previous = public_ranges.get(code) or {}
            public_ranges[code] = {
                "min": max(lower, int(previous.get("min", 0))),
                "max": max(upper, int(previous.get("max", 0))),
            }
        self._state["public_count_ranges"] = dict(
            sorted(public_ranges.items()),
        )
        self._state["public_overlap_slots"] = sum(
            max(0, int(bounds["max"]) - int(bounds["min"]))
            for bounds in public_ranges.values()
        )
        current = self._state.setdefault("public_groups", {})
        for raw in signals.get("public_groups") or []:
            if not isinstance(raw, dict):
                continue
            key = str(raw.get("key") or "")
            size = max(0, min(4, int(raw.get("size", 0))))
            if not key or size not in (3, 4):
                continue
            identity = raw.get("identity")
            try:
                if identity:
                    parse(str(identity))
                    identity = str(identity)
            except ValueError:
                identity = None
            candidates = []
            for candidate in raw.get("identity_candidates") or []:
                raw_candidates = (
                    candidate.get("candidates") or [candidate]
                    if isinstance(candidate, dict)
                    else []
                )
                for ranked_candidate in raw_candidates:
                    code = (
                        ranked_candidate.get("code")
                        if isinstance(ranked_candidate, dict)
                        else None
                    )
                    try:
                        if code:
                            parse(str(code))
                    except ValueError:
                        continue
                    if code and code not in candidates:
                        candidates.append(str(code))
            previous = current.get(key) or {}
            current[key] = {
                "key": key,
                "seat": raw.get("seat"),
                "x": raw.get("x"),
                "size": size,
                "type_hint": raw.get("type_hint"),
                "same_tile": bool(raw.get("same_tile")),
                "identity": identity or previous.get("identity"),
                "identity_source": (
                    raw.get("identity_source")
                    or previous.get("identity_source")
                ),
                "candidate_codes": (
                    candidates or previous.get("candidate_codes") or []
                ),
            }
        self._state["public_groups"] = dict(sorted(current.items()))

    @classmethod
    def _observed_public_slot_count(
        cls,
        perception: dict[str, Any],
    ) -> int:
        signals = perception.get("strategy_signals") or {}
        recognized_slots = sum(
            _clean_counts(signals.get("visible_public_counts")).values()
        )
        unknown_slots = cls._unknown_public_slots(perception)
        signal_total = recognized_slots + unknown_slots

        detected_total = 0
        for pile in (perception.get("discard_piles") or {}).values():
            pile = pile or {}
            detected_total += max(
                int(pile.get("detected_count", 0)),
                int(pile.get("recognized_count", 0))
                + int(pile.get("unknown_count", 0)),
                len(pile.get("tiles", [])),
            )
        for layout in (
            perception.get("meld_pile_layouts") or {}
        ).values():
            for column in (layout or {}).get("columns", []):
                occupied_states = [
                    slot.get("state")
                    for slot in column.get("slots", [])
                    if slot.get("state") != "empty"
                ]
                detected_total += max(
                    int(column.get("visible_slots", 0)),
                    len(occupied_states),
                )
        return max(signal_total, detected_total)

    @staticmethod
    def _unknown_public_slots(perception: dict[str, Any]) -> int:
        unknown = 0
        for pile in (perception.get("discard_piles") or {}).values():
            unknown += max(0, int((pile or {}).get("unknown_count", 0)))
        layouts = perception.get("meld_pile_layouts") or {}
        for layout in layouts.values():
            for column in (layout or {}).get("columns", []):
                occupied = max(0, int(column.get("visible_slots", 0)))
                visible = [
                    tile for tile in column.get("visible_tiles", [])
                    if tile.get("code") and tile.get("code") != "?"
                ]
                if not visible:
                    unknown += occupied
                    continue
                slots = [
                    slot for slot in column.get("slots", [])
                    if slot.get("state") != "empty"
                ]
                if slots and all(slot.get("state") == "face" for slot in slots):
                    unknown += max(0, occupied - len(visible))
        return unknown

    def _start_round(
        self,
        source_key: str,
        *,
        provisional: bool = False,
        trigger: str | None = None,
    ) -> None:
        if self._state["round_id"] is not None:
            self._persist(final=True)
        room_code = self._state.get("room_code")
        room_stage = self._state.get("room_stage")
        self._round_serial += 1
        round_id = (
            time.strftime("%Y%m%d-%H%M%S")
            + f"-{self.target}-{self._round_serial}"
        )
        self._state = self._empty_state()
        self._state.update({
            "room_code": room_code,
            "room_stage": room_stage,
            "round_id": round_id,
            "phase": "active",
            "source_revision": source_key,
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        })
        self._public_candidates.clear()
        self._append_event(
            "round_started",
            source_key,
            provisional=provisional,
            trigger=trigger,
        )

    def _settle(self, source_key: str) -> None:
        if self._state["phase"] == "settled":
            return
        self._state["phase"] = "settled"
        self._append_event("round_settled", source_key)
        self._set_health("settled", ["round is no longer actionable"])

    def _mark_gap(self, reason: str) -> None:
        previous = self._state["health"].get("status")
        self._set_health("video_gap", [reason])
        if previous != "video_gap":
            self._append_event(
                "video_gap",
                str(self._state.get("source_revision")),
                reason=reason,
            )

    def _set_health(self, status: str, reasons: list[str]) -> None:
        self._state["health"].update({
            "status": status,
            "strategy_safe": False,
            "counter_exact": False,
            "reasons": list(reasons),
        })

    def _reconcile(self) -> None:
        hand_counts = Counter(self._state["self_hand"].get("codes") or [])
        public_counts = Counter(self._state.get("public_counts") or {})
        conflicts = {
            code: hand_counts[code] + public_counts[code]
            for code in sorted(set(hand_counts) | set(public_counts))
            if hand_counts[code] + public_counts[code] > DECK_COUNT_PER_KIND
        }
        remaining = {}
        remaining_ranges = {}
        unresolved_groups = [
            group
            for group in (
                self._state.get("public_groups") or {}
            ).values()
            if (
                group.get("same_tile")
                and not group.get("identity")
                and int(group.get("size", 0)) in (3, 4)
            )
        ]
        unresolved_group_slots = sum(
            int(group.get("size", 0))
            for group in unresolved_groups
        )
        overlap_slots = max(
            0, int(self._state.get("public_overlap_slots", 0)),
        )
        generic_unknown_slots = max(
            0,
            int(self._state.get("unknown_public_slots", 0))
            - unresolved_group_slots
            - overlap_slots,
        )
        for tile in ALL_KINDS:
            upper = max(
                0,
                DECK_COUNT_PER_KIND
                - hand_counts[tile.code]
                - public_counts[tile.code],
            )
            possible_unknown = generic_unknown_slots
            public_range = (
                self._state.get("public_count_ranges") or {}
            ).get(tile.code) or {}
            possible_unknown += max(
                0,
                int(public_range.get("max", 0))
                - max(
                    public_counts[tile.code],
                    int(public_range.get("min", 0)),
                ),
            )
            for group in unresolved_groups:
                candidates = set(group.get("candidate_codes") or [])
                if not candidates or tile.code in candidates:
                    possible_unknown += int(group.get("size", 0))
            lower = max(0, upper - possible_unknown)
            remaining[tile.code] = upper
            remaining_ranges[tile.code] = {
                "min": lower,
                "max": upper,
            }
        conservation_ok = not conflicts
        self._state["remaining_counts"] = remaining
        self._state["remaining_ranges"] = remaining_ranges
        self._state["invariants"] = {
            "conservation_ok": conservation_ok,
            "conflicts": conflicts,
            "known_self_tiles": sum(hand_counts.values()),
            "known_public_tiles": sum(public_counts.values()),
        }
        health = self._state["health"]
        if conflicts:
            health.update({
                "status": "conflict",
                "strategy_safe": False,
                "counter_exact": False,
                "reasons": ["tile conservation conflict"],
            })
            return
        if (
            self._state["phase"] == "active"
            and self._state["self_hand"].get("confirmed")
            and health.get("status") == "verified"
        ):
            health["strategy_safe"] = True
        else:
            health["strategy_safe"] = False
        health["counter_exact"] = bool(
            health["strategy_safe"]
            and self._state["unknown_public_slots"] == 0
            and all(
                bounds["min"] == bounds["max"]
                for bounds in remaining_ranges.values()
            )
        )
        health["counter_mode"] = (
            "exact"
            if health["counter_exact"]
            else "known-information-upper-bound"
        )

    def _append_event(
        self,
        event_type: str,
        source_key: str,
        **payload: Any,
    ) -> None:
        event = {
            "index": len(self._state["events"]),
            "type": event_type,
            "source_revision": source_key,
            "observed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            **payload,
        }
        self._state["events"].append(event)

    def _bump_revision(self) -> None:
        self._state["revision"] = int(self._state.get("revision", 0)) + 1

    def _persist(self, *, final: bool = False) -> None:
        target_root = self.root / self.target
        atomic_write_json(target_root / "live.json", self._state)
        round_id = self._state.get("round_id")
        if round_id:
            round_path = target_root / "rounds" / f"{round_id}.json"
            atomic_write_json(round_path, self._state)
            events_path = target_root / "rounds" / f"{round_id}.jsonl"
            events_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = events_path.with_name(
                f"{events_path.name}.{os.getpid()}.tmp",
            )
            temporary.write_text(
                "".join(
                    json.dumps(event, ensure_ascii=False) + "\n"
                    for event in self._state["events"]
                ),
                encoding="utf-8",
            )
            os.replace(temporary, events_path)
        if final:
            self._persist_last_completed(target_root)
