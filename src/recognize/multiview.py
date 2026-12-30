"""Fuse the four synchronized player views into strategy-safe public facts."""
from __future__ import annotations

from typing import Any


# Clockwise table order observed from every synchronized player view. Device
# numbering is not the seating order: V1-4 sees V1-6/V1-7/V1-5 at
# left/top/right respectively.
DEVICE_ORDER = ("V1-4", "V1-6", "V1-7", "V1-5")
RELATIVE_SEATS = ("self", "left", "top", "right")
TRIPLET_DANGER_TYPES = {
    "kan",
    "kan_or_wei",
    "wei",
    "peng",
    "triplet_occluded",
    "triplet_unknown",
}


def relative_device_map(viewer: str) -> dict[str, str]:
    """Map a viewer's self/left/top/right seats to physical devices."""
    index = DEVICE_ORDER.index(viewer)
    return {
        seat: DEVICE_ORDER[(index + offset) % len(DEVICE_ORDER)]
        for offset, seat in enumerate(RELATIVE_SEATS)
    }


def _best_identity(column: dict[str, Any]) -> dict[str, Any] | None:
    visible = [
        tile for tile in column.get("visible_tiles", [])
        if tile.get("code") and tile.get("code") != "?"
    ]
    if not visible:
        return None
    return max(visible, key=lambda tile: float(tile.get("confidence", 0.0)))


def _self_groups(snapshot: dict[str, Any]) -> list[dict[str, Any]]:
    layout = snapshot.get("meld_pile_layouts", {}).get("self", {})
    groups = []
    for index, column in enumerate(layout.get("columns", [])):
        identity = _best_identity(column)
        groups.append({
            "index": index,
            "type_hint": column.get("type_hint", "group_unknown"),
            "visible_slots": column.get("visible_slots", 0),
            "code": identity.get("code") if identity else None,
            "confidence": (
                round(float(identity.get("confidence", 0.0)), 2)
                if identity else 0.0
            ),
        })
    return groups


def fuse_multiview_snapshots(
    snapshots: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Cross-fill hidden opponent group identities from each player's own view."""
    single = len(snapshots) == 1
    order = tuple(snapshots) if single else DEVICE_ORDER
    player_groups = {
        device: _self_groups(snapshot)
        for device, snapshot in snapshots.items()
        if device in order
    }
    viewers = {}
    for viewer, snapshot in snapshots.items():
        if viewer not in order:
            continue
        device_map = (
            {"self": viewer, "left": "left", "top": "top", "right": "right"}
            if single else relative_device_map(viewer)
        )
        local_layouts = snapshot.get("meld_pile_layouts", {})
        opponents = {}
        danger_codes = set()
        for seat in ("left", "top", "right"):
            player_device = device_map[seat]
            local_columns = local_layouts.get(seat, {}).get("columns", [])
            source_groups = player_groups.get(player_device, [])
            groups = []
            for index in range(max(len(local_columns), len(source_groups))):
                local = local_columns[index] if index < len(local_columns) else {}
                source = source_groups[index] if index < len(source_groups) else {}
                local_identity = _best_identity(local)
                code = source.get("code") or (
                    local_identity.get("code") if local_identity else None
                )
                confidence = source.get("confidence", 0.0) or (
                    float(local_identity.get("confidence", 0.0))
                    if local_identity else 0.0
                )
                type_hint = local.get("type_hint") or source.get(
                    "type_hint", "group_unknown"
                )
                group = {
                    "index": index,
                    "type_hint": type_hint,
                    "visible_slots": local.get(
                        "visible_slots", source.get("visible_slots", 0)
                    ),
                    "code": code,
                    "confidence": round(float(confidence), 2),
                    "identity_source": (
                        "player_self_view"
                        if source.get("code")
                        else "viewer_public_view"
                        if local_identity
                        else "unknown"
                    ),
                }
                groups.append(group)
                if code and type_hint in TRIPLET_DANGER_TYPES:
                    danger_codes.add(code)
            opponents[seat] = {
                "device": player_device,
                "group_count": len(groups),
                "groups": groups,
            }
        viewers[viewer] = {
            "seat_devices": device_map,
            "opponents": opponents,
            "pao_danger_tiles": sorted(danger_codes),
            "high_threat_seats": [
                seat for seat, data in opponents.items()
                if data["group_count"] >= 3
            ],
        }
    return {
        "schema": "mayou.multiview.v1",
        "device_order": list(order),
        "players": {
            device: {"self_groups": groups}
            for device, groups in player_groups.items()
        },
        "viewers": viewers,
    }
