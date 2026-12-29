from src.recognize.multiview import (
    fuse_multiview_snapshots,
    relative_device_map,
)


def _snapshot(self_columns=None, **seat_columns):
    layouts = {
        seat: {"columns": seat_columns.get(seat, [])}
        for seat in ("left", "top", "right")
    }
    layouts["self"] = {"columns": self_columns or []}
    return {"meld_pile_layouts": layouts}


def test_relative_device_map_matches_observed_table_order():
    assert relative_device_map("V1-4") == {
        "self": "V1-4",
        "left": "V1-6",
        "top": "V1-7",
        "right": "V1-5",
    }
    assert relative_device_map("V1-5") == {
        "self": "V1-5",
        "left": "V1-4",
        "top": "V1-6",
        "right": "V1-7",
    }
    assert relative_device_map("V1-6") == {
        "self": "V1-6",
        "left": "V1-7",
        "top": "V1-5",
        "right": "V1-4",
    }
    assert relative_device_map("V1-7") == {
        "self": "V1-7",
        "left": "V1-5",
        "top": "V1-4",
        "right": "V1-6",
    }


def test_hidden_opponent_group_uses_identity_from_player_self_view():
    snapshots = {
        "V1-4": _snapshot(
            left=[{
                "type_hint": "kan",
                "visible_slots": 3,
                "visible_tiles": [],
            }],
        ),
        "V1-6": _snapshot(self_columns=[{
            "type_hint": "kan_or_wei",
            "visible_slots": 3,
            "visible_tiles": [{"code": "L5", "confidence": 0.82}],
        }]),
        "V1-5": _snapshot(),
        "V1-7": _snapshot(),
    }

    fused = fuse_multiview_snapshots(snapshots)
    group = fused["viewers"]["V1-4"]["opponents"]["left"]["groups"][0]

    assert group["type_hint"] == "kan"
    assert group["code"] == "L5"
    assert group["identity_source"] == "player_self_view"
    assert fused["viewers"]["V1-4"]["pao_danger_tiles"] == ["L5"]
