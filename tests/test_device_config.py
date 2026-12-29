import json

import pytest

from tools.adb.device_config import DEVICE_NAMES, load_devices


def test_device_config_loads_all_four_named_endpoints(tmp_path):
    path = tmp_path / "devices.json"
    expected = {
        name: f"127.0.0.1:{61000 + index}"
        for index, name in enumerate(DEVICE_NAMES)
    }
    path.write_text(json.dumps({"devices": expected}), encoding="utf-8")

    assert load_devices(path) == expected


def test_device_config_rejects_partial_mapping(tmp_path):
    path = tmp_path / "devices.json"
    path.write_text(
        json.dumps({"devices": {"V1-4": "127.0.0.1:61000"}}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        load_devices(path)
