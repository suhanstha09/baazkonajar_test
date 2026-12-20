"""Stage 1 config tests: defaults, merge, validation, YAML/JSON loading."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from vms_vision.config import (
    DEFAULT_CONFIG,
    ConfigError,
    load_config,
    parse_config,
)


def base_config():
    return copy.deepcopy(DEFAULT_CONFIG)


def test_defaults_parse_and_are_immutable():
    config = parse_config(base_config())
    assert config.version == 1
    assert config.queues.frame_maxsize == 2
    assert config.gpu.vram_budget_mb < config.gpu.vram_warn_mb <= config.gpu.vram_hard_mb
    assert config.cameras.defaults.detection_fps == 5.0
    assert config.retention.categories


def test_nested_override_merges_without_losing_defaults():
    data = base_config()
    data["queues"]["frame_maxsize"] = 1
    data["gpu"]["batch_size"] = 4
    config = parse_config(data)
    assert config.queues.frame_maxsize == 1
    assert config.queues.ocr_maxsize == 64
    assert config.gpu.batch_size == 4
    assert config.gpu.vram_budget_mb == 5120


def test_unknown_key_is_rejected():
    data = base_config()
    data["queues"]["bogus"] = 3
    with pytest.raises(ConfigError, match="unknown key"):
        parse_config(data)


def test_invalid_queue_size_is_rejected():
    data = base_config()
    data["queues"]["ocr_maxsize"] = 0
    with pytest.raises(ConfigError, match="queues.ocr_maxsize"):
        parse_config(data)


def test_frame_queue_must_stay_tiny():
    data = base_config()
    data["queues"]["frame_maxsize"] = 9
    with pytest.raises(ConfigError, match="frame_maxsize"):
        parse_config(data)


def test_vram_order_is_enforced():
    data = base_config()
    data["gpu"]["vram_budget_mb"] = 7000
    data["gpu"]["vram_warn_mb"] = 6144
    with pytest.raises(ConfigError, match="vram_budget_mb"):
        parse_config(data)


def test_retention_emergency_must_not_exceed_minimum():
    data = base_config()
    data["retention"]["emergency_free_gb"] = 100
    data["retention"]["min_free_gb"] = 50
    with pytest.raises(ConfigError, match="emergency_free_gb"):
        parse_config(data)


def test_camera_settings_merge_defaults_and_overrides():
    data = base_config()
    data["cameras"]["overrides"]["cam1"] = {"detection_fps": 8.0, "source": "main"}
    config = parse_config(data)
    cam1 = config.camera_settings("cam1")
    cam2 = config.camera_settings("cam2")
    assert cam1["detection_fps"] == 8.0
    assert cam1["source"] == "main"
    assert cam1["plate_source"] == "main"
    assert cam2["detection_fps"] == 5.0
    assert cam2["source"] == "sub"
    assert config.is_camera_enabled("cam2") is True


def test_camera_override_can_disable_camera():
    data = base_config()
    data["cameras"]["overrides"]["cam1"] = {"enabled": False}
    config = parse_config(data)
    assert config.is_camera_enabled("cam1") is False


def test_zones_are_parsed_and_validated():
    data = base_config()
    data["zones"]["cameras"]["cam1"] = [
        {
            "name": "road",
            "points": [[0.0, 0.5], [1.0, 0.5], [1.0, 1.0], [0.0, 1.0]],
            "labels": ["car", "truck"],
        }
    ]
    config = parse_config(data)
    zones = config.zones.cameras["cam1"]
    assert len(zones) == 1
    assert zones[0].name == "road"
    assert zones[0].labels == ("car", "truck")


def test_zero_area_polygon_is_rejected():
    data = base_config()
    data["zones"]["cameras"]["cam1"] = [
        {
            "name": "line",
            "points": [[0.0, 0.0], [0.5, 0.5], [1.0, 1.0]],
            "labels": [],
        }
    ]
    with pytest.raises(ConfigError, match="zero area"):
        parse_config(data)


def test_unknown_zone_label_is_rejected():
    data = base_config()
    data["zones"]["cameras"]["cam1"] = [
        {
            "name": "road",
            "points": [[0.0, 0.5], [1.0, 0.5], [1.0, 1.0]],
            "labels": ["dog"],
        }
    ]
    with pytest.raises(ConfigError, match="unknown label"):
        parse_config(data)


def test_custom_retention_category_requires_path():
    data = base_config()
    data["retention"]["categories"]["scratch"] = {"max_gb": 1.0, "ttl_hours": 1.0}
    with pytest.raises(ConfigError, match="scratch.path"):
        parse_config(data)


def test_ratio_triplet_must_sum_to_one():
    data = base_config()
    data["dataset"]["split_ratios"] = [0.8, 0.15, 0.15]
    with pytest.raises(ConfigError, match="sum to 1.0"):
        parse_config(data)


def test_json_config_loads(tmp_path):
    path = tmp_path / "vision.json"
    path.write_text(json.dumps(base_config()), encoding="utf-8")
    config = load_config(path)
    assert config.source_path == str(path)
    assert config.queues.frame_maxsize == 2


def test_yaml_config_loads(tmp_path):
    yaml = pytest.importorskip("yaml")
    path = tmp_path / "vision.yaml"
    path.write_text(yaml.safe_dump(base_config()), encoding="utf-8")
    config = load_config(path)
    assert config.queues.frame_maxsize == 2


def test_missing_config_file_is_clear(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "missing.yaml")


def test_config_hash_is_stable_and_changes_with_content():
    first = parse_config(base_config())
    second = parse_config(base_config())
    assert first.sha256() == second.sha256()

    changed = base_config()
    changed["queues"]["frame_maxsize"] = 1
    assert parse_config(changed).sha256() != first.sha256()


def test_example_config_file_validates_with_overrides():
    root = Path(__file__).resolve().parents[1]
    config = load_config(root / "config" / "vision.example.yaml")
    assert config.queues.frame_maxsize == 2
    assert config.gpu.vram_budget_mb == 5120
    cam = config.camera_settings("hik_05_cam_192_168_1_64")
    assert cam["detection_fps"] == 8.0
    assert cam["source"] == "sub"
    assert cam["plate_source"] == "main"
