"""Contract tests for M0 playground wire configuration YAML and validation."""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from na70_core.wire.config import (
    DEFAULT_PLAYGROUND_WIRE_CONFIG_PATH,
    PlaygroundWireConfig,
    SCHEMA_VERSION_PLAYGROUND_CONFIG,
    load_playground_wire_config,
    playground_config_sha256,
    validate_playground_wire_config_dict,
)


def test_default_playground_config_loads_and_hashes_deterministically():
    assert DEFAULT_PLAYGROUND_WIRE_CONFIG_PATH.is_file()
    cfg1 = load_playground_wire_config()
    cfg2 = load_playground_wire_config()
    assert isinstance(cfg1, PlaygroundWireConfig)
    assert cfg1.schema_version == SCHEMA_VERSION_PLAYGROUND_CONFIG
    assert cfg1 == cfg2
    h1 = playground_config_sha256(cfg1)
    h2 = cfg2.sha256()
    assert len(h1) == 64
    assert h1 == h2


def test_playground_config_overrides_change_hash(tmp_path: Path):
    base = load_playground_wire_config()
    overridden = load_playground_wire_config(
        overrides={"tracking": {"max_direct_age_frames": 8}, "background": {"bootstrap_frames": 30}}
    )
    assert overridden.tracking.max_direct_age_frames == 8
    assert overridden.background.bootstrap_frames == 30
    assert overridden.sha256() != base.sha256()

    custom = tmp_path / "custom.yaml"
    custom.write_text(json.dumps(overridden.to_dict(), indent=2), encoding="utf-8")
    reloaded = load_playground_wire_config(custom)
    assert reloaded == overridden
    assert reloaded.sha256() == overridden.sha256()


@pytest.mark.parametrize(
    "bad_payload",
    [
        {"schema_version": "wrong-schema"},
        {"unknown_section": {}},
        {"background": {"unknown_key": 1}},
        {"background": {"voxel_size_m": float("nan")}},
        {"background": {"voxel_size_m": float("inf")}},
        {"background": {"voxel_size_m": -0.1}},
        {"background": {"voxel_size_m": True}},
        {"background": {"min_range_m": 100.0, "max_range_m": 50.0}},
        {"ground": {"min_normal_z": 1.5}},
        {"ground": {"range_bounds_m": [50.0, 20.0]}},
        {"proposal": {"enable_hough": False, "enable_pca": False}},
        {"proposal": {"range_layers_m": []}},
        {"proposal": {"max_vertical_cos": float("nan")}},
        {"support": {"min_span_m": 5.0, "acquire_min_span_m": 2.0}},
        {"tracking": {"max_direct_age_frames": 0}},
        {"tracking": {"max_assoc_angle_deg": 120.0}},
        {"window": {"min_frames": 12, "max_frames": 8}},
    ],
)
def test_playground_config_rejects_invalid_and_nonfinite(bad_payload):
    with pytest.raises(ValueError):
        validate_playground_wire_config_dict(bad_payload)
