"""Contract tests for tools/run_full_software_gate.py honest SKIPPED vs PASS accounting."""
from __future__ import annotations

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import run_full_software_gate as gate  # noqa: E402


def test_gate_missing_pcaps_marked_skipped_never_counted_as_pass(monkeypatch, tmp_path):
    """Missing local PCAPs must yield status='SKIPPED' and passed=False (never false PASS)."""
    monkeypatch.setattr(gate, "ROOT", tmp_path)
    res = gate._gate_ground_and_local_pcaps(profile="release", baseline_path=tmp_path / "none.json")
    assert res["status"] == "SKIPPED"
    assert res["passed"] is False
    assert res["local_pcap_regression_status"] == "SKIPPED_NO_LOCAL_PCAP"
    assert len(res["missing_pcaps"]) == 3


def test_gate_missing_native_lib_marked_skipped_never_counted_as_pass(monkeypatch, tmp_path):
    """Missing native shared library must yield status='SKIPPED' and passed=False."""
    import na70_core.native_accel as native_accel

    monkeypatch.setattr(native_accel, "default_native_lib_path", lambda: tmp_path / "missing_lib.dll")
    res = gate._gate_native_and_ros2_bench()
    assert res["status"] == "SKIPPED"
    assert res["passed"] is False
    assert res["skip_reason"] == "SKIPPED_NO_NATIVE_LIB"
