"""SYNTHETIC stop/turn segmentation and geometry checks."""
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('step_scan', ROOT/'tools/reconstruct_na70_step_scan.py')
step = importlib.util.module_from_spec(spec)
spec.loader.exec_module(step)


def test_synthetic_dwell_excludes_turn_and_rejects_bad_time():
    cfg = json.loads((ROOT/'tools/lio/step_scan.yaml').read_text())
    t = np.arange(0, 20, .01)
    yaw = np.clip((t-8)*15, 0, 30)+t*.04
    q = Rotation.from_euler('z', yaw[:, None], degrees=True).as_quat()[:, [3, 0, 1, 2]]
    result = step.dwells(t, q, cfg)
    assert len(result) == 2
    assert result[0]['end_s'] < 8 and result[1]['start_s'] > 10
    assert result[1]['yaw_deg']-result[0]['yaw_deg'] == pytest.approx(30, abs=1)
    normal = np.array([-.36, -.02, .93]); normal /= np.linalg.norm(normal)
    rotation = step.leveling(normal)
    assert np.allclose(rotation@normal, [0, 0, 1])
    assert np.linalg.det(rotation) == pytest.approx(1)
    with pytest.raises(ValueError, match='timeline'):
        step.dwells(t[::-1], q, cfg)


def test_synthetic_imu_quaternion_recovers_fixed_point_with_roll_pitch_yaw():
    sys.path.insert(0, str(ROOT/'tools'))
    from build_na70_imu_rotation_map import imu_trajectory, assumed_mount
    from na70_core.scene import transform_points
    rotations = Rotation.from_euler('ZYX', [[0,0,0], [30,5,10]], degrees=True)
    quats = rotations.as_quat()[:, [3,0,1,2]]
    rows = [dict(t_unix=0., quaternion=quats[0], segment=0),
            dict(t_unix=0., quaternion=-quats[0], segment=0),
            dict(t_unix=.05, quaternion=quats[1], segment=0)]
    trajectory = imu_trajectory(rows, 0)
    assert len(trajectory.times) == 2
    mount = assumed_mount(dict(quaternion_wxyz=quats[0], yaw_deg=0,
                               dominant_plane=[0,0,1,2]))
    world = np.array([15.,2.,3.])
    local = np.stack([r.inv().apply(world) for r in rotations])
    recovered, _, valid, _ = transform_points(local, [0,.05], trajectory,
                                             T_imu_lidar=mount, max_gap_s=.1)
    assert valid.all()
    assert np.allclose(recovered, world)


def test_comparison_pose_reader_preserves_order_and_rejects_rewind(tmp_path):
    sys.path.insert(0, str(ROOT/'tools'))
    from render_na70_method_comparison import read_trajectory
    path = tmp_path/'poses.csv'
    path.write_text('t_s,x,y,z,qx,qy,qz,qw\n1,0,0,0,0,0,0,1\n'
                    '1,9,9,9,0,0,0,1\n2,1,0,0,0,0,0,1\n')
    trajectory = read_trajectory(path, 'imu')
    assert trajectory.times.tolist() == [1,2]
    assert trajectory.positions.tolist() == [[0,0,0],[1,0,0]]
    path.write_text('t_s,x,y,z,qx,qy,qz,qw\n2,0,0,0,0,0,0,1\n1,1,0,0,0,0,0,1\n')
    with pytest.raises(ValueError, match='rewind'):
        read_trajectory(path, 'imu')
