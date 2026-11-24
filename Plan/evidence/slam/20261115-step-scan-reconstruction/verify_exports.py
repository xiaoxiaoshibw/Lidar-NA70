"""Read back the exports and verify real decoded source correspondence."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

OUTPUT = Path(__file__).resolve().parent
ROOT = OUTPUT.parents[3]
sys.path.insert(0, str(ROOT/'tools'))
import reconstruct_na70_step_scan as step
from backend import decoder

items = json.loads((OUTPUT/'submaps.json').read_text())
sessions = json.loads((OUTPUT/'inputs.json').read_text())
scans = {}
for session_index, session in enumerate(sessions):
    path = Path(session['directory'])/'raw/lidar.pcap'
    scans[session_index] = (path, decoder.scan_pcap(path))
results = []
for name in ('B_dwell_yaw', 'D_last_sweep'):
    archive = np.load(OUTPUT/f'{name}.npz')
    points, refs, dwell = archive['points'], archive['refs'], archive['dwell']
    with (OUTPUT/f'{name}.ply').open('rb') as f:
        header = b''
        while not header.endswith(b'end_header\n'):
            line = f.readline()
            assert line, 'truncated PLY header'
            header += line
    assert f'element vertex {len(points)}\n'.encode() in header
    assert (OUTPUT/f'{name}.ply').stat().st_size == len(header)+29*len(points)
    assert np.isfinite(points).all()
    error = 0.0
    for index in np.linspace(0, len(points)-1, 60, dtype=int):
        session_index, frame_index, point_index = refs[index]
        path, scan = scans[int(session_index)]
        raw = decoder.decode_frame(path, scan.frames[int(frame_index)])[int(point_index)]
        item = items[int(dwell[index])]
        rotation = Rotation.from_euler('z', item['yaw_deg']-items[0]['yaw_deg'], degrees=True).as_matrix() @ step.leveling(item['dominant_plane'][:3])
        expected = raw[:3]@rotation.T
        error = max(error, float(np.linalg.norm(expected-points[index, :3])))
        assert raw[3] == points[index, 3]
    assert error < 0.0001
    results.append(dict(file=f'{name}.ply', points=len(points), source_samples_checked=60,
                        max_roundtrip_coordinate_error_m=error, ply_size_and_count_valid=True))
step.save_json(OUTPUT/'export_validation.json', dict(status='PASS', checks=results,
    note='Numerical/export/source consistency only; does not validate scene accuracy.'))
print(json.dumps(results))
