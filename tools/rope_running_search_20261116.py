"""Exploratory wide-ROI line proposals for the 2026-11-16 running recording."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter, uniform_filter
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rope_fixed_probe_20261116 import ROOT, decoder, read_frame

OUT = ROOT / 'Plan/evidence/thin-wire/20261116-running-wide-exploration'
BOUNDS = np.array([[15, 145], [-60, 30], [0, 65]])
DIRECTION = np.array([3.05, 7.92, 1.2]); DIRECTION /= np.linalg.norm(DIRECTION)
AXIS1 = np.cross(DIRECTION, [0., 0., 1.]); AXIS1 /= np.linalg.norm(AXIS1)
AXIS2 = np.cross(DIRECTION, AXIS1)


def proposals(points, refs):
    aa, bb, tt = points @ AXIS1, points @ AXIS2, points @ DIRECTION
    edges1, edges2 = np.arange(0, 160, .25), np.arange(-80, 10, .25)
    hist = np.histogram2d(aa, bb, bins=(edges1, edges2))[0]
    scores = uniform_filter(hist, size=3, mode='constant') * 9
    peaks = np.argwhere((scores == maximum_filter(scores, size=5)) & (scores >= 6))
    peaks = sorted(peaks, key=lambda p: -scores[tuple(p)])[:300]
    result = []
    for i, j in peaks:
        a = (edges1[i] + edges1[i + 1]) / 2; b = (edges2[j] + edges2[j + 1]) / 2
        mask = np.hypot(aa-a, bb-b) <= .32
        if mask.sum() < 8: continue
        ids = np.flatnonzero(mask); t = tt[ids]; p = points[ids]
        # Avoid counting multiple people / disconnected structures as a long line.
        best = None
        for start in np.arange(t.min(), t.max(), 2.):
            sel = (t >= start) & (t < start + 11.)
            if sel.sum() < 8: continue
            bins = np.unique(np.floor(t[sel] - start)).size
            if bins < 4 or np.unique(refs[ids[sel], 0]).size < 2: continue
            value = (bins, sel.sum())
            if best is None or value > best[0]: best = (value, sel)
        if best is None: continue
        ids = ids[best[1]]; p = points[ids]; center = p.mean(axis=0)
        _, _, vt = np.linalg.svd(p - center, full_matrices=False); axis = vt[0]
        if abs(axis @ DIRECTION) < .8: continue
        t = (p - center) @ axis; ends = [center + np.quantile(t, q) * axis for q in (.05, .95)]
        residual = np.linalg.norm(np.cross(p-center, axis), axis=1)
        result.append(dict(center_m=center.tolist(), endpoints_m=np.array(ends).tolist(), range_m=float(np.linalg.norm(center)),
                           n=len(p), bins=best[0][0], rms_m=float(np.sqrt(np.mean(residual**2))), refs=refs[ids].tolist()))
    return sorted(result,key=lambda p:(-p['bins'],-p['n']))[:20]


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    paths = sorted((ROOT/'radar_capture_data/20261116').glob('*/raw/lidar.pcap'))
    background, moving = paths[0], paths[-1]
    scans = [decoder.scan_pcap(p) for p in (background, moving)]
    with background.open('rb') as f:
        bg = np.concatenate([read_frame(background, scans[0], i, f, BOUNDS)[0] for i in range(0,300,2)])
    tree = cKDTree(bg)
    metadata = {'background': str(background), 'input': str(moving), 'bounds': BOUNDS.tolist(),
                'background_frames': '0:300:2', 'ground_plane_diagnostic': [0.39694425, 0.02070543, -2.67381324],
                'background_radius_m': 0.25, 'window_frames': 10, 'status':'DIAGNOSTIC_NOT_IDENTITY'}
    (OUT/'manifest.json').write_text(json.dumps(metadata,indent=2),encoding='utf8')
    with (OUT/'windows.jsonl').open('w',encoding='utf8') as output:
        for session,path,scan,start in [(1,background,scans[0],300),(9,moving,scans[1],0)]:
            with path.open('rb') as f:
                for begin in range(start,len(scan.frames)-9,10):
                    pts=[]; refs=[]
                    for frame in range(begin,begin+10):
                        if not scan.frames[frame]['complete']: continue
                        p,ids=read_frame(path,scan,frame,f,BOUNDS); pts.append(p); refs.append(np.column_stack((np.full(len(ids),frame),ids)))
                    if not pts: continue
                    pts=np.concatenate(pts); refs=np.concatenate(refs)
                    d,_=tree.query(pts,workers=-1); height=pts[:,2] - (.39694425*pts[:,0]+.02070543*pts[:,1]-2.67381324)
                    good=(d>.25)&(height>.2)&(height<3.)
                    cand=proposals(pts[good],refs[good])
                    row={'session':session,'first_frame':begin,'last_frame':begin+9,'start_capture_s':scan.frames[begin]['time'],
                         'end_capture_s':scan.frames[begin+9]['time'],'foreground':int(good.sum()),'proposals':cand}
                    output.write(json.dumps(row)+'\n'); output.flush()
                    print(session,begin,[(round(c['range_m'],1),c['bins'],c['n']) for c in cand[:3]],flush=True)


if __name__ == '__main__': main()
