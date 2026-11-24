"""Create post-hoc interior-line candidates from previously saved source refs.

This is a guided inspection layer, not person classification or online tracking.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'web'), str(ROOT / 'packages/na70_core')]
from backend import decoder


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''): h.update(chunk)
    return h.hexdigest()


def filter_interior(points, refs, cfg):
    """Uniform spatial-bin weighting; never fill unsupported parts of the line."""
    if len(points) < cfg['min_points'] or not np.isfinite(points).all():
        return None, 'INSUFFICIENT_CANDIDATE_POINTS'
    direction = np.asarray(cfg['direction'], float); direction /= np.linalg.norm(direction)
    along = points @ direction
    lo, hi = np.quantile(along, [.05, .95])
    if hi - lo < cfg['min_original_span_m']: return None, 'ORIGINAL_SPAN_TOO_SHORT'
    edges = np.arange(lo, hi + cfg['bin_m'], cfg['bin_m'])
    bins = np.digitize(along, edges) - 1
    medians = np.array([np.median(points[bins == k], axis=0) for k in range(len(edges) - 1)
                        if (bins == k).sum() >= cfg['min_bin_points']])
    if len(medians) < 3: return None, 'INSUFFICIENT_SPATIAL_BINS'
    center = medians.mean(axis=0)
    _, _, vt = np.linalg.svd(medians - center, full_matrices=False)
    fit = vt[0]
    if fit @ direction < 0: fit = -fit
    if fit @ direction < cfg['min_direction_cos']: return None, 'DIRECTION_MISMATCH'
    coord = (points - center) @ fit
    residual = np.linalg.norm(np.cross(points - center, fit), axis=1)
    left, right = np.quantile(coord, [.05, .95])
    keep = ((coord >= left + cfg['trim_m']) & (coord <= right - cfg['trim_m']) &
            (residual <= cfg['radius_m']))
    p, r, c = points[keep], refs[keep], coord[keep]
    if len(p) < cfg['min_points']: return None, 'INSUFFICIENT_INTERIOR_POINTS'
    frames = len(np.unique(r[:, 0]))
    if frames < cfg['min_frames']: return None, 'INSUFFICIENT_SOURCE_FRAMES'
    q0, q1 = np.quantile(c, [.05, .95]); span = q1 - q0
    if span < cfg['min_interior_span_m']: return None, 'INTERIOR_SPAN_TOO_SHORT'
    c_sorted = np.sort(c[(c >= q0) & (c <= q1)])
    gap = float(np.max(np.diff(c_sorted))) if len(c_sorted) > 1 else float('inf')
    occupied = len(np.unique(np.floor((c - q0) / cfg['bin_m']).astype(int)))
    if occupied < 3 or gap > cfg['max_gap_m']: return None, 'INSUFFICIENT_INTERIOR_COVERAGE'
    endpoints = [center + q0 * fit, center + q1 * fit]
    center_line = center + (q0 + q1) * .5 * fit
    return {'status':'INTERIOR_LINE_CANDIDATE', 'points':len(p), 'frames':frames,
            'center_m':center_line.tolist(), 'endpoints_m':[x.tolist() for x in endpoints],
            'mean_range_m':float(np.linalg.norm(center_line)), 'span_m':float(span),
            'rms_m':float(np.sqrt(np.mean(residual[keep] ** 2))), 'max_gap_m':gap,
            'occupied_bins':occupied, 'refs':r.tolist()}, None


def main():
    p=argparse.ArgumentParser(); p.add_argument('--output',type=Path,required=True); args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    far=ROOT/'Plan/evidence/thin-wire/20261116-far-rope-exploration/windows.jsonl'
    moving=ROOT/'Plan/evidence/thin-wire/20261116-running-wide-exploration/review-windows.jsonl'
    rows=[json.loads(line) for path in (far,moving) for line in path.read_text(encoding='utf8').splitlines() if line]
    paths=sorted((ROOT/'radar_capture_data/20261116').glob('*/raw/lidar.pcap'))
    cfg={'direction':[3.05,7.92,1.2], 'bin_m':1., 'min_bin_points':3, 'trim_m':.75, 'radius_m':.20,
         'min_points':10,'min_frames':2,'min_original_span_m':3.,'min_interior_span_m':1.5,
         'min_direction_cos':.8,'max_gap_m':2.}
    scans={i:decoder.scan_pcap(paths[i-1]) for i in sorted({r['session'] for r in rows})}
    with (args.output/'windows.jsonl').open('w',encoding='utf8') as output:
        for row in rows:
            candidate=row.get('result'); result=None; reason='NO_ORIGINAL_CANDIDATE'
            if candidate:
                refs=np.asarray(candidate['refs'],np.int64)
                points=np.empty((len(refs),3),np.float32); scan=scans[row['session']]
                with paths[row['session']-1].open('rb') as source:
                    for frame in np.unique(refs[:,0]):
                        indices=np.flatnonzero(refs[:,0]==frame)
                        if frame < row['first_frame'] or frame > row['last_frame'] or not scan.frames[int(frame)]['complete']:
                            raise ValueError('source ref not in valid window')
                        decoded=decoder.decode_frame(paths[row['session']-1],scan.frames[int(frame)],1,source=source)
                        if np.any(refs[indices,1]<0) or np.any(refs[indices,1]>=len(decoded)): raise ValueError('invalid point index')
                        points[indices]=decoded[refs[indices,1],:3]
                result,reason=filter_interior(points,refs,cfg)
            out={k:row[k] for k in ('session','first_frame','last_frame','start_capture_s','end_capture_s')}
            out.update({'status':'INTERIOR_LINE_CANDIDATE' if result else 'UNKNOWN', 'reason':reason,'result':result,
                        'limitations':'post-hoc guided candidate, endpoints trimmed, not confirmed rope or person segmentation'})
            output.write(json.dumps(out,ensure_ascii=False)+'\n')
    (args.output/'manifest.json').write_text(json.dumps({'status':'DEVELOPMENT_NOT_EVALUATED',
        'config':cfg,'source_hash':sha(Path(__file__)), 'input_results':[{'path':str(x),'sha256':sha(x)} for x in (far,moving)],
        'captures':[{'path':str(x),'sha256':sha(x)} for x in paths],
        'note':'guided source inputs; not a live detector; removed endpoints may contain real rope'},ensure_ascii=False,indent=2),encoding='utf8')


if __name__=='__main__': main()
