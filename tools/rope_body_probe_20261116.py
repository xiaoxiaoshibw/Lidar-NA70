"""Post-hoc centreline and endpoint exclusion study, not point-level labels."""
from __future__ import annotations
import argparse
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'web'),str(ROOT/'packages/na70_core')]
from backend import decoder

parser=argparse.ArgumentParser()
parser.add_argument('--output',type=Path,required=True)
OUT=parser.parse_args().output
OUT.mkdir(parents=True,exist_ok=False)
far=[json.loads(s) for s in (ROOT/'Plan/evidence/thin-wire/20261116-far-rope-exploration/windows.jsonl').read_text(encoding='utf8').splitlines()]
moving=[json.loads(s) for s in (ROOT/'Plan/evidence/thin-wire/20261116-running-wide-exploration/review-windows.jsonl').read_text(encoding='utf8').splitlines()]
paths=sorted((ROOT/'radar_capture_data/20261116').glob('*/raw/lidar.pcap'))
targets=[far[0],far[1],far[6],moving[0]]
u=np.array([3.05,7.92,1.2],float);u/=np.linalg.norm(u)
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()
manifest={'status':'DEVELOPMENT_NOT_EVALUATED','direction':[3.05,7.92,1.2],
          'bin_width_m':1.0,'endpoint_exclusion_m':.75,'radius_m':.20,
          'inputs':[{'path':str(p),'sha256':sha(p)} for p in [paths[0],paths[1],paths[2],paths[7],paths[8]]],
          'source_sha256':sha(Path(__file__))}
(OUT/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')

def extract_refs(path, refs):
    scan=decoder.scan_pcap(path); pts=np.empty((len(refs),3),np.float32)
    with path.open('rb') as source:
        for i in np.unique(refs[:,0]):
            ix=np.flatnonzero(refs[:,0]==i)
            if not scan.frames[int(i)]['complete']:raise ValueError('incomplete source frame')
            pts[ix]=decoder.decode_frame(path,scan.frames[int(i)],1,source=source)[refs[ix,1],:3]
    return pts

def observed_window(path,first,last):
    scan=decoder.scan_pcap(path); pts=[]
    with path.open('rb') as source:
        for i in range(first,last+1):
            if not scan.frames[i]['complete']:continue
            p=decoder.decode_frame(path,scan.frames[i],1,source=source)[:,:3]
            pts.append(p[np.isfinite(p).all(axis=1)&np.any(p!=0,axis=1)])
    return np.concatenate(pts)

fig,axs=plt.subplots(4,2,figsize=(15,15)); stats=[]
for idx,row in enumerate(targets):
    result=row['result']; refs=np.asarray(result['refs'],int); pts=extract_refs(paths[row['session']-1],refs)
    t=pts@u; lo,hi=np.quantile(t,[.05,.95]); edges=np.arange(lo,hi+1,1.0)
    bins=np.digitize(t,edges)-1
    medians=np.array([np.median(pts[bins==k],axis=0) for k in range(len(edges)-1) if (bins==k).sum()>=3])
    if len(medians)<3:raise ValueError('not enough spatial bins for balanced fit')
    center=medians.mean(axis=0); _,_,vt=np.linalg.svd(medians-center,full_matrices=False); d=vt[0]
    if d@u<0:d=-d
    along=(pts-center)@d; residual=np.linalg.norm(np.cross(pts-center,d),axis=1)
    p05,p95=np.quantile(along,[.05,.95]); keep=(along>=p05+.75)&(along<=p95-.75)&(residual<=.20)
    line_end=np.array([center+(p05+.75)*d,center+(p95-.75)*d]); kept=pts[keep]
    # Fixed target-derived cylinder on same-site no-rope recording; matching
    # ray direction coverage is not guaranteed, so this is not a false alarm rate.
    bg=observed_window(paths[0],row['first_frame'],row['last_frame']); ba=(bg-center)@d; bd=np.linalg.norm(np.cross(bg-center,d),axis=1)
    bg_count=int(((ba>=p05+.75)&(ba<=p95-.75)&(bd<=.20)).sum())
    counts=np.histogram(along,bins=np.arange(np.floor(p05),np.ceil(p95)+1))[0].tolist()
    kept_counts=np.histogram(along[keep],bins=np.arange(np.floor(p05),np.ceil(p95)+1))[0].tolist()
    rec={'session':row['session'],'first_frame':row['first_frame'],'last_frame':row['last_frame'],
         'original_points':len(pts),'interior_candidate_points':int(keep.sum()),'interior_candidate_frames':len(np.unique(refs[keep,0])),
         'before_per_1m':counts,'after_per_1m':kept_counts,'center_m':center.tolist(),
         'interior_endpoints_m':line_end.tolist(),'interior_rms_m':float(np.sqrt(np.mean(residual[keep]**2))) if keep.any() else None,
         'background_same_position_count':bg_count,'warning':'exploratory crop; removed points are not proven to be people; retained points not proven rope'}
    stats.append(rec)
    np.savez_compressed(OUT/f'session{row["session"]}-points.npz',original_points=pts,original_refs=refs,interior_mask=keep)
    ax=axs[idx,0]; ax.scatter(along,residual,s=2,alpha=.4,color='slategray'); ax.scatter(along[keep],residual[keep],s=3,color='darkorange',alpha=.7); ax.axvline(p05+.75,color='red',ls='--');ax.axvline(p95-.75,color='red',ls='--');ax.axhline(.2,color='red',ls='--');ax.set(xlabel='position along balanced line (m)',ylabel='orthogonal distance (m)',title=f'Session {row["session"]}: candidate support / interior retained');ax.grid(alpha=.2)
    ax=axs[idx,1];ax.scatter(pts[:,0],pts[:,1],s=2,color='slategray',alpha=.3);ax.scatter(kept[:,0],kept[:,1],s=3,color='darkorange',alpha=.7);ax.plot(line_end[:,0],line_end[:,1],color='red');ax.set(xlabel='X (m)',ylabel='Y (m)',title=f'Session {row["session"]}: raw XY, grey all / orange interior');ax.set_aspect('equal');ax.grid(alpha=.2)
fig.suptitle('Exploratory spatial crop, not human/rope segmentation or independent truth');fig.tight_layout();fig.savefig(OUT/'interior-comparison.png',dpi=160)
(OUT/'metrics.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps(stats,ensure_ascii=False,indent=2))
