"""Fit candidate ground on no-rope training frames, assess later frames."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'web'), str(ROOT / 'packages/na70_core')]
from backend import decoder

pcap = sorted((ROOT/'radar_capture_data/20261116').glob('*/raw/lidar.pcap'))[0]
scan = decoder.scan_pcap(pcap)
out = ROOT/'Plan/evidence/thin-wire/20261116-rope-ground-plane'
out.mkdir(parents=True, exist_ok=False)

def load(indices):
    batches=[]
    with pcap.open('rb') as f:
        for i in indices:
            if not scan.frames[i]['complete']: continue
            p=decoder.decode_frame(pcap,scan.frames[i],1,source=f)[:,:3]
            m=(p[:,0]>20)&(p[:,0]<100)&(p[:,1]>-36)&(p[:,1]<4)&(p[:,2]-.34*p[:,0]>-5)&(p[:,2]-.34*p[:,0]<2)
            batches.append(p[m])
    return np.concatenate(batches).astype(float)

rng=np.random.default_rng(700)
points=load(range(0,300,2))
sample=points[rng.choice(len(points),min(25000,len(points)),replace=False)]
best=(0,None)
for _ in range(250):
    a,b,c=sample[rng.choice(len(sample),3,replace=False)]; n=np.cross(b-a,c-a); norm=np.linalg.norm(n)
    if norm<1e-6: continue
    n/=norm
    if n[2]<0:n=-n
    if n[2]<.75:continue
    d=-n@a; count=int((np.abs(sample@n+d)<.13).sum())
    if count>best[0]:best=(count,(n,d))
n,d=best[1]; q=sample[np.abs(sample@n+d)<.13]; center=q.mean(0)
_,_,vt=np.linalg.svd(q-center,full_matrices=False); n=vt[-1]
if n[2]<0:n=-n
d=-n@center
check=load(range(350,600,2)); summary=[]
for lo in range(20,100,10):
    p=check[(check[:,0]>=lo)&(check[:,0]<lo+10)]; residual=np.abs(p@n+d); inliers=residual<.13
    summary.append({'x_min_m':lo,'points':len(p),'inliers':int(inliers.sum()),'inlier_fraction':float(inliers.mean()),'median_abs_residual_m':float(np.median(residual))})
ends={'session2':[[27.33,-10.40,9.27],[30.32,-2.53,10.56]],'session3':[[35.28,-12.84,12.74],[38.39,-4.87,13.85]]}
result={'normal':n.tolist(),'offset_m':float(d),'training_frames':'0–299 stride 2','training_sample_n':len(sample),'training_inliers_n':int((np.abs(sample@n+d)<.13).sum()),'validation_frames':'350–599 stride 2','validation_by_x':summary,'user_marked_endpoints_signed_normal_distance_m':{k:(np.asarray(v)@n+d).tolist() for k,v in ends.items()},'threshold_m':.13,'input_sha256':hashlib.sha256(pcap.read_bytes()).hexdigest(),'warning':'coarse preselection; plane not independently calibrated or confirmed ground; no gravitational frame'}
(out/'ground.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf8')
print(json.dumps(result,indent=2,ensure_ascii=False))
