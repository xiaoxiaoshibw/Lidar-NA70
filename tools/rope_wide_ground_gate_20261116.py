"""Offline wide-ROI ranking probe; direction/ground prior and data-derived comparisons."""
import json
import sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import uniform_filter, maximum_filter

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'web'), str(ROOT / 'packages/na70_core')]
from backend import decoder

paths = sorted((ROOT/'radar_capture_data/20261116').glob('*/raw/lidar.pcap'))
scans = [decoder.scan_pcap(p) for p in paths]
out = ROOT/'Plan/evidence/thin-wire/20261116-wide-rope-ground-gate'
out.mkdir(parents=True, exist_ok=False)
u=np.array([3.05,7.92,1.2]); u/=np.linalg.norm(u)
v=np.cross(u,[0,0,1]); v/=np.linalg.norm(v); w=np.cross(u,v)

def getpts(si,start,n,step=1):
    pts=[]; refs=[]
    with paths[si].open('rb') as f:
        for i in range(start,min(start+n,len(scans[si].frames)),step):
            if not scans[si].frames[i]['complete']: continue
            p=decoder.decode_frame(paths[si],scans[si].frames[i],1,source=f)[:,:3]
            m=(p[:,0]>20)&(p[:,0]<100)&(p[:,1]>-36)&(p[:,1]<4)&(p[:,2]-.34*p[:,0]>-1.5)&(p[:,2]-.34*p[:,0]<4)
            n=np.array([-0.36929816,-0.02091499,0.92907558]); height=p@n+2.4015410624953977; m &= (height >= 0.5) & (height <= 2.0)
            pts.append(p[m]); refs.append(np.column_stack((np.full(m.sum(),i),np.flatnonzero(m))))
    return np.concatenate(pts),np.concatenate(refs)

bg,_=getpts(0,0,300,2); tree=cKDTree(bg)
known={r['session']:np.asarray(r['result']['center_m']) for r in map(json.loads,(ROOT/'Plan/evidence/thin-wire/20261116-far-rope-exploration/windows.jsonl').read_text(encoding='utf8').splitlines())}

def proposals(si,start):
    p,refs=getpts(si,start,50); d,_=tree.query(p,workers=-1); p,refs=p[d>.25],refs[d>.25]
    a=p@v; b=p@w; t=p@u
    ea=np.arange(5,120,.2); eb=np.arange(-45,15,.2)
    h,_,_=np.histogram2d(a,b,bins=(ea,eb)); sm=uniform_filter(h,size=3,mode='constant')*9
    peaks=np.argwhere((sm==maximum_filter(sm,size=5))&(sm>=20))
    peaks=sorted(peaks,key=lambda ij:sm[tuple(ij)],reverse=True)[:300]
    opts=[]
    for i,j in peaks:
        aa=(ea[i]+ea[i+1])/2; bb=(eb[j]+eb[j+1])/2
        ix=np.hypot(a-aa,b-bb)<.28
        if ix.sum()<20: continue
        span=np.quantile(t[ix],.95)-np.quantile(t[ix],.05)
        if not 3<span<14:continue
        pp=p[ix]; rr=refs[ix]; center=pp.mean(axis=0)
        _,_,vt=np.linalg.svd(pp-center,full_matrices=False); direct=vt[0]
        if abs(direct@u)<.80:continue
        along=(pp-center)@direct; ends=np.array([center+np.quantile(along,.05)*direct,center+np.quantile(along,.95)*direct])
        opts.append(dict(center_m=center.tolist(),range_m=float(np.linalg.norm(center)),points=len(pp),frames=len(np.unique(rr[:,0])),span_m=float(span),endpoints_m=ends.tolist(),refs=rr.tolist()))
    return sorted(opts,key=lambda r:r['points'],reverse=True)

with (out/'proposals.jsonl').open('w',encoding='utf8') as f:
    for si in range(8):
        starts=[350,400,450,500,550] if si==0 else [0,100,151,240]
        for start in starts:
            if start+50>len(scans[si].frames):continue
            options=proposals(si,start)
            close=[i+1 for i,p in enumerate(options) if si and np.linalg.norm(np.asarray(p['center_m'])-known[si+1])<2]
            row={'session':si+1,'first_frame':start,'last_frame':start+49,'proposals':options,'comparison_rank_within_2m':min(close) if close else None}
            f.write(json.dumps(row)+'\n'); f.flush()
            print(si+1,start,'proposals',len(options),'close_rank',row['comparison_rank_within_2m'],'top_range',round(options[0]['range_m'],1) if options else None,flush=True)
