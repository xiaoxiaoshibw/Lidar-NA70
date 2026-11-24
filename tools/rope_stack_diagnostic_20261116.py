"""Exploratory accumulation comparison for two fixed sessions and moving session."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'web'), str(ROOT / 'packages/na70_core')]
from backend import decoder

paths = sorted((ROOT/'radar_capture_data/20261116').glob('*/raw/lidar.pcap'))
out = ROOT/'Plan/evidence/thin-wire/20261116-stack-comparison'
out.mkdir(parents=True, exist_ok=False)
rows = [json.loads(x) for x in (ROOT/'Plan/evidence/thin-wire/20261116-far-rope-exploration/windows.jsonl').read_text(encoding='utf8').splitlines()]
metrics = []


def decode(si, indices, bounds):
    p, refs = [], []
    scan = decoder.scan_pcap(paths[si])
    with paths[si].open('rb') as f:
        for i in indices:
            if not scan.frames[i]['complete']:
                continue
            xyz = decoder.decode_frame(paths[si], scan.frames[i], 1, source=f)[:, :3]
            m = np.isfinite(xyz).all(axis=1) & np.all((xyz >= bounds[:, 0]) & (xyz <= bounds[:, 1]), axis=1)
            p.append(xyz[m]); refs.append(np.column_stack((np.full(m.sum(),i), np.flatnonzero(m))))
    return np.concatenate(p), np.concatenate(refs), scan


fig, axs = plt.subplots(2,4,figsize=(17,8),sharex='row',sharey='row')
for k, session in enumerate((2,8)):
    fit = next(r['result'] for r in rows if r['session']==session)
    A,B = np.array(fit['endpoints_m']); axis=B-A; length=np.linalg.norm(axis); axis/=length
    lateral=np.cross(axis,[0,0,1]); lateral/=np.linalg.norm(lateral); vertical=np.cross(axis,lateral)
    bounds=np.array([[min(A[0],B[0])-3,max(A[0],B[0])+3], [min(A[1],B[1])-3,max(A[1],B[1])+3], [min(A[2],B[2])-3,max(A[2],B[2])+3]])
    scan=decoder.scan_pcap(paths[session-1]); end=len(scan.frames)-2
    p,refs,scan=decode(session-1,range(end+1),bounds)
    d=p-A; t=d@axis; a=d@lateral; b=d@vertical
    m=(t>=-1)&(t<=length+1)&(np.abs(a)<1)&(np.abs(b)<.35)
    p,refs,t,a,b = p[m],refs[m],t[m],a[m],b[m]
    np.savez_compressed(out/f'session{session}-source-points.npz',xyz=p,frame=refs[:,0],point_index=refs[:,1],along=t,lateral=a,other_perpendicular=b)
    for j,n in enumerate((50,100,200,end+1)):
        begin=max(0,end-n+1); sel=refs[:,0]>=begin; core=sel & (np.abs(a)<.3) & (t>=1)&(t<=length-1)
        bins=np.histogram(t[core],bins=np.linspace(1,length-1,7))[0]; span=scan.frames[end]['packet_capture_times'][-1]-scan.frames[begin]['packet_capture_times'][0]
        metrics.append({'session':session,'frames':[begin,end],'actual_capture_span_s':span,'all_display_points':int(sel.sum()),'inner_corridor_points':int(core.sum()),'occupied_bins':int(np.count_nonzero(bins)),'counts':bins.tolist()})
        ax=axs[k,j]; ax.scatter(t[sel],a[sel],s=1,c=refs[sel,0],vmin=0,vmax=end,cmap='viridis',alpha=.5,rasterized=True)
        ax.axhline(0,c='red',lw=.5); ax.axhline(.3,c='red',ls='--',lw=.5);ax.axhline(-.3,c='red',ls='--',lw=.5)
        ax.set_title(f'{session=}  {span:.1f} s / {n} frames\ninner corridor: {core.sum()} / 6-bin {np.count_nonzero(bins)}',fontsize=9)
        ax.set(xlabel='along prior fitted segment (m)',ylabel='lateral offset (m)',ylim=(-1,1)); ax.grid(alpha=.15)
fig.suptitle('Static-labelled sessions: raw points near prior line, same end time; colours indicate frame order. Not separated from people.',fontsize=12)
fig.tight_layout(); fig.savefig(out/'static-stack-comparison.png',dpi=150)

# Compare movement beginning at frame 0; the 2/5 s windows use future frames.
bg_bounds=np.array([[20,135],[-50,25],[0,65]])
background,_,_=decode(0,range(0,300,2),bg_bounds); tree=cKDTree(background)
bounds=np.array([[65,78],[-33,-15],[22,31]])
p,refs,scan=decode(8,range(50),bounds); dist,_=tree.query(p,workers=-1); p,refs=p[dist>.25],refs[dist>.25]
np.savez_compressed(out/'moving-source-points.npz',xyz=p,frame=refs[:,0],point_index=refs[:,1])
fig,axs=plt.subplots(1,3,figsize=(15,5),sharex=True,sharey=True)
for ax,n in zip(axs,(10,20,50)):
    begin=0; end=n-1; mask=refs[:,0]<=end
    span=scan.frames[end]['packet_capture_times'][-1]-scan.frames[begin]['packet_capture_times'][0]
    ax.scatter(p[mask,0],p[mask,1],s=3,c=refs[mask,0],cmap='viridis',vmin=0,vmax=49,alpha=.65,rasterized=True)
    ax.set(xlabel='X (m)',ylabel='Y (m)',title=f'{span:.1f} s / {n} frames\n{mask.sum()} change points',xlim=(65,78),ylim=(-33,-15));ax.set_aspect('equal');ax.grid(alpha=.2)
    metrics.append({'session':9,'frames':[begin,end],'actual_capture_span_s':span,'change_points':int(mask.sum())})
fig.suptitle('Moving session: fixed spatial crop and background-neighbour filter; colour = source frame (not ground truth)')
fig.tight_layout();fig.savefig(out/'moving-stack-comparison.png',dpi=150)
(out/'metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf8')
print(json.dumps(metrics,indent=2))
