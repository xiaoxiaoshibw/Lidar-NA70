import hashlib, json, sys, platform
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT/'web'))
from backend import decoder
OUT=Path(__file__).resolve().parent

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda:f.read(1024*1024),b''): h.update(part)
    return h.hexdigest()

paths=sorted((ROOT/'radar_capture_data/20261116').glob('*/raw/lidar.pcap'))
old=json.loads((ROOT/'Plan/evidence/thin-wire/20261116-fixed-rope-probe-near-v3/manifest.json').read_text(encoding='utf-8'))
results=[]
for i,path in enumerate(paths):
    scan=decoder.scan_pcap(path)
    frames=scan.frames
    results.append(dict(session=i+1,path=str(path),sha256=sha(path),matches_baseline=sha(path)==old['inputs'][i]['sha256'],frames=len(frames),complete=sum(f['complete'] for f in frames),valid_packets=scan.valid_packets,invalid_packets=scan.invalid_packets,ignored_packets=scan.ignored_packets,capture_span_s=frames[-1]['end_time']-frames[0]['capture_time'],device_start=frames[0]['device_start_time'],device_end=frames[-1]['device_time'],packet_time_anomalies=sum(len(f['packet_time_anomalies']) for f in frames),warnings=scan.warnings,packet_loss='UNKNOWN: no verified sequence-counter audit'))
    print(i+1, results[-1], flush=True)
(OUT/'captures.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
row=json.loads((ROOT/'Plan/evidence/thin-wire/20261116-far-rope-exploration/windows.jsonl').read_text(encoding='utf-8').splitlines()[0])
path=paths[1]; scan=decoder.scan_pcap(path); refs=np.asarray(row['result']['refs']); xyz=np.empty((len(refs),3))
with path.open('rb') as f:
    for frame in np.unique(refs[:,0]):
        ix=np.flatnonzero(refs[:,0]==frame)
        xyz[ix]=decoder.decode_frame(path,scan.frames[frame],1,source=f)[refs[ix,1],:3]
ends=np.asarray(row['result']['endpoints_m']); axis=ends[1]-ends[0]; projection=(xyz-ends[0])@axis/(axis@axis); outside=(projection<0)|(projection>1)
box_outside=np.any((xyz < np.minimum(ends[0],ends[1])-.25) | (xyz > np.maximum(ends[0],ends[1])+.25),axis=1)
np.savetxt(OUT/'session2-window151-200-support.csv',np.column_stack((refs,xyz,projection,outside.astype(int),box_outside.astype(int))),delimiter=',',header='frame,point,x_m,y_m,z_m,axis_fraction,outside_endpoint,outside_3d_box',comments='',fmt=['%d','%d','%.9f','%.9f','%.9f','%.9f','%d','%d'])
n=np.array(json.loads((ROOT/'web/frontend/src/wire/rope-ground-display-20261116.json').read_text())['normal']); n=n/np.linalg.norm(n); z=np.array([0.,0.,1.]); v=np.cross(n,z); k=np.array([[0,-v[2],v[1]],[v[2],0,-v[0]],[-v[1],v[0],0]]); R=np.eye(3)+k+k@k/(1+n@z); leveled=xyz@R.T
fig,axs=plt.subplots(1,3,figsize=(17,5))
for ax,(a,b),title in zip(axs,[(0,1),(0,2),(1,2)],['Raw X/Y','Raw X/Z','Raw Y/Z']):
    ax.scatter(xyz[~outside,a],xyz[~outside,b],s=2,c='teal',alpha=.45);ax.scatter(xyz[outside,a],xyz[outside,b],s=7,c='orange');ax.plot(ends[:,a],ends[:,b],c='red');ax.set_xlabel('XYZ'[a]+' (m)');ax.set_ylabel('XYZ'[b]+' (m)');ax.set_title(title);ax.grid()
fig.tight_layout();fig.savefig(OUT/'session2-raw-three-views.png',dpi=160);plt.close(fig)
manifest={'status':'REAL_PCAP_DIAGNOSTIC_NOT_EVALUATED','command':'web/.venv/Scripts/python.exe Plan/evidence/thin-wire/20261116-p0-ui-level-audit-v1/audit.py','python':platform.python_version(),'numpy':np.__version__,'inputs':results,'files_sha256':{str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),ROOT/'web/backend/decoder.py',ROOT/'web/backend/rope_demo.py',ROOT/'web/frontend/src/wire/RopeReplay.tsx',ROOT/'web/frontend/src/wire/rope-ground-display-20261116.json',ROOT/'tools/rope_far_development_20261116.py']},'window':{'session':2,'frames':[row['first_frame'],row['last_frame']],'capture_start_s':row['start_capture_s'],'capture_end_s':row['end_capture_s'],'support':len(xyz),'outside_axis_endpoints':int(outside.sum()),'outside_3d_box':int(box_outside.sum()),'box_definition':'axis-aligned endpoint bounds expanded 0.25m, original Web visual box','below':int((projection<0).sum()),'above':int((projection>1).sum()),'rotation_normal_to_z':(R@n).tolist(),'max_range_change_m':float(np.max(np.abs(np.linalg.norm(xyz,axis=1)-np.linalg.norm(leveled,axis=1)))),'max_plane_height_error_m':float(np.max(np.abs(xyz@n-leveled[:,2])))},'limitations':'candidate refs include possible people/background; no ground truth; selected default window not confirmed original screenshot'}
(OUT/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
