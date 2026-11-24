from pathlib import Path
import sys,json,hashlib,platform
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'web'),str(ROOT/'tools')]
from backend import decoder
import rope_live_track_20261116 as rt
from scipy.spatial import cKDTree
OUT=ROOT/'Plan/evidence/thin-wire/20261117-window-demo-v1'
paths=sorted((ROOT/'radar_capture_data/20261116').glob('*/raw/lidar.pcap')); scans=[decoder.scan_pcap(p) for p in paths]
bg=rt.read_road(paths[0],scans[0],range(0,300,2));tree=cKDTree(bg)
N=[1,3,5,8,10,20]; payload={'counts':N,'sessions':[]}
for num in [2,8,9]:
 path=paths[num-1];scan=scans[num-1];points=[]
 with path.open('rb') as f:
  for frame in scan.frames:
   if not frame['complete']:points.append([]);continue
   xyz=decoder.decode_frame(path,frame,1,source=f)[:,:3];xyz=xyz[rt.sector_mask(xyz)]
   if len(xyz):dist,_=tree.query(xyz,workers=-1);xyz=xyz[dist>.25]
   points.append(np.round(xyz,3).tolist())
 tracks={};metrics={}
 for n in N:
  d=json.loads((OUT/f'f{n:02}/tracks.json').read_text(encoding='utf8'));s=next(x for x in d['sessions'] if x['session']==path.parent.parent.name)
  tracks[str(n)]=[{k:v for k,v in r.items() if k in ['frame','status','range_m','centre_m','endpoints_m','points','rms_m']} for r in s['track_rows']]
  rows=[r for r in s['track_rows'] if r['frame']>=50];direct=[r for r in rows if r['status'] in ['ACQUIRED','REACQUIRED','TRACKING']]
  metrics[str(n)]={'updates':len(rows),'direct':len(direct),'history':sum(r['status']=='SPARSE_FIT_HISTORY' for r in rows),'predicted':sum(r['status']=='HELD_PREDICTED' for r in rows),'lost':sum(r['status']=='LOST' for r in rows)}
 payload['sessions'].append({'num':num,'label':{2:'近距静止 · 第2段',8:'远距静止 · 第8段',9:'移动 · 第9段'}[num],'times':[round(f['capture_time']-scan.frames[0]['capture_time'],4) for f in scan.frames],'points':points,'tracks':tracks,'metrics':metrics,'initial_range':{2:31,8:82,9:82}[num]})
 print('export',num,sum(map(len,points)),flush=True)
(OUT/'bundle.json').write_text(json.dumps(payload,separators=(',',':'),ensure_ascii=False),encoding='utf8')
(OUT/'metrics.json').write_text(json.dumps({s['label']:s['metrics'] for s in payload['sessions']},ensure_ascii=False,indent=2),encoding='utf8')
# Bundle the viewer without network dependencies.
template=(ROOT/'tools/rope_window_demo_template.html').read_text(encoding='utf8')
(OUT/'细线算法窗口对照.html').write_text(template.replace('__BUNDLE__',json.dumps(payload,separators=(',',':'),ensure_ascii=False)),encoding='utf8')
