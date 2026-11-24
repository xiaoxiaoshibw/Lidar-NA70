import csv, hashlib, json, platform, sys
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[4]; OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'web'))
from backend import decoder
paths=sorted((ROOT/'radar_capture_data/20261116').glob('*/raw/lidar.pcap')); scans=[decoder.scan_pcap(p) for p in paths]
records=[]; sources={}
for n in [1,2,3,4,5,6,7,8,9,10,15,20,30,50]:
 if n in [2,3,4,6,7,8,9,15]: files=[OUT/f'f{n}'/'tracks.json']
 else: files=[ROOT/f'Plan/evidence/thin-wire/20261116-all-session-window-audit-v1/f{n:02}/tracks.json',ROOT/f'Plan/evidence/thin-wire/20261116-moving-window-sweep-v1/f{n:02}/tracks.json']
 for file in files:
  if not file.exists(): raise RuntimeError(f'missing {file}')
  sources[str(file.relative_to(ROOT))]=hashlib.sha256(file.read_bytes()).hexdigest()
  for s in json.loads(file.read_text(encoding='utf8'))['sessions']:
   num=next(i+1 for i,p in enumerate(paths) if p.parent.parent.name==s['session']); scan=scans[num-1]
   for row in s['track_rows']:
    end=row['frame']; start=max(0,end-row['window_frames']+1); f=scan.frames
    records.append({'session':num,'nominal_frames':n,'start_frame':start,'end_frame':end,'span_first_to_last_packet_s':f[end]['end_time']-f[start]['capture_time'],'status':row['status'],'buffered_points':row.get('buffered_points'),'state_points_may_be_stale':row.get('points'),'missed':row.get('missed'),'source':str(file.relative_to(ROOT))})
with (OUT/'windows.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader();w.writerows(records)
summary=[]
for n in [1,2,3,4,5,6,7,8,9,10,15,20,30,50]:
 for session in range(1,10):
  rows=[r for r in records if r['nominal_frames']==n and r['session']==session and r['end_frame']>= (300 if session==1 else 50)]
  counts=Counter(r['status'] for r in rows);direct=sum(counts[k] for k in ('ACQUIRED','REACQUIRED','TRACKING'))
  all_rows=[r for r in records if r['nominal_frames']==n and r['session']==session]
  first_direct=next((r['end_frame'] for r in all_rows if r['status'] in ('ACQUIRED','REACQUIRED','TRACKING')),None)
  summary.append({'first_direct_frame':first_direct,'frames':n,'session':session,'rows':len(rows),'direct':direct,'history':counts['SPARSE_FIT_HISTORY'],'predicted':counts['HELD_PREDICTED'],'lost':counts['LOST'],'no_target':counts['NO_TARGET'],'other':len(rows)-direct-counts['SPARSE_FIT_HISTORY']-counts['HELD_PREDICTED']-counts['LOST']-counts['NO_TARGET'],'min_span_s':min((r['span_first_to_last_packet_s'] for r in rows),default=None),'max_span_s':max((r['span_first_to_last_packet_s'] for r in rows),default=None)})
with (OUT/'summary.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=summary[0]);w.writeheader();w.writerows(summary)
(OUT/'manifest.json').write_text(json.dumps({'status':'REAL_PCAP_DIAGNOSTIC_NOT_EVALUATED','python':platform.python_version(),'tracker_sha256':hashlib.sha256((ROOT/'tools/rope_live_track_20261116.py').read_bytes()).hexdigest(),'decoder_sha256':hashlib.sha256((ROOT/'web/backend/decoder.py').read_bytes()).hexdigest(),'sources':sources,'commands':'for n=2,3,4,6,7,8,9,15: web/.venv/Scripts/python.exe tools/rope_live_track_20261116.py --sessions 1,2,3,4,5,6,7,8,9 --output <new>/fN --init-frames N --window-per-m 0 --min-frames N --max-frames N --history-fit-frames N','grouping':'session 1 frame >=300; sessions 2–9 frame >=50; same baseline initialization, overlapping windows, actual packet capture interval','limitations':'No independent labels, point references, true endpoint support or per-window processing latency. Missing metrics NOT_EVALUATED.'},ensure_ascii=False,indent=2),encoding='utf8')
