import json
from pathlib import Path
from collections import Counter
out=Path(__file__).resolve().parent
report={}
for n in (5,10):
 for name in ('moving','background'):
  d=json.loads((out/f'f{n:02}-{name}-v2/tracks.json').read_text(encoding='utf8'))
  rows=d['sessions'][0]['track_rows']; last=None
  for r in rows:
   status=r['status']; f=r['frame']
   if status=='TRACKING': assert last is not None and f-last<=10,(n,name,f,last)
   if status in ('ACQUIRED','REACQUIRED','TRACKING'): last=f
   if status in ('SPARSE_FIT_HISTORY','HELD_PREDICTED'): assert last is not None and f-last<=10,(n,name,f,last)
  if name=='background': assert min(r['frame'] for r in rows)>=300
  report[f'{n}_{name}']={'states':dict(Counter(r['status'] for r in rows)),'first':rows[0]['frame'],'last':rows[-1]['frame']}
(out/'invariant-results.json').write_text(json.dumps(report,indent=2),encoding='utf8')
print(json.dumps(report,indent=2))
