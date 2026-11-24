"""Produce an explicitly hindsight-guided, non-causal path for visual review."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parents[1]
output = root/'Plan/evidence/thin-wire/20261116-running-wide-exploration'
rows = [json.loads(line) for line in (output/'windows.jsonl').read_text(encoding='utf8').splitlines()]
rows = [r for r in rows if r['session'] == 9]
# Hand-guided after seeing results; anchors and interpolation are not truth or a tracker.
anchor_t = [0,10,20,30,36,42,45]
anchor_d = [81.7,73.5,65.5,54.4,44.2,33.3,32.5]
outrows=[]; cloud_t=[]; cloud_r=[]; chosen_t=[]; chosen_r=[]
for row in rows:
    t=row['start_capture_s']; expected=float(np.interp(t,anchor_t,anchor_d))
    for c in row['proposals']: cloud_t.append(t); cloud_r.append(c['range_m'])
    candidates=[c for c in row['proposals'] if abs(c['range_m']-expected)<2]
    c=min(candidates,key=lambda x:abs(x['range_m']-expected)) if candidates else None
    result=track=None
    if c:
        source=np.asarray(c['refs']); points=c['n']; frames=len(np.unique(source[:,0]))
        result={'status':'REVIEW_REQUIRED','center_m':c['center_m'],'endpoints_m':c['endpoints_m'],
                'mean_range_m':c['range_m'],'points':points,'frames':frames,'span_m':float(np.linalg.norm(np.diff(np.array(c['endpoints_m']),axis=0))),
                'rms_m':c['rms_m'],'refs':c['refs']}
        track={'status':'CANDIDATE_CURRENT','center_m':c['center_m'],'endpoints_m':c['endpoints_m'],'missed_windows':0,
               'selection':'OFFLINE_MANUAL_TRAJECTORY_GUIDED_NOT_IDENTITY'}
        chosen_t.append(t); chosen_r.append(c['range_m'])
    outrows.append({k:row[k] for k in ('session','first_frame','last_frame','start_capture_s','end_capture_s')} |
                   {'result':result,'track':track,'selection':'OFFLINE_MANUAL_TRAJECTORY_GUIDED_NOT_IDENTITY'})
with (output/'review-windows.jsonl').open('w',encoding='utf8') as f:
    for row in outrows: f.write(json.dumps(row,ensure_ascii=False)+'\n')
fig,ax=plt.subplots(figsize=(10,5)); ax.scatter(cloud_t,cloud_r,s=8,color='gray',alpha=.24,label='other geometric proposals')
ax.scatter(chosen_t,chosen_r,s=20,color='tab:red',label='hindsight-guided candidates, identity unreviewed')
ax.set(xlabel='capture time (s)',ylabel='candidate center distance (m)',title='Running recording: exploratory 1-second proposals')
ax.set_ylim(15,165); ax.grid(alpha=.2); ax.legend(); fig.tight_layout(); fig.savefig(output/'running-review-range.png',dpi=160)
print(f'candidate windows {len(chosen_t)}/{len(rows)}')
