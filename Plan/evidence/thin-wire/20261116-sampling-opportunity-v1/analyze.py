"""Observed-return audit and explicitly hypothetical uniform-scan model."""
from __future__ import annotations
import csv
import hashlib
import json
import platform
import sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[4]
OUT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/'web'),str(ROOT/'packages/na70_core')]
from backend import decoder
from na70_core.geometry import directions_from_codes, points_from_codes
from na70_core.observations import direction_known_from_codes

plt.rcParams['font.family']=['Microsoft YaHei']
plt.rcParams['axes.unicode_minus']=False
ENDS=(100,200,280)
FRAMES=(1,5,10,20,30,50)
WIDTHS=(.02,.03,1.0)
DEPTH=.5
# These are point-cloud click positions, not independently surveyed endpoints.
CASES={2:([27.33,-10.40,9.27],[30.32,-2.53,10.56]),
       3:([35.28,-12.84,12.74],[38.39,-4.87,13.85])}
paths=sorted((ROOT/'radar_capture_data/20261116').glob('*/raw/lidar.pcap'))[:3]
assert len(paths)==3

def sha256(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
 return h.hexdigest()

def solid_angle(a,b,c):
 a,b,c=(q/np.linalg.norm(q) for q in (a,b,c))
 return 2*np.arctan2(abs(np.dot(a,np.cross(b,c))),1+np.dot(a,b)+np.dot(b,c)+np.dot(c,a))

def make_area(endpoints,width):
 a,b=np.array(endpoints,dtype=float); axis=b-a
 length=np.linalg.norm(axis); axis/=length
 a=a+axis; b=b-axis  # exclude one metre at each endpoint
 centre=(a+b)/2
 normal=centre-axis*np.dot(centre,axis); normal/=np.linalg.norm(normal)
 across=np.cross(normal,axis); across/=np.linalg.norm(across)
 corners=[a-across*width/2,b-across*width/2,b+across*width/2,a+across*width/2]
 omega=solid_angle(*corners[:3])+solid_angle(corners[0],corners[2],corners[3])
 return dict(a=a,b=b,axis=axis,normal=normal,across=across,length=length-2,
             width=width,omega=omega)

def count_frame(codes, frame, areas):
 known=direction_known_from_codes(codes)
 valid=codes[:,0]!=0
 direction=directions_from_codes(codes,frame['pitch_offset'],frame['yaw_offset'])
 pts=points_from_codes(codes,frame['pitch_offset'],frame['yaw_offset'])[:,:3]
 # Check transform agreement independently on every valid return.
 ranges=codes[:,0].astype(float)*.016
 if valid.any():
  assert np.allclose(direction[valid]*ranges[valid,None],pts[valid],rtol=2e-6,atol=2e-5)
 stats=[]
 for area in areas:
  denominator=direction@area['normal']
  t=np.divide(float(area['a']@area['normal']),denominator,
              out=np.full(len(codes),-1.),where=denominator>1e-9)
  delta=direction*t[:,None]-area['a']
  along=delta@area['axis']; across=delta@area['across']
  intersects=known & (t>0) & (along>=0)&(along<=area['length']) & (np.abs(across)<=area['width']/2)
  near=intersects & valid & (np.abs(ranges-t)<=DEPTH)
  before=intersects & valid & (ranges<t-DEPTH)
  after=intersects & valid & (ranges>t+DEPTH)
  miss=intersects & ~valid
  assert int(intersects.sum())==int(near.sum()+before.sum()+after.sum()+miss.sum())
  stats.append([int(intersects.sum()),int(near.sum()),int(before.sum()),int(after.sum()),int(miss.sum())])
 return np.array(stats,dtype=np.int64),int((~known).sum())

# Driver's raw pitch-code span 2133..3488 seen in previous FOV audit, with
# full 360 deg raw azimuth assumed uniformly sampled in solid angle.
pitch_lo,pitch_hi=np.deg2rad(np.array([2133,3488])*.0258)
omega_fov=float(2*np.pi*(np.sin(pitch_hi)-np.sin(pitch_lo)))
areas={(c,w):make_area(CASES[c],w) for c in CASES for w in WIDTHS}
rows=[]; scans=[]
for session,path in enumerate(paths,1):
 scan=decoder.scan_pcap(path); scans.append(scan)
 frame_numbers=sorted({i for end in ENDS for i in range(end-49,end+1)})
 assert all(scan.frames[i]['complete'] for i in frame_numbers)
 counts={}; unknown={}; keys=list(areas)
 with path.open('rb') as source:
  for i in frame_numbers:
   codes=decoder.decode_frame_codes(path,scan.frames[i],source=source)
   counts[i],unknown[i]=count_frame(codes,scan.frames[i],[areas[k] for k in keys])
 for end in ENDS:
  for n in FRAMES:
   frames=range(end-n+1,end+1)
   matrix=sum((counts[i] for i in frames),np.zeros((len(keys),5),dtype=np.int64))
   slots=sum(len(scan.frames[i]['offsets'])*200 for i in frames)
   start=scan.frames[end-n+1]['packet_device_times'][0]
   finish=scan.frames[end]['packet_device_times'][-1]
   for j,(case,width) in enumerate(keys):
    area=areas[case,width]
    entry={'session':session,'case':case,'end_frame':end,'frames':n,
           'actual_packet_span_s':finish-start,'width_m':width,'length_m':area['length'],
           'depth_half_m':DEPTH,'record_slots':slots,
           'unknown_direction_records':sum(unknown[i] for i in frames),
           'ideal_uniform_assumed_slots':slots*area['omega']/omega_fov,
           'known_direction_intersections':int(matrix[j,0]),'valid_near_plane':int(matrix[j,1]),
           'valid_before':int(matrix[j,2]),'valid_behind':int(matrix[j,3]),'zero_distance_known':int(matrix[j,4])}
    rows.append(entry)
 print('session completed',session,flush=True)

def statistics(session,case,width,n,key):
 return [r[key] for r in rows if (r['session'],r['case'],r['width_m'],r['frames'])==(session,case,width,n)]

def line(ax,case,width,session,key,color,label,style='-'):
 values=[statistics(session,case,width,n,key) for n in FRAMES]
 avg=np.array([np.mean(v) for v in values]); lo=np.array([min(v) for v in values]); hi=np.array([max(v) for v in values])
 xs=np.array(FRAMES)/10
 ax.plot(xs,avg,style,color=color,marker='o',markersize=4,label=label)
 ax.fill_between(xs,lo,hi,color=color,alpha=.13)

fig,axs=plt.subplots(2,2,figsize=(15,9),sharex=True)
for i,case in enumerate((2,3)):
 for j,width in enumerate((.03,1.0)):
  ax=axs[i,j]
  line(ax,case,width,case,'ideal_uniform_assumed_slots','#8867af','理想均匀模型：假设记录机会','--')
  line(ax,case,width,case,'known_direction_intersections','#227caa','已知方向穿过区域')
  line(ax,case,width,case,'valid_near_plane','#15885a','有绳段：区域内有效回波')
  line(ax,case,width,1,'valid_near_plane','#db8530','无绳段：同坐标区域回波')
  ax.set_title(f'第{case}段 · 投影宽度 {width*100:.0f} cm（'+('假设绳宽' if width<1 else '宽区域对照')+'）')
  ax.set(xlabel='累计时间（s，名义10 Hz）',ylabel='记录次数（对数刻度，0 显示为 0）',yscale='symlog')
  ax.grid(alpha=.2); ax.set_xticks(np.array(FRAMES)/10,[f'{n/10:g}' for n in FRAMES])
handles,labels=axs[0,0].get_legend_handles_labels()
fig.legend(handles,labels,loc='lower center',ncol=2,bbox_to_anchor=(.5,.045),frameon=False)
fig.suptitle('原始记录几何穿过与有效回波：两处人工参考区域',fontsize=16)
fig.text(.025,.008,'3 个互不重叠的 5 秒窗：曲线为均值，阴影为最小～最大；方向未知记录未分配。参考轴无厘米级真值；模型不是实测发射数，回波未确认来自绳体。',fontsize=9)
fig.tight_layout(rect=(0,.13,1,.95)); fig.savefig(OUT/'理论采样与原始回波对照.png',dpi=165); plt.close(fig)

fig,axs=plt.subplots(2,1,figsize=(13,7),sharex=True)
for ax,case in zip(axs,(2,3)):
 area=areas[case,1.0]
 for session,color,label in ((case,'#15885a','有绳录制'),(1,'#db8530','声明无绳录制')):
  sample=[]
  with paths[session-1].open('rb') as source:
   for end in ENDS:
    for i in range(end-49,end+1):
     frame=scans[session-1].frames[i]
     code=decoder.decode_frame_codes(paths[session-1],frame,source=source)
     valid=code[:,0]!=0
     d=directions_from_codes(code,frame['pitch_offset'],frame['yaw_offset'])
     den=d@area['normal']
     t=np.divide(float(area['a']@area['normal']),den,out=np.full(len(code),-1.),where=den>1e-9)
     delta=d*t[:,None]-area['a']
     along=delta@area['axis']; cross=delta@area['across']
     mask=valid & (t>0)&(along>=0)&(along<=area['length']) & (abs(cross)<=.5) & (abs(code[:,0]*.016-t)<=DEPTH)
     sample.extend(cross[mask].tolist())
  ax.hist(sample,bins=np.linspace(-.5,.5,101),histtype='step',lw=1.5,color=color,label=f'{label}：{len(sample)} 点')
 ax.axvspan(-.015,.015,color='#9966aa',alpha=.2,label='假设 3 cm 投影带')
 ax.axvline(0,color='#9966aa',lw=1,ls='--')
 ax.set(title=f'第 {case} 段：人工参考轴附近有效回波横向分布',ylabel='回波数 / 1 cm 分箱')
 ax.legend(frameon=False); ax.grid(alpha=.2)
axs[-1].set_xlabel('投影点相对参考轴的横向偏移（m）')
fig.suptitle('参考轴偏差会显著改变 2–3 cm 窄带的统计',fontsize=15)
fig.text(.035,.012,'3 个 5 秒窗合计；两端各排除 1 m；距假设平面前后 0.5 m 内。分布可能包含人或背景，峰值也不是独立绳体真值。',fontsize=9)
fig.tight_layout(rect=(0,.04,1,.95)); fig.savefig(OUT/'参考轴附近回波横向分布.png',dpi=165); plt.close(fig)

fields=list(rows[0])
with (OUT/'metrics.csv').open('w',newline='',encoding='utf-8-sig') as f:
 w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
(OUT/'metrics.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf8')
metadata={'label':'REAL_PCAP_DIAGNOSTIC_WITH_HYPOTHETICAL_MODEL','python':sys.version,'platform':platform.platform(),
          'inputs':[{'session':i,'path':str(p),'sha256':sha256(p),'scan_warnings':scans[i-1].warnings} for i,p in enumerate(paths,1)],
          'script_sha256':sha256(Path(__file__)),'end_frames':ENDS,'widths_m':WIDTHS,'depth_half_m':DEPTH,
          'coordinates':CASES,'end_margin_m':1.0,'fov_angular_code_extrema':[2133,3488],
          'assumed_fov_solid_angle_sr':omega_fov,
          'model':'All recorded slots are assumed to correspond to uniformly distributed opportunities over full azimuth and measured pitch-band solid angle; NOT validated emission directions or actual firing rate.',
          'limitations':'Reference endpoints are point-cloud clicks, not surveyed. 2-3cm strips are hypothetical projected sizes; no beam divergence, range error or wire identity verification. Unknown directions unallocated.'}
(OUT/'manifest.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf8')
for case in (2,3):
 for width in WIDTHS:
  for n in (5,10,20,50):
   print('case',case,'width',width,'frames',n,
         'model',np.mean(statistics(case,case,width,n,'ideal_uniform_assumed_slots')),
         'known',statistics(case,case,width,n,'known_direction_intersections'),
         'near',statistics(case,case,width,n,'valid_near_plane'),
         'background',statistics(1,case,width,n,'valid_near_plane'))
