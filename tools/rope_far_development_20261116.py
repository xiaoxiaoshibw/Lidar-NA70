import sys,json,argparse
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import uniform_filter,maximum_filter
ROOT=Path.cwd(); sys.path[:0]=[str(ROOT/'web'),str(ROOT/'packages/na70_core')]; from backend import decoder
paths=sorted((ROOT/'radar_capture_data/20261116').glob('*/raw/lidar.pcap')); scans=[decoder.scan_pcap(p) for p in paths]
def getpts(si,start,n,step=1):
 out=[]; refs=[]
 with paths[si].open('rb') as f:
  for i in range(start,min(start+n,len(scans[si].frames)),step):
   if not scans[si].frames[i]['complete']:continue
   p=decoder.decode_frame(paths[si],scans[si].frames[i],1,source=f)[:,:3]; v=(p[:,0]>20)&(p[:,0]<135)&(p[:,1]>-50)&(p[:,1]<25)&(p[:,2]>0)&(p[:,2]<65); out.append(p[v]); refs.append(np.column_stack((np.full(v.sum(),i),np.flatnonzero(v))))
 return np.concatenate(out),np.concatenate(refs)
bg,_=getpts(0,0,300,2); print('bg',len(bg),flush=True); tree=cKDTree(bg)
u=np.array([3.05,7.92,1.2]);u/=np.linalg.norm(u); v=np.cross(u,[0,0,1]);v/=np.linalg.norm(v); w=np.cross(u,v)

from datetime import datetime
parser=argparse.ArgumentParser()
parser.add_argument('--output', type=Path, required=True)
args=parser.parse_args()
out=args.output
out.mkdir(parents=True,exist_ok=False)
records=[]; slabs={1:(25,34),2:(33,42),3:(39,49),4:(46,56),5:(54,64),6:(62,72),7:(69,81)}
for si,(lo,hi) in slabs.items():
 p,refs=getpts(si,151,50); d,_=tree.query(p,workers=-1); m=(d>.25)&(p[:,0]>lo)&(p[:,0]<hi)&(p[:,1]>-36)&(p[:,1]<4)&(p[:,2]-.34*p[:,0]>-1.5)&(p[:,2]-.34*p[:,0]<4)
 p,refs=p[m],refs[m]; a=p@v;b=p@w;t=p@u
 ea=np.arange(lo-10,hi+22,.2);eb=np.arange(-40,10,.2); h,ea,eb=np.histogram2d(a,b,bins=(ea,eb));sm=uniform_filter(h,size=3,mode='constant')*9; peaks=np.argwhere((sm==maximum_filter(sm,size=5))&(sm>=20)); peaks=sorted(peaks,key=lambda ij:sm[tuple(ij)],reverse=True)[:60]; opts=[]
 for i,j in peaks:
  aa=(ea[i]+ea[i+1])/2;bb=(eb[j]+eb[j+1])/2; ix=np.hypot(a-aa,b-bb)<.28
  if ix.sum()<20:continue
  span=np.quantile(t[ix],.95)-np.quantile(t[ix],.05)
  if not 3<span<14:continue
  pp=p[ix]; rr=refs[ix]; center=pp.mean(axis=0); _,_,vt=np.linalg.svd(pp-center,full_matrices=False); direction=vt[0]
  if abs(direction@u)<.80:continue
  tt=(pp-center)@direction; ends=np.array([center+np.quantile(tt,.05)*direction,center+np.quantile(tt,.95)*direction]); residual=np.linalg.norm(np.cross(pp-center,direction),axis=1)
  opts.append({'points':len(pp),'frames':len(np.unique(rr[:,0])),'span_m':float(span),'center_m':center.tolist(),'mean_range_m':float(np.linalg.norm(center)),'endpoints_m':ends.tolist(),'rms_m':float(np.sqrt(np.mean(residual**2))),'refs':rr.tolist()})
 opts.sort(key=lambda r:r['points'],reverse=True)
 result=opts[0] if opts else None
 record={'session':si+1,'file':str(paths[si]),'first_frame':151,'last_frame':200,'start_capture_s':scans[si].frames[151]['time'],'end_capture_s':scans[si].frames[200]['time'],'result':result,'track':{'status':'CANDIDATE_CURRENT','center_m':result['center_m'],'endpoints_m':result['endpoints_m'],'missed_windows':0} if result else None,'limitations':'DEVELOPMENT_CANDIDATE; post-hoc manually selected session-specific ROI; foreground points may include people/background'}
 records.append(record);print('SESSION',si+1,'RESULT',None if not result else {k:v for k,v in result.items() if k!='refs'},flush=True)
(out/'windows.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in records),encoding='utf8')
