"""Export 10/100 consecutive native-decoder frames, without pose transforms."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools'))
from reconstruct_na70_step_scan import decoder, digest, save_json, write_ply


def export(session, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output.mkdir(parents=True, exist_ok=True)
    pcap = session/'raw/lidar.pcap'
    scan = decoder.scan_pcap(pcap)
    if len(scan.frames) < 100 or not all(f['complete'] for f in scan.frames[:100]):
        raise ValueError('need 100 complete consecutive frames')
    chunks, refs, stacks, report = [], [], {}, []
    rows = [json.loads(l) for l in (session/'imu_frames.jsonl').read_text().splitlines()]
    with pcap.open('rb') as source:
        for frame in scan.frames[:100]:
            points = decoder.decode_frame(pcap, frame, source=source)
            valid = np.flatnonzero(np.isfinite(points).all(axis=1) & (np.linalg.norm(points[:,:3],axis=1)>0))
            chunks.append(points[valid])
            refs.append(np.column_stack((np.zeros(len(valid),dtype=int), np.full(len(valid),frame['index']),valid)))
            count = frame['index']+1
            if count not in (10,100):
                continue
            p, r = np.concatenate(chunks), np.concatenate(refs).astype(np.int32)
            stacks[count] = p
            write_ply(output/f'raw_{count}_frames.ply',p,r,np.full(len(p),-1))
            np.savez_compressed(output/f'raw_{count}_frames.npz',points=p,refs=r)
            selected=[v for v in rows if scan.frames[0]['capture_time']<=v['t_unix']<=frame['end_time']]
            angles=np.array([v['euler'] for v in selected])
            report.append(dict(frames=count,first_frame=0,last_frame=frame['index'],
                start_unix=scan.frames[0]['capture_time'],end_unix=frame['end_time'],
                duration_s=frame['end_time']-scan.frames[0]['capture_time'],valid_returns=len(p),
                imu_euler_peak_to_peak_deg=np.ptp(angles,axis=0).tolist()))
    # Projection changes only the camera view, never the exported XYZ.
    angle=np.deg2rad(52)
    full=stacks[100]
    u=-full[:,1];v=full[:,0]*np.sin(angle)+full[:,2]*np.cos(angle)
    bounds=tuple(float(x) for x in (np.quantile(u,.001)-4,np.quantile(u,.999)+4,
                                    np.quantile(v,.001)-4,np.quantile(v,.999)+4))
    color_bounds=tuple(float(x) for x in np.quantile(full[:,2],[.001,.999]))
    plt.style.use('dark_background')
    def draw(ax,count):
        p=stacks[count]
        im=ax.scatter(-p[:,1],p[:,0]*np.sin(angle)+p[:,2]*np.cos(angle),c=p[:,2],
            cmap='jet',vmin=color_bounds[0],vmax=color_bounds[1],s=.5,linewidths=0)
        ax.set_facecolor('#06121c');ax.set_aspect('equal');ax.grid(alpha=.15)
        ax.set(xlim=bounds[:2],ylim=bounds[2:],xlabel='Projected horizontal distance (m)',
            ylabel='Projected distance (m)',title=f'{count} native frames | {len(p):,} returns | no pose transform')
        return im
    for count in (10,100):
        fig,ax=plt.subplots(figsize=(13,10),facecolor='#06121c')
        im=draw(ax,count);fig.colorbar(im,ax=ax,label='Native LiDAR Z (m)',shrink=.75)
        fig.savefig(output/f'raw_{count}_frames.png',dpi=150,bbox_inches='tight');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(20,9),facecolor='#06121c')
    for ax,count in zip(axes,(10,100)):draw(ax,count)
    fig.savefig(output/'raw_10_vs_100.png',dpi=150,bbox_inches='tight');plt.close(fig)
    save_json(output/'report.json',dict(session=session.name,pcap_sha256=digest(pcap),
        script_sha256=digest(__file__),command=sys.argv,windows=report,
        processing='SOLE_NATIVE_DECODER_OUTPUT; ZERO_RETURNS_REMOVED; NO_OTHER_FILTERS',
        pose_rotation_applied=False,ground_leveling_applied=False,imu_compensation_applied=False,
        voxel_downsampling_applied=False,display_only=dict(elevation_deg=52,bounds=bounds,color_bounds=color_bounds,
            extent='0.1%-99.9% projected quantiles; rare extreme returns remain in PLY/NPZ')))
    # The 10-frame output must be exactly the prefix of the 100-frame output.
    assert np.array_equal(stacks[10],stacks[100][:len(stacks[10])])
    print(json.dumps(report))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();export(args.session,args.output)
