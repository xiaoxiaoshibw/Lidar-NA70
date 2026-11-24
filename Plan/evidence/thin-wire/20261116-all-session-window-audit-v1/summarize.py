"""Reproduce fixed-window diagnostics; figures show guided regions, not truth."""
from __future__ import annotations

import hashlib
import json
import platform
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parents[4]
OUT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / 'web'), str(ROOT / 'packages/na70_core')]
from backend import decoder

plt.rcParams['font.family'] = ['Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False
WINDOWS = (1, 5, 10, 20, 30, 50)
DIRECT = {'ACQUIRED', 'REACQUIRED', 'TRACKING'}
PRIOR_RANGES = {2: 30.58, 3: 39.80, 4: 47.57, 5: 55.68,
                6: 64.79, 7: 73.34, 8: 81.86}
BASE = ROOT / 'Plan/evidence/thin-wire/20261116-moving-window-sweep-v1'
GUIDED = ROOT / 'Plan/evidence/thin-wire/20261116-far-rope-exploration/windows.jsonl'
paths = sorted((ROOT / 'radar_capture_data/20261116').glob('*/raw/lidar.pcap'))
assert len(paths) == 9
guided = {x['session']: x['result'] for x in map(json.loads, GUIDED.read_text(encoding='utf-8').splitlines())}


def load_tracks(n, session):
    parent = OUT if session in range(2, 9) else BASE
    payload = json.loads((parent / f'f{n:02d}/tracks.json').read_text(encoding='utf-8'))
    name = paths[session - 1].parent.parent.name
    return next(s['track_rows'] for s in payload['sessions'] if s['session'] == name)


def longest_missing(flags):
    longest = run = 0
    for ok in flags:
        run = 0 if ok else run + 1
        longest = max(longest, run)
    return longest


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


tracks = {(s, n): load_tracks(n, s) for s in range(1, 10) for n in WINDOWS}
summary = []
for s in range(1, 10):
    for n in WINDOWS:
        rows = tracks[s, n]
        # Same assessment range for all N; 50 is the first 5-frame-aligned
        # update containing a complete 50-frame window.
        # The first 300 background frames supplied the reference map. Only
        # the later part is a time holdout, still not an independent scene.
        eligible = [r for r in rows if r['frame'] >= (300 if s == 1 else 50)]
        direct = [r for r in eligible if r['status'] in DIRECT]
        c = Counter(r['status'] for r in eligible)
        flags = [r['status'] in DIRECT for r in eligible]
        plausible = [r for r in direct if abs(r['range_m'] - PRIOR_RANGES[s]) <= 3] if s in PRIOR_RANGES else []
        summary.append(dict(session=s, frames=n, first_update_frame=eligible[0]['frame'],
                            total=len(eligible), direct=len(direct),
                            direct_rate=len(direct)/len(eligible),
                            within_3m_prior=len(plausible) if s in PRIOR_RANGES else None,
                            history=c['SPARSE_FIT_HISTORY'], predicted=c['HELD_PREDICTED'],
                            lost=c['LOST'], no_target=c['NO_TARGET'] + c['BOOTSTRAP'],
                            max_consecutive_no_direct=longest_missing(flags),
                            first_direct=next((r['frame'] for r in rows if r['status'] in DIRECT), None)))

def plot_summary():
    fig, ax = plt.subplots(figsize=(14, 7.5))
    arr = np.array([[next(x for x in summary if x['session']==s and x['frames']==n)['direct_rate']
                     for n in WINDOWS] for s in range(2, 10)])
    im = ax.imshow(arr, cmap='YlGn', vmin=0, vmax=1, aspect='auto')
    for i, s in enumerate(range(2,10)):
        for j,n in enumerate(WINDOWS):
            row = next(x for x in summary if x['session']==s and x['frames']==n)
            ax.text(j, i, f"{row['direct']}/{row['total']}\n{row['direct_rate']:.0%}",
                    ha='center', va='center', fontsize=10,
                    color='white' if row['direct_rate'] > .65 else '#17251f')
    ax.set_xticks(range(len(WINDOWS)), [f'{n} 帧\n{n/10:.1f} s' for n in WINDOWS])
    ax.set_yticks(range(8), [f'第{s}段 约 {PRIOR_RANGES[s]:.1f} m 静止' if s < 9
                             else '第9段 跑动' for s in range(2,10)])
    ax.set_title('固定算法积累窗口：直接当前拟合占比（非识别准确率）', fontsize=16, pad=15)
    fig.colorbar(im, ax=ax, label='直接当前拟合 / 全部评估更新', pad=.02)
    fig.text(.08, .035, '从第50帧至结束，每5帧更新一次；不计历史补拟合、预测与丢失。固定区域/方向先验，无独立真值。', fontsize=9)
    fig.tight_layout(rect=(0, .065, 1, 1))
    fig.savefig(OUT / '01-八段固定窗口当前拟合对照.png', dpi=170)
    plt.close(fig)


def plot_points(s):
    end = 250
    scan = decoder.scan_pcap(paths[s-1])
    assert all(scan.frames[i]['complete'] for i in range(end-49, end+1))
    if s < 9:
        a, b = np.array(guided[s]['endpoints_m'], dtype=float)
        source = '事后引导的静止段拟合轴'
    else:
        ref = next(r for r in tracks[s,5] if r['frame'] == end)
        assert ref['status'] in DIRECT
        a, b = np.array(ref['endpoints_m'], dtype=float)
        source = '该时刻5帧跟踪拟合轴'
    axis = b-a
    length = np.linalg.norm(axis)
    axis /= length
    lat = np.cross(axis, [0,0,1]); lat /= np.linalg.norm(lat)
    vert = np.cross(axis, lat)
    xyz, frame = [], []
    with paths[s-1].open('rb') as f:
        for i in range(end-49,end+1):
            raw = decoder.decode_frame(paths[s-1], scan.frames[i], 1, source=f)[:, :3]
            d = raw-a
            t, u, v = d @ axis, d @ lat, d @ vert
            mask = (t >= -2) & (t <= length+2) & (np.abs(u) <= 1) & (np.abs(v) <= .5)
            xyz.append(raw[mask]); frame.append(np.full(mask.sum(), i))
    xyz, frame = np.concatenate(xyz), np.concatenate(frame)
    t, u = (xyz-a)@axis, (xyz-a)@lat
    fig, axs = plt.subplots(2,3,figsize=(16,8), sharex=True, sharey=True)
    for ax,n in zip(axs.ravel(),WINDOWS):
        mask = frame >= end-n+1
        ax.scatter(t[mask],u[mask], c=frame[mask], s=6, cmap='viridis',
                   vmin=end-n+1,vmax=end, alpha=.65, rasterized=True)
        ax.axhline(0,color='#d46a26',lw=1,ls='--',label='引导参考轴')
        row = next(r for r in tracks[s,n] if r['frame']==end)
        status = row['status']
        if row.get('endpoints_m'):
            points=np.array(row['endpoints_m']); d=points-a
            color='#168359' if status in DIRECT else '#d18421'
            ax.plot(d@axis,d@lat,color=color,lw=3,label='当前拟合' if status in DIRECT else '历史/预测')
        ax.set_title(f'{n} 帧 / {n/10:.1f} s · {mask.sum()} 个回波\n{status}',fontsize=11)
        ax.set(xlim=(-2,length+2),ylim=(-1,1),xlabel='沿参考轴距离 (m)',ylabel='横向偏移 (m)')
        ax.grid(alpha=.18)
    handles = [Line2D([0],[0],color='#d46a26',ls='--',label='引导参考轴'),
               Line2D([0],[0],color='#168359',lw=3,label='当前拟合'),
               Line2D([0],[0],color='#d18421',lw=3,label='历史补拟合/预测')]
    fig.legend(handles=handles,loc='lower center',ncol=3,frameon=False,bbox_to_anchor=(.5,.06))
    label = f'第{s}段 约{PRIOR_RANGES[s]:.1f} m 静止' if s<9 else '第9段 跑动'
    fig.suptitle(f'{label}：相同结束帧 {end} 的原始回波与算法输出',fontsize=15)
    fig.text(.04,.015,f'参考轴：{source}；仅显示轴附近 ±1 m、另一垂直方向 ±0.5 m 的原始回波；颜色随帧变化；点可能含人/背景。跑动段未运动补偿，旧位置可被裁出。',fontsize=9)
    fig.tight_layout(rect=(0,.10,1,.94))
    fig.savefig(OUT/f'02-第{s}段-原始回波窗口对照.png',dpi=150)
    plt.close(fig)


plot_summary()
for s in range(2,10):
    plot_points(s)

manifest = {'label':'REAL_PCAP_DIAGNOSTIC', 'environment':{'python':sys.version,'platform':platform.platform(),
            'numpy':np.__version__,'matplotlib':matplotlib.__version__},
            'tracker_sha256':sha256(ROOT/'tools/rope_live_track_20261116.py'),
            'prior_sha256':sha256(GUIDED),'script_sha256':sha256(Path(__file__)),
            'inputs':[{'session':s,'path':str(p),'sha256':sha256(p)} for s,p in enumerate(paths,1)],
            'windows':WINDOWS, 'metric_start_frame':50,'negative_metric_start_frame':300,'update_step_frames':5,
            'common_tracker_options':'--window-per-m 0 --init-frames N --min-frames N --max-frames N --history-fit-frames N',
            'note':'Development only: fixed ROI/direction, background built using session 1, no independently reviewed truth. Windows overlap.'}
(OUT/'metrics.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
(OUT/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(summary,ensure_ascii=False,indent=2))
