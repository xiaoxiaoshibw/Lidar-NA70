import { useEffect, useMemo, useState } from 'react';
import { CloudView, type DashedPath, type MapCloud, type Marker, type MovingObjectOverlay, type Settings } from '../CloudView';
import groundConfig from './rope-ground-display-20261116.json';
import { Quaternion, Vector3 } from 'three';

type Vec = [number, number, number];
type Fit = { center_m: Vec; endpoints_m: [Vec, Vec]; mean_range_m: number; points: number; frames: number; span_m: number; rms_m: number };
type Track = { status: 'CANDIDATE_CURRENT' | 'HELD_STALE_NO_CURRENT_SUPPORT'; center_m: Vec; endpoints_m: [Vec, Vec]; missed_windows: number };
type Window = { first_frame: number; last_frame: number; start_capture_s: number; end_capture_s: number; result: Fit | null; track: Track | null; reason?: string | null };
type CausalResult = {forecast?: {target_frame:number; endpoints_m:[Vec,Vec]} | null; status:string; source_frame?:number; last_direct_frame?:number; age_frames?:number; center_m?:Vec; endpoints_m?:[Vec,Vec]; range_m?:number; reason?:string};
type Session = { session: number; name: string; windows: Window[] };
type Cloud = { points: Vec[]; refs?: [number, number][]; total_points: number; sampled: boolean };
type SceneInfo = {count:number; start:number; end:number; frames:number; skipped:number; future:boolean};
type DurationRow = {session:number; segment:string; end_frame:number; duration_s:number|string; span_s:number; valid_points_in_corridor:number; occupied_of_6_bins:number};
const sceneSettings: Settings = { color:'distance', size:2, opacity:1, min:0, max:1200, accumulation:0, grid:true, gridSize:10, axes:true, budget:0, navigation:'rotate', showMotion:false };
const reportStats = () => {};
// Display-only rotation: preserve the sensor origin and all pairwise distances.
const levelRotation = new Quaternion().setFromUnitVectors(new Vector3(...groundConfig.normal as Vec).normalize(), new Vector3(0, 0, 1));
function levelPoint(point: Vec): Vec {
  const p = new Vector3(...point).applyQuaternion(levelRotation);
  return [p.x, p.y, p.z];
}


function DurationComparison() {
  const [rows, setRows] = useState<DurationRow[]>([]);
  const [choice, setChoice] = useState(2);
  const [failure, setFailure] = useState(false);
  useEffect(() => { fetch('/api/rope-demo/duration-comparison').then(r => { if (!r.ok) throw Error(); return r.json(); }).then(v => setRows(v.metrics)).catch(() => setFailure(true)); }, []);
  const segment = choice === 2 ? 'near31' : 'near40';
  const values = rows.filter(r => r.session === choice && r.segment === segment);
  return <div className="rope-duration"><h3>积累时长对照 · 原始点</h3>
    <p className="wire-muted">沿你标出的线身，去掉两端各 1 m，统计 0.5 m 走廊内原始点及 6 段覆盖；只是位置引导的探索，不等于已确认绳子回波或自动识别率。三个终点窗相互分离，同一终点的不同时长窗口互相重叠。</p>
    <label>位置 <select aria-label="时长对照位置" value={choice} onChange={e => setChoice(Number(e.target.value))}><option value={2}>第 2 包 · 约 31 m</option><option value={3}>第 3 包 · 约 40 m</option></select></label>
    {failure ? <p>时长对照数据不可用。</p> : !values.length ? <p>正在读取时长对照…</p> : <div style={{overflowX:'auto'}}><table><thead><tr><th>终点帧</th><th>窗口</th><th>实际跨度</th><th>有绳区域点数</th><th>6 段覆盖</th><th>无绳同位置点数</th></tr></thead><tbody>{values.map(r => { const bg=rows.find(x => x.session===1 && x.segment===segment && x.end_frame===r.end_frame && x.duration_s===r.duration_s); return <tr key={`${r.end_frame}-${r.duration_s}`}><td>{r.end_frame}</td><td>{r.duration_s==='single_frame'?'单帧':`${r.duration_s} 秒`}</td><td>{r.span_s.toFixed(3)} 秒</td><td>{r.valid_points_in_corridor}</td><td>{r.occupied_of_6_bins}/6</td><td>{bg?.valid_points_in_corridor ?? '—'}</td></tr>; })}</tbody></table></div>}
    <p className="wire-muted">2 秒仅是这组三个窗口里六段均有点的观察，并非经过验证的最短识别时间；运动目标长窗会拖影。</p>
  </div>;
}

function Projection({ title, points, outside, outsideBox, track, axes, limits }: { title: string; points: Vec[]; outside: boolean[]; outsideBox: boolean[]; track: Track | null; axes: [number, number]; limits: [[number, number], [number, number]] }) {
  const [i, j] = axes;
  const X = (p: Vec) => 30 + (p[i] - limits[0][0]) / (limits[0][1] - limits[0][0]) * 340;
  const Y = (p: Vec) => 190 - (p[j] - limits[1][0]) / (limits[1][1] - limits[1][0]) * 165;
  const ends = track?.endpoints_m;
  const stale = track?.status === 'HELD_STALE_NO_CURRENT_SUPPORT';
  return <div className="rope-projection"><strong>{title}</strong><svg viewBox="0 0 400 220" role="img" aria-label={`${title}候选点与拟合框`}>
    <rect x="30" y="25" width="340" height="165" fill="#0b1722" stroke="#385465" />
    {[0, 1, 2, 3, 4].map(k => <g key={k}><line x1={30 + 85*k} x2={30 + 85*k} y1="25" y2="190" stroke="#203746"/><line x1="30" x2="370" y1={25 + 41.25*k} y2={25 + 41.25*k} stroke="#203746"/></g>)}
    {points.map((p, k) => <circle key={k} cx={X(p)} cy={Y(p)} r="1.7" fill={outsideBox[k] ? "#ff70b0" : outside[k] ? "#ffcf55" : "#65d8c1"} opacity=".85" />)}
    {ends && <g stroke={stale ? '#e6b56b' : '#ff956f'} fill="none" strokeWidth="2" strokeDasharray={stale ? '5 5' : '0'}>
      <line x1={X(ends[0])} y1={Y(ends[0])} x2={X(ends[1])} y2={Y(ends[1])}/>
      <rect x={Math.min(X(ends[0]),X(ends[1]))-5} y={Math.min(Y(ends[0]),Y(ends[1]))-5} width={Math.abs(X(ends[0])-X(ends[1]))+10} height={Math.abs(Y(ends[0])-Y(ends[1]))+10} />
    </g>}
    <text x="30" y="210" fill="#91a7b3" fontSize="10">{limits[0][0]} m</text><text x="335" y="210" fill="#91a7b3" fontSize="10">{limits[0][1]} m</text>
  </svg></div>;
}

export function RopeReplay() {
  const [sessions, setSessions] = useState<Session[]>([]);
  const [mode, setMode] = useState<'near'|'review'|'body'>('review');
  const [sessionId, setSessionId] = useState(2);
  const [index, setIndex] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [rolling, setRolling] = useState(false);
  const [rollingFrame, setRollingFrame] = useState(0);
  const [rollingCount, setRollingCount] = useState('5');
  const [totalFrames, setTotalFrames] = useState(0);
  const [rollingReady, setRollingReady] = useState(false);
  const [causal, setCausal] = useState<{frame:number; session:number; count:string; result:CausalResult} | null>(null);
  const [causalError, setCausalError] = useState('');
  const [cloud, setCloud] = useState<Cloud | null>(null);
  const [scene, setScene] = useState<MapCloud | null>(null);
  const [sceneInfo, setSceneInfo] = useState<SceneInfo | null>(null);
  const [accumulation, setAccumulation] = useState('50');
  const [anchor, setAnchor] = useState<'center'|'causal'>('center');
  const [showSupport, setShowSupport] = useState(true);
  const [dimBackground, setDimBackground] = useState(true);
  const [level, setLevel] = useState(false);
  const [follow, setFollow] = useState(true);
  const [error, setError] = useState('');
  useEffect(() => { setSessions([]); setError(''); fetch(`/api/rope-demo?mode=${mode}`).then(r => { if (!r.ok) throw new Error(`HTTP ${r.status}`); return r.json(); }).then(v => setSessions(v.sessions)).catch(e => setError(String(e))); }, [mode]);
  const session = sessions.find(s => s.session === sessionId);
  const windows = session?.windows ?? [];
  const current = windows[index];
  useEffect(() => {
    setCausal(null); setCausalError('');
    if (!rolling) return;
    if (![1,9].includes(sessionId)) {setCausalError('该段尚无逐窗跟踪结果'); return;}
    const controller=new AbortController();
    fetch(`/api/rope-demo/${sessionId}/causal-track?frame=${rollingFrame}&count=${rollingCount}`,{signal:controller.signal})
      .then(r=>{if(!r.ok) throw new Error(`HTTP ${r.status}`); return r.json();})
      .then(v=>setCausal({frame:rollingFrame,session:sessionId,count:rollingCount,result:v.result}))
      .catch(e=>{if(e.name !== 'AbortError') setCausalError(`跟踪结果不可用：${String(e)}`);});
    return ()=>controller.abort();
  }, [rolling,rollingFrame,sessionId,rollingCount]);
  const cr=causal?.frame === rollingFrame && causal?.session === sessionId && causal?.count === rollingCount ? causal.result : null;
  const rollingTrack: Track | null = cr?.center_m && cr.endpoints_m ? {center_m:cr.center_m,endpoints_m:cr.endpoints_m,status: ['ACQUIRED','REACQUIRED','TRACKING'].includes(cr.status) ? 'CANDIDATE_CURRENT' : 'HELD_STALE_NO_CURRENT_SUPPORT',missed_windows:0} : null;
  const activeTrack = rolling ? rollingTrack : current?.track;
  const forecastPath = useMemo(() => {
    if (!rolling || !cr?.endpoints_m || !cr.forecast) return undefined;
    const [a, b] = cr.endpoints_m;
    const [nextA, nextB] = cr.forecast.endpoints_m;
    return [[a, nextA, nextB, b].map(p => level ? levelPoint(p) : p)];
  }, [rolling, cr, level]);

  const outside = useMemo(() => {
    const ends = current?.track?.status === 'CANDIDATE_CURRENT' ? current.track.endpoints_m : null;
    if (!ends || !cloud) return [];
    const axis = ends[1].map((v, i) => v - ends[0][i]);
    const length2 = axis.reduce((sum, v) => sum + v * v, 0);
    return cloud.points.map(p => {
      const t = p.reduce((sum, v, i) => sum + (v - ends[0][i]) * axis[i], 0);
      return length2 > 0 && (t < 0 || t > length2);
    });
  }, [cloud, current?.track]);
  const groundBox = useMemo(() => {
    if (!activeTrack) return null;
    const [a,b] = activeTrack.endpoints_m.map(p => new Vector3(...levelPoint(p)));
    const along = new Vector3(b.x-a.x,b.y-a.y,0); const length=along.length();
    if (length < 1e-6) return null;
    along.normalize(); const side=new Vector3(-along.y,along.x,0);
    const lo=Math.min(a.z,b.z)-.25, hi=Math.max(a.z,b.z)+.25;
    const base=[a.clone().addScaledVector(side,-.25),b.clone().addScaledVector(side,-.25),b.clone().addScaledVector(side,.25),a.clone().addScaledVector(side,.25)];
    const vec=(p:Vector3):Vec=>[p.x,p.y,p.z];
    const leveled=[...base.map(p=>vec(p.clone().setZ(lo))),...base.map(p=>vec(p.clone().setZ(hi)))];
    const raw=leveled.map(p=>vec(new Vector3(...p).applyQuaternion(levelRotation.clone().invert())));
    return {a,along,side,length,lo,hi,leveled,raw};
  }, [activeTrack]);
  const outsideBox = useMemo(() => {
    if (!groundBox || !cloud || current?.track?.status !== 'CANDIDATE_CURRENT') return [];
    return cloud.points.map(p=>{const q=new Vector3(...levelPoint(p)),d=q.clone().sub(groundBox.a),t=d.dot(groundBox.along); return t<0 || t>groundBox.length || Math.abs(d.dot(groundBox.side))>.25 || q.z<groundBox.lo || q.z>groundBox.hi;});
  }, [cloud,current?.track,groundBox]);
  const displayedTrack = useMemo(() => {
    if (!activeTrack || !level) return activeTrack ?? null;
    return {...activeTrack, center_m: levelPoint(activeTrack.center_m), endpoints_m: activeTrack.endpoints_m.map(levelPoint) as [Vec, Vec]};
  }, [activeTrack, level]);
  const displayedBox=groundBox ? (level ? groundBox.leveled : groundBox.raw) : undefined;
  const estimatedHeight=current?.track?.status === 'CANDIDATE_CURRENT' ? levelPoint(current.track.center_m)[2]+groundConfig.offset_m : null;
  const displayedScene = useMemo(() => {
    if (!scene || !level) return scene;
    const positions = new Float32Array(scene.positions.length);
    const p = new Vector3();
    for (let i = 0; i < positions.length; i += 3) {
      p.set(scene.positions[i], scene.positions[i + 1], scene.positions[i + 2]).applyQuaternion(levelRotation);
      positions.set([p.x, p.y, p.z], i);
    }
    return {...scene, key: `${scene.key}-level`, positions};
  }, [scene, level]);
  const markers = useMemo(() => (showSupport ? cloud?.points ?? [] : []).map((position, i) => ({position: level ? levelPoint(position) : position, color:(outsideBox[i] ? [1,0.44,0.69] : outside[i] ? [1,0.81,0.33] : [0.2,1,0.85]) as [number,number,number]})), [cloud, showSupport, level, outside, outsideBox]);
  useEffect(() => { if (rolling || !playing || !windows.length) return; const timer = window.setInterval(() => setIndex(i => { if (i >= windows.length - 1) { setPlaying(false); return i; } return i + 1; }), 2000); return () => window.clearInterval(timer); }, [playing, windows.length, rolling]);
  useEffect(() => {
    setCloud(null);
    if (!current || current.track?.status !== 'CANDIDATE_CURRENT') return;
    const controller = new AbortController();
    fetch(`/api/rope-demo/${sessionId}/${current.first_frame}/cloud?mode=${mode}`, { signal: controller.signal }).then(r => { if (!r.ok) throw new Error(`HTTP ${r.status}`); return r.json(); }).then(setCloud).catch(e => { if (e.name !== 'AbortError') setError(`候选点加载失败：${String(e)}`); });
    return () => controller.abort();
  }, [mode, sessionId, current?.first_frame, current?.track?.status]);
  useEffect(() => {
    setScene(null); setSceneInfo(null);
    if (!current) return;
    if (rolling) {
      const controller = new AbortController(); setRollingReady(false);
      fetch(`/api/rope-demo/${sessionId}/rolling?end_frame=${rollingFrame}&count=${rollingCount}`, {signal:controller.signal}).then(async r => {
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        const positions=new Float32Array(await r.arrayBuffer()), count=Number(r.headers.get('X-Point-Count'));
        if (positions.length !== count*3) throw new Error('点云长度不匹配');
        setTotalFrames(Number(r.headers.get('X-Total-Frames')));
        setScene({key:`rolling-${sessionId}-${rollingFrame}-${rollingCount}`,positions,intensity:new Float32Array(count)});
        setSceneInfo({count,start:Number(r.headers.get('X-Frame-Start')),end:Number(r.headers.get('X-Frame-End')),frames:Number(r.headers.get('X-Frame-Count')),skipped:Number(r.headers.get('X-Frame-Skipped')),future:false});
        setRollingReady(true);
      }).catch(e => {if(e.name !== 'AbortError') {setError(`滚动回放失败：${String(e)}`);setPlaying(false);}});
      return () => controller.abort();
    }
    const controller = new AbortController();
    const query = new URLSearchParams({mode});
    if (accumulation !== 'window') { query.set('accumulation', accumulation); query.set('anchor', anchor); }
    fetch(`/api/rope-demo/${sessionId}/${current.first_frame}/scene?${query}`, {signal:controller.signal}).then(async r => {
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      const positions = new Float32Array(await r.arrayBuffer());
      const count = Number(r.headers.get('X-Point-Count'));
      if (positions.length % 3 || positions.length / 3 !== count) throw new Error('点云长度不匹配');
      const start=Number(r.headers.get('X-Frame-Start')), end=Number(r.headers.get('X-Frame-End'));
      const frames=Number(r.headers.get('X-Frame-Count')), skipped=Number(r.headers.get('X-Frame-Skipped') ?? 0);
      const future=r.headers.get('X-Window-Contains-Future') === 'true';
      if (![start,end,frames,skipped].every(Number.isFinite)) throw new Error('帧范围无效');
      setScene({key:`${sessionId}-${current.first_frame}-${accumulation}-${anchor}`, positions, intensity:new Float32Array(count)});
      setSceneInfo({count,start,end,frames,skipped,future});
    }).catch(e => { if (e.name !== 'AbortError') setError(`场景点云加载失败：${String(e)}`); });
    return () => controller.abort();
  }, [mode, sessionId, current?.first_frame, accumulation, anchor, rolling, rollingFrame, rollingCount]);
  useEffect(() => {
    if (!rolling || !playing || !rollingReady || !totalFrames || (!cr && !causalError)) return;
    if (rollingFrame >= totalFrames-1) {setPlaying(false); return;}
    const timer=window.setTimeout(()=>setRollingFrame(f=>f+1), 250);
    return ()=>window.clearTimeout(timer);
  }, [rolling, playing, rollingReady, rollingFrame, totalFrames, cr, causalError]);
  const label = current?.track?.status === 'CANDIDATE_CURRENT' ? '当前窗口线形候选' : current?.track ? '缺测 · 保留上一结果' : '无候选';
  const distance = current?.track?.status === 'CANDIDATE_CURRENT' ? current.result?.mean_range_m : null;
  const ends = current?.track?.endpoints_m;
  const limits = (axis:number): [number,number] => ends ? [Math.min(ends[0][axis], ends[1][axis])-2, Math.max(ends[0][axis], ends[1][axis])+2] : (axis===0?[26.5,43]:axis===1?[-16,1]:[7,17]);
  return <section className="wire-card rope-replay" aria-label="固定雷达绳索回放实验">
    <div className="wire-section-head"><h2>固定雷达 · 绳索距离回放</h2><span>开发实验 / 非实时 / 未验收</span></div>
    <p className="rope-intro">使用第一包无绳背景对比后续录制。线框是候选点的拟合范围；候选可能混有人和背景，距离不是已验证的识别量程。</p>
    {error && <div className="wire-error">{error}</div>}
    {!sessions.length ? <p className="wire-muted">正在读取实验记录……</p> : <>
      <div className="rope-controls"><label>回放模式<select aria-label="回放模式" value={mode} onChange={e => { setMode(e.target.value as 'near'|'review'|'body'); setIndex(0); setPlaying(false); }}><option value="review">逐包候选复核 · 事后引导</option><option value="body">中段线形候选 · 探索筛选</option><option value="near">近距固定 ROI · 2 秒</option></select></label><label>录制会话<select value={sessionId} onChange={e => { setSessionId(Number(e.target.value)); setIndex(0); setRollingFrame(0); setPlaying(false); }}>
        {sessions.map(s => <option value={s.session} key={s.session}>第 {s.session} 段 · {s.name}{s.session === 1 ? '（无绳背景）' : ''}</option>)}
      </select></label><button onClick={() => setPlaying(!playing)} disabled={!windows.length}>{playing ? '暂停' : rolling ? '逐帧播放' : '播放窗口'}</button><button onClick={() => { setPlaying(false); setIndex(0); setRollingFrame(0); }} disabled={!windows.length}>回到开头</button></div>
      {!current ? <p className="wire-muted">该会话没有完整窗口。</p> : <>
        {!rolling && <><div className="rope-metrics"><div><small>窗口状态</small><strong>{label}</strong></div><div><small>候选中心距雷达</small><strong>{distance == null ? '—' : `${distance.toFixed(1)} m`}</strong></div><div><small>候选中心到拟合面 · 未标定</small><strong>{estimatedHeight == null ? '—' : `${estimatedHeight.toFixed(2)} m`}</strong></div><div><small>抓包相对时间</small><strong>{current.start_capture_s.toFixed(1)}–{current.end_capture_s.toFixed(1)} s</strong></div><div><small>窗口支撑</small><strong>{current.track?.status === 'CANDIDATE_CURRENT' && current.result ? `${current.result.points} 点 / ${current.result.frames} 帧` : '—'}</strong></div></div>
        <input aria-label="选择回放窗口" className="rope-slider" type="range" min="0" max={windows.length - 1} value={index} onChange={e => { setIndex(Number(e.target.value)); setPlaying(false); }}/>
        <div className="rope-window-label">窗口 {index + 1} / {windows.length} · 帧 {current.first_frame}–{current.last_frame} · 抓包帧首跨度 {(current.end_capture_s-current.start_capture_s).toFixed(2)} 秒，运动时可能拖影</div>
        {mode === 'body' && <p className="wire-muted">中段几何筛选会裁掉两端真实线点，无法保证去除人物或背景；支撑不足显示未知。{current.reason ? ` 本窗原因：${current.reason}。` : ''}此模式尚未使用地面高度门限。</p>}
        </>}
        <div className="rope-controls"><label><input type="checkbox" checked={rolling} onChange={e=>{setPlaying(false);setRollingFrame(0);setRolling(e.target.checked);}}/> 逐帧滚动回放（仅显示）</label>{rolling && <><label>滚动叠加 <select aria-label="滚动叠加帧数" value={rollingCount} onChange={e=>{setPlaying(false);setRollingCount(e.target.value);}}><option value="5">5 帧</option><option value="10">10 帧</option></select></label><label>当前帧 <input aria-label="滚动当前帧" type="range" min="0" max={Math.max(0,totalFrames-1)} value={rollingFrame} onChange={e=>{setPlaying(false);setRollingFrame(Number(e.target.value));}}/> {rollingFrame} / {Math.max(0,totalFrames-1)}</label></>}</div>
        {rolling && <><div className="rope-metrics"><div><small>移动线候选状态</small><strong>{causalError || (cr ? ({ACQUIRED:'当前拟合 · 初次发现',REACQUIRED:'当前拟合 · 重新关联',TRACKING:'当前拟合',HELD_LAST_FIT:'上次拟合 · 等待更新',SPARSE_FIT_HISTORY:'历史补拟合',HELD_PREDICTED:'预测',UNKNOWN_LINE:'未知 / 失锁'} as Record<string,string>)[cr.status] || cr.status : '读取中')}</strong></div><div><small>候选中心距雷达 · 米</small><strong>{cr?.range_m == null ? '—' : `${cr.range_m.toFixed(2)} m`}</strong></div><div><small>结果帧 / 最后当前拟合帧</small><strong>{cr?.source_frame ?? '—'} / {cr?.last_direct_frame ?? '—'}</strong></div><div><small>当前拟合来源年龄</small><strong>{cr?.age_frames == null ? '—' : `${cr.age_frames} 帧`}</strong></div></div><p className="wire-muted">离线因果回放：使用本批开发结果，约每 5 帧更新，不读未来结果；更新间隔显示旧拟合，历史和预测单独标记，距最后当前拟合超过 10 帧即显示未知。距离为候选中心到雷达原点，未经独立真值核实。播放速度受解码绘制影响，不是设备实时性能。</p></>}
        {rolling && <p className="wire-muted">{cr?.forecast ? `青色折线连接当前两端与第 ${cr.forecast.target_frame} 帧的预计线段。两端取自线形拟合，持线人身份待核实。` : "暂无下一步预测路径。"}</p>}
        <div className="rope-scene-heading"><strong>全场点云 · 三维视角</strong><label><input type="checkbox" checked={follow} onChange={e => setFollow(e.target.checked)}/> 跟随当前候选线段</label></div>
        <div className="rope-controls"><label style={{display:rolling ? "none" : undefined}}>场景叠加帧数<select aria-label="场景叠加帧数" value={accumulation} onChange={e => setAccumulation(e.target.value)}><option value="window">原检测窗口</option><option value="1">1 帧</option><option value="10">10 帧</option><option value="50">50 帧</option><option value="100">100 帧</option><option value="200">200 帧</option><option value="all">整段</option></select></label><label style={{display:rolling ? "none" : undefined}}>叠加方式<select aria-label="叠加方式" value={anchor} disabled={accumulation === 'window'} onChange={e => setAnchor(e.target.value as 'center'|'causal')}><option value="center">居中 · 离线</option><option value="causal">仅当前及之前</option></select></label><label style={{display:rolling ? "none" : undefined}}><input type="checkbox" checked={showSupport} onChange={e => setShowSupport(e.target.checked)}/> 显示候选支撑点</label><label style={{display:rolling ? "none" : undefined}}><input type="checkbox" checked={dimBackground} onChange={e => setDimBackground(e.target.checked)}/> 淡化候选附近以外的点</label><label><input type="checkbox" checked={level} onChange={e => setLevel(e.target.checked)}/> 候选平面配平（仅显示）</label></div>
        <div className="rope-scene"><CloudView frames={[]} settings={sceneSettings} capture={`rope-${sessionId}-${level ? "level" : "raw"}`} focusIndex={current.first_frame} map={displayedScene} trajectory={forecastPath} ropeTrack={displayedTrack} ropeBoxCorners={displayedBox} followRope={follow} dimOutsideRope={rolling ? false : dimBackground} markers={rolling ? [] : markers} markerSize={3} onStats={reportStats}/></div>
        <p className="wire-muted">{sceneInfo === null ? '正在读取场景点云…' : `${rolling ? '滚动显示' : '场景'}帧 ${sceneInfo.start}–${sceneInfo.end}，有效 ${sceneInfo.frames} 帧${sceneInfo.skipped ? `，跳过 ${sceneInfo.skipped} 个不完整帧` : ''}，加载全场有效点 ${sceneInfo.count.toLocaleString()}，不抽样。${sceneInfo.future ? ' 包含当前检测窗之后的帧，仅供离线观察。' : ''}`} 淡化仅改变显示亮度，没有当前候选时不淡化。候选中心高度为到拟合面的有符号法向距离，并非已标定离地高度。地面质量 GROUND_UNKNOWN：候选平面未经独立标定，远场一致性下降；不使用 0.5–2 m 硬过滤。配平仅将场景、支撑点和框一起旋转，保持雷达原点及距离，坐标轴和跟随视角同步使用显示坐标；不是重力标定或检测结果。{rolling ? "滚动回放显示已计算的因果跟踪候选，黄色虚线为保留、历史或预测结果；不会重新运行检测。" : "叠加只改变场景显示，候选点、拟合框和距离仍来自上方原检测窗口，不会重新识别。运动目标长窗可能拖影；橙色为候选拟合框，黄色虚线是旧框。"}无当前候选时视角停在上次位置；鼠标拖动旋转、滚轮缩放。</p>
        {!rolling && <><div className="rope-charts"><Projection title="原始雷达坐标 · 俯视 X / Y" points={cloud?.points ?? []} outside={outside} outsideBox={outsideBox} track={current.track} axes={[0,1]} limits={[limits(0),limits(1)]}/><Projection title="原始雷达坐标 · 侧视 X / Z" points={cloud?.points ?? []} outside={outside} outsideBox={outsideBox} track={current.track} axes={[0,2]} limits={[limits(0),limits(2)]}/><Projection title="原始雷达坐标 · 正视 Y / Z" points={cloud?.points ?? []} outside={outside} outsideBox={outsideBox} track={current.track} axes={[1,2]} limits={[limits(1),limits(2)]}/></div>
        <p className="wire-muted">粉色点：位于三维显示框外的候选支撑；黄色点：框内但沿拟合轴投影位于端点之外的候选支撑（不等于已确认绳点或空间框外）；青色：其余候选支撑点{cloud?.sampled ? `（显示 ${cloud.points.length}/${cloud.total_points}，已抽样）` : ''}；橙红：拟合线与投影框；黄色虚线：仅保留的旧结果，无当前支撑。框的宽度为显示留白，不代表绳径或真实端点。</p>
        {outsideBox.some(Boolean) && <details><summary>查看三维框外候选来源（{outsideBox.filter(Boolean).length}{cloud?.sampled ? '，抽样' : ''}）</summary><p className="wire-muted">帧索引:帧内点索引；归属待复核。框沿候选水平线方向并垂直候选平面；框外候选不能自动认定为线体。</p><div style={{maxHeight:120, overflow:'auto'}}>{cloud?.refs ? cloud.refs.filter((_, i) => outsideBox[i]).map(([f,p]) => `${f}:${p}`).join('、') : '当前服务尚未提供索引，请使用更新后的服务。'}</div></details>}
        {outside.some(Boolean) && <details><summary>查看端点外候选来源（{outside.filter(Boolean).length}{cloud?.sampled ? '，抽样' : ''}）</summary><p className="wire-muted">帧索引:帧内点索引；归属待复核。</p><div style={{maxHeight:120, overflow:'auto'}}>{cloud?.refs ? cloud.refs.filter((_, i) => outside[i]).map(([f,p]) => `${f}:${p}`).join('、') : '当前服务尚未提供索引，请使用更新后的服务。'}</div></details>}
        </>}
        <div className="rope-distance-title">本段各窗口候选中心距离 <span>空白表示无当前关联候选</span></div>
        <div className="rope-bars" role="group" aria-label="各窗口候选中心距离">
          {windows.map((w,k) => { const d = w.track?.status === 'CANDIDATE_CURRENT' ? w.result?.mean_range_m : null; return <button key={w.first_frame} className={k===index?'selected':''} onClick={() => {setPlaying(false);setIndex(k);}} title={`${w.start_capture_s.toFixed(1)} 秒：${d == null ? '无当前候选' : `${d.toFixed(1)} 米`}`} aria-label={`${w.start_capture_s.toFixed(1)} 秒 ${d == null ? '无当前候选' : `${d.toFixed(1)} 米`}`}><span style={{height:d == null?'2px':`${Math.max(2, Math.min(100, d / 100 * 100))}%`}} className={d == null?'missing':''}/></button>; })}
        </div>
        <p className="wire-muted">{mode !== 'near' ? '逐包复核采用看过数据后为各包人工选定的区域；跑动段使用整段事后人工轨迹引导。候选可能含人体或背景，不是实时自动跟踪，也未独立验收。第 2–8 段仅展示各自一个约 5 秒窗口；跑动段为约 1 秒窗口。' : '固定范围 X 26.5–43、Y −16–1、Z 7–17 m；超出范围未搜索。第 4–8 段及跑动初段无候选不能解释为现场无绳或已确定漏检。'} 距离为候选点中心距雷达。第一包前 300 帧用于建立背景，展示其后的完整窗口；未展示的时段不代表无绳。</p>
      </>}
    </>}
    <DurationComparison />
  </section>;
}

type PlaygroundGround = {
  status: string;
  reason: string | null;
  normal: Vec | null;
  offset_m: number | null;
  level_rotation: [Vec, Vec, Vec] | null;
  reliable_max_range_m: number | null;
};
type HolderCandidate = {
  end_index: number;
  centroid_m: Vec;
  aabb_min_m: Vec;
  aabb_max_m: Vec;
  point_count: number;
  vertical_span_m: number;
  density_ratio: number;
};
type MovingObjectRow = {
  object_id: string;
  track_state: string;
  motion_state: string;
  semantic_label: string;
  semantic_confidence: number;
  semantic_is_unknown: boolean;
  unknown_reason?: string | null;
  size_tier: string;
  linked_wire_track_id?: string | null;
  center_m: Vec;
  center_leveled_m?: Vec;
  range_m: number;
  velocity_mps: Vec;
  speed_mps: number;
  net_displacement_m?: number;
  bbox_min_m?: Vec;
  bbox_max_m?: Vec;
  bbox_3d_leveled?: {
    center_m: Vec;
    size_lwh_m: Vec;
    yaw_rad: number;
    z_rel_min_m: number;
    z_rel_max_m: number;
  } | null;
  size_m?: Vec;
  body_height_robust_m?: number;
  yaw_rad?: number;
  z_rel_min_m?: number;
  z_rel_max_m?: number;
  ground_contact_ratio?: number;
  accumulated_3d_points?: number;
  point_count?: number;
  hits?: number;
  history_centers_m?: Vec[];
};
type MovingObjectSummary = {
  total_count: number;
  moving_count: number;
  stopped_human_count?: number;
  quasi_static_count?: number;
  confirmed_count?: number;
  coasting_count?: number;
  active_internal_tracks?: number;
  raw_cluster_count?: number;
  suppressed_static_count?: number;
  class_counts?: Record<string, number>;
  moving_class_counts?: Record<string, number>;
};
type PlaygroundFrameRow = {
  status: string;
  transition?: string | null;
  evidence_role?: string;
  is_causal?: boolean;
  query_frame?: number;
  source_frame?: number | null;
  last_direct_frame?: number | null;
  direct_age_frames?: number | null;
  window_frames_requested?: number;
  window_frames_actual?: number;
  window_policy_reason?: string | null;
  window_start_frame?: number;
  window_end_frame?: number;
  window_span_s?: number;
  ground_status?: string;
  ground_reliable_max_range_m?: number | null;
  center_m?: Vec;
  center_range_m?: number | null;
  nearest_distance_m?: number | null;
  span_m?: number | null;
  locked_length_m?: number | null;
  raw_observed_span_m?: number | null;
  raw_observed_segment_m?: [Vec, Vec] | null;
  track_confidence?: number | null;
  length_confidence?: number | null;
  length_change_diagnosis?: string | null;
  length_constrained?: boolean;
  length_radar_dropout_likely?: boolean;
  rms_orthogonal_m?: number | null;
  sag_amplitude_m?: number | null;
  support_point_count?: number;
  outside_box_count?: number;
  active_track_count?: number;
  tracks?: Array<{
    track_id?: string;
    status: string;
    measured_segment_m?: [Vec, Vec] | null;
    predicted_segment_m?: [Vec, Vec] | null;
    center_range_m?: number | null;
  }>;
  ego_motion_status?: string | null;
  ego_motion_compensated?: boolean;
  deskew_velocity_refined?: boolean;
  measured_segment_m?: [Vec, Vec] | null;
  predicted_segment_m?: [Vec, Vec] | null;
  extrapolated_endpoints_m?: [Vec, Vec] | null;
  forecast_endpoints_m?: [Vec, Vec] | null;
  forecast_target_frame?: number | null;
  box_corners?: Vec[] | null;
  holder_candidates?: HolderCandidate[];
  processing_ms?: number;
  deskew_applied?: boolean;
  deskew_eligible?: boolean;
  deskew_velocity_mps?: Vec | null;
  deskew_speed_perp_mps?: number | null;
  deskew_window_frames?: number;
  deskew_rms_raw_vs_shifted?: {
    raw_rms_m: number | null;
    shifted_rms_m: number | null;
    raw_bins: number | null;
    shifted_bins: number | null;
    raw_span_m: number | null;
    shifted_span_m: number | null;
  } | null;
  deskew_fallback_reason?: string | null;
  measurement_time_s?: number | null;
  display_note?: string;
  reason?: string;
  moving_objects?: MovingObjectRow[];
  moving_object_summary?: MovingObjectSummary | null;
};
type PlaygroundSessionSummary = {
  session: number;
  name: string;
  start_frame: number;
  total_frames: number | null;
  background_voxels: number | null;
  ground: PlaygroundGround | null;
  invariant_passed: boolean;
  update_frames: number[];
  summary: {
    updates: number;
    measured_count: number;
    predicted_count: number;
    lost_count: number;
    range_median_m: number | null;
    nearest_median_m: number | null;
    span_median_m: number | null;
    holders_any_updates: number;
  };
};

function applyMat3(R: [Vec, Vec, Vec], p: Vec): Vec {
  return [
    R[0][0] * p[0] + R[0][1] * p[1] + R[0][2] * p[2],
    R[1][0] * p[0] + R[1][1] * p[1] + R[1][2] * p[2],
    R[2][0] * p[0] + R[2][1] * p[1] + R[2][2] * p[2],
  ];
}

function applyMat3T(R: [Vec, Vec, Vec], p: Vec): Vec {
  return [
    R[0][0] * p[0] + R[1][0] * p[1] + R[2][0] * p[2],
    R[0][1] * p[0] + R[1][1] * p[1] + R[2][1] * p[2],
    R[0][2] * p[0] + R[1][2] * p[1] + R[2][2] * p[2],
  ];
}

function buildMovingObjectCorners3D(
  obj: MovingObjectRow,
  level: boolean,
  levelRotation: [Vec, Vec, Vec] | null,
): Vec[] | undefined {
  const b3 = obj.bbox_3d_leveled;
  if (b3 && b3.center_m && b3.size_lwh_m) {
    const [cx, cy, cz] = b3.center_m;
    const hl = Math.max(0.15, b3.size_lwh_m[0]) * 0.5;
    const hw = Math.max(0.15, b3.size_lwh_m[1]) * 0.5;
    const hh = Math.max(0.15, b3.size_lwh_m[2]) * 0.5;
    const yaw = Number(b3.yaw_rad ?? obj.yaw_rad ?? 0);
    const cyaw = Math.cos(yaw), syaw = Math.sin(yaw);
    const local: Vec[] = [
      [-hl,-hw,-hh], [hl,-hw,-hh], [hl,hw,-hh], [-hl,hw,-hh],
      [-hl,-hw, hh], [hl,-hw, hh], [hl,hw, hh], [-hl,hw, hh],
    ];
    return local.map(([lx, ly, lz]) => {
      const rx = lx * cyaw - ly * syaw;
      const ry = lx * syaw + ly * cyaw;
      const pLvl: Vec = [rx + cx, ry + cy, lz + cz];
      if (level) return pLvl;
      if (levelRotation) return applyMat3T(levelRotation, pLvl);
      return [rx + obj.center_m[0], ry + obj.center_m[1], lz + obj.center_m[2]];
    });
  }
  if (obj.bbox_min_m && obj.bbox_max_m) {
    const [x0, y0, z0] = obj.bbox_min_m;
    const [x1, y1, z1] = obj.bbox_max_m;
    const raw: Vec[] = [
      [x0,y0,z0], [x1,y0,z0], [x1,y1,z0], [x0,y1,z0],
      [x0,y0,z1], [x1,y0,z1], [x1,y1,z1], [x0,y1,z1],
    ];
    return level && levelRotation ? raw.map(p => applyMat3(levelRotation, p)) : raw;
  }
  return undefined;
}

const HUMAN_CLASS_CN: Record<string, string> = {
  pedestrian_runner: '行人/跑者',
  wire_holder: '持线人',
  UNKNOWN_MOVING: '未知移动',
};

const PG_STATUS_LABEL: Record<string, string> = {
  MEASURED_CURRENT: '当前实测 (MEASURED_CURRENT)',
  PREDICTED_RECENT: '短期速度预测 (PREDICTED_RECENT)',
  LOST: '失锁 (LOST · 框已清空)',
  NO_TARGET: '无目标 (NO_TARGET)',
  TENTATIVE: '待确认 (TENTATIVE)',
  BOOTSTRAP: '背景自学习 (BOOTSTRAP)',
};

type PlaygroundMode =
  | 'mode_a_dynamic'
  | 'mode_a_nodeskew_dynamic'
  | 'mode_a_f05'
  | 'mode_a_f10'
  | 'mode_a_deskew_f08'
  | 'mode_a_deskew_f10'
  | 'mode_b_self_bootstrap';

const PG_MODE_LABEL: Record<PlaygroundMode, string> = {
  mode_a_dynamic: 'Mode A · 速度+距离自适应滑窗（去畸变 5–15 帧）',
  mode_a_nodeskew_dynamic: 'Mode A · 基线动态滑窗（去畸变关）',
  mode_a_f05: 'Mode A · 固定 5 帧（去畸变关）',
  mode_a_f10: 'Mode A · 固定 10 帧（去畸变关）',
  mode_a_deskew_f08: 'Mode A · 去畸变固定 8 帧',
  mode_a_deskew_f10: 'Mode A · 去畸变固定 10 帧',
  mode_b_self_bootstrap: 'Mode B · 开场 50 帧自建背景',
};

const WINDOW_POLICY_LABEL: Record<string, string> = {
  UNLOCKED_INIT: '未锁定初捕',
  UNLOCKED_SHORT_FALLBACK: '初捕短窗回退',
  RELOCK_FAR: '远距重捕扩窗',
  TENTATIVE_FAR: '远距待确认扩窗',
  STATIC_NEAR: '静止近距',
  STATIC_MID: '静止中距',
  STATIC_FAR: '静止远距扩窗',
  STATIC_FAR_MID_FALLBACK: '远距中窗回退',
  STATIC_SHORT_FALLBACK: '静止短窗回退',
  MOVING_RAW: '无去畸变短窗',
  DESKEW_FAR_SLOW: '去畸变远慢扩窗',
  DESKEW_FAR_MEDIUM: '去畸变远中速扩窗',
  DESKEW_RECEDING_MID: '去畸变径向远离扩窗',
  DESKEW_SPARSE_EXPAND: '去畸变稀疏扩窗回退',
  DESKEW_MEDIUM: '去畸变中速',
  DESKEW_FAST: '去畸变高速收紧',
  DESKEW_SPRINT: '去畸变冲刺收紧',
  DESKEW_SPRINT_FAR: '去畸变远距保底',
  DESKEW_FIXED_TARGET: '去畸变固定窗',
  DESKEW_SHORT_FALLBACK: '去畸变短窗回退',
  FIXED_OVERRIDE: '固定窗覆盖',
  BOOTSTRAP: '背景学习',
};

const LENGTH_DIAG_LABEL: Record<string, string> = {
  CONSISTENT: '长度一致',
  RADAR_PARTIAL_SCAN_SHORT: '雷达局部漏扫·保持绳长',
  CLUTTER_OR_HOLDER_ELONGATION: '端杂点抑制·保持绳长',
  INITIAL_FULL_REVEAL_GROWTH: '初捕扫全收敛',
  LATE_FULL_REVEAL_GROWTH: '持续扫全修正',
  INITIAL_CLEAN_REFINEMENT: '初捕去噪收敛',
  COASTING_HOLD_LENGTH: '外推滑行·保持绳长',
  INITIALIZING: '初捕建立中',
  LOST: '失锁',
  DISABLED: '未启用长度锁定',
};

export function PlaygroundWireReplay() {
  const [pgMode, setPgMode] = useState<PlaygroundMode>('mode_a_dynamic');
  const [availableModes, setAvailableModes] = useState<PlaygroundMode[]>([
    'mode_a_dynamic', 'mode_a_f05', 'mode_a_f10', 'mode_b_self_bootstrap',
  ]);
  const [sessions, setSessions] = useState<PlaygroundSessionSummary[]>([]);
  const [evidenceDir, setEvidenceDir] = useState<string>('');
  const [configSha, setConfigSha] = useState<string>('');
  const [sessionId, setSessionId] = useState<number>(9);
  const [frame, setFrame] = useState<number>(100);
  const [playing, setPlaying] = useState<boolean>(false);
  const [level, setLevel] = useState<boolean>(false);
  const [follow, setFollow] = useState<boolean>(true);
  const [showHolders, setShowHolders] = useState<boolean>(true);
  const [showOutsideSupport, setShowOutsideSupport] = useState<boolean>(true);
  const [showMovingObjects, setShowMovingObjects] = useState<boolean>(true);
  const [rowState, setRowState] = useState<{ session: number; frame: number; mode: string; ground: PlaygroundGround | null; result: PlaygroundFrameRow } | null>(null);
  const [scene, setScene] = useState<MapCloud | null>(null);
  const [sceneInfo, setSceneInfo] = useState<SceneInfo | null>(null);
  const [cloudReady, setCloudReady] = useState<boolean>(false);
  const [liveSupport, setLiveSupport] = useState<{ session: number; frame: number; body: Vec[]; outside: Vec[]; elapsed_ms: number } | null>(null);
  const [liveBusy, setLiveBusy] = useState<boolean>(false);
  const [error, setError] = useState<string>('');

  useEffect(() => {
    const controller = new AbortController();
    fetch('/api/wire/playground/capabilities', { signal: controller.signal })
      .then(r => (r.ok ? r.json() : null))
      .then(cap => {
        if (cap?.available_modes?.length) {
          const valid = (cap.available_modes as string[]).filter((m): m is PlaygroundMode => m in PG_MODE_LABEL);
          if (valid.length) setAvailableModes(valid);
        }
      })
      .catch(() => {});
    return () => controller.abort();
  }, []);

  useEffect(() => {
    setError('');
    setSessions([]);
    const controller = new AbortController();
    fetch(`/api/wire/playground/overview?mode=${pgMode}`, { signal: controller.signal })
      .then(r => { if (!r.ok) throw new Error(`HTTP ${r.status}`); return r.json(); })
      .then(data => {
        setEvidenceDir(data.evidence_dir || '');
        setConfigSha(data.config_sha256 || '');
        setSessions(data.sessions || []);
      })
      .catch(e => { if (e.name !== 'AbortError') setError(`无先验追踪总览不可用：${String(e)}`); });
    return () => controller.abort();
  }, [pgMode]);

  const currentSession = sessions.find(s => s.session === sessionId) ?? sessions[0] ?? null;
  const minFrame = currentSession?.start_frame ?? 0;
  const maxFrame = Math.max(minFrame, (currentSession?.total_frames ?? 1) - 1);
  const safeFrame = Math.max(minFrame, Math.min(maxFrame, frame));

  useEffect(() => {
    if (!currentSession) return;
    setFrame(prev => {
      if (prev < currentSession.start_frame || prev > maxFrame) {
        return currentSession.session === 1 ? Math.max(currentSession.start_frame, 350) : Math.min(maxFrame, Math.max(currentSession.start_frame, 100));
      }
      return prev;
    });
  }, [currentSession?.session, currentSession?.start_frame, maxFrame]);

  useEffect(() => {
    if (!currentSession) return;
    setError('');
    const controller = new AbortController();
    fetch(`/api/wire/playground/sessions/${currentSession.session}/frame?frame=${safeFrame}&mode=${pgMode}`, { signal: controller.signal })
      .then(r => { if (!r.ok) throw new Error(`HTTP ${r.status}`); return r.json(); })
      .then(data => setRowState({ session: currentSession.session, frame: safeFrame, mode: pgMode, ground: data.ground, result: data.result }))
      .catch(e => { if (e.name !== 'AbortError') setError(`帧状态加载失败：${String(e)}`); });
    return () => controller.abort();
  }, [currentSession?.session, safeFrame, pgMode]);

  const activeRow = rowState && rowState.session === currentSession?.session && rowState.frame === safeFrame && rowState.mode === pgMode ? rowState.result : null;
  const activeGround = rowState?.ground ?? currentSession?.ground ?? null;
  const cloudCount = Math.max(
    1,
    Math.min(
      20,
      activeRow?.window_frames_requested ||
        (pgMode === 'mode_a_f10' || pgMode === 'mode_a_deskew_f10' ? 10 : pgMode === 'mode_a_deskew_f08' ? 8 : 5),
    ),
  );

  useEffect(() => {
    if (!currentSession) return;
    setCloudReady(false);
    const controller = new AbortController();
    fetch(`/api/wire/playground/sessions/${currentSession.session}/cloud?end_frame=${safeFrame}&count=${cloudCount}`, { signal: controller.signal })
      .then(async r => {
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        const positions = new Float32Array(await r.arrayBuffer());
        const count = Number(r.headers.get('X-Point-Count'));
        if (positions.length !== count * 3) throw new Error('点云长度不匹配');
        setScene({ key: `pg-${currentSession.session}-${safeFrame}-${cloudCount}`, positions, intensity: new Float32Array(count) });
        setSceneInfo({
          count,
          start: Number(r.headers.get('X-Frame-Start')),
          end: Number(r.headers.get('X-Frame-End')),
          frames: Number(r.headers.get('X-Frame-Count')),
          skipped: Number(r.headers.get('X-Frame-Skipped') ?? 0),
          future: r.headers.get('X-Window-Contains-Future') === 'true',
        });
        setCloudReady(true);
      })
      .catch(e => { if (e.name !== 'AbortError') { setError(`点云加载失败：${String(e)}`); setPlaying(false); } });
    return () => controller.abort();
  }, [currentSession?.session, safeFrame, cloudCount]);

  useEffect(() => {
    if (!playing || !cloudReady || !activeRow) return;
    if (frame >= maxFrame) { setPlaying(false); return; }
    const timer = window.setTimeout(() => setFrame(f => Math.min(maxFrame, f + 5)), 260);
    return () => window.clearTimeout(timer);
  }, [playing, cloudReady, activeRow, frame, maxFrame]);

  const groundUsable = Boolean(activeGround?.level_rotation && activeGround.status !== 'GROUND_UNKNOWN');
  const transformPt = (p: Vec): Vec => (level && groundUsable && activeGround?.level_rotation ? applyMat3(activeGround.level_rotation, p) : p);

  const displayedScene = useMemo(() => {
    if (!scene || !level || !groundUsable || !activeGround?.level_rotation) return scene;
    const R = activeGround.level_rotation;
    const out = new Float32Array(scene.positions.length);
    for (let i = 0; i < out.length; i += 3) {
      const x = scene.positions[i], y = scene.positions[i + 1], z = scene.positions[i + 2];
      out[i] = R[0][0] * x + R[0][1] * y + R[0][2] * z;
      out[i + 1] = R[1][0] * x + R[1][1] * y + R[1][2] * z;
      out[i + 2] = R[2][0] * x + R[2][1] * y + R[2][2] * z;
    }
    return { ...scene, key: `${scene.key}-pglevel`, positions: out };
  }, [scene, level, groundUsable, activeGround]);

  const displayedTrack = useMemo(() => {
    if (!activeRow) return null;
    if (activeRow.status === 'MEASURED_CURRENT' && activeRow.measured_segment_m && activeRow.center_m) {
      return {
        status: 'CANDIDATE_CURRENT',
        center_m: transformPt(activeRow.center_m),
        endpoints_m: [transformPt(activeRow.measured_segment_m[0]), transformPt(activeRow.measured_segment_m[1])] as [Vec, Vec],
      };
    }
    if (activeRow.status === 'PREDICTED_RECENT' && activeRow.predicted_segment_m && activeRow.center_m) {
      return {
        status: 'HELD_STALE_NO_CURRENT_SUPPORT',
        center_m: transformPt(activeRow.center_m),
        endpoints_m: [transformPt(activeRow.predicted_segment_m[0]), transformPt(activeRow.predicted_segment_m[1])] as [Vec, Vec],
      };
    }
    return null;
  }, [activeRow, level, groundUsable, activeGround]);

  const displayedBox = useMemo(() => {
    if (!activeRow?.box_corners || !displayedTrack) return undefined;
    return activeRow.box_corners.map(c => transformPt(c));
  }, [activeRow, displayedTrack, level, groundUsable, activeGround]);

  const dashedPaths = useMemo<DashedPath[]>(() => {
    const out: DashedPath[] = [];
    if (activeRow?.forecast_endpoints_m) {
      out.push({
        points: [transformPt(activeRow.forecast_endpoints_m[0]), transformPt(activeRow.forecast_endpoints_m[1])],
        color: 0x4ade80,
      });
    }
    if (activeRow?.length_constrained && activeRow?.raw_observed_segment_m) {
      out.push({
        points: [transformPt(activeRow.raw_observed_segment_m[0]), transformPt(activeRow.raw_observed_segment_m[1])],
        color: 0xf8fafc,
      });
    }
    if (activeRow?.extrapolated_endpoints_m) {
      out.push({
        points: [transformPt(activeRow.extrapolated_endpoints_m[0]), transformPt(activeRow.extrapolated_endpoints_m[1])],
        color: 0xfbbf24,
      });
    }
    if (Array.isArray(activeRow?.tracks) && activeRow.tracks.length > 1) {
      for (const sec of activeRow.tracks.slice(1)) {
        const seg = sec.measured_segment_m ?? sec.predicted_segment_m;
        if (seg) {
          out.push({
            points: [transformPt(seg[0]), transformPt(seg[1])],
            color: 0xe879f9,
          });
        }
      }
    }
    return out;
  }, [activeRow, level, groundUsable, activeGround]);

  const markers = useMemo<Marker[]>(() => {
    const out: Marker[] = [];
    if (showHolders && activeRow?.holder_candidates) {
      for (const h of activeRow.holder_candidates) {
        out.push({ position: transformPt(h.centroid_m), color: [1.0, 0.62, 0.12] });
      }
    }
    if (showOutsideSupport && liveSupport && liveSupport.session === currentSession?.session && liveSupport.frame === safeFrame) {
      for (const p of liveSupport.body) {
        out.push({ position: transformPt(p), color: [0.18, 0.92, 0.98] });
      }
      for (const p of liveSupport.outside) {
        out.push({ position: transformPt(p), color: [1.0, 0.42, 0.72] });
      }
    }
    return out;
  }, [showHolders, showOutsideSupport, activeRow, liveSupport, currentSession?.session, safeFrame, level, groundUsable, activeGround]);

  const displayedMovingObjects = useMemo<MovingObjectOverlay[]>(() => {
    const raw = activeRow?.moving_objects;
    if (!showMovingObjects || !Array.isArray(raw) || !raw.length) return [];
    const R = groundUsable ? (activeGround?.level_rotation ?? null) : null;
    return raw.map(obj => ({
      object_id: obj.object_id,
      semantic_label: obj.semantic_label,
      motion_state: obj.motion_state,
      track_state: obj.track_state,
      size_tier: obj.size_tier,
      center_m: transformPt(obj.center_m),
      corners_3d: buildMovingObjectCorners3D(obj, level && groundUsable, R),
      velocity_mps: obj.velocity_mps ? (level && R ? applyMat3(R, obj.velocity_mps) : obj.velocity_mps) : undefined,
      speed_mps: obj.speed_mps,
      body_height_robust_m: obj.body_height_robust_m,
      range_m: obj.range_m,
      history_centers_m: obj.history_centers_m ? obj.history_centers_m.map(p => transformPt(p)) : undefined,
    }));
  }, [showMovingObjects, activeRow, level, groundUsable, activeGround]);

  async function runBackendCoreNow() {
    if (!currentSession || liveBusy) return;
    setLiveBusy(true);
    setError('');
    try {
      const resp = await fetch('/api/wire/playground/run', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          session: currentSession.session,
          end_frame: safeFrame,
          span_frames: 35,
          fixed_window_frames:
            pgMode === 'mode_a_f10' || pgMode === 'mode_a_deskew_f10'
              ? 10
              : pgMode === 'mode_a_deskew_f08'
                ? 8
                : pgMode === 'mode_a_f05'
                  ? 5
                  : null,
          deskew_enabled: !(pgMode === 'mode_a_nodeskew_dynamic' || pgMode === 'mode_a_f05' || pgMode === 'mode_a_f10'),
        }),
      });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const data = await resp.json();
      if (data.latest) {
        setRowState({ session: currentSession.session, frame: safeFrame, mode: pgMode, ground: data.ground, result: data.latest });
      }
      setLiveSupport({
        session: currentSession.session,
        frame: safeFrame,
        body: data.body_support_points || [],
        outside: data.outside_box_points || [],
        elapsed_ms: data.elapsed_ms || 0,
      });
    } catch (e) {
      setError(`后端核心即时复算失败：${String(e)}`);
    } finally {
      setLiveBusy(false);
    }
  }

  return (
    <section className="wire-card rope-replay" aria-label="无先验操场细线统一核心追踪">
      <div className="wire-section-head">
        <h2>无先验操场细线追踪（统一 na70_core/wire 核心）</h2>
        <span>REAL_PCAP_DIAGNOSTIC · 纯因果 · NOT_EVALUATED</span>
      </div>
      <p className="rope-intro">
        已移除固定方位扇区、固定高度带与固定线方向常量；同一后端 <code>PlaygroundWireEngine</code> 驱动离线对照与实时流，前端不单独重算识别。
        {evidenceDir ? <> 证据包 <code>{evidenceDir}</code> · 配置 <code>{configSha.slice(0, 12)}</code>。</> : null}
      </p>
      {error && <div className="wire-error" role="alert">{error}</div>}
      {!sessions.length ? (
        <p className="wire-muted">正在加载无先验追踪总览…</p>
      ) : (
        <>
          <div className="rope-controls">
            <label>
              追踪模式
              <select aria-label="无先验追踪模式" value={pgMode} onChange={e => { setPlaying(false); setPgMode(e.target.value as PlaygroundMode); }}>
                {availableModes.map(m => (
                  <option key={m} value={m}>{PG_MODE_LABEL[m]}</option>
                ))}
              </select>
            </label>
            <label>
              录制会话
              <select aria-label="无先验录制会话" value={sessionId} onChange={e => { setPlaying(false); setSessionId(Number(e.target.value)); }}>
                {sessions.map(s => (
                  <option key={s.session} value={s.session}>
                    第 {s.session} 段 · {s.name}{s.session === 1 ? '（无绳留出）' : s.session === 9 ? '（移动）' : ''} · M={s.summary.measured_count}/{s.summary.updates}
                  </option>
                ))}
              </select>
            </label>
            <button onClick={() => setPlaying(p => !p)}>{playing ? '暂停' : '步进播放'}</button>
            <button onClick={() => { setPlaying(false); setFrame(minFrame); }}>回到起点</button>
            <button onClick={runBackendCoreNow} disabled={liveBusy}>
              {liveBusy ? '核心计算中…' : '后端核心复算当前窗'}
            </button>
          </div>

          <div className="rope-controls">
            <label>
              当前帧 ({safeFrame} / {maxFrame})
              <input
                aria-label="无先验当前帧"
                type="range"
                min={minFrame}
                max={maxFrame}
                value={safeFrame}
                onChange={e => { setPlaying(false); setFrame(Number(e.target.value)); }}
              />
            </label>
            <label className="wire-check"><input type="checkbox" checked={level} disabled={!groundUsable} onChange={e => setLevel(e.target.checked)} /> 地面配平（仅显示旋转）</label>
            <label className="wire-check"><input type="checkbox" checked={follow} onChange={e => setFollow(e.target.checked)} /> 跟随实测线段</label>
            <label className="wire-check"><input type="checkbox" checked={showHolders} onChange={e => setShowHolders(e.target.checked)} /> 持线人候选标记（橙）</label>
            <label className="wire-check"><input type="checkbox" checked={showOutsideSupport} onChange={e => setShowOutsideSupport(e.target.checked)} /> 线身/框外点高亮</label>
            <label className="wire-check"><input type="checkbox" checked={showMovingObjects} onChange={e => setShowMovingObjects(e.target.checked)} /> 3D 人体/移动目标立体框</label>
          </div>

          <div className="rope-metrics" data-testid="playground-status-bar">
            <div>
              <small>状态与因果年龄（限龄 ≤10 帧）</small>
              <strong>{activeRow ? (PG_STATUS_LABEL[activeRow.status] || activeRow.status) : '读取中'}</strong>
              <span className="wire-muted">
                {activeRow?.transition ? `转换 ${activeRow.transition} · ` : ''}
                最后实测帧 {activeRow?.last_direct_frame ?? '—'} · 年龄 {activeRow?.direct_age_frames ?? '—'} 帧 · 纯因果
              </span>
            </div>
            <div>
              <small>中心距 / 最近点距（明确区分）</small>
              <strong>
                {activeRow?.center_range_m != null ? `${activeRow.center_range_m.toFixed(2)} m` : '—'}
                {' / '}
                {activeRow?.nearest_distance_m != null ? `${activeRow.nearest_distance_m.toFixed(2)} m` : '—'}
              </strong>
              <span className="wire-muted">
                锁定绳长 {activeRow?.span_m != null ? `${activeRow.span_m.toFixed(2)} m` : '—'}
                {activeRow?.raw_observed_span_m != null ? `（当窗实测 ${activeRow.raw_observed_span_m.toFixed(2)} m）` : ''}
                {' · '}RMS {activeRow?.rms_orthogonal_m != null ? `${activeRow.rms_orthogonal_m.toFixed(3)} m` : '—'}
                {activeRow?.sag_amplitude_m != null ? ` · 垂度 ${activeRow.sag_amplitude_m.toFixed(3)} m` : ''}
                {activeRow?.active_track_count && activeRow.active_track_count > 1 ? ` · 多目标 ${activeRow.active_track_count}` : ''}
              </span>
            </div>
            <div>
              <small>锁定置信度 / 长度恒定诊断</small>
              <strong>
                {activeRow?.track_confidence != null ? `${(activeRow.track_confidence * 100).toFixed(0)}%` : '—'}
                {' / '}
                {activeRow?.length_confidence != null ? `${(activeRow.length_confidence * 100).toFixed(0)}%` : '—'}
              </strong>
              <span className="wire-muted">
                {activeRow?.length_change_diagnosis
                  ? (LENGTH_DIAG_LABEL[activeRow.length_change_diagnosis] || activeRow.length_change_diagnosis)
                  : '—'}
                {activeRow?.length_radar_dropout_likely ? ' · 优先判雷达未扫全' : ''}
              </span>
            </div>
            <div>
              <small>检测窗口与调窗策略</small>
              <strong>
                {activeRow?.window_start_frame != null && activeRow?.window_end_frame != null
                  ? `帧 ${activeRow.window_start_frame}–${activeRow.window_end_frame} (${activeRow.window_frames_actual ?? '—'} 帧)`
                  : '—'}
              </strong>
              <span className="wire-muted">
                {activeRow?.window_policy_reason
                  ? `${WINDOW_POLICY_LABEL[activeRow.window_policy_reason] || activeRow.window_policy_reason} · `
                  : ''}
                跨度 {activeRow?.window_span_s != null ? `${activeRow.window_span_s.toFixed(3)} s` : '—'} · 处理 {activeRow?.processing_ms != null ? `${activeRow.processing_ms.toFixed(1)} ms` : '—'}
              </span>
            </div>
            <div>
              <small>地面质量与持线人剥离</small>
              <strong>{activeGround?.status ?? activeRow?.ground_status ?? 'GROUND_UNKNOWN'}</strong>
              <span className="wire-muted">
                可靠上限 {activeGround?.reliable_max_range_m != null ? `${activeGround.reliable_max_range_m.toFixed(0)} m` : '—'} · 持线人 {activeRow?.holder_candidates?.length ?? 0} · 框外点 {activeRow?.outside_box_count ?? 0}
              </span>
            </div>
            <div>
              <small>因果速度去畸变</small>
              <strong>
                {activeRow?.deskew_applied
                  ? `已激活 (${activeRow.deskew_window_frames ?? activeRow.window_frames_actual ?? '—'} 帧${activeRow.deskew_velocity_refined ? '·4D精修' : ''})`
                  : '未激活'}
              </strong>
              <span className="wire-muted">
                v⊥ {activeRow?.deskew_speed_perp_mps != null ? `${activeRow.deskew_speed_perp_mps.toFixed(2)} m/s` : '—'}
                {' · '}
                {activeRow?.deskew_applied && activeRow.deskew_rms_raw_vs_shifted?.raw_rms_m != null && activeRow.deskew_rms_raw_vs_shifted?.shifted_rms_m != null
                  ? `RMS ${activeRow.deskew_rms_raw_vs_shifted.raw_rms_m.toFixed(3)}→${activeRow.deskew_rms_raw_vs_shifted.shifted_rms_m.toFixed(3)} m`
                  : activeRow?.deskew_fallback_reason
                    ? `未用: ${activeRow.deskew_fallback_reason}`
                    : '未触发'}
              </span>
            </div>
          </div>

          <div className="rope-scene">
            <CloudView
              frames={[]}
              settings={sceneSettings}
              capture={`pg-${currentSession?.session ?? 0}-${level ? 'level' : 'raw'}`}
              focusIndex={safeFrame}
              map={displayedScene}
              dashedPaths={dashedPaths}
              ropeTrack={displayedTrack}
              ropeBoxCorners={displayedBox}
              followRope={follow}
              dimOutsideRope={false}
              markers={markers}
              markerSize={7}
              movingObjects={showMovingObjects ? displayedMovingObjects : undefined}
              onStats={reportStats}
            />
          </div>

          <div className="human-inventory" data-testid="human-3d-inventory">
            <div className="human-inventory-head">
              <h3>全视场 3D 人体与移动目标清单（2.5D 峰值分裂 + 3D 因果微云）</h3>
              <div className="human-pills">
                <span className="human-pill human-pill-runner">
                  行人/跑者 {activeRow?.moving_object_summary?.class_counts?.pedestrian_runner ?? 0}
                </span>
                <span className="human-pill human-pill-holder">
                  持线人 {activeRow?.moving_object_summary?.class_counts?.wire_holder ?? 0}
                </span>
                <span className="human-pill human-pill-stopped">
                  停顿保持 {activeRow?.moving_object_summary?.stopped_human_count ?? 0}
                </span>
                <span className="human-pill human-pill-unknown">
                  未知移动 {activeRow?.moving_object_summary?.class_counts?.UNKNOWN_MOVING ?? 0}
                </span>
                <span className="human-pill">
                  静态抑制 {activeRow?.moving_object_summary?.suppressed_static_count ?? 0}
                </span>
                <span className="human-pill">REAL_PCAP_DIAGNOSTIC · NOT_EVALUATED</span>
              </div>
            </div>
            {Array.isArray(activeRow?.moving_objects) && activeRow.moving_objects.length > 0 ? (
              <div className="human-table-wrap">
                <table className="human-table">
                  <thead>
                    <tr>
                      <th>ID</th>
                      <th>语义类别</th>
                      <th>运动/轨迹状态</th>
                      <th>距离</th>
                      <th>速度</th>
                      <th>3D 稳健身高</th>
                      <th>3D 尺寸 (L×W×H)</th>
                      <th>累积 3D 点</th>
                      <th>尺寸分级</th>
                    </tr>
                  </thead>
                  <tbody>
                    {activeRow.moving_objects.map(obj => {
                      const badgeCls = obj.semantic_label === 'wire_holder'
                        ? 'human-badge human-badge-holder'
                        : obj.semantic_label === 'pedestrian_runner'
                          ? (obj.motion_state === 'STOPPED_HUMAN' ? 'human-badge human-badge-stopped' : 'human-badge human-badge-runner')
                          : 'human-badge human-badge-unknown';
                      const sz = obj.size_m;
                      const szText = sz && sz.length === 3 ? `${sz[0].toFixed(2)}×${sz[1].toFixed(2)}×${sz[2].toFixed(2)} m` : '—';
                      return (
                        <tr key={obj.object_id}>
                          <td><code>{obj.object_id}</code></td>
                          <td>
                            <span className={badgeCls}>{HUMAN_CLASS_CN[obj.semantic_label] || obj.semantic_label}</span>
                            {obj.semantic_is_unknown && obj.unknown_reason ? <small className="wire-muted"> ({obj.unknown_reason})</small> : null}
                          </td>
                          <td>{obj.motion_state} · {obj.track_state}</td>
                          <td>{obj.range_m != null ? `${obj.range_m.toFixed(1)} m` : '—'}</td>
                          <td>{obj.speed_mps != null ? `${obj.speed_mps.toFixed(2)} m/s` : '—'}</td>
                          <td>{obj.body_height_robust_m != null ? `${obj.body_height_robust_m.toFixed(2)} m` : '—'}</td>
                          <td>{szText}</td>
                          <td>{obj.accumulated_3d_points ?? obj.point_count ?? 0}</td>
                          <td>{obj.size_tier}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            ) : (
              <p className="wire-muted" style={{ margin: 0 }}>
                {activeRow?.moving_object_summary
                  ? '当前帧无确认移动目标（空场静态回波已被背景邻接与语义门控抑制）。'
                  : '当前历史预计算包未含 3D 人体字段；点击上方「后端核心复算当前窗」即可实时生成 3D 人体立体框与清单。'}
              </p>
            )}
          </div>

          <p className="wire-muted">
            {sceneInfo
              ? `当前因果点云窗口：帧 ${sceneInfo.start}–${sceneInfo.end}（有效 ${sceneInfo.frames} 帧，${sceneInfo.count.toLocaleString()} 点，不含未来帧）。`
              : '正在加载因果窗口点云…'}
            {' '}实线橙红框 = 实测连续线身 <code>measured_segment_m</code>；黄色虚线 = <code>PREDICTED_RECENT</code> 速度外推；3D 立体框 = 橙(行人/跑者)·金(持线人)·青蓝(停顿保持)·紫红(未知移动，未训练类别绝不强猜)。
            {liveSupport && liveSupport.session === currentSession?.session && liveSupport.frame === safeFrame
              ? ` 后端即时复算完成（${liveSupport.elapsed_ms.toFixed(1)} ms）：高亮线身 ${liveSupport.body.length} 点（青）、框外支持 ${liveSupport.outside.length} 点（粉）。`
              : ''}
          </p>
        </>
      )}
    </section>
  );
}
