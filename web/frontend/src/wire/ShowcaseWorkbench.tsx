import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  Crosshair,
  Eye,
  FastForward,
  Layers,
  Map as MapIcon,
  Maximize2,
  Minimize2,
  Pause,
  Play,
  Radar,
  RefreshCw,
  RotateCcw,
  Ruler,
  ShieldAlert,
  SkipBack,
  SkipForward,
  Sparkles,
  Target,
  Users,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import {
  applyMat3,
  HUMAN_CLASS_LABEL,
  LENGTH_DIAG_CN,
  selectCausalRowFromTimeline,
  STATUS_META,
  WIRE_SEM_CLASS_LABEL,
  type MovingObjectItem,
  type ShowcaseCatalog,
  type ShowcaseSessionItem,
  type ShowcaseTimeline,
  type ShowcaseTrackRow,
  type Vec3,
} from './showcaseTypes';
import { TelemetrySparkCharts, TimelineEventStrip } from './TacticalTelemetryPanel';
import {
  TacticalMap25D,
  type CameraTrackingMode,
  type Map25DHandle,
  type Map25DLayerFlags,
  type Map25DMeasurement,
  type ScanColorMode,
} from './TacticalMap25D';

type TargetFilter = 'all' | 'pedestrian_runner' | 'wire_holder' | 'STOPPED_HUMAN' | 'UNKNOWN_MOVING';
type TargetSort = 'range' | 'speed' | 'points';

export function ShowcaseWorkbench({
  initialPreset = 'default',
}: {
  initialPreset?: 'default' | 'airborne';
}) {
  const [catalog, setCatalog] = useState<ShowcaseCatalog | null>(null);
  const [catalogError, setCatalogError] = useState('');
  const [sessionKey, setSessionKey] = useState('');
  const [mode, setMode] = useState('');
  const [timeline, setTimeline] = useState<ShowcaseTimeline | null>(null);
  const [timelineLoading, setTimelineLoading] = useState(false);
  const [timelineError, setTimelineError] = useState('');

  // Playback & frame controls
  const [frame, setFrame] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState<number>(1);
  const [stepSize, setStepSize] = useState<number>(5);
  const [loop, setLoop] = useState<boolean>(true);

  // Lightweight 4D causal scan overlay for 2.5D map
  const [stackCount, setStackCount] = useState<number>(5);
  const [liveScan, setLiveScan] = useState<{ key: string; data: Float32Array; count: number } | null>(null);
  const [scanReady, setScanReady] = useState(false);
  const [scanMeta, setScanMeta] = useState<{ start: number; end: number; count: number; frames: number } | null>(null);

  // 2.5D Fixed / Adaptive Variable Tracking Camera State
  const mapRef = useRef<Map25DHandle>(null);
  const [cameraMode, setCameraMode] = useState<CameraTrackingMode>('fixed');
  const [measureMode, setMeasureMode] = useState(false);
  const [measurement, setMeasurement] = useState<Map25DMeasurement | null>(null);
  const [presentationMode, setPresentationMode] = useState(false);
  const [showChartsTray, setShowChartsTray] = useState(true);
  const [fps, setFps] = useState(60);

  // 2.5D Visual Layers (SLAM basemap ON by default!)
  const [showBasemap, setShowBasemap] = useState(true);
  const [basemapOpacity, setBasemapOpacity] = useState(0.88);
  const [showLiveScan, setShowLiveScan] = useState(true);
  const [scanColorMode, setScanColorMode] = useState<ScanColorMode>('highlight');
  const [showWire, setShowWire] = useState(true);
  const [showImm, setShowImm] = useState(true);
  const [showBoxes, setShowBoxes] = useState(true);
  const [showArrows, setShowArrows] = useState(true);
  const [showTrails, setShowTrails] = useState(true);
  const [showLabels, setShowLabels] = useState(true);
  const [showHolders, setShowHolders] = useState(true);
  const [showRangeRings, setShowRangeRings] = useState(true);

  // 2.5D/3D Dynamic Target Selection & Filtering
  const [selectedObjId, setSelectedObjId] = useState<string | null>(null);
  const [targetFilter, setTargetFilter] = useState<TargetFilter>('all');
  const [targetSort, setTargetSort] = useState<TargetSort>('range');

  // On-demand single-window live A/B inspection
  const [liveInspectBusy, setLiveInspectBusy] = useState(false);
  const [abDeskew, setAbDeskew] = useState(true);
  const [abSemantics, setAbSemantics] = useState(true);
  const [liveOverride, setLiveOverride] = useState<{
    sessionKey: string;
    frame: number;
    row: ShowcaseTrackRow;
    body: Vec3[];
    outside: Vec3[];
    elapsed_ms: number;
  } | null>(null);

  // Load showcase catalog once
  useEffect(() => {
    const controller = new AbortController();
    fetch('/api/wire/showcase/catalog', { signal: controller.signal })
      .then(r => { if (!r.ok) throw new Error(`HTTP ${r.status}`); return r.json(); })
      .then((cat: ShowcaseCatalog) => {
        setCatalog(cat);
        if (initialPreset === 'airborne') {
          setSessionKey('synth_airborne_235m_approach');
          setMode('mode_airborne_open_air');
        } else {
          setSessionKey(cat.default_session);
          setMode(cat.default_mode);
        }
      })
      .catch(e => { if (e.name !== 'AbortError') setCatalogError(`场景目录加载失败：${String(e)}`); });
    return () => controller.abort();
  }, [initialPreset]);

  const allSessions = useMemo<ShowcaseSessionItem[]>(
    () => (catalog ? catalog.groups.flatMap(g => g.sessions) : []),
    [catalog],
  );
  const currentCatalogItem = useMemo(
    () => allSessions.find(s => s.key === sessionKey) ?? null,
    [allSessions, sessionKey],
  );

  useEffect(() => {
    if (!catalog) return;
    if (initialPreset === 'airborne' && !sessionKey.startsWith('synth_airborne_')) {
      setPlaying(false);
      setSessionKey('synth_airborne_235m_approach');
      setMode('mode_airborne_open_air');
    }
  }, [initialPreset, catalog, sessionKey]);

  // Fetch full v9 causal timeline when sessionKey/mode changes
  useEffect(() => {
    if (!sessionKey) return;
    setTimelineLoading(true);
    setTimelineError('');
    setPlaying(false);
    setLiveOverride(null);
    setSelectedObjId(null);
    const controller = new AbortController();
    const qs = mode ? `?mode=${encodeURIComponent(mode)}` : '';
    fetch(`/api/wire/showcase/sessions/${encodeURIComponent(sessionKey)}/timeline${qs}`, {
      signal: controller.signal,
    })
      .then(r => { if (!r.ok) throw new Error(`HTTP ${r.status}`); return r.json(); })
      .then((tl: ShowcaseTimeline) => {
        setTimeline(tl);
        setTimelineLoading(false);
        const preferred =
          tl.highlights.find(h => h.tag === 'over_200m')
          ?? tl.highlights.find(h => h.tag === 'dual_holder')
          ?? tl.highlights.find(h => h.tag === 'imm_maneuver')
          ?? tl.highlights.find(h => h.tag === 'peak_crowd')
          ?? tl.highlights.find(h => h.tag === 'first_lock')
          ?? tl.highlights[0];
        const initFrame = preferred ? preferred.frame : Math.min(tl.total_frames - 1, Math.max(tl.start_frame, 20));
        setFrame(initFrame);
        setStepSize(tl.is_airborne ? 1 : 5);
        setStackCount(tl.is_airborne ? 3 : 5);
        // Default to fixed full-stadium SLAM view for playground, adaptive wire follow for airborne!
        setCameraMode(tl.is_airborne ? 'follow_wire' : 'fixed');
      })
      .catch(e => {
        if (e.name !== 'AbortError') {
          setTimelineError(`时间线计算失败：${String(e)}`);
          setTimelineLoading(false);
        }
      });
    return () => controller.abort();
  }, [sessionKey, mode]);

  const minFrame = timeline?.start_frame ?? 0;
  const maxFrame = Math.max(minFrame, (timeline?.total_frames ?? 1) - 1);
  const safeFrame = Math.max(minFrame, Math.min(maxFrame, frame));

  // Fetch compact 4D causal scan points (max_points=8000 for instant 60 FPS overlay)
  useEffect(() => {
    if (!timeline) return;
    if (!showLiveScan) {
      setLiveScan(null);
      setScanReady(true);
      return;
    }
    setScanReady(false);
    const controller = new AbortController();
    fetch(
      `/api/wire/showcase/sessions/${encodeURIComponent(timeline.session_key)}/cloud?end_frame=${safeFrame}&count=${stackCount}&max_points=8000`,
      { signal: controller.signal },
    )
      .then(async r => {
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        const count = Number(r.headers.get('X-Point-Count'));
        const data = new Float32Array(await r.arrayBuffer());
        const actual = Math.min(count, Math.floor(data.length / 4));
        setLiveScan({ key: `${timeline.session_key}-${safeFrame}-${stackCount}`, data, count: actual });
        setScanMeta({
          start: Number(r.headers.get('X-Frame-Start')),
          end: Number(r.headers.get('X-Frame-End')),
          count: actual,
          frames: Number(r.headers.get('X-Frame-Count')),
        });
        setScanReady(true);
      })
      .catch(e => {
        if (e.name !== 'AbortError') {
          setTimelineError(`实时扫帧点云加载失败：${String(e)}`);
          setPlaying(false);
        }
      });
    return () => controller.abort();
  }, [timeline?.session_key, safeFrame, stackCount, showLiveScan]);

  // Smooth playback timer
  useEffect(() => {
    if (!playing || !scanReady || !timeline) return;
    const baseMs = stepSize === 1 ? 100 : 240;
    const delayMs = Math.max(45, Math.round(baseMs / speed));
    const timer = window.setTimeout(() => {
      setFrame(prev => {
        if (prev >= maxFrame) {
          if (loop) return minFrame;
          setPlaying(false);
          return prev;
        }
        return Math.min(maxFrame, prev + stepSize);
      });
    }, delayMs);
    return () => window.clearTimeout(timer);
  }, [playing, scanReady, timeline, frame, maxFrame, minFrame, stepSize, speed, loop]);

  // Keyboard shortcuts
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      const tag = (event.target as HTMLElement | null)?.tagName;
      if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA') return;
      if (event.code === 'Space') {
        event.preventDefault();
        setPlaying(p => !p);
      } else if (event.key === 'ArrowRight') {
        event.preventDefault();
        setPlaying(false);
        setFrame(f => Math.min(maxFrame, f + stepSize));
      } else if (event.key === 'ArrowLeft') {
        event.preventDefault();
        setPlaying(false);
        setFrame(f => Math.max(minFrame, f - stepSize));
      } else if (event.key === 'Escape' && presentationMode) {
        setPresentationMode(false);
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [maxFrame, minFrame, stepSize, presentationMode]);

  const activeRow = useMemo<ShowcaseTrackRow | null>(() => {
    if (liveOverride && liveOverride.sessionKey === timeline?.session_key && liveOverride.frame === safeFrame) {
      return liveOverride.row;
    }
    if (!timeline) return null;
    return selectCausalRowFromTimeline(timeline.rows, safeFrame, timeline.max_direct_age_frames);
  }, [timeline, safeFrame, liveOverride]);

  const activeGround = timeline?.ground ?? null;
  const mapFrame = timeline?.map_frame ?? null;

  const layers = useMemo<Map25DLayerFlags>(
    () => ({
      showBasemap,
      basemapOpacity,
      showLiveScan,
      scanColorMode,
      showWire,
      showImm,
      showBoxes,
      showArrows,
      showTrails,
      showLabels,
      showHolders,
      showRangeRings,
    }),
    [
      showBasemap,
      basemapOpacity,
      showLiveScan,
      scanColorMode,
      showWire,
      showImm,
      showBoxes,
      showArrows,
      showTrails,
      showLabels,
      showHolders,
      showRangeRings,
    ],
  );

  // Filtered & sorted dynamic targets
  const filteredObjects = useMemo<MovingObjectItem[]>(() => {
    const raw = activeRow?.moving_objects ?? [];
    const filtered = raw.filter(o => {
      if (targetFilter === 'all') return true;
      if (targetFilter === 'STOPPED_HUMAN') return o.motion_state === 'STOPPED_HUMAN';
      return o.semantic_label === targetFilter;
    });
    return [...filtered].sort((a, b) => {
      if (targetSort === 'speed') return (b.speed_mps ?? 0) - (a.speed_mps ?? 0);
      if (targetSort === 'points') return (b.accumulated_3d_points ?? b.point_count ?? 0) - (a.accumulated_3d_points ?? a.point_count ?? 0);
      return (a.range_m ?? 999) - (b.range_m ?? 999);
    });
  }, [activeRow, targetFilter, targetSort]);

  const selectedObj = useMemo(
    () => (activeRow?.moving_objects ?? []).find(o => o.object_id === selectedObjId) ?? null,
    [activeRow, selectedObjId],
  );

  const focusObjectOnMap = useCallback(
    (obj: MovingObjectItem, lockFollow = false) => {
      setSelectedObjId(obj.object_id);
      if (lockFollow) {
        setCameraMode('follow_target');
      } else {
        const pt = mapFrame
          ? (() => {
              const r = applyMat3(mapFrame.R_map_from_sensor, obj.center_m);
              return [r[0] + mapFrame.t_map_from_sensor[0], r[1] + mapFrame.t_map_from_sensor[1]];
            })()
          : [obj.center_m[0], obj.center_m[1]];
        setCameraMode('fixed');
        mapRef.current?.focusWorld(pt[0], pt[1], 28);
      }
    },
    [mapFrame],
  );

  const runLiveInspect = async () => {
    if (!timeline || timeline.is_synthetic || liveInspectBusy) return;
    setLiveInspectBusy(true);
    setTimelineError('');
    try {
      const resp = await fetch('/api/wire/showcase/live-inspect', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          session_key: timeline.session_key,
          mode: timeline.mode,
          end_frame: safeFrame,
          span_frames: Math.min(80, Math.max(35, safeFrame - minFrame + 1)),
          deskew_enabled: abDeskew,
          semantics_enabled: abSemantics,
        }),
      });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const data = await resp.json();
      if (data.latest) {
        setLiveOverride({
          sessionKey: timeline.session_key,
          frame: safeFrame,
          row: data.latest,
          body: data.body_support_points || [],
          outside: data.outside_box_points || [],
          elapsed_ms: data.elapsed_ms || 0,
        });
      }
    } catch (e) {
      setTimelineError(`单窗即时复算失败：${String(e)}`);
    } finally {
      setLiveInspectBusy(false);
    }
  };

  const statusMeta = STATUS_META[activeRow?.status ?? 'NO_TARGET'] ?? {
    label: activeRow?.status ?? '—',
    short: activeRow?.status ?? '—',
    color: '#94a3b8',
  };

  const quickShortcuts = useMemo(() => {
    const keys = [
      '1125_s2_receding',
      '1125_s3_lateral',
      '20261116_s9',
      'synth_airborne_235m_approach',
      'synth_playground_maneuver_humans',
    ];
    return keys
      .map(k => allSessions.find(s => s.key === k))
      .filter((x): x is ShowcaseSessionItem => Boolean(x));
  }, [allSessions]);

  const immProbs = activeRow?.imm_mode_probs;
  const adv = activeRow?.avoidance;

  return (
    <div className={`sc-root ${presentationMode ? 'sc-presentation' : ''}`} data-testid="showcase-workbench">
      {/* Top Scenario & Mode Selector Bar */}
      <section className="sc-control-bar">
        <div className="sc-quick-pills" role="group" aria-label="快捷展示场景">
          {quickShortcuts.map(item => (
            <button
              key={item.key}
              className={`sc-pill-btn ${item.key === sessionKey ? 'active' : ''} ${item.is_synthetic ? 'synth' : ''}`}
              onClick={() => {
                setPlaying(false);
                setSessionKey(item.key);
                setMode(item.default_mode);
              }}
              title={item.subtitle}
            >
              {item.is_airborne ? <ShieldAlert size={13} /> : item.is_synthetic ? <Sparkles size={13} /> : <Radar size={13} />}
              <span>{item.short_title}</span>
            </button>
          ))}
        </div>

        <div className="sc-selectors">
          <label className="sc-inline-select">
            <span>全量场景</span>
            <select
              aria-label="选择全量展示场景"
              value={sessionKey}
              onChange={e => {
                const next = allSessions.find(s => s.key === e.target.value);
                setPlaying(false);
                setSessionKey(e.target.value);
                if (next) setMode(next.default_mode);
              }}
            >
              {catalog?.groups.map(group => (
                <optgroup key={group.id} label={group.label}>
                  {group.sessions.map(s => (
                    <option key={s.key} value={s.key}>{s.title}</option>
                  ))}
                </optgroup>
              ))}
            </select>
          </label>

          <label className="sc-inline-select">
            <span>模式</span>
            <select
              aria-label="选择追踪模式"
              value={mode}
              onChange={e => { setPlaying(false); setMode(e.target.value); }}
              disabled={!currentCatalogItem || currentCatalogItem.modes.length <= 1}
            >
              {(currentCatalogItem?.modes ?? []).map(m => (
                <option key={m.id} value={m.id}>{m.label}</option>
              ))}
            </select>
          </label>

          <button
            className={`sc-icon-btn ${presentationMode ? 'active' : ''}`}
            onClick={() => setPresentationMode(p => !p)}
            title={presentationMode ? '退出演示全屏 (Esc)' : '进入沉浸演示全屏'}
          >
            {presentationMode ? <Minimize2 size={14} /> : <Maximize2 size={14} />}
            <span>{presentationMode ? '退出演示' : '演示模式'}</span>
          </button>
        </div>
      </section>

      {catalogError && <div className="wire-error" role="alert">{catalogError}</div>}
      {timelineError && <div className="wire-error" role="alert">{timelineError}</div>}

      {/* Session KPI Strip */}
      {timeline && !presentationMode && (
        <section className="sc-kpi-strip" data-testid="showcase-kpi-strip">
          <div className="sc-kpi-card">
            <small>细线连续跟踪率</small>
            <strong className={timeline.summary.lost_count === 0 ? 'sc-good' : 'sc-warn'}>
              {timeline.summary.continuity_pct.toFixed(1)}%
            </strong>
            <span>实测 {timeline.summary.measured_count} · 预测 {timeline.summary.predicted_count} · 失锁 {timeline.summary.lost_count}</span>
          </div>
          <div className="sc-kpi-card">
            <small>细线距离覆盖 / 绳长</small>
            <strong>
              {timeline.summary.range_min_m != null && timeline.summary.range_max_m != null
                ? `${timeline.summary.range_min_m.toFixed(1)}–${timeline.summary.range_max_m.toFixed(1)} m`
                : '—'}
            </strong>
            <span>中位绳长 {timeline.summary.span_median_m != null ? `${timeline.summary.span_median_m.toFixed(2)} m` : '—'}</span>
          </div>
          <div className="sc-kpi-card">
            <small>全视场 2.5D/3D 动态轨迹</small>
            <strong>{timeline.summary.unique_moving_tracks} 条</strong>
            <span>非持线 {timeline.summary.unique_non_holder_tracks} 条 · 同屏峰值 {timeline.summary.max_concurrent_objects} 目标</span>
          </div>
          <div className="sc-kpi-card">
            <small>2.5D SLAM 底图与性能</small>
            <strong className="sc-good">{mapFrame?.kind === 'slam_1125' ? '484万点 SLAM' : mapFrame?.basemap_url ? '300帧静态图' : '开放空域'}</strong>
            <span title={mapFrame?.label ?? '2.5D 实时画布'}>
              {mapFrame?.kind === 'slam_1125'
                ? '1125 七朝向语义地图 · 0.125m/px'
                : mapFrame?.kind === 'static_1116'
                  ? '20261116 300帧地面拉平底图'
                  : '2.5D 实时画布 · HTML5 Canvas'}
            </span>
          </div>
          <div className="sc-kpi-card sc-kpi-honesty">
            <small>证据与配置指纹</small>
            <strong className={timeline.is_synthetic ? 'sc-synth-txt' : 'sc-warn'}>{timeline.identity_status}</strong>
            <span title={timeline.evidence_label}>{timeline.config_schema_version} · {timeline.config_sha256.slice(0, 10)}</span>
          </div>
        </section>
      )}

      {/* Auto-extracted Highlight Keyframe Jumps */}
      {timeline && timeline.highlights.length > 0 && (
        <div className="sc-highlights-bar" role="group" aria-label="一键跳转高光关键帧">
          <span className="sc-highlights-label"><Sparkles size={13} /> 高光帧快跳：</span>
          {timeline.highlights.map(hl => (
            <button
              key={`${hl.tag}-${hl.frame}`}
              className={`sc-hl-chip ${Math.abs(safeFrame - hl.frame) <= 2 ? 'active' : ''}`}
              onClick={() => { setPlaying(false); setFrame(hl.frame); }}
              title={hl.detail}
            >
              <strong>{hl.label}</strong>
              <small>{hl.detail}</small>
            </button>
          ))}
        </div>
      )}

      {/* Main Split Stage: 60fps 2.5D SLAM Map + Elevation Profile + Timeline | Right Telemetry & Target Inspector */}
      <div className="sc-stage">
        <div className="sc-main-col">
          <div className="sc-viewport-card">
            {/* Fixed / Adaptive Variable Tracking Camera Toolbar */}
            <div className="sc-viewport-toolbar">
              <div className="sc-cam-group">
                <div className="sc-track-seg" role="group" aria-label="2.5D 固定或可变跟踪视角">
                  <button
                    className={cameraMode === 'fixed' ? 'active' : ''}
                    onClick={() => { setCameraMode('fixed'); mapRef.current?.resetOverview(); }}
                    title="固定整个 SLAM 地图全景不动，可自由拖拽平移与滚轮缩放"
                  >
                    <MapIcon size={12} /> 固定全景
                  </button>
                  <button
                    className={cameraMode === 'follow_wire' ? 'active' : ''}
                    onClick={() => setCameraMode('follow_wire')}
                    title="自适应平滑跟踪细线中心，并随距离与绳长动态调节视野"
                  >
                    <Target size={12} /> 可变 · 跟细线
                  </button>
                  <button
                    className={cameraMode === 'follow_target' ? 'active' : ''}
                    onClick={() => setCameraMode('follow_target')}
                    title="自适应平滑锁定并放大跟踪当前选中的动态目标"
                  >
                    <Crosshair size={12} /> 可变 · 跟目标
                  </button>
                </div>
                <button onClick={() => { setCameraMode('fixed'); mapRef.current?.resetOverview(); }} title="恢复默认全景 (双击画布亦可)">
                  <RotateCcw size={12} /> 全景
                </button>
                <button onClick={() => mapRef.current?.zoomIn()} title="放大"><ZoomIn size={13} /></button>
                <button onClick={() => mapRef.current?.zoomOut()} title="缩小"><ZoomOut size={13} /></button>
                <button
                  className={measureMode ? 'active' : ''}
                  onClick={() => setMeasureMode(m => !m)}
                  title="在 2.5D 地图上点击两点测量真实水平距离"
                >
                  <Ruler size={12} /> 测距
                </button>
              </div>

              <div className="sc-display-group">
                {mapFrame?.basemap_url && (
                  <label className="sc-mini-ctrl" title="调节 SLAM 静态底图透明度">
                    <span>底图</span>
                    <input
                      type="range"
                      min={0.2}
                      max={1.0}
                      step={0.05}
                      value={basemapOpacity}
                      onChange={e => setBasemapOpacity(Number(e.target.value))}
                      style={{ width: 56 }}
                    />
                  </label>
                )}
                <div className="sc-seg" role="group" aria-label="实时扫描点配色">
                  {([
                    ['highlight', '青亮'],
                    ['height', '高度Z'],
                    ['intensity', '反射率'],
                  ] as Array<[ScanColorMode, string]>).map(([mId, lbl]) => (
                    <button key={mId} className={scanColorMode === mId ? 'active' : ''} onClick={() => setScanColorMode(mId)}>
                      {lbl}
                    </button>
                  ))}
                </div>
                <label className="sc-mini-ctrl" title="实时扫描叠加帧数">
                  <span>叠帧</span>
                  <select value={stackCount} onChange={e => setStackCount(Number(e.target.value))}>
                    <option value={1}>1f</option>
                    <option value={3}>3f</option>
                    <option value={5}>5f</option>
                    <option value={10}>10f</option>
                  </select>
                </label>
              </div>
            </div>

            {/* 2.5D SLAM Tactical Map + Synchronized Height Profile */}
            <div className="sc-map25d-wrap">
              {timelineLoading && (
                <div className="sc-loading-overlay">
                  <RefreshCw size={22} className="spin" />
                  <strong>正在加载 2.5D SLAM 地图与统一 v9 因果跟踪…</strong>
                  <span>首次计算自动落盘缓存，后续 60 FPS 丝滑回放</span>
                </div>
              )}

              <TacticalMap25D
                ref={mapRef}
                sessionKey={timeline?.session_key ?? 'init'}
                mapFrame={mapFrame}
                ground={activeGround}
                isAirborne={Boolean(timeline?.is_airborne)}
                row={activeRow}
                liveScan={liveScan}
                bodySupportPoints={liveOverride && liveOverride.frame === safeFrame ? liveOverride.body : undefined}
                outsideBoxPoints={liveOverride && liveOverride.frame === safeFrame ? liveOverride.outside : undefined}
                cameraMode={cameraMode}
                onCameraModeChange={setCameraMode}
                selectedObjectId={selectedObjId}
                onSelectObject={oid => {
                  setSelectedObjId(oid);
                }}
                layers={layers}
                measureMode={measureMode}
                onMeasurementChange={setMeasurement}
                onFpsReport={setFps}
              />

              {/* Top-Right Status & Honesty HUD */}
              <div className="sc-hud-top-right">
                <span className="sc-hud-status" style={{ borderColor: statusMeta.color, color: statusMeta.color }}>
                  ● {statusMeta.short}
                  {activeRow?.transition ? ` · ${activeRow.transition}` : ''}
                </span>
                <span className={`sc-hud-label ${timeline?.is_synthetic ? 'synth' : ''}`}>
                  {timeline?.evidence_label ?? 'NOT_EVALUATED'}
                </span>
                <span className="sc-hud-meta">
                  帧 {safeFrame}/{maxFrame} · {scanMeta && showLiveScan ? `${scanMeta.count.toLocaleString()} 实时点 · ` : ''}{fps > 0 ? `${fps} FPS` : '2.5D 实时'}
                </span>
              </div>

              {/* Measurement Readout */}
              {measurement && (
                <div className="sc-hud-measure">
                  <strong>2.5D 测距</strong>
                  <span>
                    水平距 {measurement.distanceM.toFixed(2)} m (ΔX {measurement.dxM.toFixed(1)} · ΔY {measurement.dyM.toFixed(1)} m)
                  </span>
                  <button onClick={() => { setMeasureMode(false); setMeasurement(null); }}>×</button>
                </div>
              )}
            </div>

            {/* Compact Dual Legend (Targets + SLAM Semantic Classes) */}
            <div className="sc-legend-strip">
              <div className="sc-legend-group">
                <span><i style={{ background: '#ff704d' }} />细线实测</span>
                <span><i style={{ background: '#4ade80' }} />IMM预测+95%包络</span>
                <span><i style={{ background: '#f97316' }} />行人/跑者</span>
                <span><i style={{ background: '#facc15' }} />持线人</span>
                <span><i style={{ background: '#38bdf8' }} />停顿保持</span>
                <span><i style={{ background: '#e879f9' }} />未知移动</span>
              </div>
              {mapFrame?.legend && mapFrame.legend.length > 0 && (
                <div className="sc-legend-group sc-legend-slam">
                  <b>SLAM底图：</b>
                  {mapFrame.legend.map(item => (
                    <span key={item.label}><i style={{ background: item.color }} />{item.label}</span>
                  ))}
                </div>
              )}
            </div>

            {/* Granular Layer Toggles */}
            <div className="sc-layer-bar">
              <span className="sc-layer-title"><Layers size={13} /> 图层：</span>
              {mapFrame?.basemap_url && (
                <label className="sc-chip-check sc-chip-accent">
                  <input type="checkbox" checked={showBasemap} onChange={e => setShowBasemap(e.target.checked)} /> SLAM 静态底图
                </label>
              )}
              <label className="sc-chip-check"><input type="checkbox" checked={showLiveScan} onChange={e => setShowLiveScan(e.target.checked)} /> 实时雷达扫描点</label>
              <label className="sc-chip-check"><input type="checkbox" checked={showWire} onChange={e => setShowWire(e.target.checked)} /> 细线</label>
              <label className="sc-chip-check"><input type="checkbox" checked={showImm} onChange={e => setShowImm(e.target.checked)} /> IMM 预测+95%包络</label>
              <label className="sc-chip-check"><input type="checkbox" checked={showBoxes} onChange={e => setShowBoxes(e.target.checked)} /> 2.5D 目标框+身高柱</label>
              <label className="sc-chip-check"><input type="checkbox" checked={showArrows} onChange={e => setShowArrows(e.target.checked)} /> 速度箭头</label>
              <label className="sc-chip-check"><input type="checkbox" checked={showTrails} onChange={e => setShowTrails(e.target.checked)} /> 运动尾迹</label>
              <label className="sc-chip-check"><input type="checkbox" checked={showLabels} onChange={e => setShowLabels(e.target.checked)} /> 防重叠标签</label>
              <label className="sc-chip-check"><input type="checkbox" checked={showHolders} onChange={e => setShowHolders(e.target.checked)} /> 持线人点</label>
              <label className="sc-chip-check"><input type="checkbox" checked={showRangeRings} onChange={e => setShowRangeRings(e.target.checked)} /> 距离环/FOV</label>
            </div>

            {/* Interactive Timeline with Event Strip & Transport */}
            <div className="sc-timeline-box">
              {timeline && (
                <TimelineEventStrip
                  rows={timeline.rows}
                  minFrame={minFrame}
                  maxFrame={maxFrame}
                  currentFrame={safeFrame}
                  highlights={timeline.highlights}
                  onSeek={f => { setPlaying(false); setFrame(f); }}
                />
              )}
              <input
                aria-label="主时间轴帧滑块"
                className="sc-frame-slider"
                type="range"
                min={minFrame}
                max={maxFrame}
                value={safeFrame}
                onChange={e => { setPlaying(false); setFrame(Number(e.target.value)); }}
              />
              <div className="sc-transport-row">
                <div className="sc-transport-btns">
                  <button onClick={() => { setPlaying(false); setFrame(minFrame); }} title="回到起点"><SkipBack size={14} /></button>
                  <button onClick={() => { setPlaying(false); setFrame(f => Math.max(minFrame, f - stepSize)); }} title="上一帧 (←)">-{stepSize}f</button>
                  <button className="sc-play-btn" onClick={() => setPlaying(p => !p)} title="播放/暂停 (Space)">
                    {playing ? <Pause size={15} /> : <Play size={15} />}
                    <span>{playing ? '暂停' : '因果播放'}</span>
                  </button>
                  <button onClick={() => { setPlaying(false); setFrame(f => Math.min(maxFrame, f + stepSize)); }} title="下一帧 (→)">+{stepSize}f</button>
                  <button onClick={() => { setPlaying(false); setFrame(maxFrame); }} title="跳至末尾"><SkipForward size={14} /></button>
                  <label className="sc-mini-ctrl">
                    <FastForward size={12} />
                    <select aria-label="播放倍速" value={speed} onChange={e => setSpeed(Number(e.target.value))}>
                      <option value={0.5}>0.5×</option>
                      <option value={1}>1×</option>
                      <option value={2}>2×</option>
                      <option value={4}>4×</option>
                    </select>
                  </label>
                  <label className="sc-mini-ctrl">
                    <span>步进</span>
                    <select aria-label="步进帧数" value={stepSize} onChange={e => setStepSize(Number(e.target.value))}>
                      <option value={1}>1 帧</option>
                      <option value={5}>5 帧 (tick)</option>
                    </select>
                  </label>
                  <label className="sc-chip-check">
                    <input type="checkbox" checked={loop} onChange={e => setLoop(e.target.checked)} /> 循环
                  </label>
                </div>

                {timeline && !timeline.is_synthetic && (
                  <div className="sc-live-ab">
                    <label className="sc-chip-check" title="即时复算时开启/关闭因果速度去畸变">
                      <input type="checkbox" checked={abDeskew} onChange={e => setAbDeskew(e.target.checked)} /> 去畸变
                    </label>
                    <label className="sc-chip-check" title="即时复算时开启/关闭强语义与动态体">
                      <input type="checkbox" checked={abSemantics} onChange={e => setAbSemantics(e.target.checked)} /> 强语义
                    </label>
                    <button onClick={runLiveInspect} disabled={liveInspectBusy} className="sc-recompute-btn">
                      <RefreshCw size={12} className={liveInspectBusy ? 'spin' : ''} />
                      <span>{liveInspectBusy ? '复算中…' : '即时核心复算+线身点'}</span>
                    </button>
                    {liveOverride && liveOverride.frame === safeFrame && (
                      <button onClick={() => setLiveOverride(null)} title="恢复整段缓存状态">重置</button>
                    )}
                  </div>
                )}
              </div>
              {liveOverride && liveOverride.frame === safeFrame && (
                <p className="sc-ab-note">
                  即时复算完成（{liveOverride.elapsed_ms.toFixed(1)} ms，去畸变={abDeskew ? '开' : '关'}，语义={abSemantics ? '开' : '关'}）：已高亮线身支持 {liveOverride.body.length} 点（青）、框外点 {liveOverride.outside.length} 点（粉）。
                </p>
              )}
            </div>
          </div>

          {/* Synchronized Multi-Channel Telemetry Spark Charts */}
          {!presentationMode && timeline && (
            <section className="sc-tactical-card">
              <div className="sc-tactical-head">
                <h3><Activity size={14} /> 时序趋势曲线（距离 / 避障净距 &amp; IMM-EKF 三模型演化）</h3>
                <button onClick={() => setShowChartsTray(v => !v)}>
                  {showChartsTray ? '收起曲线' : '展开曲线'}
                </button>
              </div>
              {showChartsTray && (
                <div className="sc-charts-2col">
                  <TelemetrySparkCharts
                    rows={timeline.rows}
                    currentFrame={safeFrame}
                    isAirborne={timeline.is_airborne}
                    onSeek={f => { setPlaying(false); setFrame(f); }}
                  />
                </div>
              )}
            </section>
          )}
        </div>

        {/* Right Column: Live Wire + IMM + Avoidance Telemetry & Interactive Target Inventory */}
        <aside className="sc-inspector-col">
          {adv && (timeline?.is_airborne || adv.has_active_wire) && (
            <section className={`sc-panel sc-avoidance-card ${timeline?.is_airborne ? 'airborne' : ''}`} data-testid="avoidance-advisory-card">
              <div className="sc-panel-head">
                <h3><ShieldAlert size={14} /> {timeline?.is_airborne ? '机载 200 m+ 避障感知告警' : '线目标几何净距遥测'}</h3>
                <span className={`sc-ego-badge ${adv.ego_motion_verified ? 'ok' : 'warn'}`}>
                  P6: {adv.ego_motion_status}
                </span>
              </div>
              <div className="sc-avoidance-grid">
                <div>
                  <small>最近点斜距</small>
                  <strong className={adv.exceeds_200m_detection ? 'sc-good' : ''}>
                    {adv.closest_range_m != null ? `${adv.closest_range_m.toFixed(1)} m` : '—'}
                  </strong>
                </div>
                <div>
                  <small>95% 膨胀保守净距</small>
                  <strong>{adv.conservative_clearance_m != null ? `${adv.conservative_clearance_m.toFixed(1)} m` : '—'}</strong>
                </div>
                <div>
                  <small>径向逼近速度</small>
                  <strong>{adv.closing_speed_mps != null ? `${adv.closing_speed_mps.toFixed(1)} m/s` : '—'}</strong>
                </div>
                <div>
                  <small>保守 TTC</small>
                  <strong className={adv.conservative_ttc_s != null && adv.conservative_ttc_s < 8 ? 'sc-danger' : 'sc-warn'}>
                    {adv.conservative_ttc_s != null ? `${adv.conservative_ttc_s.toFixed(2)} s` : '—'}
                  </strong>
                </div>
              </div>
              <div className="sc-avoidance-foot">
                <span>95% 不确定度 {adv.uncertainty_95_m != null ? `±${adv.uncertainty_95_m.toFixed(2)} m` : '—'} · 裕度 {adv.safety_margin_m.toFixed(0)} m</span>
                <code>{adv.readiness_label}</code>
              </div>
            </section>
          )}

          <section className="sc-panel" data-testid="wire-telemetry-card">
            <div className="sc-panel-head">
              <h3><Target size={14} /> 细线追踪与 IMM-EKF 预测</h3>
              <span className="sc-badge" style={{ borderColor: statusMeta.color, color: statusMeta.color }}>
                {activeRow?.status ?? '—'}
              </span>
            </div>

            <div className="sc-kv-grid">
              <div>
                <small>中心距 / 最近距</small>
                <strong>
                  {activeRow?.center_range_m != null ? activeRow.center_range_m.toFixed(2) : '—'}
                  {' / '}
                  {activeRow?.nearest_distance_m != null ? `${activeRow.nearest_distance_m.toFixed(2)} m` : '—'}
                </strong>
              </div>
              <div>
                <small>锁定绳长 / 当窗实测</small>
                <strong>
                  {activeRow?.span_m != null ? `${activeRow.span_m.toFixed(2)} m` : '—'}
                  {activeRow?.raw_observed_span_m != null ? ` (${activeRow.raw_observed_span_m.toFixed(2)})` : ''}
                </strong>
              </div>
              <div>
                <small>正交 RMS / 曲线模型</small>
                <strong>
                  {activeRow?.rms_orthogonal_m != null ? `${activeRow.rms_orthogonal_m.toFixed(3)} m` : '—'}
                  {' · '}
                  {activeRow?.curve_model === 'CATENARY_PARABOLA'
                    ? `悬链(${(activeRow.catenary_sag_m ?? 0).toFixed(2)}m)`
                    : '直线'}
                </strong>
              </div>
              <div>
                <small>因果年龄 / 窗口</small>
                <strong>
                  {activeRow?.direct_age_frames != null ? `${activeRow.direct_age_frames}f` : '—'}
                  {' / '}
                  {activeRow?.window_frames_actual != null ? `${activeRow.window_frames_actual} 帧` : '—'}
                </strong>
              </div>
            </div>

            <div className="sc-bars-group">
              <div className="sc-bar-row">
                <span>锁定置信度</span>
                <div className="sc-bar-track">
                  <div className="sc-bar-fill" style={{ width: `${Math.round((activeRow?.track_confidence ?? 0) * 100)}%`, background: '#22c55e' }} />
                </div>
                <code>{activeRow?.track_confidence != null ? `${Math.round(activeRow.track_confidence * 100)}%` : '—'}</code>
              </div>
              <div className="sc-bar-row">
                <span>绳长置信度</span>
                <div className="sc-bar-track">
                  <div className="sc-bar-fill" style={{ width: `${Math.round((activeRow?.length_confidence ?? 0) * 100)}%`, background: '#38bdf8' }} />
                </div>
                <code>{activeRow?.length_confidence != null ? `${Math.round(activeRow.length_confidence * 100)}%` : '—'}</code>
              </div>
            </div>

            {immProbs && immProbs.length === 3 && (
              <div className="sc-subblock">
                <div className="sc-subblock-head">
                  <strong>IMM-EKF 三模型概率</strong>
                  <span>ω={activeRow?.imm_omega_rps != null ? `${activeRow.imm_omega_rps.toFixed(2)} rad/s` : '—'} · v={activeRow?.speed_mps != null ? `${activeRow.speed_mps.toFixed(2)} m/s` : '—'}</span>
                </div>
                <div className="sc-bars-group">
                  {[
                    { name: 'Quasi-Static 静止', val: immProbs[0], col: '#38bdf8' },
                    { name: 'CV-CT 匀速/恒转', val: immProbs[1], col: '#4ade80' },
                    { name: 'Singer CA 机动', val: immProbs[2], col: '#f97316' },
                  ].map(m => (
                    <div key={m.name} className="sc-bar-row">
                      <span>{m.name}</span>
                      <div className="sc-bar-track">
                        <div className="sc-bar-fill" style={{ width: `${Math.round(m.val * 100)}%`, background: m.col }} />
                      </div>
                      <code>{(m.val * 100).toFixed(0)}%</code>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {activeRow?.forecast_multistep && activeRow.forecast_multistep.length > 0 && (
              <div className="sc-subblock">
                <div className="sc-subblock-head">
                  <strong>多步刚体预测 &amp; 95% 置信半径</strong>
                  <span>保持定长</span>
                </div>
                <table className="sc-mini-table">
                  <thead>
                    <tr><th>时域</th><th>法向 95%</th><th>端点 95%</th><th>预测距</th></tr>
                  </thead>
                  <tbody>
                    {activeRow.forecast_multistep.map(fc => {
                      const d = Math.hypot(fc.center_m[0], fc.center_m[1], fc.center_m[2]);
                      return (
                        <tr key={fc.horizon_s}>
                          <td>+{fc.horizon_s.toFixed(1)} s</td>
                          <td>±{(fc.conf95_perp_m ?? 0).toFixed(2)} m</td>
                          <td>±{(fc.conf95_endpoint_m ?? 0).toFixed(2)} m</td>
                          <td>{d.toFixed(1)} m</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}

            <div className="sc-meta-chips">
              <span>长度诊断：{activeRow?.length_change_diagnosis ? (LENGTH_DIAG_CN[activeRow.length_change_diagnosis] ?? activeRow.length_change_diagnosis) : '—'}</span>
              <span>去畸变：{activeRow?.deskew_applied ? `已激活 (${activeRow.deskew_speed_perp_mps?.toFixed(2) ?? '—'} m/s)` : '未触发'}</span>
              {activeRow?.semantic_smoothed_label && (
                <span>
                  细线强语义：{WIRE_SEM_CLASS_LABEL[activeRow.semantic_smoothed_label] ?? activeRow.semantic_smoothed_label}
                  {' '}({Math.round((activeRow.semantic_smoothed_confidence ?? 0) * 100)}%)
                </span>
              )}
              <span>地面：{activeGround?.status ?? activeRow?.ground_status ?? '—'}</span>
            </div>
          </section>

          <section className="sc-panel sc-targets-panel" data-testid="showcase-targets-panel">
            <div className="sc-panel-head">
              <h3><Users size={14} /> 全视场 2.5D/3D 动态目标 ({activeRow?.moving_objects?.length ?? 0})</h3>
              <select
                aria-label="动态目标排序"
                className="sc-sort-select"
                value={targetSort}
                onChange={e => setTargetSort(e.target.value as TargetSort)}
              >
                <option value="range">按距离</option>
                <option value="speed">按速度</option>
                <option value="points">按 3D 点数</option>
              </select>
            </div>

            <div className="sc-filter-chips" role="group" aria-label="目标类别筛选">
              {([
                ['all', `全部 ${activeRow?.moving_objects?.length ?? 0}`],
                ['pedestrian_runner', `行人 ${activeRow?.moving_object_summary?.class_counts?.pedestrian_runner ?? 0}`],
                ['wire_holder', `持线 ${activeRow?.moving_object_summary?.class_counts?.wire_holder ?? 0}`],
                ['STOPPED_HUMAN', `停顿 ${activeRow?.moving_object_summary?.stopped_human_count ?? 0}`],
                ['UNKNOWN_MOVING', `未知 ${activeRow?.moving_object_summary?.class_counts?.UNKNOWN_MOVING ?? 0}`],
              ] as Array<[TargetFilter, string]>).map(([val, lbl]) => (
                <button
                  key={val}
                  className={`sc-filter-btn ${targetFilter === val ? 'active' : ''} cls-${val}`}
                  onClick={() => setTargetFilter(val)}
                >
                  {lbl}
                </button>
              ))}
            </div>

            {filteredObjects.length === 0 ? (
              <p className="wire-muted" style={{ margin: '8px 0 0' }}>
                {timeline?.is_airborne
                  ? '机载 200 m+ 开放空域预设已显式关闭地面操场人体语义分支（防止域外误判）。'
                  : '当前筛选条件下无活跃动态目标（静物回波已被背景邻接与语义门控抑制）。'}
              </p>
            ) : (
              <div className="sc-target-list">
                {filteredObjects.map(obj => {
                  const isSel = obj.object_id === selectedObjId;
                  const isFollow = isSel && cameraMode === 'follow_target';
                  const badgeCls =
                    obj.semantic_label === 'wire_holder'
                      ? 'human-badge human-badge-holder'
                      : obj.semantic_label === 'pedestrian_runner'
                        ? (obj.motion_state === 'STOPPED_HUMAN' ? 'human-badge human-badge-stopped' : 'human-badge human-badge-runner')
                        : 'human-badge human-badge-unknown';
                  return (
                    <div
                      key={obj.object_id}
                      className={`sc-target-row ${isSel ? 'selected' : ''}`}
                      onClick={() => focusObjectOnMap(obj, false)}
                      role="button"
                      tabIndex={0}
                      onKeyDown={e => { if (e.key === 'Enter') focusObjectOnMap(obj, false); }}
                    >
                      <div className="sc-target-top">
                        <code>{obj.object_id}</code>
                        <span className={badgeCls}>
                          {HUMAN_CLASS_LABEL[obj.semantic_label] ?? obj.semantic_label}
                          {obj.motion_state === 'STOPPED_HUMAN' ? '·停顿' : ''}
                        </span>
                        <span className="sc-target-range">{obj.range_m.toFixed(1)} m</span>
                      </div>
                      <div className="sc-target-mid">
                        <span>{obj.speed_mps.toFixed(2)} m/s</span>
                        <span>H={obj.body_height_robust_m != null ? `${obj.body_height_robust_m.toFixed(2)}m` : '—'}</span>
                        <span>{obj.accumulated_3d_points ?? obj.point_count ?? 0} pt</span>
                        <div className="sc-target-actions" onClick={e => e.stopPropagation()}>
                          <button
                            className="sc-tiny-btn"
                            onClick={() => focusObjectOnMap(obj, false)}
                            title="在 2.5D 地图上定位该目标"
                          >
                            <Eye size={11} /> 定位
                          </button>
                          <button
                            className={`sc-tiny-btn ${isFollow ? 'active' : ''}`}
                            onClick={() => {
                              if (isFollow) {
                                setCameraMode('fixed');
                              } else {
                                focusObjectOnMap(obj, true);
                              }
                            }}
                            title="开启可变视角平滑跟踪该目标"
                          >
                            <Crosshair size={11} /> {isFollow ? '取消跟踪' : '可变跟踪'}
                          </button>
                        </div>
                      </div>
                    </div>
                  );
                })}
              </div>
            )}

            {selectedObj && (
              <div className="sc-selected-detail" data-testid="selected-target-detail">
                <div className="sc-subblock-head">
                  <strong>单目标 2.5D/3D 透视：{selectedObj.object_id}</strong>
                  <button className="sc-tiny-btn" onClick={() => { setSelectedObjId(null); if (cameraMode === 'follow_target') setCameraMode('fixed'); }}>清除</button>
                </div>
                <div className="sc-detail-grid">
                  <span>语义 / 置信度</span>
                  <strong>
                    {HUMAN_CLASS_LABEL[selectedObj.semantic_label] ?? selectedObj.semantic_label}
                    {' · '}{Math.round((selectedObj.semantic_confidence ?? 0) * 100)}%
                    {selectedObj.unknown_reason ? ` (${selectedObj.unknown_reason})` : ''}
                  </strong>
                  <span>定向 3D 尺寸</span>
                  <strong>
                    {selectedObj.size_m
                      ? `${selectedObj.size_m[0].toFixed(2)} × ${selectedObj.size_m[1].toFixed(2)} × ${selectedObj.size_m[2].toFixed(2)} m`
                      : '—'}
                    {' · '}{selectedObj.size_tier}
                  </strong>
                  <span>稳健身高 / Z 范围</span>
                  <strong>
                    {selectedObj.body_height_robust_m != null ? `${selectedObj.body_height_robust_m.toFixed(2)} m` : '—'}
                    {selectedObj.z_rel_min_m != null && selectedObj.z_rel_max_m != null
                      ? ` [${selectedObj.z_rel_min_m.toFixed(2)}, ${selectedObj.z_rel_max_m.toFixed(2)} m]`
                      : ''}
                  </strong>
                  <span>速度 / 净位移</span>
                  <strong>
                    {selectedObj.speed_mps.toFixed(2)} m/s
                    {selectedObj.net_displacement_m != null ? ` · 净移 ${selectedObj.net_displacement_m.toFixed(1)} m` : ''}
                  </strong>
                  <span>3D 微云点 / 贴地率</span>
                  <strong>
                    {selectedObj.accumulated_3d_points ?? selectedObj.point_count ?? 0} 点
                    {selectedObj.ground_contact_ratio != null ? ` · 贴地 ${(selectedObj.ground_contact_ratio * 100).toFixed(0)}%` : ''}
                  </strong>
                  <span>状态 / 关联细线</span>
                  <strong>
                    {selectedObj.motion_state} · {selectedObj.track_state}
                    {selectedObj.linked_wire_track_id ? ` · ${selectedObj.linked_wire_track_id}` : ''}
                  </strong>
                </div>
              </div>
            )}
          </section>
        </aside>
      </div>
    </div>
  );
}
