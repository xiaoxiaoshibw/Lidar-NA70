import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Compass,
  Pause,
  Play,
  RotateCcw,
  ShieldAlert,
  SkipBack,
  SkipForward,
  Sliders,
} from 'lucide-react';
import {
  CloudView,
  type AirborneWireOverlay,
  type ImmForecastOverlay,
  type Settings,
  type ViewHandle,
} from '../CloudView';
import type { Frame } from '../api';

type AirborneScenarioMeta = {
  scenario_id: string;
  title: string;
  description: string;
  frame_count: number;
  nominal_fps: number;
  expected_wire_count: number;
  has_fault_injection: boolean;
  classification: string;
  readiness_label: string;
};

type TimelinePoint = {
  frame: number;
  time_s: number | null;
  status: string;
  active_track_count: number;
  alert_level: string | null;
  health_state: string | null;
  closest_range_m: number | null;
  conservative_clearance_m: number | null;
  conservative_ttc_s: number | null;
  cpa_miss_distance_m?: number | null;
  conservative_cpa_clearance_m?: number | null;
  tcpa_s?: number | null;
  flyover_vertical_clearance_m?: number | null;
  conflict_geometry?: string | null;
  rms_orthogonal_m: number | null;
  processing_ms: number | null;
};

type AirborneOverview = {
  schema_version: string;
  classification: string;
  readiness_label: string;
  config_sha256: string;
  scenario_id: string;
  title: string;
  description: string;
  intra_deskew: boolean;
  frame_count: number;
  frame_indices: number[];
  nominal_fps: number;
  expected_wire_count: number;
  has_fault_injection: boolean;
  summary: Record<string, unknown>;
  timeline: TimelinePoint[];
};

type AvoidanceWireEntry = {
  track_id: string;
  status: string;
  is_tentative?: boolean;
  curve_model: string;
  catenary_sag_m: number;
  closest_point_sensor_m: [number, number, number];
  chord_closest_point_sensor_m?: [number, number, number];
  closest_range_m: number;
  chord_closest_range_m?: number;
  conf95_perp_m?: number;
  uncertainty_95_m?: number;
  safety_margin_m: number;
  conservative_clearance_m: number;
  closing_speed_mps: number | null;
  conservative_ttc_s: number | null;
  cpa_miss_distance_m?: number | null;
  conservative_cpa_clearance_m?: number | null;
  tcpa_s?: number | null;
  straight_cpa_miss_distance_m?: number | null;
  straight_tcpa_s?: number | null;
  turn_cpa_miss_distance_m?: number | null;
  turn_tcpa_s?: number | null;
  flyover_vertical_clearance_m?: number | null;
  conflict_geometry?: string | null;
  alert_level: string;
  curve_points_m: [number, number, number][];
};

type AvoidanceAdvisory = {
  schema_version: string;
  readiness_label: string;
  alert_level: string;
  system_health_state: string;
  fault_codes?: string[];
  system_fault_codes?: string[];
  wire_count: number;
  tentative_wire_count?: number;
  tentative_count?: number;
  cpa_miss_distance_m?: number | null;
  conservative_cpa_clearance_m?: number | null;
  tcpa_s?: number | null;
  flyover_vertical_clearance_m?: number | null;
  conflict_geometry?: string | null;
  primary_hazard: AvoidanceWireEntry | null;
  wires: AvoidanceWireEntry[];
};

type SystemHealth = {
  health_state: string;
  fault_codes: string[];
  ego_motion_status: string;
  intra_frame_ego_status: string;
  frame_dt_s?: number | null;
  near_clutter_count?: number;
  near_clutter_ratio?: number;
};

type AirborneTrackItem = {
  track_id?: string;
  status?: string;
  measured_segment_m?: [[number, number, number], [number, number, number]] | null;
  predicted_segment_m?: [[number, number, number], [number, number, number]] | null;
  forecast_multistep?: ImmForecastOverlay[];
  rms_orthogonal_m?: number | null;
};

type AirborneFramePayload = {
  classification: string;
  readiness_label: string;
  config_sha256: string;
  scenario_id: string;
  intra_deskew: boolean;
  frame: number;
  time_s: number;
  aircraft_vel_sensor_mps: [number, number, number];
  expected_fault_unobservable: boolean;
  row: {
    status: string;
    transition?: string | null;
    active_track_count?: number;
    ego_motion_status?: string;
    ego_motion_compensated?: boolean;
    intra_frame_ego_deskew_applied?: boolean;
    intra_frame_ego_status?: string;
    rms_orthogonal_m?: number | null;
    processing_ms?: number | null;
    tracks?: AirborneTrackItem[];
    tentative_tracks?: AirborneTrackItem[];
    avoidance_advisory?: AvoidanceAdvisory | null;
    system_health?: SystemHealth | null;
  };
};

const AIRBORNE_SETTINGS: Settings = {
  color: 'distance',
  size: 3.4,
  opacity: 0.92,
  min: 0,
  max: 350,
  accumulation: 3,
  grid: true,
  gridSize: 25,
  axes: true,
  budget: 0,
  navigation: 'orbit',
  showMotion: false,
};

const AIRBORNE_RANGE_RINGS = [50, 100, 150, 200, 250, 300];
const AIRBORNE_BOUNDS = {
  minimum: [-20, -90, -25],
  maximum: [310, 90, 55],
};

function fmtNum(v: number | null | undefined, digits = 1, unit = ''): string {
  if (v == null || !Number.isFinite(v)) return '—';
  return `${v.toFixed(digits)}${unit}`;
}

function alertStyleClass(level: string | null | undefined): string {
  switch (level) {
    case 'WARNING': return 'ab-alert-warning';
    case 'CAUTION': return 'ab-alert-caution';
    case 'ADVISORY': return 'ab-alert-advisory';
    case 'UNOBSERVABLE': return 'ab-alert-unobs';
    default: return 'ab-alert-clear';
  }
}

function alertLabelCn(level: string | null | undefined): string {
  switch (level) {
    case 'WARNING': return 'WARNING · 紧急告警';
    case 'CAUTION': return 'CAUTION · 警戒注意';
    case 'ADVISORY': return 'ADVISORY · 远距提示';
    case 'UNOBSERVABLE': return 'UNOBSERVABLE · 故障不可观测';
    default: return 'CLEAR · 视场清空';
  }
}

function healthStyleClass(state: string | null | undefined): string {
  switch (state) {
    case 'HEALTHY': return 'ab-health-ok';
    case 'DEGRADED': return 'ab-health-deg';
    default: return 'ab-health-unobs';
  }
}

function conflictGeometryLabelCn(geom: string | null | undefined): string {
  switch (geom) {
    case 'DIRECT_CONFLICT': return '直飞冲突';
    case 'TURN_CUT_IN_CONFLICT': return '转弯切入';
    case 'SAFE_PASS_BY': return '安全飞越';
    case 'RECEDING_CLEAR': return '远离清空';
    case 'UNKNOWN_MOTION': return '运动未知';
    default: return '—';
  }
}

function shortEgoLabel(status: string | null | undefined): string {
  if (!status) return 'P6: UNKNOWN';
  if (status === 'EGO_COMPENSATED') return 'P6: COMPENSATED';
  return `P6: ${status}`;
}

export function AirborneAvoidanceReplay() {
  const viewRef = useRef<ViewHandle>(null);
  const [scenarios, setScenarios] = useState<AirborneScenarioMeta[]>([]);
  const [scenarioId, setScenarioId] = useState<string>('s2_35mps_260m_three_phase');
  const [intraDeskew, setIntraDeskew] = useState<boolean>(true);
  const [stackCount, setStackCount] = useState<number>(3);
  const [showImm, setShowImm] = useState<boolean>(true);

  const [overview, setOverview] = useState<AirborneOverview | null>(null);
  const [frameIdx, setFrameIdx] = useState<number>(6);
  const [frameData, setFrameData] = useState<AirborneFramePayload | null>(null);
  const [cloudFrames, setCloudFrames] = useState<Frame[]>([]);
  const [playing, setPlaying] = useState<boolean>(false);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string>('');
  const [viewStats, setViewStats] = useState<{ count: number; fps: number }>({ count: 0, fps: 0 });

  // 1. Fetch frozen 8-scenario catalog on mount
  useEffect(() => {
    const controller = new AbortController();
    fetch('/api/wire/playground/airborne/scenarios', { signal: controller.signal })
      .then(r => { if (!r.ok) throw new Error(`HTTP ${r.status}`); return r.json(); })
      .then(data => {
        const list: AirborneScenarioMeta[] = data.scenarios ?? [];
        setScenarios(list);
        if (list.length > 0 && !list.some(s => s.scenario_id === scenarioId)) {
          setScenarioId(list[0].scenario_id);
        }
      })
      .catch(err => {
        if (err.name !== 'AbortError') setError(`无法加载机载仿真场景列表：${String(err)}`);
      });
    return () => controller.abort();
  }, []);

  // 2. Fetch scenario overview & causal timeline whenever (scenarioId, intraDeskew) changes
  useEffect(() => {
    if (!scenarioId) return;
    const controller = new AbortController();
    setLoading(true);
    setError('');
    setPlaying(false);
    fetch(
      `/api/wire/playground/airborne/scenarios/${encodeURIComponent(scenarioId)}/overview?intra_deskew=${intraDeskew}`,
      { signal: controller.signal },
    )
      .then(r => { if (!r.ok) throw new Error(`HTTP ${r.status}`); return r.json(); })
      .then((ov: AirborneOverview) => {
        setOverview(ov);
        // Jump to first interesting frame (first >200m / measured / fault frame) for immediate clarity
        const firstActive = ov.timeline.find(t => t.active_track_count > 0 || t.alert_level === 'UNOBSERVABLE');
        setFrameIdx(firstActive ? firstActive.frame : Math.min(4, Math.max(0, ov.frame_count - 1)));
      })
      .catch(err => {
        if (err.name !== 'AbortError') setError(`机载 SIL 推演加载失败：${String(err)}`);
      })
      .finally(() => setLoading(false));
    return () => controller.abort();
  }, [scenarioId, intraDeskew]);

  // 3. Strictly causal per-frame & stacked-cloud fetch via HTTP polling (no WebSocket)
  useEffect(() => {
    if (!overview || frameIdx < 0 || frameIdx >= overview.frame_count) return;
    const controller = new AbortController();
    const q = `intra_deskew=${intraDeskew}`;
    Promise.all([
      fetch(
        `/api/wire/playground/airborne/scenarios/${encodeURIComponent(scenarioId)}/frame?frame=${frameIdx}&${q}`,
        { signal: controller.signal },
      ).then(r => { if (!r.ok) throw new Error(`HTTP ${r.status}`); return r.json(); }),
      fetch(
        `/api/wire/playground/airborne/scenarios/${encodeURIComponent(scenarioId)}/cloud?end_frame=${frameIdx}&count=${stackCount}&${q}`,
        { signal: controller.signal },
      ).then(async r => {
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        const buf = await r.arrayBuffer();
        const pts = new Float32Array(buf);
        return {
          meta: {
            index: frameIdx,
            time: frameIdx / Math.max(overview.nominal_fps, 1),
            point_count: Math.floor(pts.length / 4),
            packet_count: 100,
            complete: true,
          },
          points: pts,
        } as Frame;
      }),
    ])
      .then(([fPayload, fCloud]: [AirborneFramePayload, Frame]) => {
        setFrameData(fPayload);
        setCloudFrames([fCloud]);
      })
      .catch(err => {
        if (err.name !== 'AbortError') setError(`帧数据加载失败：${String(err)}`);
      });
    return () => controller.abort();
  }, [overview, scenarioId, frameIdx, stackCount, intraDeskew]);

  // 4. Playback timer (strictly sequential HTTP polling)
  useEffect(() => {
    if (!playing || !overview) return;
    const id = window.setInterval(() => {
      setFrameIdx(prev => (prev + 1 >= overview.frame_count ? 0 : prev + 1));
    }, 240);
    return () => window.clearInterval(id);
  }, [playing, overview]);

  const handleStats = useCallback((count: number, fps: number) => {
    setViewStats({ count, fps });
  }, []);

  const row = frameData?.row ?? null;
  const advisory = row?.avoidance_advisory ?? null;
  const health = row?.system_health ?? null;
  const primaryHazard = advisory?.primary_hazard ?? null;

  const airborneWires = useMemo<AirborneWireOverlay[]>(() => {
    if (!advisory || !advisory.wires?.length) return [];
    const forecastById = new Map<string, ImmForecastOverlay[]>();
    for (const t of [...(row?.tracks ?? []), ...(row?.tentative_tracks ?? [])]) {
      if (t?.track_id && Array.isArray(t.forecast_multistep) && t.forecast_multistep.length > 0) {
        forecastById.set(t.track_id, t.forecast_multistep);
      }
    }
    const primaryId = primaryHazard?.track_id ?? null;
    return advisory.wires.map(w => ({
      track_id: w.track_id,
      curve_points_m: w.curve_points_m ?? [],
      is_primary_hazard: primaryId != null && w.track_id === primaryId,
      is_tentative: !!w.is_tentative,
      closest_point_sensor_m: w.closest_point_sensor_m,
      closest_range_m: w.closest_range_m,
      conservative_clearance_m: w.conservative_clearance_m,
      conservative_ttc_s: w.conservative_ttc_s,
      alert_level: w.alert_level,
      forecast_multistep: showImm ? (forecastById.get(w.track_id) ?? []) : [],
    }));
  }, [advisory, primaryHazard, row, showImm]);

  const avoidanceClosestPoint = primaryHazard?.closest_point_sensor_m ?? null;
  const avoidanceRayLabel = useMemo(() => {
    if (!primaryHazard) return null;
    const ttc = primaryHazard.conservative_ttc_s != null ? `${primaryHazard.conservative_ttc_s.toFixed(1)}s` : '∞';
    const cpa = primaryHazard.conservative_cpa_clearance_m != null
      ? ` · CPA ${primaryHazard.conservative_cpa_clearance_m.toFixed(1)}m`
      : '';
    const tcpa = primaryHazard.tcpa_s != null ? ` @${primaryHazard.tcpa_s.toFixed(1)}s` : '';
    return `CLR ${primaryHazard.conservative_clearance_m.toFixed(1)}m · TTC ${ttc}${cpa}${tcpa}`;
  }, [primaryHazard]);

  const alertLevel = advisory?.alert_level ?? (health?.health_state === 'UNOBSERVABLE' ? 'UNOBSERVABLE' : 'CLEAR');
  const healthState = health?.health_state ?? 'HEALTHY';
  const faultCodes = health?.fault_codes ?? advisory?.fault_codes ?? advisory?.system_fault_codes ?? [];
  const p6Label = shortEgoLabel(row?.ego_motion_status ?? health?.ego_motion_status);
  const summaryObj = (overview?.summary ?? {}) as Record<string, unknown>;

  return (
    <div className="ab-root" data-testid="airborne-avoidance-workbench">
      {/* Explicit SYNTHETIC & Readiness Watermark Banner */}
      <div className="ab-watermark-bar">
        <span className="ab-pill ab-pill-synth">SYNTHETIC · 6-DoF SIL</span>
        <span className="ab-pill ab-pill-readiness">PERCEPTION_ADVISORY_ONLY_NOT_FLIGHT_CERTIFIED</span>
        <span className="ab-watermark-text">
          标称假想低空飞行器（15–40 m/s、≤15°/s、200 Hz Grade-A INS） · 真实 200 m+ 机载回波 / 硬件同步 / 外参冻结 / 飞控适航均保持 NOT_EVALUATED
        </span>
      </div>

      {/* Top Control Bar */}
      <div className="ab-toolbar">
        <div className="ab-control-group">
          <label className="ab-label" htmlFor="ab-scenario-select">
            <Sliders size={13} /> 基准场景
          </label>
          <select
            id="ab-scenario-select"
            className="ab-select"
            value={scenarioId}
            onChange={e => setScenarioId(e.target.value)}
          >
            {scenarios.map(s => (
              <option key={s.scenario_id} value={s.scenario_id}>
                {s.title}
              </option>
            ))}
          </select>
        </div>

        <label className="ab-toggle" title="切换帧内逐包 SE(3) 去畸变（S3 大机动场景可直接观察同源 A/B 差异）">
          <input
            type="checkbox"
            checked={intraDeskew}
            onChange={e => setIntraDeskew(e.target.checked)}
          />
          <span>帧内逐包 SE(3) 去畸变 (EgoPoseBuffer)</span>
        </label>

        <label className="ab-toggle">
          <input type="checkbox" checked={showImm} onChange={e => setShowImm(e.target.checked)} />
          <span>IMM 0.2–2.0s 预测带 + 95% 包络</span>
        </label>

        <div className="ab-control-group">
          <span className="ab-label">叠帧</span>
          <select className="ab-select ab-select-sm" value={stackCount} onChange={e => setStackCount(Number(e.target.value))}>
            <option value={1}>1 帧</option>
            <option value={3}>3 帧</option>
            <option value={5}>5 帧</option>
          </select>
        </div>

        <div className="ab-btn-row">
          <button type="button" className="ab-btn" onClick={() => viewRef.current?.view('top')}>俯视 BEV</button>
          <button type="button" className="ab-btn" onClick={() => viewRef.current?.view('front')}>正视</button>
          <button type="button" className="ab-btn" onClick={() => viewRef.current?.view('side')}>侧视</button>
          <button type="button" className="ab-btn" onClick={() => viewRef.current?.view('all')}>
            <RotateCcw size={13} /> 300m 全局
          </button>
        </div>
      </div>

      {error && <div className="ab-error-banner">{error}</div>}

      {/* Main Split: 3D 300 m Viewport + Airborne Avoidance HUD */}
      <div className="ab-main-grid">
        <div className="ab-stage-col">
          <div className="ab-stage-wrap">
            <CloudView
              ref={viewRef}
              frames={cloudFrames}
              settings={AIRBORNE_SETTINGS}
              capture={`airborne:${scenarioId}:${intraDeskew}`}
              focusIndex={frameIdx}
              playbackActive={playing}
              mapBounds={AIRBORNE_BOUNDS}
              airborneWires={airborneWires}
              rangeRings={AIRBORNE_RANGE_RINGS}
              sensorOriginMarker={true}
              avoidanceClosestPoint={avoidanceClosestPoint}
              avoidanceRayLabel={avoidanceRayLabel}
              onStats={handleStats}
            />
            <div className="ab-stage-watermark">
              SYNTHETIC · PERCEPTION_ADVISORY_ONLY · 300m 视场 · {viewStats.count.toLocaleString()} pts · {viewStats.fps} FPS
            </div>
            {loading && <div className="ab-stage-loading">正在因果推演机载 6-DoF SIL 场景…</div>}
          </div>

          {/* Causal Scrubber & Timeline Alert Strip */}
          <div className="ab-scrubber-card">
            <div className="ab-scrubber-row">
              <button
                type="button"
                className="ab-btn"
                onClick={() => setFrameIdx(f => Math.max(0, f - 1))}
                aria-label="上一帧"
              >
                <SkipBack size={14} />
              </button>
              <button
                type="button"
                className="ab-btn ab-btn-primary"
                onClick={() => setPlaying(p => !p)}
              >
                {playing ? <><Pause size={14} /> 暂停</> : <><Play size={14} /> 播放</>}
              </button>
              <button
                type="button"
                className="ab-btn"
                onClick={() => setFrameIdx(f => Math.min((overview?.frame_count ?? 1) - 1, f + 1))}
                aria-label="下一帧"
              >
                <SkipForward size={14} />
              </button>
              <input
                type="range"
                className="ab-range"
                min={0}
                max={Math.max(0, (overview?.frame_count ?? 1) - 1)}
                value={frameIdx}
                onChange={e => { setPlaying(false); setFrameIdx(Number(e.target.value)); }}
              />
              <span className="ab-frame-badge">
                帧 {frameIdx} / {Math.max(0, (overview?.frame_count ?? 1) - 1)} · t={fmtNum(frameData?.time_s, 2, 's')}
              </span>
            </div>

            {overview && overview.timeline.length > 0 && (
              <div className="ab-timeline-strip" title="点击跳转至任意因果更新帧">
                {overview.timeline.map(pt => (
                  <button
                    key={pt.frame}
                    type="button"
                    className={`ab-tl-cell ${alertStyleClass(pt.alert_level)} ${pt.frame === frameIdx ? 'current' : ''}`}
                    title={`帧 ${pt.frame} | ${pt.alert_level ?? 'CLEAR'} | 净距=${fmtNum(pt.conservative_clearance_m, 1, 'm')} | CPA=${fmtNum(pt.conservative_cpa_clearance_m, 1, 'm')} | TCPA=${fmtNum(pt.tcpa_s, 1, 's')} | ${conflictGeometryLabelCn(pt.conflict_geometry)}`}
                    onClick={() => { setPlaying(false); setFrameIdx(pt.frame); }}
                  />
                ))}
              </div>
            )}
          </div>
        </div>

        {/* Right Column: Airborne Avoidance HUD + BIT Health + Multi-Wire Table */}
        <aside className="ab-hud-col">
          {/* Primary Avoidance Advisory Card (preserves data-testid="avoidance-advisory-card") */}
          <section className="ab-card" data-testid="avoidance-advisory-card">
            <div className={`ab-alert-banner ${alertStyleClass(alertLevel)}`}>
              <ShieldAlert size={18} />
              <div>
                <div className="ab-alert-title">{alertLabelCn(alertLevel)}</div>
                <div className="ab-alert-sub">
                  PERCEPTION_ADVISORY_ONLY_NOT_FLIGHT_CERTIFIED
                </div>
              </div>
            </div>

            <div className="ab-kpi-grid">
              <div className="ab-kpi">
                <span>最近导线距离</span>
                <strong>{fmtNum(primaryHazard?.closest_range_m, 1, ' m')}</strong>
                <small>{primaryHazard ? primaryHazard.curve_model : '无锁定目标'}</small>
              </div>
              <div className="ab-kpi">
                <span>保守安全净距</span>
                <strong>{fmtNum(primaryHazard?.conservative_clearance_m, 1, ' m')}</strong>
                <small>含 95% 包络 + {fmtNum(primaryHazard?.safety_margin_m ?? 15, 0, 'm')} 裕度</small>
              </div>
              <div className="ab-kpi">
                <span>径向逼近速度</span>
                <strong>{fmtNum(primaryHazard?.closing_speed_mps, 1, ' m/s')}</strong>
                <small>本机 {frameData ? fmtNum(Math.hypot(...frameData.aircraft_vel_sensor_mps), 1, ' m/s') : '—'}</small>
              </div>
              <div className="ab-kpi">
                <span>保守 TTC</span>
                <strong>{primaryHazard?.conservative_ttc_s != null ? `${primaryHazard.conservative_ttc_s.toFixed(2)} s` : '—'}</strong>
                <small>净距 / 逼近速度</small>
              </div>
              <div className="ab-kpi">
                <span>3D 航迹 CPA 净距</span>
                <strong>{fmtNum(primaryHazard?.conservative_cpa_clearance_m, 1, ' m')}</strong>
                <small>
                  几何 {fmtNum(primaryHazard?.cpa_miss_distance_m, 1, 'm')} · TCPA {fmtNum(primaryHazard?.tcpa_s, 1, 's')}
                </small>
              </div>
              <div className="ab-kpi">
                <span>冲突几何 / 飞越垂距</span>
                <strong>{conflictGeometryLabelCn(primaryHazard?.conflict_geometry ?? advisory?.conflict_geometry)}</strong>
                <small>
                  垂距 {fmtNum(primaryHazard?.flyover_vertical_clearance_m, 1, ' m')}
                </small>
              </div>
            </div>

            <div className="ab-meta-row">
              <span>追踪状态：<b>{row?.status ?? '—'}</b></span>
              <span>活跃轨：<b>{advisory?.wire_count ?? 0}</b>（试探 {advisory?.tentative_wire_count ?? advisory?.tentative_count ?? 0}）</span>
              <span>正交 RMS：<b>{fmtNum(row?.rms_orthogonal_m, 3, ' m')}</b></span>
              <span>耗时：<b>{fmtNum(row?.processing_ms, 1, ' ms')}</b></span>
            </div>
          </section>

          {/* BIT Health & P6 Sync Status Card */}
          <section className="ab-card">
            <div className="ab-card-head">
              <h3><Activity size={14} /> BIT 自检与 P6 同步门禁</h3>
              <span className={`ab-health-lamp ${healthStyleClass(healthState)}`}>
                {healthState === 'HEALTHY' ? <CheckCircle2 size={13} /> : <AlertTriangle size={13} />}
                {healthState}
              </span>
            </div>
            <div className="ab-badge-row">
              <span className="ab-tag">{p6Label}</span>
              <span className="ab-tag">
                Intra-SE(3): {row?.intra_frame_ego_deskew_applied ? 'APPLIED' : (row?.intra_frame_ego_status ?? 'OFF')}
              </span>
            </div>
            {faultCodes.length > 0 ? (
              <div className="ab-fault-list">
                {faultCodes.map(fc => (
                  <span key={fc} className="ab-fault-chip">{fc}</span>
                ))}
              </div>
            ) : (
              <div className="ab-muted">BIT 正常：帧率、时间单调性、Grade-A INS 同步与近距视场遮挡均在阈值内。</div>
            )}
          </section>

          {/* Multi-Wire Hazard List (supports 3-phase parallel wires) */}
          <section className="ab-card">
            <div className="ab-card-head">
              <h3><Compass size={14} /> 多线悬链线目标清单</h3>
              <span className="ab-muted">按最危险优先排序</span>
            </div>
            {advisory && advisory.wires.length > 0 ? (
              <div className="ab-wire-table-wrap">
                <table className="ab-wire-table">
                  <thead>
                    <tr>
                      <th>轨号</th>
                      <th>最近距</th>
                      <th>CPA 净距</th>
                      <th>垂度</th>
                      <th>TCPA/TTC</th>
                      <th>几何</th>
                      <th>告警</th>
                    </tr>
                  </thead>
                  <tbody>
                    {advisory.wires.map(w => (
                      <tr key={w.track_id} className={w.track_id === primaryHazard?.track_id ? 'primary' : ''}>
                        <td>{w.track_id}{w.is_tentative ? '*' : ''}</td>
                        <td>{w.closest_range_m.toFixed(1)}m</td>
                        <td>{fmtNum(w.conservative_cpa_clearance_m ?? w.conservative_clearance_m, 1, 'm')}</td>
                        <td>{w.catenary_sag_m.toFixed(2)}m</td>
                        <td>{w.tcpa_s != null ? `${w.tcpa_s.toFixed(1)}s` : (w.conservative_ttc_s != null ? `${w.conservative_ttc_s.toFixed(1)}s` : '—')}</td>
                        <td>{conflictGeometryLabelCn(w.conflict_geometry)}</td>
                        <td><span className={`ab-mini-badge ${alertStyleClass(w.alert_level)}`}>{w.alert_level}</span></td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <div className="ab-muted">
                {alertLevel === 'UNOBSERVABLE'
                  ? '系统处于 UNOBSERVABLE 故障降级状态：禁止输出安全清空（CLEAR）。'
                  : '当前视场无活跃导线轨。'}
              </div>
            )}
          </section>

          {/* Scenario Summary & Config Provenance */}
          {overview && (
            <section className="ab-card ab-card-compact">
              <div className="ab-card-head">
                <h3>场景摘要（SYNTHETIC）</h3>
                <span className="ab-mono">sha={overview.config_sha256.slice(0, 10)}</span>
              </div>
              <p className="ab-desc">{overview.description}</p>
              <div className="ab-meta-row">
                <span>首检距：<b>{fmtNum(summaryObj.first_detect_range_m as number | null, 1, ' m')}</b></span>
                <span>&gt;200m 更新：<b>{String(summaryObj.over_200m_updates ?? 0)}</b></span>
                <span>最大并发轨：<b>{String(summaryObj.max_concurrent_tracks ?? 0)}</b></span>
                <span>CPU P95：<b>{fmtNum(summaryObj.processing_ms_p95 as number | null, 2, ' ms')}</b></span>
              </div>
            </section>
          )}
        </aside>
      </div>
    </div>
  );
}
