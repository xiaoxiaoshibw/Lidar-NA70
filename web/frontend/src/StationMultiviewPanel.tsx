import { useEffect, useState } from 'react';
import { api } from './api';
import type { MapCloud } from './CloudView';

export type StationMultiviewSummary = {
  run_id: string;
  status: string;
  config_version: string;
  anchor_session: string;
  session_count: number;
  pass_count: number;
  degraded_count: number;
  merged_points: number;
  has_cloud_npz: boolean;
  has_viewer_html: boolean;
  figures: string[];
};

type SessionGate = {
  index: number;
  label: string;
  status: string;
  best_adjacent_p50_m: number | null;
  worst_adjacent_p50_m: number | null;
  reasons: string[];
};

type SessionRow = {
  index: number;
  label: string;
  imu: { yaw_med_deg: number; yaw_ptp_deg: number };
  opt_dyaw_deg: number;
  opt_corr_3d_deg: number;
  static_voxels: number;
};

type RunDetail = {
  run_id: string;
  status: string;
  config_version: string;
  anchor_session: string;
  merged: { points: number; voxel_m: number; bounds_min_m: number[]; bounds_max_m: number[] };
  global_ground: { tripod_height_m: number; tilt_deg: number };
  sessions: SessionRow[];
  quality_gates: { pass_count: number; degraded_count: number; sessions: SessionGate[] };
  figures: string[];
  has_cloud_npz: boolean;
  claims: Record<string, unknown>;
};

export type LoadedMultiviewCloud = {
  runId: string;
  cloud: MapCloud;
  bounds: { minimum: number[]; maximum: number[] } | null;
  returnedPoints: number;
  totalPoints: number;
};

async function fetchMultiviewCloud(runId: string, limit = 240000): Promise<LoadedMultiviewCloud> {
  const response = await fetch(`/api/mapping/station-multiview/runs/${encodeURIComponent(runId)}/cloud?limit=${limit}`);
  if (!response.ok) {
    throw new Error(`加载多朝向点云失败 (${response.status})`);
  }
  const buffer = await response.arrayBuffer();
  const headerLen = new DataView(buffer, 0, 4).getUint32(0, true);
  const headerText = new TextDecoder('utf-8').decode(new Uint8Array(buffer, 4, headerLen)).trim();
  const header = JSON.parse(headerText) as { returned_points: number; total_points: number; stride: number };
  const raw = new Float32Array(buffer, 4 + headerLen);
  const count = header.returned_points;
  const stride = header.stride || 5;
  const positions = new Float32Array(count * 3);
  const intensity = new Float32Array(count);
  const support = new Float32Array(count);
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  for (let i = 0; i < count; i++) {
    const x = raw[i * stride];
    const y = raw[i * stride + 1];
    const z = raw[i * stride + 2];
    positions[i * 3] = x;
    positions[i * 3 + 1] = y;
    positions[i * 3 + 2] = z;
    intensity[i] = Math.min(255, Math.max(0, raw[i * stride + 3]));
    support[i] = raw[i * stride + 4];
    if (x < minX) minX = x; if (x > maxX) maxX = x;
    if (y < minY) minY = y; if (y > maxY) maxY = y;
    if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
  }
  return {
    runId,
    cloud: { key: `multiview:${runId}:${count}`, positions, intensity, support },
    bounds: count > 0 ? { minimum: [minX, minY, minZ], maximum: [maxX, maxY, maxZ] } : null,
    returnedPoints: count,
    totalPoints: header.total_points,
  };
}

export function StationMultiviewPanel({
  activeRunId,
  onLoadCloud,
  onClearCloud,
}: {
  activeRunId: string | null;
  onLoadCloud: (loaded: LoadedMultiviewCloud) => void;
  onClearCloud: () => void;
}) {
  const [runs, setRuns] = useState<StationMultiviewSummary[]>([]);
  const [selectedId, setSelectedId] = useState('');
  const [detail, setDetail] = useState<RunDetail | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  useEffect(() => {
    let alive = true;
    api<{ runs: StationMultiviewSummary[]; latest: string | null }>('/mapping/station-multiview/runs')
      .then(res => {
        if (!alive) return;
        setRuns(res.runs || []);
        if (res.latest) setSelectedId(res.latest);
      })
      .catch(() => { /* optional offline evidence discovery */ });
    return () => { alive = false; };
  }, []);

  useEffect(() => {
    if (!selectedId) { setDetail(null); return; }
    let alive = true;
    api<RunDetail>(`/mapping/station-multiview/runs/${encodeURIComponent(selectedId)}`)
      .then(res => { if (alive) setDetail(res); })
      .catch(e => { if (alive) setError((e as Error).message); });
    return () => { alive = false; };
  }, [selectedId]);

  if (!runs.length) return null;

  async function loadIntoViewer() {
    if (!selectedId || loading) return;
    setLoading(true);
    setError('');
    try {
      const loaded = await fetchMultiviewCloud(selectedId);
      onLoadCloud(loaded);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setLoading(false);
    }
  }

  return (
    <details className="job-details" open>
      <summary>固定站位多朝向建图（{runs.length} 个证据包）</summary>
      <div className="job-details-body">
        <select
          aria-label="选择多朝向固定站位证据包"
          value={selectedId}
          onChange={e => setSelectedId(e.target.value)}
        >
          {runs.map(r => (
            <option key={r.run_id} value={r.run_id}>
              {r.run_id} · {r.pass_count} PASS / {r.degraded_count} DEGRADED
            </option>
          ))}
        </select>
        {detail && (
          <>
            <p className="hint">
              <strong>{detail.status}</strong> · 绝对精度 <code>{String(detail.claims?.absolute_accuracy ?? 'NOT_EVALUATED')}</code> · 锚点 {detail.anchor_session}
            </p>
            <dl>
              <dt>合并静态点云</dt>
              <dd>{detail.merged.points.toLocaleString()} 点（{detail.merged.voxel_m} m 体素）</dd>
              <dt>站位离地高度</dt>
              <dd>{detail.global_ground.tripod_height_m.toFixed(2)} m</dd>
              <dt>门禁状态</dt>
              <dd>PASS {detail.quality_gates.pass_count} / DEGRADED {detail.quality_gates.degraded_count}</dd>
            </dl>
            <div style={{ fontSize: 11, marginTop: 6, maxHeight: 165, overflowY: 'auto' }}>
              {detail.sessions.map((s, idx) => {
                const gate = detail.quality_gates.sessions[idx];
                const degraded = gate?.status !== 'PASS';
                return (
                  <div key={s.index} style={{ display: 'flex', justifyContent: 'space-between', padding: '2px 0', borderBottom: '1px solid rgba(255,255,255,0.06)' }}>
                    <span>S{s.index} {s.label} ({s.imu.yaw_med_deg.toFixed(1)}°)</span>
                    <span>Δ{s.opt_dyaw_deg >= 0 ? '+' : ''}{s.opt_dyaw_deg.toFixed(2)}° · {gate?.best_adjacent_p50_m?.toFixed(2) ?? '—'}m</span>
                    <strong className={degraded ? 'warn-text' : ''}>{gate?.status ?? '—'}</strong>
                  </div>
                );
              })}
            </div>
            {error && <p className="warn-text">{error}</p>}
            <div className="job-actions" style={{ marginTop: 8 }}>
              <button disabled={!detail.has_cloud_npz || loading} onClick={() => void loadIntoViewer()}>
                {loading ? '载入中…' : activeRunId === detail.run_id ? '重新载入主视图' : '载入主三维视图'}
              </button>
              {activeRunId && <button onClick={onClearCloud}>退出证据视图</button>}
              <a
                href={`/api/mapping/station-multiview/runs/${encodeURIComponent(detail.run_id)}/artifacts/viewer.html`}
                target="_blank"
                rel="noreferrer"
                style={{ fontSize: 12, color: '#6cc8f5', alignSelf: 'center' }}
              >
                独立离线 3D 查看器 ↗
              </a>
            </div>
            {detail.figures.includes('bev_playground_closeup.png') && (
              <a
                href={`/api/mapping/station-multiview/runs/${encodeURIComponent(detail.run_id)}/artifacts/bev_playground_closeup.png`}
                target="_blank"
                rel="noreferrer"
                title="点击查看高清操场 BEV 图"
              >
                <img
                  src={`/api/mapping/station-multiview/runs/${encodeURIComponent(detail.run_id)}/artifacts/bev_playground_closeup.png`}
                  alt="1125 七朝向操场 BEV 预览"
                  style={{ width: '100%', borderRadius: 4, marginTop: 8, border: '1px solid rgba(255,255,255,0.12)' }}
                />
              </a>
            )}
          </>
        )}
      </div>
    </details>
  );
}
