import { useEffect, useRef } from 'react';
import type {
  HighlightKeyframe,
  MovingObjectItem,
  ShowcaseTrackRow,
  Vec3,
} from './showcaseTypes';

function objColorCss(obj: MovingObjectItem, selected: boolean): string {
  if (selected) return '#67e8f9';
  if (obj.semantic_label === 'wire_holder') return '#facc15';
  if (obj.semantic_label === 'pedestrian_runner') {
    return obj.motion_state === 'STOPPED_HUMAN' ? '#38bdf8' : '#f97316';
  }
  return '#e879f9';
}

export function TimelineEventStrip({
  rows,
  minFrame,
  maxFrame,
  currentFrame,
  highlights,
  onSeek,
}: {
  rows: ShowcaseTrackRow[];
  minFrame: number;
  maxFrame: number;
  currentFrame: number;
  highlights: HighlightKeyframe[];
  onSeek: (frame: number) => void;
}) {
  const ref = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    const paint = () => {
      const w = Math.max(1, canvas.clientWidth);
      const h = Math.max(1, canvas.clientHeight);
      const dpr = window.devicePixelRatio || 1;
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
      const ctx = canvas.getContext('2d');
      if (!ctx) return;
      ctx.scale(dpr, dpr);
      ctx.fillStyle = '#0a141f';
      ctx.fillRect(0, 0, w, h);

      const span = Math.max(1, maxFrame - minFrame);
      const toX = (f: number) => ((f - minFrame) / span) * w;

      // Upper lane: dynamic target density area sparkline
      const topH = Math.round(h * 0.56);
      ctx.strokeStyle = '#1b2d3c';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(0, topH);
      ctx.lineTo(w, topH);
      ctx.stroke();

      const maxObjs = Math.max(4, ...rows.map(r => r.moving_objects?.length ?? 0));
      if (rows.length > 1) {
        ctx.beginPath();
        ctx.moveTo(toX(rows[0].frame), topH);
        for (const r of rows) {
          const cnt = r.moving_objects?.length ?? 0;
          const x = toX(r.frame);
          const y = topH - 2 - (cnt / maxObjs) * (topH - 6);
          ctx.lineTo(x, y);
        }
        ctx.lineTo(toX(rows[rows.length - 1].frame), topH);
        ctx.closePath();
        ctx.fillStyle = 'rgba(249, 115, 22, 0.22)';
        ctx.fill();

        ctx.beginPath();
        rows.forEach((r, idx) => {
          const cnt = r.moving_objects?.length ?? 0;
          const x = toX(r.frame);
          const y = topH - 2 - (cnt / maxObjs) * (topH - 6);
          if (idx === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        });
        ctx.strokeStyle = '#fb923c';
        ctx.lineWidth = 1.4;
        ctx.stroke();
      }

      // Lower lane: per-tick wire tracking status bar
      const barY = topH + 3;
      const barH = h - barY - 3;
      for (let i = 0; i < rows.length; i++) {
        const r = rows[i];
        const x0 = toX(r.frame);
        const x1 = i + 1 < rows.length ? toX(rows[i + 1].frame) : w;
        const bw = Math.max(2, x1 - x0 - 0.5);
        ctx.fillStyle =
          r.status === 'MEASURED_CURRENT'
            ? '#22c55e'
            : r.status === 'PREDICTED_RECENT'
              ? '#f59e0b'
              : r.status === 'LOST'
                ? '#ef4444'
                : r.status === 'TENTATIVE'
                  ? '#38bdf8'
                  : r.status === 'BOOTSTRAP'
                    ? '#475569'
                    : '#1e293b';
        ctx.fillRect(x0, barY, bw, barH);
      }

      // Highlight keyframe diamonds
      for (const hl of highlights) {
        const hx = toX(hl.frame);
        ctx.fillStyle = '#fde047';
        ctx.beginPath();
        ctx.moveTo(hx, 2);
        ctx.lineTo(hx + 4, 6);
        ctx.lineTo(hx, 10);
        ctx.lineTo(hx - 4, 6);
        ctx.closePath();
        ctx.fill();
      }

      // Current frame playhead
      const px = toX(currentFrame);
      ctx.fillStyle = '#67e8f9';
      ctx.fillRect(px - 1, 0, 2, h);
    };

    const obs = typeof ResizeObserver === 'undefined' ? null : new ResizeObserver(paint);
    obs?.observe(canvas);
    paint();
    return () => obs?.disconnect();
  }, [rows, minFrame, maxFrame, currentFrame, highlights]);

  const handleClick = (event: React.MouseEvent<HTMLCanvasElement>) => {
    const rect = event.currentTarget.getBoundingClientRect();
    const frac = Math.max(0, Math.min(1, (event.clientX - rect.left) / Math.max(1, rect.width)));
    onSeek(Math.round(minFrame + frac * Math.max(1, maxFrame - minFrame)));
  };

  return (
    <canvas
      ref={ref}
      className="sc-event-strip"
      onClick={handleClick}
      role="img"
      aria-label="细线状态与动态目标密度时间带（点击跳转帧）"
      title="上轨：3D动态目标数量 · 下轨：细线锁定状态（绿实测/黄预测/红失锁）· 菱形：高光关键帧"
    />
  );
}

export function BevRadarCanvas({
  row,
  isAirborne,
  selectedObjectId,
  onSelectObject,
}: {
  row: ShowcaseTrackRow | null;
  isAirborne: boolean;
  selectedObjectId: string | null;
  onSelectObject: (objectId: string | null) => void;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  const hitRegions = useRef<Array<{ id: string; px: number; py: number }>>([]);

  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    const paint = () => {
      const w = Math.max(1, canvas.clientWidth);
      const h = Math.max(1, canvas.clientHeight);
      const dpr = window.devicePixelRatio || 1;
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
      const ctx = canvas.getContext('2d');
      if (!ctx) return;
      ctx.scale(dpr, dpr);

      ctx.fillStyle = '#08121c';
      ctx.fillRect(0, 0, w, h);

      // Sensor forward is +X (pointing UP in tactical BEV), +Y is LEFT
      const maxRange = isAirborne ? 260 : 95;
      const latHalf = isAirborne ? 95 : 52;
      const pad = 16;
      const plotW = w - pad * 2;
      const plotH = h - pad * 2;
      const scale = Math.min(plotW / (2 * latHalf), plotH / maxRange);
      const originX = w * 0.5;
      const originY = h - pad;
      const toXY = (x: number, y: number): [number, number] => [originX - y * scale, originY - x * scale];

      // Distance rings
      const rings = isAirborne ? [50, 100, 150, 200, 250] : [20, 40, 60, 80];
      ctx.lineWidth = 1;
      ctx.font = '10px Consolas, monospace';
      for (const r of rings) {
        const radPx = r * scale;
        const is200 = isAirborne && r === 200;
        ctx.strokeStyle = is200 ? 'rgba(245, 158, 11, 0.55)' : 'rgba(60, 96, 118, 0.42)';
        ctx.beginPath();
        ctx.arc(originX, originY, radPx, -Math.PI * 0.86, -Math.PI * 0.14);
        ctx.stroke();
        ctx.fillStyle = is200 ? '#fbbf24' : '#648396';
        ctx.fillText(`${r}m`, originX + radPx * Math.cos(-Math.PI * 0.18) - 24, originY + radPx * Math.sin(-Math.PI * 0.18) + 3);
      }

      // FOV wedge lines (+/- 55 deg)
      ctx.strokeStyle = 'rgba(72, 118, 140, 0.35)';
      ctx.setLineDash([4, 4]);
      for (const sign of [-1, 1]) {
        const ang = (55 * Math.PI) / 180;
        const [ex, ey] = toXY(maxRange * Math.cos(ang), sign * maxRange * Math.sin(ang));
        ctx.beginPath();
        ctx.moveTo(originX, originY);
        ctx.lineTo(ex, ey);
        ctx.stroke();
      }
      ctx.setLineDash([]);

      // Sensor origin beacon
      ctx.fillStyle = '#2dd4bf';
      ctx.beginPath();
      ctx.moveTo(originX, originY - 6);
      ctx.lineTo(originX + 5, originY + 4);
      ctx.lineTo(originX - 5, originY + 4);
      ctx.closePath();
      ctx.fill();

      hitRegions.current = [];
      if (!row) return;

      // Avoidance closest point ray
      if (row.avoidance?.has_active_wire && row.avoidance.closest_point_sensor_m) {
        const [cx, cy] = row.avoidance.closest_point_sensor_m;
        const [px, py] = toXY(cx, cy);
        ctx.strokeStyle = 'rgba(248, 113, 113, 0.72)';
        ctx.setLineDash([5, 3]);
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(originX, originY);
        ctx.lineTo(px, py);
        ctx.stroke();
        ctx.setLineDash([]);
      }

      // IMM multi-step forecast segments
      const fcColors = ['#34d399', '#4ade80', '#a3e635', '#fbbf24'];
      (row.forecast_multistep ?? []).forEach((fc, idx) => {
        if (!fc?.endpoints_m) return;
        const [p0, p1] = fc.endpoints_m;
        const [x0, y0] = toXY(p0[0], p0[1]);
        const [x1, y1] = toXY(p1[0], p1[1]);
        ctx.strokeStyle = fcColors[idx % fcColors.length];
        ctx.setLineDash([4, 3]);
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(x0, y0);
        ctx.lineTo(x1, y1);
        ctx.stroke();
      });
      ctx.setLineDash([]);

      // Secondary wire tracks
      if (Array.isArray(row.tracks) && row.tracks.length > 1) {
        for (const sec of row.tracks.slice(1)) {
          const seg = sec.measured_segment_m ?? sec.predicted_segment_m;
          if (!seg) continue;
          const [x0, y0] = toXY(seg[0][0], seg[0][1]);
          const [x1, y1] = toXY(seg[1][0], seg[1][1]);
          ctx.strokeStyle = '#e879f9';
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.moveTo(x0, y0);
          ctx.lineTo(x1, y1);
          ctx.stroke();
        }
      }

      // Primary wire segment
      const seg: [Vec3, Vec3] | null | undefined =
        row.status === 'MEASURED_CURRENT' ? row.measured_segment_m : row.predicted_segment_m;
      if (seg) {
        const [x0, y0] = toXY(seg[0][0], seg[0][1]);
        const [x1, y1] = toXY(seg[1][0], seg[1][1]);
        ctx.strokeStyle = row.status === 'MEASURED_CURRENT' ? '#ff7b54' : '#f59e0b';
        ctx.lineWidth = 3;
        if (row.status !== 'MEASURED_CURRENT') ctx.setLineDash([5, 3]);
        ctx.beginPath();
        ctx.moveTo(x0, y0);
        ctx.lineTo(x1, y1);
        ctx.stroke();
        ctx.setLineDash([]);
        for (const [ex, ey] of [[x0, y0], [x1, y1]]) {
          ctx.fillStyle = '#fff';
          ctx.beginPath();
          ctx.arc(ex, ey, 2.5, 0, Math.PI * 2);
          ctx.fill();
        }
      }

      // 3D moving objects: trail + footprint + velocity arrow + click hit region
      for (const obj of row.moving_objects ?? []) {
        const isSel = selectedObjectId === obj.object_id;
        const col = objColorCss(obj, isSel);

        if (obj.history_centers_m && obj.history_centers_m.length >= 2) {
          ctx.strokeStyle = col;
          ctx.globalAlpha = isSel ? 0.95 : 0.45;
          ctx.lineWidth = isSel ? 2 : 1.2;
          ctx.beginPath();
          obj.history_centers_m.forEach((pt, idx) => {
            const [tx, ty] = toXY(pt[0], pt[1]);
            if (idx === 0) ctx.moveTo(tx, ty);
            else ctx.lineTo(tx, ty);
          });
          ctx.stroke();
          ctx.globalAlpha = 1;
        }

        const [cx, cy] = toXY(obj.center_m[0], obj.center_m[1]);
        hitRegions.current.push({ id: obj.object_id, px: cx, py: cy });

        // Velocity vector
        if (obj.velocity_mps && obj.speed_mps >= 0.35) {
          const [vx, vy] = toXY(
            obj.center_m[0] + obj.velocity_mps[0] * 1.1,
            obj.center_m[1] + obj.velocity_mps[1] * 1.1,
          );
          ctx.strokeStyle = col;
          ctx.lineWidth = 1.6;
          ctx.beginPath();
          ctx.moveTo(cx, cy);
          ctx.lineTo(vx, vy);
          ctx.stroke();
        }

        ctx.fillStyle = col;
        ctx.beginPath();
        ctx.arc(cx, cy, isSel ? 5.5 : 3.8, 0, Math.PI * 2);
        ctx.fill();

        if (isSel) {
          ctx.strokeStyle = '#ecfeff';
          ctx.lineWidth = 1.8;
          ctx.beginPath();
          ctx.arc(cx, cy, 9.5, 0, Math.PI * 2);
          ctx.stroke();
          ctx.fillStyle = '#ecfeff';
          ctx.font = 'bold 10px Consolas, monospace';
          ctx.fillText(obj.object_id, cx + 10, cy + 3);
        }
      }
    };

    const obs = typeof ResizeObserver === 'undefined' ? null : new ResizeObserver(paint);
    obs?.observe(canvas);
    paint();
    return () => obs?.disconnect();
  }, [row, isAirborne, selectedObjectId]);

  const handleClick = (event: React.MouseEvent<HTMLCanvasElement>) => {
    const rect = event.currentTarget.getBoundingClientRect();
    const x = event.clientX - rect.left;
    const y = event.clientY - rect.top;
    let bestId: string | null = null;
    let bestD2 = 16 * 16;
    for (const r of hitRegions.current) {
      const d2 = (r.px - x) ** 2 + (r.py - y) ** 2;
      if (d2 < bestD2) {
        bestD2 = d2;
        bestId = r.id;
      }
    }
    onSelectObject(bestId);
  };

  return (
    <canvas
      ref={ref}
      className="sc-bev-canvas"
      onClick={handleClick}
      role="img"
      aria-label="2D 俯视战术雷达图（点击目标联动3D高亮）"
    />
  );
}

export function TelemetrySparkCharts({
  rows,
  currentFrame,
  isAirborne,
  onSeek,
}: {
  rows: ShowcaseTrackRow[];
  currentFrame: number;
  isAirborne: boolean;
  onSeek: (frame: number) => void;
}) {
  const c1 = useRef<HTMLCanvasElement>(null);
  const c2 = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const paintRangeChart = () => {
      const canvas = c1.current;
      if (!canvas) return;
      const w = Math.max(1, canvas.clientWidth);
      const h = Math.max(1, canvas.clientHeight);
      const dpr = window.devicePixelRatio || 1;
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
      const ctx = canvas.getContext('2d');
      if (!ctx) return;
      ctx.scale(dpr, dpr);
      ctx.fillStyle = '#09131d';
      ctx.fillRect(0, 0, w, h);
      if (rows.length < 2) return;

      const f0 = rows[0].frame;
      const f1 = Math.max(f0 + 1, rows[rows.length - 1].frame);
      const toX = (f: number) => 8 + ((f - f0) / (f1 - f0)) * (w - 16);

      const vals = rows
        .map(r => (isAirborne ? r.avoidance?.closest_range_m : r.center_range_m))
        .filter((v): v is number => v != null && Number.isFinite(v));
      const vMin = vals.length ? Math.max(0, Math.min(...vals) - 6) : 0;
      const vMax = vals.length ? Math.max(...vals) + 6 : 100;
      const toY = (v: number) => h - 14 - ((v - vMin) / Math.max(1, vMax - vMin)) * (h - 24);

      if (isAirborne && vMin < 200 && vMax > 200) {
        const y200 = toY(200);
        ctx.strokeStyle = 'rgba(245, 158, 11, 0.55)';
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        ctx.moveTo(8, y200);
        ctx.lineTo(w - 8, y200);
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillStyle = '#fbbf24';
        ctx.font = '9px Consolas, monospace';
        ctx.fillText('200m', 10, y200 - 3);
      }

      // Range polyline
      ctx.strokeStyle = '#38bdf8';
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      let started = false;
      for (const r of rows) {
        const v = isAirborne ? r.avoidance?.closest_range_m : r.center_range_m;
        if (v == null) {
          started = false;
          continue;
        }
        const x = toX(r.frame);
        const y = toY(v);
        if (!started) { ctx.moveTo(x, y); started = true; }
        else ctx.lineTo(x, y);
      }
      ctx.stroke();

      // Secondary: conservative clearance (airborne) or dynamic object count overlay
      if (isAirborne) {
        ctx.strokeStyle = '#f87171';
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        started = false;
        for (const r of rows) {
          const cl = r.avoidance?.conservative_clearance_m;
          if (cl == null) { started = false; continue; }
          const x = toX(r.frame);
          const y = toY(cl);
          if (!started) { ctx.moveTo(x, y); started = true; }
          else ctx.lineTo(x, y);
        }
        ctx.stroke();
      }

      // Playhead
      const px = toX(currentFrame);
      ctx.strokeStyle = '#67e8f9';
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(px, 0);
      ctx.lineTo(px, h);
      ctx.stroke();

      ctx.fillStyle = '#7ea1b4';
      ctx.font = '9px Consolas, monospace';
      ctx.fillText(`${vMax.toFixed(0)}m`, w - 34, 11);
      ctx.fillText(`${vMin.toFixed(0)}m`, w - 34, h - 4);
    };

    const paintImmChart = () => {
      const canvas = c2.current;
      if (!canvas) return;
      const w = Math.max(1, canvas.clientWidth);
      const h = Math.max(1, canvas.clientHeight);
      const dpr = window.devicePixelRatio || 1;
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
      const ctx = canvas.getContext('2d');
      if (!ctx) return;
      ctx.scale(dpr, dpr);
      ctx.fillStyle = '#09131d';
      ctx.fillRect(0, 0, w, h);
      if (rows.length < 2) return;

      const f0 = rows[0].frame;
      const f1 = Math.max(f0 + 1, rows[rows.length - 1].frame);
      const toX = (f: number) => 8 + ((f - f0) / (f1 - f0)) * (w - 16);
      const toY = (p: number) => h - 10 - Math.max(0, Math.min(1, p)) * (h - 20);

      const series: Array<{ idx: number; color: string }> = [
        { idx: 0, color: '#38bdf8' }, // Static
        { idx: 1, color: '#4ade80' }, // CV-CT
        { idx: 2, color: '#f97316' }, // Singer CA
      ];
      for (const s of series) {
        ctx.strokeStyle = s.color;
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        let started = false;
        for (const r of rows) {
          const mp = r.imm_mode_probs;
          if (!mp || mp.length !== 3) { started = false; continue; }
          const x = toX(r.frame);
          const y = toY(mp[s.idx]);
          if (!started) { ctx.moveTo(x, y); started = true; }
          else ctx.lineTo(x, y);
        }
        ctx.stroke();
      }

      const px = toX(currentFrame);
      ctx.strokeStyle = '#67e8f9';
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(px, 0);
      ctx.lineTo(px, h);
      ctx.stroke();
    };

    paintRangeChart();
    paintImmChart();
    const obs = typeof ResizeObserver === 'undefined' ? null : new ResizeObserver(() => {
      paintRangeChart();
      paintImmChart();
    });
    if (c1.current) obs?.observe(c1.current);
    if (c2.current) obs?.observe(c2.current);
    return () => obs?.disconnect();
  }, [rows, currentFrame, isAirborne]);

  const seekFromEvent = (event: React.MouseEvent<HTMLCanvasElement>) => {
    if (rows.length < 2) return;
    const rect = event.currentTarget.getBoundingClientRect();
    const frac = Math.max(0, Math.min(1, (event.clientX - rect.left - 8) / Math.max(1, rect.width - 16)));
    const f0 = rows[0].frame;
    const f1 = rows[rows.length - 1].frame;
    onSeek(Math.round(f0 + frac * (f1 - f0)));
  };

  return (
    <div className="sc-charts-stack">
      <div className="sc-mini-chart">
        <div className="sc-mini-chart-head">
          <strong>{isAirborne ? '最近距 (青) & 保守避障净距 (红)' : '细线实测中心距演化'}</strong>
          <span>点击曲线跳转帧</span>
        </div>
        <canvas ref={c1} onClick={seekFromEvent} role="img" aria-label="细线距离演化曲线" />
      </div>
      <div className="sc-mini-chart">
        <div className="sc-mini-chart-head">
          <strong>IMM-EKF 三模型权重</strong>
          <span>
            <i style={{ background: '#38bdf8' }} />静止
            <i style={{ background: '#4ade80' }} />CV-CT
            <i style={{ background: '#f97316' }} />Singer CA
          </span>
        </div>
        <canvas ref={c2} onClick={seekFromEvent} role="img" aria-label="IMM-EKF 模型概率演化曲线" />
      </div>
    </div>
  );
}
