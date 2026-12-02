import { forwardRef, useEffect, useImperativeHandle, useMemo, useRef, useState } from 'react';
import {
  applyMat3,
  buildMovingObjectCorners3D,
  type GroundModelInfo,
  type MapFrameInfo,
  type Mat3,
  type MovingObjectItem,
  type ShowcaseTrackRow,
  type Vec3,
} from './showcaseTypes';

export type CameraTrackingMode = 'fixed' | 'follow_wire' | 'follow_target';
export type ScanColorMode = 'highlight' | 'height' | 'intensity';

export type Map25DHandle = {
  resetOverview: () => void;
  zoomIn: () => void;
  zoomOut: () => void;
  focusWorld: (cx: number, cy: number, spanM?: number) => void;
};

export type Map25DLayerFlags = {
  showBasemap: boolean;
  basemapOpacity: number;
  showLiveScan: boolean;
  scanColorMode: ScanColorMode;
  showWire: boolean;
  showImm: boolean;
  showBoxes: boolean;
  showArrows: boolean;
  showTrails: boolean;
  showLabels: boolean;
  showHolders: boolean;
  showRangeRings: boolean;
};

export type Map25DMeasurement = {
  a: [number, number];
  b: [number, number];
  distanceM: number;
  dxM: number;
  dyM: number;
};

type LiveScan4D = {
  key: string;
  data: Float32Array; // interleaved [x, y, z, intensity] in sensor frame
  count: number;
};

function toMapPoint(p: Vec3, mf: MapFrameInfo | null | undefined): Vec3 {
  if (!mf) return p;
  const r = applyMat3(mf.R_map_from_sensor, p);
  const t = mf.t_map_from_sensor;
  return [r[0] + t[0], r[1] + t[1], r[2] + t[2]];
}

function toMapVec(v: Vec3, mf: MapFrameInfo | null | undefined): Vec3 {
  if (!mf) return v;
  return applyMat3(mf.R_map_from_sensor, v);
}

function objColors(obj: MovingObjectItem, selected: boolean): { stroke: string; fill: string; badge: string } {
  if (selected) return { stroke: '#67e8f9', fill: 'rgba(103, 232, 249, 0.30)', badge: '#67e8f9' };
  if (obj.semantic_label === 'wire_holder') {
    return { stroke: '#facc15', fill: 'rgba(250, 204, 21, 0.24)', badge: '#facc15' };
  }
  if (obj.semantic_label === 'pedestrian_runner') {
    return obj.motion_state === 'STOPPED_HUMAN'
      ? { stroke: '#38bdf8', fill: 'rgba(56, 189, 248, 0.24)', badge: '#38bdf8' }
      : { stroke: '#f97316', fill: 'rgba(249, 115, 22, 0.24)', badge: '#fb923c' };
  }
  return { stroke: '#e879f9', fill: 'rgba(232, 121, 249, 0.24)', badge: '#f0abfc' };
}

function niceStep(raw: number): number {
  const pow = Math.pow(10, Math.floor(Math.log10(Math.max(raw, 1e-4))));
  const f = raw / pow;
  if (f <= 1.5) return pow;
  if (f <= 3.5) return 2 * pow;
  if (f <= 7.5) return 5 * pow;
  return 10 * pow;
}

function heightColorCss(z: number, isAirborne: boolean): string {
  const t = isAirborne
    ? Math.max(0, Math.min(1, (z + 25) / 45))
    : Math.max(0, Math.min(1, z / 3.0));
  if (t < 0.35) return 'rgba(56, 189, 248, 0.72)';
  if (t < 0.7) return 'rgba(52, 211, 153, 0.80)';
  return 'rgba(251, 191, 36, 0.86)';
}

export const TacticalMap25D = forwardRef<
  Map25DHandle,
  {
    sessionKey: string;
    mapFrame: MapFrameInfo | null | undefined;
    ground: GroundModelInfo | null;
    isAirborne: boolean;
    row: ShowcaseTrackRow | null;
    liveScan: LiveScan4D | null;
    bodySupportPoints?: Vec3[];
    outsideBoxPoints?: Vec3[];
    cameraMode: CameraTrackingMode;
    onCameraModeChange: (mode: CameraTrackingMode) => void;
    selectedObjectId: string | null;
    onSelectObject: (objectId: string | null) => void;
    layers: Map25DLayerFlags;
    measureMode: boolean;
    onMeasurementChange?: (m: Map25DMeasurement | null) => void;
    onFpsReport?: (fps: number) => void;
  }
>(function TacticalMap25D(
  {
    sessionKey,
    mapFrame,
    ground,
    isAirborne,
    row,
    liveScan,
    bodySupportPoints,
    outsideBoxPoints,
    cameraMode,
    onCameraModeChange,
    selectedObjectId,
    onSelectObject,
    layers,
    measureMode,
    onMeasurementChange,
    onFpsReport,
  },
  ref,
) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const elevRef = useRef<HTMLCanvasElement>(null);
  const [basemapImg, setBasemapImg] = useState<HTMLImageElement | null>(null);
  const [basemapLoadedUrl, setBasemapLoadedUrl] = useState<string>('');
  const [hoverWorld, setHoverWorld] = useState<[number, number] | null>(null);

  // Camera state: (cx, cy) in mapFrame world meters, spanM = vertical span in meters
  const defaultView = useMemo(
    () => mapFrame?.default_view ?? (isAirborne ? { cx: 135, cy: 0, span_m: 250 } : { cx: 48, cy: 0, span_m: 96 }),
    [mapFrame, isAirborne],
  );
  const camRef = useRef({ cx: defaultView.cx, cy: defaultView.cy, spanM: defaultView.span_m });
  const targetCamRef = useRef({ cx: defaultView.cx, cy: defaultView.cy, spanM: defaultView.span_m });
  const followZoomBiasRef = useRef(1.0);
  const draggingRef = useRef<{ x: number; y: number; cx: number; cy: number; moved: boolean } | null>(null);
  const hitTargetsRef = useRef<Array<{ id: string; sx: number; sy: number; r: number }>>([]);
  const elevHitsRef = useRef<Array<{ id: string; sx: number; sy0: number; sy1: number }>>([]);
  const measureStartRef = useRef<[number, number] | null>(null);
  const measureEndRef = useRef<[number, number] | null>(null);
  const lastSessionRef = useRef<string>('');

  // Load high-DPI SLAM / static basemap PNG whenever basemap_url changes
  const basemapUrl = mapFrame?.basemap_url ?? null;
  useEffect(() => {
    if (!basemapUrl) {
      setBasemapImg(null);
      setBasemapLoadedUrl('');
      return;
    }
    if (basemapLoadedUrl === basemapUrl && basemapImg) return;
    let alive = true;
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => {
      if (!alive) return;
      setBasemapImg(img);
      setBasemapLoadedUrl(basemapUrl);
    };
    img.onerror = () => {
      if (alive) setBasemapImg(null);
    };
    img.src = basemapUrl;
    return () => {
      alive = false;
    };
  }, [basemapUrl, basemapLoadedUrl, basemapImg]);

  // Reset camera cleanly on session switch
  useEffect(() => {
    if (lastSessionRef.current === sessionKey && mapFrame) return;
    lastSessionRef.current = sessionKey;
    followZoomBiasRef.current = 1.0;
    camRef.current = { cx: defaultView.cx, cy: defaultView.cy, spanM: defaultView.span_m };
    targetCamRef.current = { cx: defaultView.cx, cy: defaultView.cy, spanM: defaultView.span_m };
    measureStartRef.current = null;
    measureEndRef.current = null;
    onMeasurementChange?.(null);
  }, [sessionKey, defaultView, mapFrame, onMeasurementChange]);

  // Clear ruler when measure mode turns off
  useEffect(() => {
    if (!measureMode) {
      measureStartRef.current = null;
      measureEndRef.current = null;
      onMeasurementChange?.(null);
    }
  }, [measureMode, onMeasurementChange]);

  // Pre-transform live 4D scan into mapFrame ONCE per incoming scan buffer
  const mappedScan = useMemo(() => {
    if (!liveScan || !liveScan.count) return null;
    const n = liveScan.count;
    const src = liveScan.data;
    const R: Mat3 = mapFrame?.R_map_from_sensor ?? [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
    const t: Vec3 = mapFrame?.t_map_from_sensor ?? [0, 0, 0];
    const out = new Float32Array(n * 4);
    for (let i = 0; i < n; i++) {
      const x = src[i * 4];
      const y = src[i * 4 + 1];
      const z = src[i * 4 + 2];
      out[i * 4] = R[0][0] * x + R[0][1] * y + R[0][2] * z + t[0];
      out[i * 4 + 1] = R[1][0] * x + R[1][1] * y + R[1][2] * z + t[1];
      out[i * 4 + 2] = R[2][0] * x + R[2][1] * y + R[2][2] * z + t[2];
      out[i * 4 + 3] = src[i * 4 + 3];
    }
    return { count: n, data: out };
  }, [liveScan, mapFrame]);

  // Update adaptive variable-tracking target camera when row / mode / selection updates
  useEffect(() => {
    if (cameraMode === 'fixed') return;
    if (cameraMode === 'follow_target') {
      const objs = row?.moving_objects ?? [];
      const chosen =
        (selectedObjectId ? objs.find(o => o.object_id === selectedObjectId) : null)
        ?? objs.find(o => o.semantic_label === 'pedestrian_runner')
        ?? objs[0];
      if (chosen) {
        const cMap = toMapPoint(chosen.center_m, mapFrame);
        const adaptiveSpan = Math.max(12, Math.min(75, 22 * followZoomBiasRef.current));
        targetCamRef.current = { cx: cMap[0], cy: cMap[1], spanM: adaptiveSpan };
      }
      return;
    }
    if (cameraMode === 'follow_wire') {
      const hasWire = row && (row.status === 'MEASURED_CURRENT' || row.status === 'PREDICTED_RECENT') && row.center_m;
      if (hasWire && row.center_m) {
        const cMap = toMapPoint(row.center_m, mapFrame);
        const wireSpan = Number(row.span_m ?? 4.0);
        const rng = Number(row.center_range_m ?? 40.0);
        const baseSpan = isAirborne
          ? Math.max(55, Math.min(185, Math.max(wireSpan * 2.2, rng * 0.58)))
          : Math.max(24, Math.min(72, Math.max(wireSpan * 5.8, rng * 0.48)));
        targetCamRef.current = {
          cx: cMap[0],
          cy: cMap[1],
          spanM: Math.max(12, Math.min(260, baseSpan * followZoomBiasRef.current)),
        };
      }
    }
  }, [cameraMode, row, selectedObjectId, mapFrame, isAirborne]);

  useImperativeHandle(
    ref,
    () => ({
      resetOverview() {
        followZoomBiasRef.current = 1.0;
        targetCamRef.current = { cx: defaultView.cx, cy: defaultView.cy, spanM: defaultView.span_m };
        if (cameraMode === 'fixed') {
          camRef.current = { ...targetCamRef.current };
        }
      },
      zoomIn() {
        if (cameraMode === 'fixed') {
          const next = Math.max(8, targetCamRef.current.spanM / 1.35);
          targetCamRef.current = { ...targetCamRef.current, spanM: next };
        } else {
          followZoomBiasRef.current = Math.max(0.35, followZoomBiasRef.current / 1.3);
          targetCamRef.current = { ...targetCamRef.current, spanM: Math.max(10, targetCamRef.current.spanM / 1.3) };
        }
      },
      zoomOut() {
        if (cameraMode === 'fixed') {
          const next = Math.min(320, targetCamRef.current.spanM * 1.35);
          targetCamRef.current = { ...targetCamRef.current, spanM: next };
        } else {
          followZoomBiasRef.current = Math.min(3.0, followZoomBiasRef.current * 1.3);
          targetCamRef.current = { ...targetCamRef.current, spanM: Math.min(300, targetCamRef.current.spanM * 1.3) };
        }
      },
      focusWorld(cx, cy, spanM) {
        targetCamRef.current = {
          cx,
          cy,
          spanM: spanM ?? Math.min(targetCamRef.current.spanM, 26),
        };
      },
    }),
    [defaultView, cameraMode],
  );

  // Store latest render props in a ref so the 60fps animation loop and wheel listener never re-subscribe
  const stateRef = useRef({
    mapFrame,
    ground,
    isAirborne,
    row,
    mappedScan,
    basemapImg,
    layers,
    cameraMode,
    selectedObjectId,
    bodySupportPoints,
    outsideBoxPoints,
    measureMode,
    hoverWorld,
  });
  stateRef.current = {
    mapFrame,
    ground,
    isAirborne,
    row,
    mappedScan,
    basemapImg,
    layers,
    cameraMode,
    selectedObjectId,
    bodySupportPoints,
    outsideBoxPoints,
    measureMode,
    hoverWorld,
  };

  // Smooth 60 FPS requestAnimationFrame renderer for the 2.5D SLAM Tactical Map
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    let rafId = 0;
    let frameTicks = 0;
    let lastFpsAt = performance.now();

    const drawFrame = () => {
      rafId = requestAnimationFrame(drawFrame);

      // Smooth exponential camera damping (instant feel, zero jump!)
      const cam = camRef.current;
      const tgt = targetCamRef.current;
      const alpha = draggingRef.current ? 1.0 : 0.18;
      cam.cx += (tgt.cx - cam.cx) * alpha;
      cam.cy += (tgt.cy - cam.cy) * alpha;
      cam.spanM += (tgt.spanM - cam.spanM) * alpha;

      const cssW = Math.max(1, canvas.clientWidth);
      const cssH = Math.max(1, canvas.clientHeight);
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const targetW = Math.round(cssW * dpr);
      const targetH = Math.round(cssH * dpr);
      if (canvas.width !== targetW || canvas.height !== targetH) {
        canvas.width = targetW;
        canvas.height = targetH;
      }
      const ctx = canvas.getContext('2d');
      if (!ctx) return;

      ctx.save();
      ctx.scale(dpr, dpr);
      ctx.fillStyle = '#09111a';
      ctx.fillRect(0, 0, cssW, cssH);

      const {
        mapFrame: mf,
        ground: gnd,
        isAirborne: air,
        row: curRow,
        mappedScan: scan,
        basemapImg: bImg,
        layers: ly,
        selectedObjectId: selId,
        bodySupportPoints: bodyPts,
        outsideBoxPoints: outPts,
        measureMode: isMeas,
        hoverWorld: hovW,
      } = stateRef.current;

      // Forward-up right-handed projection:
      // +X (forward) -> screen UP, +Y (left) -> screen LEFT
      const pxPerM = cssH / Math.max(6, cam.spanM);
      const worldToScreen = (wx: number, wy: number): [number, number] => [
        cssW * 0.5 - (wy - cam.cy) * pxPerM,
        cssH * 0.5 - (wx - cam.cx) * pxPerM,
      ];

      // Layer 1: High-Resolution Pre-Baked 2.5D SLAM / Static Basemap PNG
      if (ly.showBasemap && bImg && mf?.bounds) {
        const b = mf.bounds;
        const [leftPx, topPx] = worldToScreen(b.x_max, b.y_max);
        const [rightPx, bottomPx] = worldToScreen(b.x_min, b.y_min);
        ctx.save();
        ctx.globalAlpha = ly.basemapOpacity;
        ctx.imageSmoothingEnabled = pxPerM < 6;
        ctx.drawImage(bImg, leftPx, topPx, rightPx - leftPx, bottomPx - topPx);
        ctx.restore();
      }

      // Layer 2: Subtle Metric Coordinate Grid
      const visSpanY = cssW / pxPerM;
      const visSpanX = cssH / pxPerM;
      const step = niceStep(Math.max(visSpanX, visSpanY) / 7);
      const xStart = Math.floor((cam.cx - visSpanX * 0.55) / step) * step;
      const xEnd = Math.ceil((cam.cx + visSpanX * 0.55) / step) * step;
      const yStart = Math.floor((cam.cy - visSpanY * 0.55) / step) * step;
      const yEnd = Math.ceil((cam.cy + visSpanY * 0.55) / step) * step;

      ctx.strokeStyle = bImg && ly.showBasemap ? 'rgba(130, 178, 204, 0.14)' : 'rgba(62, 98, 120, 0.30)';
      ctx.lineWidth = 1;
      ctx.font = '10px Consolas, monospace';
      ctx.fillStyle = 'rgba(148, 182, 202, 0.65)';
      ctx.beginPath();
      for (let gx = xStart; gx <= xEnd; gx += step) {
        const [, sy] = worldToScreen(gx, cam.cy);
        ctx.moveTo(0, sy);
        ctx.lineTo(cssW, sy);
        if (sy > 16 && sy < cssH - 18) ctx.fillText(`X ${gx.toFixed(0)}m`, 6, sy - 3);
      }
      for (let gy = yStart; gy <= yEnd; gy += step) {
        const [sx] = worldToScreen(cam.cx, gy);
        ctx.moveTo(sx, 0);
        ctx.lineTo(sx, cssH);
        if (sx > 44 && sx < cssW - 44) ctx.fillText(`Y ${gy.toFixed(0)}m`, sx + 4, cssH - 7);
      }
      ctx.stroke();

      // Layer 3: Sensor Origin Tripod / Aircraft + FOV Wedge + Range Rings
      const [ox, oy] = worldToScreen(0, 0);
      const fovYaw = mf?.sensor_fov_yaw_rad ?? 0;
      const rings = air ? [50, 100, 150, 200, 250] : [20, 40, 60, 80, 100, 120, 140];
      if (ly.showRangeRings) {
        const halfFov = (56 * Math.PI) / 180;
        for (const r of rings) {
          const rPx = r * pxPerM;
          if (rPx < 14 || rPx > Math.max(cssW, cssH) * 3.5) continue;
          const is200 = air && r === 200;
          ctx.strokeStyle = is200 ? 'rgba(251, 191, 36, 0.72)' : 'rgba(116, 178, 206, 0.34)';
          ctx.lineWidth = is200 ? 1.8 : 1;
          ctx.beginPath();
          const steps = 48;
          for (let k = 0; k <= steps; k++) {
            const ang = fovYaw - halfFov + (2 * halfFov * k) / steps;
            const [px, py] = worldToScreen(r * Math.cos(ang), r * Math.sin(ang));
            if (k === 0) ctx.moveTo(px, py);
            else ctx.lineTo(px, py);
          }
          ctx.stroke();
          const labelAng = fovYaw - halfFov * 0.88;
          const [lx, lyPx] = worldToScreen(r * Math.cos(labelAng), r * Math.sin(labelAng));
          ctx.fillStyle = is200 ? '#fcd34d' : 'rgba(155, 202, 224, 0.78)';
          ctx.fillText(`${r}m`, lx + 4, lyPx + 3);
        }

        // FOV boundary rays
        const maxR = rings[rings.length - 1];
        ctx.strokeStyle = 'rgba(72, 196, 178, 0.32)';
        ctx.setLineDash([6, 5]);
        ctx.lineWidth = 1.1;
        for (const sign of [-1, 1]) {
          const ang = fovYaw + sign * halfFov;
          const [ex, ey] = worldToScreen(maxR * Math.cos(ang), maxR * Math.sin(ang));
          ctx.beginPath();
          ctx.moveTo(ox, oy);
          ctx.lineTo(ex, ey);
          ctx.stroke();
        }
        ctx.setLineDash([]);
      }

      // Layer 4: Live Causal Radar Scan Points (ultra-fast 2D fillRect)
      if (ly.showLiveScan && scan && scan.count > 0) {
        const d = scan.data;
        const n = scan.count;
        const ptSz = pxPerM > 14 ? 2.6 : 1.9;
        for (let i = 0; i < n; i++) {
          const wx = d[i * 4];
          const wy = d[i * 4 + 1];
          const wz = d[i * 4 + 2];
          const sx = cssW * 0.5 - (wy - cam.cy) * pxPerM;
          const sy = cssH * 0.5 - (wx - cam.cx) * pxPerM;
          if (sx < -4 || sx > cssW + 4 || sy < -4 || sy > cssH + 4) continue;
          if (ly.scanColorMode === 'height') {
            ctx.fillStyle = heightColorCss(wz, air);
          } else if (ly.scanColorMode === 'intensity') {
            const k = Math.min(1, d[i * 4 + 3] / 140);
            ctx.fillStyle = `rgba(${Math.round(60 + 195 * k)}, ${Math.round(170 + 70 * (1 - k))}, ${Math.round(255 - 160 * k)}, 0.78)`;
          } else {
            ctx.fillStyle = bImg && ly.showBasemap ? 'rgba(125, 249, 255, 0.52)' : 'rgba(94, 234, 212, 0.68)';
          }
          ctx.fillRect(sx - ptSz * 0.5, sy - ptSz * 0.5, ptSz, ptSz);
        }
      }

      // Sensor origin beacon (drawn above basemap & scan)
      ctx.save();
      ctx.translate(ox, oy);
      ctx.rotate(-fovYaw);
      ctx.fillStyle = '#2dd4bf';
      ctx.strokeStyle = '#042f2e';
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(0, -9);
      ctx.lineTo(6.5, 6);
      ctx.lineTo(0, 3);
      ctx.lineTo(-6.5, 6);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
      ctx.restore();
      ctx.fillStyle = '#99f6e4';
      ctx.font = 'bold 10px Consolas, monospace';
      ctx.fillText(air ? 'NA70 机载平台' : 'NA70 雷达站位', ox + 10, oy + 4);

      // Layer 5: Live-inspect support points (if user triggered recompute)
      if (bodyPts?.length) {
        ctx.fillStyle = '#22d3ee';
        for (const pt of bodyPts) {
          const m = toMapPoint(pt, mf);
          const [sx, sy] = worldToScreen(m[0], m[1]);
          ctx.fillRect(sx - 2, sy - 2, 4, 4);
        }
      }
      if (outPts?.length) {
        ctx.fillStyle = '#f472b6';
        for (const pt of outPts) {
          const m = toMapPoint(pt, mf);
          const [sx, sy] = worldToScreen(m[0], m[1]);
          ctx.fillRect(sx - 2, sy - 2, 4, 4);
        }
      }

      // Shared screen-space label collision tracker across wire tags, avoidance callouts, and dynamic targets
      const placedLabels: Array<{ x: number; y: number; w: number; h: number }> = [];
      const overlapArea = (a: { x: number; y: number; w: number; h: number }, b: { x: number; y: number; w: number; h: number }) => {
        const ox = Math.max(0, Math.min(a.x + a.w + 3, b.x + b.w + 3) - Math.max(a.x - 3, b.x - 3));
        const oy = Math.max(0, Math.min(a.y + a.h + 2, b.y + b.h + 2) - Math.max(a.y - 2, b.y - 2));
        return ox * oy;
      };
      const reserveLabelBox = (
        anchorX: number,
        anchorY: number,
        w: number,
        h: number,
        candidates: Array<[number, number]>,
      ): { x: number; y: number } => {
        const clampX = (x: number) => Math.max(8, Math.min(cssW - w - 8, x));
        const clampY = (y: number) => Math.max(8, Math.min(cssH - h - 28, y));
        let bestX = clampX(anchorX);
        let bestY = clampY(anchorY);
        let bestScore = Number.POSITIVE_INFINITY;
        for (const [cx0, cy0] of candidates) {
          const x = clampX(cx0);
          const y = clampY(cy0);
          const box = { x, y, w, h };
          let score = 0;
          for (const p of placedLabels) score += overlapArea(box, p);
          if (score === 0) {
            placedLabels.push(box);
            return { x, y };
          }
          if (score < bestScore) {
            bestScore = score;
            bestX = x;
            bestY = y;
          }
        }
        placedLabels.push({ x: bestX, y: bestY, w, h });
        return { x: bestX, y: bestY };
      };

      // Layer 6: Thin Wire + Multi-Step IMM Forecasts + 95% Confidence Corridors + Avoidance Ray
      if (curRow && ly.showWire) {
        const activeSeg =
          curRow.status === 'MEASURED_CURRENT'
            ? curRow.measured_segment_m
            : curRow.status === 'PREDICTED_RECENT'
              ? curRow.predicted_segment_m
              : null;

        // IMM Multi-Step Forecasts + 95% confidence corridors
        if (ly.showImm && curRow.forecast_multistep?.length) {
          const hColors = ['#34d399', '#4ade80', '#a3e635', '#fbbf24'];
          const hFills = [
            'rgba(52, 211, 153, 0.14)',
            'rgba(74, 222, 128, 0.11)',
            'rgba(163, 230, 53, 0.09)',
            'rgba(251, 191, 36, 0.08)',
          ];
          const ribbon0: Array<[number, number]> = [];
          const ribbon1: Array<[number, number]> = [];
          if (activeSeg) {
            const a0 = toMapPoint(activeSeg[0], mf);
            const a1 = toMapPoint(activeSeg[1], mf);
            ribbon0.push(worldToScreen(a0[0], a0[1]));
            ribbon1.push(worldToScreen(a1[0], a1[1]));
          }

          curRow.forecast_multistep.forEach((fc, idx) => {
            if (!fc?.endpoints_m || fc.endpoints_m.length !== 2) return;
            const p0 = toMapPoint(fc.endpoints_m[0], mf);
            const p1 = toMapPoint(fc.endpoints_m[1], mf);
            const [x0, y0] = worldToScreen(p0[0], p0[1]);
            const [x1, y1] = worldToScreen(p1[0], p1[1]);
            ribbon0.push([x0, y0]);
            ribbon1.push([x1, y1]);

            const rPerpPx = Math.max(2, (fc.conf95_perp_m ?? 0.2) * pxPerM);
            const dx = x1 - x0;
            const dy = y1 - y0;
            const len = Math.hypot(dx, dy) || 1;
            const nx = (-dy / len) * rPerpPx;
            const ny = (dx / len) * rPerpPx;

            // 95% Confidence Corridor Polygon
            ctx.fillStyle = hFills[idx % hFills.length];
            ctx.strokeStyle = hColors[idx % hColors.length];
            ctx.lineWidth = 1;
            ctx.beginPath();
            ctx.moveTo(x0 + nx, y0 + ny);
            ctx.lineTo(x1 + nx, y1 + ny);
            ctx.lineTo(x1 - nx, y1 - ny);
            ctx.lineTo(x0 - nx, y0 - ny);
            ctx.closePath();
            ctx.fill();

            // Forecast Centerline
            ctx.setLineDash([6, 4]);
            ctx.lineWidth = 1.8;
            ctx.beginPath();
            ctx.moveTo(x0, y0);
            ctx.lineTo(x1, y1);
            ctx.stroke();
            ctx.setLineDash([]);
          });

          // Endpoint sweep ribbons
          ctx.strokeStyle = 'rgba(52, 211, 153, 0.55)';
          ctx.lineWidth = 1.2;
          for (const rib of [ribbon0, ribbon1]) {
            if (rib.length >= 2) {
              ctx.beginPath();
              rib.forEach(([rx, ry], i) => (i === 0 ? ctx.moveTo(rx, ry) : ctx.lineTo(rx, ry)));
              ctx.stroke();
            }
          }
        }

        // Avoidance Closest-Point Vector (Airborne mode)
        if (air && curRow.avoidance?.has_active_wire && curRow.avoidance.closest_point_sensor_m) {
          const cp = toMapPoint(curRow.avoidance.closest_point_sensor_m, mf);
          const [cx, cy] = worldToScreen(cp[0], cp[1]);
          ctx.strokeStyle = '#f87171';
          ctx.lineWidth = 2.0;
          ctx.setLineDash([8, 4]);
          ctx.beginPath();
          ctx.moveTo(ox, oy);
          ctx.lineTo(cx, cy);
          ctx.stroke();
          ctx.setLineDash([]);

          ctx.fillStyle = '#ef4444';
          ctx.beginPath();
          ctx.arc(cx, cy, 5.5, 0, Math.PI * 2);
          ctx.fill();
          ctx.strokeStyle = '#fff';
          ctx.lineWidth = 1.5;
          ctx.stroke();

          const mx = (ox + cx) * 0.5;
          const my = (oy + cy) * 0.5;
          const advTxt = `最近 ${curRow.avoidance.closest_range_m?.toFixed(1)}m · 净距 ${curRow.avoidance.conservative_clearance_m?.toFixed(1)}m${curRow.avoidance.conservative_ttc_s != null ? ` · TTC ${curRow.avoidance.conservative_ttc_s.toFixed(1)}s` : ''}`;
          ctx.font = 'bold 11px Consolas, monospace';
          const tw = ctx.measureText(advTxt).width + 12;
          const advPos = reserveLabelBox(mx - tw * 0.5, my - 11, tw, 20, [
            [mx - tw * 0.5, my - 11],
            [mx - tw * 0.5, my - 34],
            [mx - tw * 0.5, my + 12],
          ]);
          ctx.fillStyle = 'rgba(42, 14, 16, 0.90)';
          ctx.strokeStyle = '#f87171';
          ctx.lineWidth = 1.2;
          ctx.fillRect(advPos.x, advPos.y, tw, 20);
          ctx.strokeRect(advPos.x, advPos.y, tw, 20);
          ctx.fillStyle = '#fecaca';
          ctx.fillText(advTxt, advPos.x + 6, advPos.y + 14);
        }

        // Secondary Wire Tracks
        if (Array.isArray(curRow.tracks) && curRow.tracks.length > 1) {
          for (const sec of curRow.tracks.slice(1)) {
            const seg = sec.measured_segment_m ?? sec.predicted_segment_m;
            if (!seg) continue;
            const s0 = toMapPoint(seg[0], mf);
            const s1 = toMapPoint(seg[1], mf);
            const [x0, y0] = worldToScreen(s0[0], s0[1]);
            const [x1, y1] = worldToScreen(s1[0], s1[1]);
            ctx.strokeStyle = '#e879f9';
            ctx.lineWidth = 2.6;
            ctx.beginPath();
            ctx.moveTo(x0, y0);
            ctx.lineTo(x1, y1);
            ctx.stroke();
          }
        }

        // Primary Wire Segment + 2.5D Elevation Tag
        if (activeSeg) {
          const p0 = toMapPoint(activeSeg[0], mf);
          const p1 = toMapPoint(activeSeg[1], mf);
          const [x0, y0] = worldToScreen(p0[0], p0[1]);
          const [x1, y1] = worldToScreen(p1[0], p1[1]);
          const isMeasWire = curRow.status === 'MEASURED_CURRENT';

          // Soft glow halo behind wire so it pops against the stadium track/grass
          ctx.strokeStyle = isMeasWire ? 'rgba(255, 110, 74, 0.35)' : 'rgba(245, 158, 11, 0.30)';
          ctx.lineWidth = 9;
          ctx.lineCap = 'round';
          ctx.beginPath();
          ctx.moveTo(x0, y0);
          ctx.lineTo(x1, y1);
          ctx.stroke();

          ctx.strokeStyle = isMeasWire ? '#ff704d' : '#fbbf24';
          ctx.lineWidth = 3.2;
          if (!isMeasWire) ctx.setLineDash([7, 4]);
          ctx.beginPath();
          ctx.moveTo(x0, y0);
          ctx.lineTo(x1, y1);
          ctx.stroke();
          ctx.setLineDash([]);

          for (const [ex, ey] of [[x0, y0], [x1, y1]]) {
            ctx.fillStyle = '#fff';
            ctx.strokeStyle = isMeasWire ? '#ff704d' : '#fbbf24';
            ctx.lineWidth = 2;
            ctx.beginPath();
            ctx.arc(ex, ey, 3.8, 0, Math.PI * 2);
            ctx.fill();
            ctx.stroke();
          }

          // Wire 2.5D pill tag (registered into placedLabels so nearby wire-holder tags never overlap it)
          const mx = (x0 + x1) * 0.5;
          const my = Math.min(y0, y1) - 24;
          const zMid = 0.5 * (p0[2] + p1[2]);
          const wireTag = `细线 ${curRow.center_range_m?.toFixed(1) ?? '—'}m · L=${curRow.span_m?.toFixed(2) ?? '—'}m · Z=${zMid.toFixed(1)}m`;
          ctx.font = 'bold 11px Consolas, monospace';
          const tw = ctx.measureText(wireTag).width + 12;
          const wPos = reserveLabelBox(mx - tw * 0.5, my - 10, tw, 19, [
            [mx - tw * 0.5, my - 10],
            [mx - tw * 0.5, Math.max(y0, y1) + 14],
            [mx - tw - 16, my - 10],
            [mx + 16, my - 10],
          ]);
          ctx.fillStyle = 'rgba(26, 13, 10, 0.92)';
          ctx.strokeStyle = isMeasWire ? '#ff7b54' : '#fbbf24';
          ctx.lineWidth = 1.4;
          ctx.fillRect(wPos.x, wPos.y, tw, 19);
          ctx.strokeRect(wPos.x, wPos.y, tw, 19);
          ctx.fillStyle = '#ffedd5';
          ctx.fillText(wireTag, wPos.x + 6, wPos.y + 13);
        }

        // Wire Holder Markers
        if (ly.showHolders && curRow.holder_candidates?.length) {
          for (const hc of curRow.holder_candidates) {
            const hm = toMapPoint(hc.centroid_m, mf);
            const [hx, hy] = worldToScreen(hm[0], hm[1]);
            ctx.fillStyle = '#f59e0b';
            ctx.strokeStyle = '#fffbeb';
            ctx.lineWidth = 1.5;
            ctx.beginPath();
            ctx.arc(hx, hy, 5, 0, Math.PI * 2);
            ctx.fill();
            ctx.stroke();
          }
        }
      }

      // Layer 7: All 2.5D Dynamic Targets (Oriented Boxes + 2.5D Height Bars + Trails + Velocity + Anti-Overlap Labels)
      hitTargetsRef.current = [];
      const levelRot = gnd?.level_rotation && gnd.status !== 'GROUND_UNKNOWN' ? gnd.level_rotation : null;
      const pendingLabels: Array<{
        obj: MovingObjectItem;
        isSel: boolean;
        pal: { fill: string; stroke: string; badge: string };
        sx: number;
        sy: number;
        prio: number;
      }> = [];

      for (const obj of curRow?.moving_objects ?? []) {
        const isSel = selId === obj.object_id;
        const pal = objColors(obj, isSel);
        const cMap = toMapPoint(obj.center_m, mf);
        const [sx, sy] = worldToScreen(cMap[0], cMap[1]);
        hitTargetsRef.current.push({ id: obj.object_id, sx, sy, r: Math.max(12, 0.9 * pxPerM) });

        // Motion trail
        if (ly.showTrails && obj.history_centers_m && obj.history_centers_m.length >= 2) {
          ctx.strokeStyle = pal.stroke;
          ctx.globalAlpha = isSel ? 0.95 : 0.62;
          ctx.lineWidth = isSel ? 2.6 : 1.7;
          ctx.beginPath();
          obj.history_centers_m.forEach((pt, idx) => {
            const mp = toMapPoint(pt, mf);
            const [tx, ty] = worldToScreen(mp[0], mp[1]);
            if (idx === 0) ctx.moveTo(tx, ty);
            else ctx.lineTo(tx, ty);
          });
          ctx.stroke();
          ctx.globalAlpha = 1;
        }

        // Oriented 2.5D Ground Footprint + Height Bar Glyph
        if (ly.showBoxes) {
          const cornersSensor = buildMovingObjectCorners3D(obj, false, levelRot);
          const isCoast = obj.track_state === 'COASTING';
          if (cornersSensor && cornersSensor.length === 8) {
            const bot4 = cornersSensor.slice(0, 4).map(c => {
              const mp = toMapPoint(c, mf);
              return worldToScreen(mp[0], mp[1]);
            });
            ctx.fillStyle = pal.fill;
            ctx.strokeStyle = pal.stroke;
            ctx.lineWidth = isSel ? 2.6 : 1.8;
            if (isCoast && !isSel) ctx.setLineDash([4, 3]);
            ctx.beginPath();
            bot4.forEach(([bx, by], idx) => (idx === 0 ? ctx.moveTo(bx, by) : ctx.lineTo(bx, by)));
            ctx.closePath();
            ctx.fill();
            ctx.stroke();
            ctx.setLineDash([]);
          } else {
            ctx.fillStyle = pal.fill;
            ctx.strokeStyle = pal.stroke;
            ctx.lineWidth = isSel ? 2.5 : 1.6;
            ctx.beginPath();
            ctx.arc(sx, sy, Math.max(5, 0.45 * pxPerM), 0, Math.PI * 2);
            ctx.fill();
            ctx.stroke();
          }

          // 2.5D mini vertical height pillar right next to the footprint
          const bodyH = Number(obj.body_height_robust_m ?? obj.size_m?.[2] ?? 0);
          if (bodyH > 0.1) {
            const barMaxH = 18;
            const barH = Math.max(4, Math.min(barMaxH, (bodyH / 2.0) * barMaxH));
            const bx = sx + Math.max(7, 0.55 * pxPerM);
            ctx.fillStyle = 'rgba(9, 17, 26, 0.8)';
            ctx.fillRect(bx - 1, sy - barMaxH * 0.5 - 1, 5, barMaxH + 2);
            ctx.fillStyle = pal.stroke;
            ctx.fillRect(bx, sy + barMaxH * 0.5 - barH, 3, barH);
          }

          if (isSel) {
            ctx.strokeStyle = '#ecfeff';
            ctx.lineWidth = 2;
            ctx.beginPath();
            ctx.arc(sx, sy, Math.max(13, 1.05 * pxPerM), 0, Math.PI * 2);
            ctx.stroke();
          }
        }

        // Velocity Vector Arrow
        if (ly.showArrows && obj.velocity_mps && obj.speed_mps >= 0.35) {
          const vMap = toMapVec(obj.velocity_mps, mf);
          const scaleS = 1.15;
          const [ex, ey] = worldToScreen(cMap[0] + vMap[0] * scaleS, cMap[1] + vMap[1] * scaleS);
          const ang = Math.atan2(ey - sy, ex - sx);
          ctx.strokeStyle = pal.stroke;
          ctx.lineWidth = isSel ? 2.4 : 1.8;
          ctx.beginPath();
          ctx.moveTo(sx, sy);
          ctx.lineTo(ex, ey);
          ctx.stroke();
          ctx.fillStyle = pal.stroke;
          ctx.beginPath();
          ctx.moveTo(ex, ey);
          ctx.lineTo(ex - 7 * Math.cos(ang - 0.42), ey - 7 * Math.sin(ang - 0.42));
          ctx.lineTo(ex - 7 * Math.cos(ang + 0.42), ey - 7 * Math.sin(ang + 0.42));
          ctx.closePath();
          ctx.fill();
        }

        if (ly.showLabels || isSel) {
          const prio = isSel
            ? 0
            : obj.semantic_label === 'wire_holder'
              ? 1
              : obj.semantic_label === 'pedestrian_runner'
                ? 2
                : 3;
          pendingLabels.push({ obj, isSel, pal, sx, sy, prio });
        }
      }

      // Draw dynamic target labels in priority order with 12-slot zero-overlap search & canvas clamping
      pendingLabels.sort((a, b) => a.prio - b.prio || a.sy - b.sy);
      for (const item of pendingLabels) {
        const { obj, isSel, pal, sx, sy } = item;
        if (sx < -40 || sx > cssW + 40 || sy < -40 || sy > cssH + 40) continue;
        const tag =
          obj.semantic_label === 'wire_holder'
            ? '持线'
            : obj.semantic_label === 'pedestrian_runner'
              ? (obj.motion_state === 'STOPPED_HUMAN' ? '停顿' : '跑者')
              : `未知[${obj.size_tier ?? '?'}]`;
        const hTxt = obj.body_height_robust_m != null ? ` H=${obj.body_height_robust_m.toFixed(1)}m` : '';
        const txt = `${obj.object_id} ${tag} ${obj.speed_mps.toFixed(1)}m/s${hTxt}`;
        ctx.font = isSel ? 'bold 11px Consolas, monospace' : '10px Consolas, monospace';
        const lw = ctx.measureText(txt).width + 10;
        const lh = 16;
        const candidates: Array<[number, number]> = [
          [sx + 14, sy - 18],
          [sx + 14, sy + 6],
          [sx - lw - 14, sy - 18],
          [sx - lw - 14, sy + 6],
          [sx - lw * 0.5, sy - 36],
          [sx - lw * 0.5, sy + 20],
          [sx + 14, sy - 38],
          [sx + 14, sy + 26],
          [sx - lw - 14, sy - 38],
          [sx - lw - 14, sy + 26],
          [sx + 14, sy - 58],
          [sx + 14, sy + 46],
        ];
        const pos = reserveLabelBox(sx + 14, sy - 18, lw, lh, candidates);
        const lx = pos.x;
        const lyBox = pos.y;

        // Clean leader line connecting box to footprint anchor
        const anchorX = lx + (lx + lw * 0.5 >= sx ? 0 : lw);
        const anchorY = lyBox + lh * 0.5;
        if (Math.hypot(anchorX - sx, anchorY - sy) > 14) {
          ctx.strokeStyle = isSel ? 'rgba(103, 232, 249, 0.72)' : 'rgba(148, 197, 218, 0.48)';
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(sx, sy);
          ctx.lineTo(anchorX, anchorY);
          ctx.stroke();
        }

        ctx.fillStyle = isSel ? 'rgba(11, 36, 48, 0.94)' : 'rgba(9, 17, 27, 0.86)';
        ctx.strokeStyle = pal.badge;
        ctx.lineWidth = isSel ? 1.8 : 1;
        ctx.fillRect(lx, lyBox, lw, lh);
        ctx.strokeRect(lx, lyBox, lw, lh);
        ctx.fillStyle = isSel ? '#ecfeff' : '#e6f3f8';
        ctx.fillText(txt, lx + 5, lyBox + 11.5);
      }

      // Layer 8: Interactive 2-Point Distance Ruler
      if (isMeas && measureStartRef.current) {
        const a = measureStartRef.current;
        const b = measureEndRef.current ?? hovW;
        const [ax, ay] = worldToScreen(a[0], a[1]);
        ctx.fillStyle = '#5eead4';
        ctx.beginPath();
        ctx.arc(ax, ay, 4.5, 0, Math.PI * 2);
        ctx.fill();
        if (b) {
          const [bx, by] = worldToScreen(b[0], b[1]);
          const dist = Math.hypot(b[0] - a[0], b[1] - a[1]);
          ctx.strokeStyle = '#5eead4';
          ctx.lineWidth = 2;
          ctx.setLineDash([6, 4]);
          ctx.beginPath();
          ctx.moveTo(ax, ay);
          ctx.lineTo(bx, by);
          ctx.stroke();
          ctx.setLineDash([]);
          ctx.fillStyle = '#5eead4';
          ctx.beginPath();
          ctx.arc(bx, by, 4.5, 0, Math.PI * 2);
          ctx.fill();
          const txt = `${dist.toFixed(2)} m`;
          ctx.font = 'bold 11px Consolas, monospace';
          const tw = ctx.measureText(txt).width + 10;
          const mx = (ax + bx) * 0.5;
          const my = (ay + by) * 0.5 - 12;
          ctx.fillStyle = 'rgba(8, 28, 34, 0.92)';
          ctx.strokeStyle = '#5eead4';
          ctx.fillRect(mx - tw * 0.5, my - 10, tw, 18);
          ctx.strokeRect(mx - tw * 0.5, my - 10, tw, 18);
          ctx.fillStyle = '#ccfbf1';
          ctx.fillText(txt, mx - tw * 0.5 + 5, my + 2.5);
        }
      }

      // Layer 9: Dynamic Metric Scale Bar (bottom-right)
      const scaleMeters = niceStep(95 / pxPerM);
      const scalePx = scaleMeters * pxPerM;
      const sbX = cssW - scalePx - 18;
      const sbY = cssH - 18;
      ctx.fillStyle = 'rgba(8, 15, 23, 0.78)';
      ctx.fillRect(sbX - 8, sbY - 18, scalePx + 16, 26);
      ctx.strokeStyle = '#7dd3fc';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(sbX, sbY - 5);
      ctx.lineTo(sbX, sbY);
      ctx.lineTo(sbX + scalePx, sbY);
      ctx.lineTo(sbX + scalePx, sbY - 5);
      ctx.stroke();
      ctx.fillStyle = '#bae6fd';
      ctx.font = 'bold 10px Consolas, monospace';
      ctx.fillText(`${scaleMeters} m`, sbX + scalePx * 0.5 - 12, sbY - 6);

      ctx.restore();

      // FPS telemetry (1 Hz)
      frameTicks += 1;
      const now = performance.now();
      if (now - lastFpsAt >= 1000) {
        onFpsReport?.(Math.round((frameTicks * 1000) / (now - lastFpsAt)));
        frameTicks = 0;
        lastFpsAt = now;
      }
    };

    rafId = requestAnimationFrame(drawFrame);
    return () => cancelAnimationFrame(rafId);
  }, [onFpsReport]);

  // Synchronized 2.5D Elevation Cross-Section (Range vs Height Z_rel)
  useEffect(() => {
    const canvas = elevRef.current;
    if (!canvas) return;
    const paintElev = () => {
      const w = Math.max(1, canvas.clientWidth);
      const h = Math.max(1, canvas.clientHeight);
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
      const ctx = canvas.getContext('2d');
      if (!ctx) return;
      ctx.scale(dpr, dpr);
      ctx.fillStyle = '#08121c';
      ctx.fillRect(0, 0, w, h);

      const padL = 38;
      const padR = 14;
      const padT = 14;
      const padB = 18;
      const plotW = Math.max(1, w - padL - padR);
      const plotH = Math.max(1, h - padT - padB);

      const maxR = isAirborne ? 260 : 95;
      const zMin = isAirborne ? -30 : -0.3;
      const zMax = isAirborne ? 22 : 3.6;
      const toX = (r: number) => padL + (Math.max(0, Math.min(maxR, r)) / maxR) * plotW;
      const toY = (z: number) => padT + (1 - (Math.max(zMin, Math.min(zMax, z)) - zMin) / (zMax - zMin)) * plotH;

      // Grid & height ticks
      const zTicks = isAirborne ? [-20, 0, 10, 20] : [0, 1, 2, 3];
      ctx.strokeStyle = 'rgba(62, 98, 120, 0.35)';
      ctx.lineWidth = 1;
      ctx.font = '9px Consolas, monospace';
      ctx.fillStyle = '#7ba0b5';
      for (const zt of zTicks) {
        const y = toY(zt);
        ctx.beginPath();
        ctx.moveTo(padL, y);
        ctx.lineTo(w - padR, y);
        ctx.stroke();
        ctx.fillText(`${zt}m`, 6, y + 3);
      }

      // Ground baseline Z=0
      if (zMin <= 0 && zMax >= 0) {
        const y0 = toY(0);
        ctx.strokeStyle = 'rgba(52, 211, 153, 0.55)';
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        ctx.moveTo(padL, y0);
        ctx.lineTo(w - padR, y0);
        ctx.stroke();
      }

      // Range ticks
      const rTicks = isAirborne ? [0, 50, 100, 150, 200, 250] : [0, 20, 40, 60, 80];
      for (const rt of rTicks) {
        const x = toX(rt);
        ctx.strokeStyle = rt === 200 && isAirborne ? 'rgba(251, 191, 36, 0.55)' : 'rgba(62, 98, 120, 0.25)';
        ctx.beginPath();
        ctx.moveTo(x, padT);
        ctx.lineTo(x, h - padB);
        ctx.stroke();
        ctx.fillStyle = rt === 200 && isAirborne ? '#fbbf24' : '#7ba0b5';
        ctx.fillText(`${rt}m`, x - 8, h - 4);
      }

      // Radar tripod / aircraft origin height marker
      const sensorZ = mapFrame?.t_map_from_sensor?.[2] ?? 0;
      ctx.fillStyle = '#2dd4bf';
      ctx.beginPath();
      ctx.arc(toX(0), toY(sensorZ), 4, 0, Math.PI * 2);
      ctx.fill();

      elevHitsRef.current = [];
      if (!row) return;

      // Dynamic targets vertical elevation bars (z_rel_min -> z_rel_max)
      for (const obj of row.moving_objects ?? []) {
        const isSel = selectedObjectId === obj.object_id;
        const pal = objColors(obj, isSel);
        const rx = toX(obj.range_m);
        const zLo = obj.z_rel_min_m ?? 0.05;
        const zHi = obj.z_rel_max_m ?? Math.max(zLo + 0.5, obj.body_height_robust_m ?? 1.6);
        const yBot = toY(zLo);
        const yTop = toY(zHi);
        const barW = isSel ? 9 : 6;
        ctx.fillStyle = pal.fill;
        ctx.strokeStyle = pal.stroke;
        ctx.lineWidth = isSel ? 2 : 1.3;
        ctx.fillRect(rx - barW * 0.5, yTop, barW, Math.max(4, yBot - yTop));
        ctx.strokeRect(rx - barW * 0.5, yTop, barW, Math.max(4, yBot - yTop));
        elevHitsRef.current.push({ id: obj.object_id, sx: rx, sy0: yTop - 6, sy1: yBot + 6 });
        if (isSel) {
          ctx.fillStyle = '#ecfeff';
          ctx.font = 'bold 9px Consolas, monospace';
          ctx.fillText(`${obj.object_id} (${zHi.toFixed(1)}m)`, Math.min(w - 92, rx + 7), Math.max(padT + 9, yTop + 4));
        }
      }

      // Thin wire elevation + catenary sag curve
      const seg =
        row.status === 'MEASURED_CURRENT'
          ? row.measured_segment_m
          : row.status === 'PREDICTED_RECENT'
            ? row.predicted_segment_m
            : null;
      if (seg) {
        const p0 = toMapPoint(seg[0], mapFrame);
        const p1 = toMapPoint(seg[1], mapFrame);
        const sag = row.catenary_sag_m ?? row.sag_amplitude_m ?? 0;
        ctx.strokeStyle = row.status === 'MEASURED_CURRENT' ? '#ff7b54' : '#fbbf24';
        ctx.lineWidth = 2.6;
        ctx.beginPath();
        for (let i = 0; i <= 16; i++) {
          const t = i / 16;
          const x = p0[0] + (p1[0] - p0[0]) * t;
          const y = p0[1] + (p1[1] - p0[1]) * t;
          const z = p0[2] + (p1[2] - p0[2]) * t - sag * 4 * t * (1 - t);
          const r = Math.hypot(x, y);
          const sx = toX(r);
          const sy = toY(z);
          if (i === 0) ctx.moveTo(sx, sy);
          else ctx.lineTo(sx, sy);
        }
        ctx.stroke();

        // Highlight wire center height dot
        const rc = row.center_range_m ?? Math.hypot(0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1]));
        const zc = 0.5 * (p0[2] + p1[2]) - sag;
        ctx.fillStyle = '#fff';
        ctx.strokeStyle = '#ff7b54';
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(toX(rc), toY(zc), 3.6, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      }
    };

    paintElev();
    const obs = typeof ResizeObserver === 'undefined' ? null : new ResizeObserver(paintElev);
    obs?.observe(canvas);
    return () => obs?.disconnect();
  }, [row, mapFrame, isAirborne, selectedObjectId]);

  // Coordinate helper for mouse interactions
  const screenToWorld = (clientX: number, clientY: number): [number, number] | null => {
    const canvas = canvasRef.current;
    if (!canvas) return null;
    const rect = canvas.getBoundingClientRect();
    const sx = clientX - rect.left;
    const sy = clientY - rect.top;
    const cam = camRef.current;
    const pxPerM = rect.height / Math.max(6, cam.spanM);
    const wy = cam.cy - (sx - rect.width * 0.5) / pxPerM;
    const wx = cam.cx - (sy - rect.height * 0.5) / pxPerM;
    return [wx, wy];
  };

  // Native non-passive wheel listener so preventDefault() never triggers passive-listener warnings
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const factor = e.deltaY > 0 ? 1.16 : 1 / 1.16;
      const mode = stateRef.current.cameraMode;
      if (mode === 'fixed') {
        const rect = canvas.getBoundingClientRect();
        const sx = e.clientX - rect.left;
        const sy = e.clientY - rect.top;
        const cam = camRef.current;
        const curPxPerM = rect.height / Math.max(6, cam.spanM);
        const beforeWy = cam.cy - (sx - rect.width * 0.5) / curPxPerM;
        const beforeWx = cam.cx - (sy - rect.height * 0.5) / curPxPerM;
        const nextSpan = Math.max(8, Math.min(320, targetCamRef.current.spanM * factor));
        const nextPxPerM = rect.height / nextSpan;
        const nextCy = beforeWy + (sx - rect.width * 0.5) / nextPxPerM;
        const nextCx = beforeWx + (sy - rect.height * 0.5) / nextPxPerM;
        targetCamRef.current = { cx: nextCx, cy: nextCy, spanM: nextSpan };
        camRef.current = { cx: nextCx, cy: nextCy, spanM: nextSpan };
      } else {
        followZoomBiasRef.current = Math.max(0.35, Math.min(3.0, followZoomBiasRef.current * factor));
        targetCamRef.current = {
          ...targetCamRef.current,
          spanM: Math.max(10, Math.min(300, targetCamRef.current.spanM * factor)),
        };
      }
    };
    canvas.addEventListener('wheel', onWheel, { passive: false });
    return () => canvas.removeEventListener('wheel', onWheel);
  }, []);

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (e.button !== 0) return;
    if (measureMode) {
      const wpt = screenToWorld(e.clientX, e.clientY);
      if (!wpt) return;
      if (!measureStartRef.current || measureEndRef.current) {
        measureStartRef.current = wpt;
        measureEndRef.current = null;
        onMeasurementChange?.(null);
      } else {
        measureEndRef.current = wpt;
        const dxM = wpt[0] - measureStartRef.current[0];
        const dyM = wpt[1] - measureStartRef.current[1];
        onMeasurementChange?.({
          a: measureStartRef.current,
          b: wpt,
          distanceM: Math.hypot(dxM, dyM),
          dxM,
          dyM,
        });
      }
      return;
    }
    draggingRef.current = {
      x: e.clientX,
      y: e.clientY,
      cx: camRef.current.cx,
      cy: camRef.current.cy,
      moved: false,
    };
    e.currentTarget.setPointerCapture(e.pointerId);
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const wpt = screenToWorld(e.clientX, e.clientY);
    setHoverWorld(wpt);
    const drag = draggingRef.current;
    if (!drag || !canvasRef.current) return;
    const dx = e.clientX - drag.x;
    const dy = e.clientY - drag.y;
    if (!drag.moved && Math.hypot(dx, dy) > 4) {
      drag.moved = true;
      if (cameraMode !== 'fixed') onCameraModeChange('fixed');
    }
    if (drag.moved) {
      const rect = canvasRef.current.getBoundingClientRect();
      const pxPerM = rect.height / Math.max(6, camRef.current.spanM);
      const nextCx = drag.cx + dy / pxPerM;
      const nextCy = drag.cy + dx / pxPerM;
      camRef.current.cx = nextCx;
      camRef.current.cy = nextCy;
      targetCamRef.current.cx = nextCx;
      targetCamRef.current.cy = nextCy;
    }
  };

  const handlePointerUp = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const drag = draggingRef.current;
    draggingRef.current = null;
    if (!drag || drag.moved || !canvasRef.current) return;
    // Click pick dynamic target
    const rect = canvasRef.current.getBoundingClientRect();
    const sx = e.clientX - rect.left;
    const sy = e.clientY - rect.top;
    let bestId: string | null = null;
    let bestD = Number.POSITIVE_INFINITY;
    for (const h of hitTargetsRef.current) {
      const d = Math.hypot(h.sx - sx, h.sy - sy);
      if (d <= Math.max(18, h.r) && d < bestD) {
        bestD = d;
        bestId = h.id;
      }
    }
    if (bestId) onSelectObject(bestId);
  };

  const handleElevClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const sx = e.clientX - rect.left;
    const sy = e.clientY - rect.top;
    let bestId: string | null = null;
    let bestDx = 14;
    for (const h of elevHitsRef.current) {
      const dx = Math.abs(h.sx - sx);
      if (dx < bestDx && sy >= h.sy0 && sy <= h.sy1) {
        bestDx = dx;
        bestId = h.id;
      }
    }
    if (bestId) onSelectObject(bestId);
  };

  return (
    <div className="map25d-container" data-testid="map-25d-stage">
      <div className="map25d-canvas-wrap">
        <canvas
          ref={canvasRef}
          className={`map25d-canvas ${measureMode ? 'measure-cursor' : ''}`}
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
          onPointerLeave={() => { draggingRef.current = null; setHoverWorld(null); }}
          onDoubleClick={() => {
            onCameraModeChange('fixed');
            targetCamRef.current = { cx: defaultView.cx, cy: defaultView.cy, spanM: defaultView.span_m };
          }}
          role="img"
          aria-label="2.5D SLAM 地图与细线动态目标实时跟踪画布"
        />
        {hoverWorld && (
          <div className="map25d-cursor-coords">
            X {hoverWorld[0].toFixed(1)} m · Y {hoverWorld[1].toFixed(1)} m · R {Math.hypot(hoverWorld[0], hoverWorld[1]).toFixed(1)} m
          </div>
        )}
      </div>

      {/* Synchronized 2.5D Range-Height Elevation Strip */}
      <div className="map25d-elev-bar">
        <div className="map25d-elev-head">
          <strong>2.5D 距离–高度剖面（R vs 离地高度 Z）</strong>
          <span>绿线=地面 · 橙线=细线高度/垂度 · 竖条=动态目标 3D 身高区间（点击可选中）</span>
        </div>
        <canvas
          ref={elevRef}
          className="map25d-elev-canvas"
          onClick={handleElevClick}
          role="img"
          aria-label="2.5D 距离高度剖面图"
        />
      </div>
    </div>
  );
});
