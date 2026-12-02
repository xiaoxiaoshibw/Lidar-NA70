import { forwardRef, useEffect, useImperativeHandle, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import type { Frame } from './api';

export type Settings = { color: string; size: number; opacity: number; min: number; max: number; accumulation: number; grid: boolean; gridSize: number; axes: boolean; budget: number; navigation: string; showMotion: boolean };
export type ViewerTool = 'navigate' | 'range';
export type RangeMeasurement = {
  point: [number, number, number];
  distance: number;
  horizontal: number;
  vertical: number;
};
export type ViewHandle = {
  view: (name: string) => void;
  focusPoint?: (center: [number, number, number], span?: number) => void;
};
export type MapCloud = { key: string; positions: Float32Array; intensity: Float32Array; support?: Float32Array };
export type Marker = { position: number[]; color: [number, number, number] };
export type DashedPath = { points: number[][]; color?: number };
export type ImmForecastOverlay = {
  horizon_s: number;
  endpoints_m: [[number, number, number], [number, number, number]];
  conf95_perp_m?: number;
  conf95_endpoint_m?: number;
};
export type AirborneWireOverlay = {
  track_id: string;
  curve_points_m: [number, number, number][];
  endpoints_m?: [[number, number, number], [number, number, number]] | null;
  is_primary_hazard?: boolean;
  is_tentative?: boolean;
  closest_point_sensor_m?: [number, number, number] | null;
  closest_range_m?: number | null;
  conservative_clearance_m?: number | null;
  conservative_ttc_s?: number | null;
  alert_level?: string | null;
  forecast_multistep?: ImmForecastOverlay[];
};
export type MovingObjectDisplayOptions = {
  showBoxes?: boolean;
  showArrows?: boolean;
  showTrails?: boolean;
  showLabels?: boolean;
};
export type MovingObjectOverlay = {
  object_id: string;
  semantic_label: string;
  motion_state: string;
  track_state?: string;
  size_tier?: string;
  center_m: [number, number, number];
  corners_3d?: [number, number, number][];
  velocity_mps?: [number, number, number];
  speed_mps?: number;
  body_height_robust_m?: number;
  range_m?: number;
  history_centers_m?: [number, number, number][];
};
type Cloud = { key: string; mesh: THREE.Points; count: number; samples: THREE.Vector3[]; bounds: THREE.Box3; positions: Float32Array };
type World = { scene: THREE.Scene; camera: THREE.OrthographicCamera; renderer: THREE.WebGLRenderer; controls: OrbitControls; material: THREE.ShaderMaterial; chunks: Map<number, Cloud>; map: Cloud | null; contextMesh: { key: string; mesh: THREE.Points } | null; mapBounds?: THREE.Box3 | null; grid: THREE.GridHelper; axes: THREE.AxesHelper; overlay: THREE.Group; center: THREE.Vector3; radius: number; bodyCenter: THREE.Vector3; bodyRadius: number; span: number; autoFit: boolean; capture: string };

// GPU colour/clipping: sliders never rebuild millions of positions.
// Fixed groups of 25 frames retain their buffers across timeline updates.
// Raw observations and the fused map use the same selected colour palette and legend.
const vertexShader = `
  attribute float intensity;
  attribute float motion;
  attribute float tint;
  attribute float support;
  varying float value;
  varying float radius;
  varying float moving;
  varying float tinted;
  varying vec3 observedPosition;
  uniform float pointSize;
  uniform float mode;
  void main() {
    radius = length(position);
    moving = motion;
    tinted = tint;
    observedPosition = position;
    value = mode < 0.5 ? position.z : (mode < 1.5 ? intensity : (mode < 2.5 ? radius : log2(1.0 + support)));
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
    gl_PointSize = pointSize;
  }
`;
const fragmentShader = `
  varying float value;
  varying float radius;
  varying float moving;
  varying float tinted;
  varying vec3 observedPosition;
  uniform float low;
  uniform float high;
  uniform float minDistance;
  uniform float maxDistance;
  uniform float opacity;
  uniform float showMotion;
  uniform float focusEnabled;
  uniform float focusRadius;
  uniform vec3 focusCenter;
  uniform float displayHeightEnabled;
  uniform vec3 displayPlaneNormal;
  uniform float displayPlaneOffset;
  uniform float displayHeightMin;
  uniform float displayHeightMax;
  vec3 palette(float t) {
    vec3 a = vec3(0.10, 0.35, 0.95), b = vec3(0.08, 0.87, 0.74);
    vec3 c = vec3(0.97, 0.91, 0.24), d = vec3(1.0, 0.26, 0.16);
    return t < .33 ? mix(a,b,t/.33) : t < .66 ? mix(b,c,(t-.33)/.33) : mix(c,d,(t-.66)/.34);
  }
  void main() {
    if (radius < minDistance || radius > maxDistance) discard;
    // This is a display-only, uncalibrated experimental plane, not a
    // segmentation result or a transformation of the stored points.
    float estimatedHeight = dot(observedPosition, displayPlaneNormal) + displayPlaneOffset;
    if (displayHeightEnabled > .5 && (estimatedHeight < displayHeightMin || estimatedHeight > displayHeightMax)) discard;
    if (length(gl_PointCoord - vec2(.5)) > .5) discard;
    float t = clamp((value-low)/max(high-low,0.001),0.0,1.0);
    vec3 body = showMotion > .5 && moving > .5 ? vec3(1.0, .12, .08) : palette(t);
    if (focusEnabled > .5 && distance(observedPosition, focusCenter) > focusRadius) body *= .14;
    // Fused map points use the selected mode's palette, matching its legend.
    gl_FragColor = vec4(body, opacity);
    #include <colorspace_fragment>
  }
`;

function orient(w: World, name: string) {
  if (name === 'in' || name === 'out') {
    w.camera.zoom = THREE.MathUtils.clamp(w.camera.zoom * (name === 'in' ? 1.35 : 1 / 1.35), .05, 1000);
    w.camera.updateProjectionMatrix(); w.controls.update(); return;
  }
  // 'top' deliberately keeps a small lateral offset: a camera exactly on the +Z
  // pole has no defined azimuth, which is what made horizontal dragging break.
  const directions: Record<string, number[]> = { reset: [1, -1.4, .8], all: [1, -1.4, .8], top: [0, -.35, 1], front: [0, -1, .001], side: [1, 0, .001] };
  const center = name === 'all' ? w.center : w.bodyCenter;
  const radius = name === 'all' ? w.radius : w.bodyRadius;
  const aspect = w.renderer.domElement.clientWidth / Math.max(1, w.renderer.domElement.clientHeight);
  w.span = radius * 2.25 / Math.min(1, aspect);
  w.camera.left = -w.span * aspect / 2; w.camera.right = w.span * aspect / 2;
  w.camera.top = w.span / 2; w.camera.bottom = -w.span / 2;
  // camera.up is fixed once, before OrbitControls is constructed; never touch it here.
  w.camera.zoom = 1;
  w.camera.position.copy(center).add(new THREE.Vector3(...directions[name] as [number, number, number]).normalize().multiplyScalar(Math.max(w.radius * 3, 1000)));
  w.camera.near = .01; w.camera.far = Math.max(20000, w.radius * 12);
  w.camera.updateProjectionMatrix(); w.controls.target.copy(center); w.controls.update();
}
function quantile(values: number[], q: number) { values.sort((a, b) => a - b); return values[Math.floor((values.length - 1) * q)] || 0; }
// Polar is measured from the camera up vector (+Z), which is exactly what the
// OrbitControls clamp constrains. Exposing it keeps the orbit limits observable.
function cameraAngles(w: World) {
  const offset = w.camera.position.clone().sub(w.controls.target);
  const radius = Math.max(offset.length(), 1e-6);
  return {
    polar: Math.acos(THREE.MathUtils.clamp(offset.z / radius, -1, 1)) * 180 / Math.PI,
    azimuth: Math.atan2(offset.y, offset.x) * 180 / Math.PI,
  };
}
function clearOverlay(group: THREE.Group) {
  for (const child of [...group.children]) {
    group.remove(child);
    child.traverse(object => {
      const renderable = object as THREE.Object3D & { geometry?: THREE.BufferGeometry; material?: THREE.Material | THREE.Material[] };
      renderable.geometry?.dispose();
      const disposeMat = (m: THREE.Material) => {
        const spriteMat = m as THREE.SpriteMaterial;
        if (spriteMat.map) spriteMat.map.dispose();
        m.dispose();
      };
      if (Array.isArray(renderable.material)) renderable.material.forEach(disposeMat);
      else if (renderable.material) disposeMat(renderable.material);
    });
  }
}

function movingObjectColor(obj: MovingObjectOverlay): { hex: number; css: string } {
  if (obj.semantic_label === 'wire_holder') return { hex: 0xfacc15, css: '#facc15' };
  if (obj.semantic_label === 'pedestrian_runner') {
    return obj.motion_state === 'STOPPED_HUMAN'
      ? { hex: 0x38bdf8, css: '#38bdf8' }
      : { hex: 0xf97316, css: '#f97316' };
  }
  return { hex: 0xe879f9, css: '#e879f9' };
}

function makeLabelSprite(text: string, borderCss: string, emphasized = false): THREE.Sprite | null {
  const canvas = document.createElement('canvas');
  const ctx = canvas.getContext('2d');
  if (!ctx) return null;
  canvas.width = 380;
  canvas.height = 58;
  ctx.fillStyle = emphasized ? 'rgba(13, 36, 48, 0.94)' : 'rgba(10, 17, 27, 0.84)';
  ctx.strokeStyle = emphasized ? '#67e8f9' : borderCss;
  ctx.lineWidth = emphasized ? 5 : 3;
  ctx.fillRect(3, 3, canvas.width - 6, canvas.height - 6);
  ctx.strokeRect(3, 3, canvas.width - 6, canvas.height - 6);
  ctx.font = 'bold 21px Consolas, ui-monospace, monospace';
  ctx.fillStyle = emphasized ? '#ecfeff' : '#f8fafc';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(text, canvas.width / 2, canvas.height / 2);
  const tex = new THREE.CanvasTexture(canvas);
  tex.needsUpdate = true;
  const mat = new THREE.SpriteMaterial({ map: tex, transparent: true, depthTest: false });
  const sprite = new THREE.Sprite(mat);
  sprite.scale.set(emphasized ? 5.5 : 4.8, emphasized ? 0.86 : 0.75, 1);
  sprite.renderOrder = emphasized ? 21 : 18;
  return sprite;
}

function makeRangeTagSprite(text: string, colorCss = '#7ea6b8'): THREE.Sprite | null {
  const canvas = document.createElement('canvas');
  const ctx = canvas.getContext('2d');
  if (!ctx) return null;
  canvas.width = 140;
  canvas.height = 42;
  ctx.fillStyle = 'rgba(10, 18, 28, 0.72)';
  ctx.strokeStyle = colorCss;
  ctx.lineWidth = 2;
  ctx.fillRect(2, 2, canvas.width - 4, canvas.height - 4);
  ctx.strokeRect(2, 2, canvas.width - 4, canvas.height - 4);
  ctx.font = '600 20px Consolas, ui-monospace, monospace';
  ctx.fillStyle = colorCss;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(text, canvas.width / 2, canvas.height / 2);
  const tex = new THREE.CanvasTexture(canvas);
  tex.needsUpdate = true;
  const mat = new THREE.SpriteMaterial({ map: tex, transparent: true, depthTest: false });
  const sprite = new THREE.Sprite(mat);
  sprite.scale.set(3.2, 0.96, 1);
  sprite.renderOrder = 12;
  return sprite;
}

function segmentEnvelopeCorners(p0: THREE.Vector3, p1: THREE.Vector3, radiusPerp: number, padEnd = 0): THREE.Vector3[] {
  const axis = p1.clone().sub(p0);
  const len = axis.length();
  const u = len > 1e-6 ? axis.clone().divideScalar(len) : new THREE.Vector3(1, 0, 0);
  const refUp = Math.abs(u.z) < 0.92 ? new THREE.Vector3(0, 0, 1) : new THREE.Vector3(0, 1, 0);
  const side = new THREE.Vector3().crossVectors(u, refUp).normalize();
  const up = new THREE.Vector3().crossVectors(side, u).normalize();
  const r = Math.max(0.08, Math.min(4.0, radiusPerp));
  const a = p0.clone().addScaledVector(u, -padEnd);
  const b = p1.clone().addScaledVector(u, padEnd);
  return [
    a.clone().addScaledVector(side, -r).addScaledVector(up, -r),
    b.clone().addScaledVector(side, -r).addScaledVector(up, -r),
    b.clone().addScaledVector(side, r).addScaledVector(up, -r),
    a.clone().addScaledVector(side, r).addScaledVector(up, -r),
    a.clone().addScaledVector(side, -r).addScaledVector(up, r),
    b.clone().addScaledVector(side, -r).addScaledVector(up, r),
    b.clone().addScaledVector(side, r).addScaledVector(up, r),
    a.clone().addScaledVector(side, r).addScaledVector(up, r),
  ];
}
function makeGrid(cellSize: number) {
  const grid = new THREE.GridHelper(cellSize * 100, 100, '#4b6571', '#253c46');
  grid.rotation.x = Math.PI / 2;
  (grid.material as THREE.Material).transparent = true;
  (grid.material as THREE.Material).opacity = .32;
  return grid;
}
function nearestSample(w: World, event: MouseEvent, maxPixels = 18) {
  const box = w.renderer.domElement.getBoundingClientRect();
  const cursorX = event.clientX - box.left, cursorY = event.clientY - box.top;
  const projected = new THREE.Vector3();
  let best = maxPixels * maxPixels;
  let target: THREE.Vector3 | null = null;
  for (const cloud of [...w.chunks.values(), ...(w.map ? [w.map] : [])]) {
    for (const point of cloud.samples) {
      const radius = point.length();
      if (radius < w.material.uniforms.minDistance.value || radius > w.material.uniforms.maxDistance.value) continue;
      projected.copy(point).project(w.camera);
      if (projected.z < -1 || projected.z > 1) continue;
      const x = (projected.x + 1) * box.width / 2;
      const y = (1 - projected.y) * box.height / 2;
      const distance = (x - cursorX) ** 2 + (y - cursorY) ** 2;
      if (distance < best) { best = distance; target = point; }
    }
  }
  return target?.clone() ?? null;
}
function buildCloud(material: THREE.ShaderMaterial, key: string, positions: Float32Array, intensity: ArrayLike<number>, tint: number, sampleBudget = 512, support?: Float32Array): Cloud {
  const count = Math.floor(positions.length / 3);
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geometry.setAttribute('intensity', new THREE.BufferAttribute(intensity instanceof Uint8Array ? intensity : new Uint8Array(intensity), 1));
  geometry.setAttribute('motion', new THREE.BufferAttribute(new Uint8Array(count), 1));
  geometry.setAttribute('tint', new THREE.BufferAttribute(tint ? new Uint8Array(count).fill(1) : new Uint8Array(count), 1));
  geometry.setAttribute('support', new THREE.BufferAttribute(support ?? new Float32Array(count), 1));
  const bounds = new THREE.Box3(), point = new THREE.Vector3(), samples: THREE.Vector3[] = [];
  const stride = Math.max(1, Math.floor(count / sampleBudget));
  for (let i = 0; i < count; i++) {
    point.set(positions[i * 3], positions[i * 3 + 1], positions[i * 3 + 2]);
    bounds.expandByPoint(point);
    if (i % stride === 0) samples.push(point.clone());
  }
  const mesh = new THREE.Points(geometry, material);
  mesh.frustumCulled = false;
  return { key, mesh, count, samples, bounds, positions };
}
function disposeCloud(w: World, cloud: Cloud) {
  w.scene.remove(cloud.mesh);
  cloud.mesh.geometry.dispose();
}

export const CloudView = forwardRef<ViewHandle, {
  frames: Frame[]; settings: Settings; capture: string; focusIndex: number; playbackActive?: boolean; trail?: number[][]; selectedBand?: number | null;
  map?: MapCloud | null; contextCloud?: MapCloud | null; mapBounds?: { minimum: number[] | null; maximum: number[] | null } | null;
  trajectory?: number[][][]; dashedPaths?: DashedPath[]; markers?: Marker[]; markerSize?: number;
  movingObjects?: MovingObjectOverlay[];
  movingObjectOptions?: MovingObjectDisplayOptions;
  selectedObjectId?: string | null;
  focusObjectId?: string | null;
  immForecasts?: ImmForecastOverlay[];
  catenaryCurve?: [number, number, number][];
  airborneWires?: AirborneWireOverlay[];
  rangeRings?: number[];
  sensorOriginMarker?: boolean;
  avoidanceClosestPoint?: [number, number, number] | null;
  avoidanceRayLabel?: string | null;
  ropeTrack?: { center_m: [number,number,number]; endpoints_m: [[number,number,number],[number,number,number]]; status: string } | null;
  followRope?: boolean; dimOutsideRope?: boolean; ropeBoxCorners?: [number,number,number][];
  displayPlane?: {normal: [number, number, number]; offset_m: number; min_height_m: number; max_height_m: number} | null;
  activeTool?: ViewerTool; measurement?: RangeMeasurement | null;
  onMeasure?: (measurement: RangeMeasurement | null) => void;
  onStats: (count: number, fps: number, camera: { azimuth: number; polar: number }) => void;
  onChunkNeeded?: (box: { min: number[]; max: number[] }) => void;
}>(function CloudView({ frames, settings, capture, focusIndex, playbackActive = false, trail, selectedBand, map, contextCloud = null, mapBounds, trajectory, dashedPaths, markers, markerSize = 10, movingObjects, movingObjectOptions, selectedObjectId = null, focusObjectId = null, immForecasts, catenaryCurve, airborneWires, rangeRings, sensorOriginMarker = false, avoidanceClosestPoint = null, avoidanceRayLabel = null, ropeTrack, ropeBoxCorners, followRope = false, dimOutsideRope = false, displayPlane = null, activeTool = 'navigate', measurement, onMeasure, onStats, onChunkNeeded }, ref) {
  const host = useRef<HTMLDivElement>(null);
  const world = useRef<World | null>(null);
  const stats = useRef(onStats); stats.current = onStats;
  const needChunk = useRef(onChunkNeeded); needChunk.current = onChunkNeeded;
  const tool = useRef(activeTool); tool.current = activeTool;
  const measure = useRef(onMeasure); measure.current = onMeasure;
  const count = useRef(0), measuredFps = useRef(0);
  const following = useRef(false);
  const [error, setError] = useState('');
  const [legend, setLegend] = useState([0, 0]);
  useImperativeHandle(ref, () => ({
    view(name) { if (world.current) orient(world.current, name); },
    focusPoint(center, span) {
      const w = world.current;
      if (!w) return;
      const target = new THREE.Vector3(...center);
      if (span != null && Number.isFinite(span) && span > 1) {
        w.span = span;
        const aspect = w.renderer.domElement.clientWidth / Math.max(1, w.renderer.domElement.clientHeight);
        w.camera.left = -w.span * aspect / 2; w.camera.right = w.span * aspect / 2;
        w.camera.top = w.span / 2; w.camera.bottom = -w.span / 2;
        w.camera.zoom = 1;
        w.camera.updateProjectionMatrix();
      }
      w.autoFit = false;
      w.camera.position.add(target.clone().sub(w.controls.target));
      w.controls.target.copy(target);
      w.controls.update();
    },
  }), []);

  useEffect(() => {
    const el = host.current!;
    let renderer: THREE.WebGLRenderer;
    try { renderer = new THREE.WebGLRenderer({ antialias: false, powerPreference: 'high-performance' }); }
    catch { setError('无法创建 WebGL 画布，请开启浏览器硬件加速并重新打开页面。'); return; }
    renderer.setPixelRatio(Math.min(devicePixelRatio, 1.5)); renderer.setClearColor('#080d12');
    renderer.domElement.tabIndex = 0;
    renderer.domElement.setAttribute('aria-label', '三维点云，双击定位；F 聚焦主体，R 查看全部，1/2/3 切换视角');
    el.appendChild(renderer.domElement);
    const scene = new THREE.Scene();
    const camera = new THREE.OrthographicCamera(-30, 30, 30, -30, .01, 20000);
    // Z-up MUST be set before OrbitControls is constructed. OrbitControls bakes a
    // fixed "object.up -> +Y" quaternion in its constructor and never recomputes
    // it, so changing up afterwards leaves the orbit maths using Y as the pole
    // while the camera renders with Z up. The camera is then clamped onto the
    // wrong pole, where the azimuth is ill-conditioned: horizontal drags stop
    // responding and then jump unpredictably.
    camera.up.set(0, 0, 1);
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true; controls.dampingFactor = .08;
    // Make orbiting feel like direct manipulation: the point cloud follows
    // the cursor instead of moving in the opposite direction.
    controls.rotateSpeed = -.45; controls.panSpeed = .85; controls.zoomSpeed = .8;
    controls.zoomToCursor = true; controls.screenSpacePanning = true;
    controls.minZoom = .05; controls.maxZoom = 1000;
    // The polar angle is measured from +Z (the camera up vector). Stop well short
    // of the pole so the azimuth stays conditioned, and stop at the horizon so
    // the scene never flips underneath the viewer.
    controls.minPolarAngle = .25; controls.maxPolarAngle = Math.PI / 2 + .02;
    const material = new THREE.ShaderMaterial({ vertexShader, fragmentShader, transparent: false, depthWrite: true,
      uniforms: { pointSize: { value: 2 }, mode: { value: 0 }, low: { value: -10 }, high: { value: 30 }, minDistance: { value: 0 }, maxDistance: { value: 1200 }, opacity: { value: 1 }, showMotion: { value: 1 }, focusEnabled: { value: 0 }, focusRadius: { value: 1 }, focusCenter: { value: new THREE.Vector3() }, displayHeightEnabled: { value: 0 }, displayPlaneNormal: { value: new THREE.Vector3() }, displayPlaneOffset: { value: 0 }, displayHeightMin: { value: 0 }, displayHeightMax: { value: 0 } },
    });
    const grid = makeGrid(settings.gridSize);
    scene.add(grid);
    const axes = new THREE.AxesHelper(10); scene.add(axes);
    const overlay = new THREE.Group(); overlay.renderOrder = 10; scene.add(overlay);
    const w: World = { scene, camera, controls, material, chunks: new Map(), map: null, contextMesh: null, grid, axes, overlay, renderer, center: new THREE.Vector3(), bodyCenter: new THREE.Vector3(), bodyRadius: 30, radius: 30, span: 60, autoFit: true, capture: '' };
    world.current = w;
    const resize = () => { const width = el.clientWidth, height = el.clientHeight; renderer.setSize(width, height); const a = width / Math.max(height, 1); camera.left = -w.span * a / 2; camera.right = w.span * a / 2; camera.top = w.span / 2; camera.bottom = -w.span / 2; camera.updateProjectionMatrix(); };
    const observer = new ResizeObserver(resize); observer.observe(el); resize(); orient(w, 'reset');
    let token = 0, ticks = 0, then = performance.now();
    const draw = () => {
      token = requestAnimationFrame(draw); controls.update(); renderer.render(scene, camera); ticks++;
      const now = performance.now();
      if (now - then >= 1000) { measuredFps.current = Math.round(ticks * 1000 / (now - then)); stats.current(count.current, measuredFps.current, cameraAngles(w)); ticks = 0; then = now; }
    }; draw();
    // Bounded picking: do not raycast twenty million points on a double click.
    const focus = (event: MouseEvent) => {
      if (tool.current !== 'navigate') return;
      const target = nearestSample(w, event, 26);
      if (target) { camera.position.add(target.clone().sub(controls.target)); controls.target.copy(target); controls.update(); }
    };
    let pointerStart: [number, number] | null = null;
    const pointerDown = (event: PointerEvent) => { if (event.button === 0) pointerStart = [event.clientX, event.clientY]; };
    const pointerUp = (event: PointerEvent) => {
      if (tool.current !== 'range' || !pointerStart || event.button !== 0) return;
      const moved = Math.hypot(event.clientX - pointerStart[0], event.clientY - pointerStart[1]);
      pointerStart = null;
      if (moved > 5) return;
      const point = nearestSample(w, event, 22);
      if (!point) return;
      measure.current?.({
        point: [point.x, point.y, point.z],
        distance: point.length(),
        horizontal: Math.hypot(point.x, point.y),
        vertical: point.z,
      });
    };
    const key = (event: KeyboardEvent) => { const name = ({ f: 'reset', r: 'all', '1': 'top', '2': 'front', '3': 'side', '+': 'in', '=': 'in', '-': 'out' } as Record<string, string>)[event.key.toLowerCase()]; if (name) { event.preventDefault(); orient(w, name); } };
    const lost = (event: Event) => { event.preventDefault(); setError('显卡上下文已丢失，请刷新并选择较小的叠加窗口；原始文件会保留。'); };
    renderer.domElement.addEventListener('dblclick', focus); renderer.domElement.addEventListener('pointerdown', pointerDown); renderer.domElement.addEventListener('pointerup', pointerUp); renderer.domElement.addEventListener('keydown', key); renderer.domElement.addEventListener('webglcontextlost', lost);
    // Report the visible world region so the caller can stream only the map
    // chunks inside it instead of the whole map.
    const report = window.setInterval(() => {
      if (!needChunk.current) return;
      const target = controls.target;
      const half = Math.max(w.span * .6, 6);
      needChunk.current({ min: [target.x - half, target.y - half, target.z - half], max: [target.x + half, target.y + half, target.z + half] });
    }, 400);
    return () => {
      cancelAnimationFrame(token); window.clearInterval(report); observer.disconnect(); controls.dispose();
      for (const chunk of w.chunks.values()) chunk.mesh.geometry.dispose();
      if (w.map) w.map.mesh.geometry.dispose();
      if (w.contextMesh) {
        w.scene.remove(w.contextMesh.mesh);
        w.contextMesh.mesh.geometry.dispose();
        (w.contextMesh.mesh.material as THREE.Material).dispose();
      }
      clearOverlay(overlay);
      material.dispose(); grid.geometry.dispose(); (grid.material as THREE.Material).dispose(); axes.geometry.dispose(); (axes.material as THREE.Material).dispose();
      renderer.domElement.removeEventListener('dblclick', focus); renderer.domElement.removeEventListener('pointerdown', pointerDown); renderer.domElement.removeEventListener('pointerup', pointerUp); renderer.domElement.removeEventListener('keydown', key); renderer.domElement.removeEventListener('webglcontextlost', lost);
      renderer.dispose(); renderer.forceContextLoss(); el.removeChild(renderer.domElement); world.current = null;
    };
  }, []);

  // Raw capture frames: one GPU buffer per group of 25 frames.
  useEffect(() => {
    const w = world.current; if (!w) return;
    if (capture !== w.capture) {
      for (const chunk of w.chunks.values()) { w.scene.remove(chunk.mesh); chunk.mesh.geometry.dispose(); }
      w.chunks.clear(); w.capture = capture; w.autoFit = true; following.current = false;
    }
    const total = frames.reduce((sum, frame) => sum + frame.meta.point_count, 0);
    // Dense raw windows remain available when paused. During playback, draw a
    // bounded preview so frame loading and GPU uploads can keep up with time.
    const displayBudget = playbackActive
      ? Math.min(settings.budget || Number.POSITIVE_INFINITY, 1_000_000)
      : settings.budget;
    const stride = displayBudget === 0 ? 1 : Math.max(1, Math.ceil(total / displayBudget));
    const groups = new Map<number, Frame[]>();
    for (const frame of frames) { const group = Math.floor(frame.meta.index / 25); if (!groups.has(group)) groups.set(group, []); groups.get(group)!.push(frame); }
    for (const [id, chunk] of w.chunks) if (!groups.has(id)) { w.scene.remove(chunk.mesh); chunk.mesh.geometry.dispose(); w.chunks.delete(id); }
    for (const [id, group] of groups) {
      const key = group[0].meta.index + ':' + group.at(-1)!.meta.index + ':' + stride + ':' + (group.some(frame => frame.motion) ? 'analysis' : 'raw');
      if (w.chunks.get(id)?.key === key) continue;
      const capacity = group.reduce((sum, frame) => sum + Math.ceil(frame.meta.point_count / stride), 0);
      const positions = new Float32Array(capacity * 3), intensities = new Uint8Array(capacity), motions = new Uint8Array(capacity);
      const bounds = new THREE.Box3(), point = new THREE.Vector3(), samples: THREE.Vector3[] = [];
      let n = 0;
      const sampleStride = Math.max(1, Math.floor(capacity / 2048));
      for (const frame of group) {
        const data = frame.points;
        for (let i = 0; i < data.length; i += 4 * stride) {
          const x = data[i], y = data[i + 1], z = data[i + 2];
          if (!Number.isFinite(x + y + z) || x*x + y*y + z*z < .000001) continue;
          positions[n*3] = x; positions[n*3+1] = y; positions[n*3+2] = z; intensities[n] = data[i+3]; motions[n] = frame.motion?.[i / 4] || 0;
          point.set(x,y,z); bounds.expandByPoint(point);
          if (n % sampleStride === 0) samples.push(point.clone()); n++;
        }
      }
      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute('position', new THREE.BufferAttribute(positions.subarray(0,n*3), 3));
      geometry.setAttribute('intensity', new THREE.BufferAttribute(intensities.subarray(0,n), 1));
      geometry.setAttribute('motion', new THREE.BufferAttribute(motions.subarray(0,n), 1));
      geometry.setAttribute('tint', new THREE.BufferAttribute(new Uint8Array(n), 1));
      geometry.setAttribute('support', new THREE.BufferAttribute(new Float32Array(n), 1));
      const mesh = new THREE.Points(geometry, w.material); mesh.frustumCulled = false;
      const old = w.chunks.get(id); if (old) { w.scene.remove(old.mesh); old.mesh.geometry.dispose(); }
      w.chunks.set(id, { key, mesh, count: n, samples, bounds, positions: positions.subarray(0, n * 3) }); w.scene.add(mesh);
    }
    refit(w);
  }, [frames, capture, settings.budget, playbackActive]);

  // Fit the map's persisted bounds before its first chunk arrives. Fitting the
  // first batch creates a local view that never requests the rest of the map.
  useEffect(() => {
    const w = world.current; if (!w) return;
    w.mapBounds = mapBounds?.minimum && mapBounds?.maximum
      ? new THREE.Box3(new THREE.Vector3(...mapBounds.minimum as [number, number, number]),
                       new THREE.Vector3(...mapBounds.maximum as [number, number, number])) : null;
    w.autoFit = true;
    refit(w);
  }, [mapBounds, capture]);

  // The fused map is produced by the backend and arrives as voxel chunks. The
  // browser never transforms a point to build it.
  useEffect(() => {
    const w = world.current; if (!w) return;
    const key = `${capture}:${map?.key ?? ''}`;
    if (!map) {
      if (w.map) { disposeCloud(w, w.map); w.map = null; }
      return;
    }
    if (w.map?.key === key) return;
    if (w.map) disposeCloud(w, w.map);
    w.map = buildCloud(w.material, key, map.positions, map.intensity, 1, 1024, map.support);
    w.scene.add(w.map.mesh);
    refit(w);
  }, [map, capture]);

  // Optional low-opacity static SLAM context cloud (does not alter live color scale or framing).
  useEffect(() => {
    const w = world.current; if (!w) return;
    const disposeCtx = () => {
      if (!w.contextMesh) return;
      w.scene.remove(w.contextMesh.mesh);
      w.contextMesh.mesh.geometry.dispose();
      (w.contextMesh.mesh.material as THREE.Material).dispose();
      w.contextMesh = null;
    };
    if (!contextCloud || !contextCloud.positions.length) {
      disposeCtx();
      return;
    }
    const key = `${capture}:${contextCloud.key}`;
    if (w.contextMesh?.key === key) return;
    disposeCtx();
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(contextCloud.positions, 3));
    const mat = new THREE.PointsMaterial({
      color: 0x62839c,
      size: 1.5,
      sizeAttenuation: false,
      transparent: true,
      opacity: 0.28,
      depthWrite: false,
    });
    const mesh = new THREE.Points(geo, mat);
    mesh.frustumCulled = false;
    mesh.renderOrder = 1;
    w.scene.add(mesh);
    w.contextMesh = { key, mesh };
  }, [contextCloud, capture]);

  // Smoothly track a locked moving object when requested.
  useEffect(() => {
    const w = world.current; if (!w || !focusObjectId || !movingObjects?.length) return;
    const targetObj = movingObjects.find(o => o.object_id === focusObjectId);
    if (!targetObj) return;
    const target = new THREE.Vector3(...targetObj.center_m);
    w.autoFit = false;
    w.camera.position.add(target.clone().sub(w.controls.target));
    w.controls.target.copy(target);
    w.controls.update();
  }, [focusObjectId, movingObjects]);

  // Translate camera with the candidate while preserving user-controlled orbit/zoom.
  // A missing or held track never moves the camera to an invented measurement.
  useEffect(() => {
    const w = world.current; if (!w) return;
    if (!followRope) { following.current = false; return; }
    if (!ropeTrack || ropeTrack.status !== 'CANDIDATE_CURRENT') return;
    const target = new THREE.Vector3(...ropeTrack.center_m);
    if (!following.current) {
      w.span = 24;
      const aspect = w.renderer.domElement.clientWidth / Math.max(1, w.renderer.domElement.clientHeight);
      w.camera.left = -w.span * aspect / 2; w.camera.right = w.span * aspect / 2;
      w.camera.top = w.span / 2; w.camera.bottom = -w.span / 2;
      w.camera.zoom = 1; w.camera.updateProjectionMatrix(); following.current = true;
    }
    w.autoFit = false;
    w.camera.position.add(target.clone().sub(w.controls.target));
    w.controls.target.copy(target); w.controls.update();
  }, [followRope, ropeTrack, capture]);

  // Display-only contrast: all raw points remain in the buffer and no target
  // attribution follows from a point being inside the bright region.
  useEffect(() => {
    const w = world.current; if (!w) return;
    const current = dimOutsideRope && ropeTrack?.status === 'CANDIDATE_CURRENT';
    w.material.uniforms.focusEnabled.value = current ? 1 : 0;
    if (current && ropeTrack) {
      const center = new THREE.Vector3(...ropeTrack.center_m);
      w.material.uniforms.focusCenter.value.copy(center);
      w.material.uniforms.focusRadius.value = Math.max(3, ...ropeTrack.endpoints_m.map(p => center.distanceTo(new THREE.Vector3(...p))) ) + 1;
    }
  }, [dimOutsideRope, ropeTrack]);

  useEffect(() => {
    const w = world.current; if (!w) return;
    w.material.uniforms.displayHeightEnabled.value = displayPlane ? 1 : 0;
    if (displayPlane) {
      w.material.uniforms.displayPlaneNormal.value.set(...displayPlane.normal);
      w.material.uniforms.displayPlaneOffset.value = displayPlane.offset_m;
      w.material.uniforms.displayHeightMin.value = displayPlane.min_height_m;
      w.material.uniforms.displayHeightMax.value = displayPlane.max_height_m;
    }
  }, [displayPlane]);

  useEffect(() => {
    const w = world.current; if (!w) return;
    w.grid.visible = settings.grid; w.axes.visible = settings.axes;
    if (Number(w.grid.userData.cellSize) !== settings.gridSize) {
      const position = w.grid.position.clone();
      w.scene.remove(w.grid); w.grid.geometry.dispose(); (w.grid.material as THREE.Material).dispose();
      w.grid = makeGrid(settings.gridSize); w.grid.userData.cellSize = settings.gridSize; w.grid.position.copy(position); w.grid.visible = settings.grid; w.scene.add(w.grid);
    }
    w.controls.mouseButtons.LEFT = settings.navigation === 'pan' ? THREE.MOUSE.PAN : THREE.MOUSE.ROTATE;
    w.controls.mouseButtons.RIGHT = settings.navigation === 'pan' ? THREE.MOUSE.ROTATE : THREE.MOUSE.PAN;
    const u = w.material.uniforms;
    u.pointSize.value = settings.size * w.renderer.getPixelRatio(); u.opacity.value = settings.opacity;
    w.material.transparent = settings.opacity < 1; w.material.depthWrite = settings.opacity === 1;
    u.minDistance.value = settings.min; u.maxDistance.value = settings.max;
    u.showMotion.value = settings.showMotion ? 1 : 0;
    u.mode.value = settings.color === 'height' ? 0 : settings.color === 'intensity' ? 1 : settings.color === 'support' ? 3 : 2;
    const clouds = [...w.chunks.values(), ...(w.map ? [w.map] : [])];
    const values: number[] = []; let n = 0;
    for (const cloud of clouds) {
      if (settings.min === 0 && settings.max === 1200) n += cloud.count;
      else {
        const xyz = cloud.positions;
        for (let i = 0; i < xyz.length; i += 3) { const d = Math.hypot(xyz[i],xyz[i+1],xyz[i+2]); if (d >= settings.min && d <= settings.max) n++; }
      }
      for (const p of cloud.samples) { const d = p.length(); if (d >= settings.min && d <= settings.max) values.push(settings.color === 'height' ? p.z : d); }
    }
    if (settings.color === 'support' && map?.support?.length) {
      const sampled = Array.from(map.support.filter((_, i) => i % Math.max(1, Math.floor(map.support!.length / 2048)) === 0));
      u.low.value = Math.log2(1 + quantile([...sampled], .02));
      u.high.value = Math.log2(1 + quantile(sampled, .98));
      setLegend([Math.pow(2, u.low.value) - 1, Math.pow(2, u.high.value) - 1]);
    } else {
      u.low.value = settings.color === 'intensity' ? 0 : quantile(values,.02);
      u.high.value = settings.color === 'intensity' ? 255 : quantile(values,.98);
      setLegend([u.low.value, u.high.value]);
    }
    count.current = n; stats.current(n, measuredFps.current, cameraAngles(w));
  }, [frames, settings, capture, map]);

  useEffect(() => {
    const w = world.current; if (!w) return;
    clearOverlay(w.overlay);
    const boxEdgeIdx = [0,1,1,2,2,3,3,0,4,5,5,6,6,7,7,4,0,4,1,5,2,6,3,7];
    const boxFaceIdx = [
      0,1,2, 0,2,3,  4,6,5, 4,7,6,
      0,4,5, 0,5,1,  1,5,6, 1,6,2,
      2,6,7, 2,7,3,  3,7,4, 3,4,0,
    ];

    if (sensorOriginMarker) {
      const beaconGeo = new THREE.OctahedronGeometry(0.65, 0);
      const beaconMat = new THREE.MeshBasicMaterial({ color: 0x2dd4bf, wireframe: true, depthTest: false });
      const beacon = new THREE.Mesh(beaconGeo, beaconMat);
      beacon.renderOrder = 16;
      w.overlay.add(beacon);
      const fovMax = rangeRings && rangeRings.length ? Math.max(...rangeRings) : 90;
      const fovRad = (55 * Math.PI) / 180;
      const fovPts = [
        new THREE.Vector3(0, 0, 0),
        new THREE.Vector3(fovMax * Math.cos(fovRad), fovMax * Math.sin(fovRad), 0),
        new THREE.Vector3(0, 0, 0),
        new THREE.Vector3(fovMax * Math.cos(-fovRad), fovMax * Math.sin(-fovRad), 0),
      ];
      const fovLines = new THREE.LineSegments(
        new THREE.BufferGeometry().setFromPoints(fovPts),
        new THREE.LineDashedMaterial({ color: 0x3b6778, dashSize: 2.0, gapSize: 1.5, transparent: true, opacity: 0.45, depthTest: false }),
      );
      fovLines.computeLineDistances();
      fovLines.renderOrder = 11;
      w.overlay.add(fovLines);
    }

    if (rangeRings && rangeRings.length) {
      const zRing = 0;
      const ringSegments = 64;
      const startAng = (-65 * Math.PI) / 180;
      const endAng = (65 * Math.PI) / 180;
      for (const rad of rangeRings) {
        if (!Number.isFinite(rad) || rad <= 0) continue;
        const pts: THREE.Vector3[] = [];
        for (let k = 0; k <= ringSegments; k++) {
          const ang = startAng + (endAng - startAng) * (k / ringSegments);
          pts.push(new THREE.Vector3(rad * Math.cos(ang), rad * Math.sin(ang), zRing));
        }
        const is200 = Math.abs(rad - 200) < 1;
        const ringLine = new THREE.Line(
          new THREE.BufferGeometry().setFromPoints(pts),
          new THREE.LineBasicMaterial({
            color: is200 ? 0xf59e0b : 0x38586b,
            transparent: true,
            opacity: is200 ? 0.65 : 0.36,
            depthTest: false,
          }),
        );
        ringLine.renderOrder = 11;
        w.overlay.add(ringLine);
        const tag = makeRangeTagSprite(`${rad}m`, is200 ? '#fbbf24' : '#7ba4b8');
        if (tag) {
          tag.position.set(rad * Math.cos(startAng * 0.85), rad * Math.sin(startAng * 0.85), zRing + 0.6);
          w.overlay.add(tag);
        }
      }
    }

    if (ropeTrack) {
      const endpoints = ropeTrack.endpoints_m.map(p => new THREE.Vector3(...p));
      const stale = ropeTrack.status === 'HELD_STALE_NO_CURRENT_SUPPORT';
      const material = stale ? new THREE.LineDashedMaterial({color:0xe6b56b, dashSize:.5, gapSize:.3, depthTest:false}) : new THREE.LineBasicMaterial({color:0xff7b54, depthTest:false});
      const line = new THREE.Line(new THREE.BufferGeometry().setFromPoints(endpoints), material);
      if (stale) line.computeLineDistances();
      line.renderOrder = 15; w.overlay.add(line);
      const min = endpoints[0].clone().min(endpoints[1]).addScalar(-.25);
      const max = endpoints[0].clone().max(endpoints[1]).addScalar(.25);
      const corners = ropeBoxCorners?.map(p => new THREE.Vector3(...p)) ?? [new THREE.Vector3(min.x,min.y,min.z),new THREE.Vector3(max.x,min.y,min.z),new THREE.Vector3(max.x,max.y,min.z),new THREE.Vector3(min.x,max.y,min.z),new THREE.Vector3(min.x,min.y,max.z),new THREE.Vector3(max.x,min.y,max.z),new THREE.Vector3(max.x,max.y,max.z),new THREE.Vector3(min.x,max.y,max.z)];
      const edges = new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(boxEdgeIdx.map(i => corners[i])), material.clone());
      if (stale) edges.computeLineDistances();
      edges.renderOrder=15; w.overlay.add(edges);
    }

    if (catenaryCurve && catenaryCurve.length >= 2) {
      const curvePts = catenaryCurve.map(p => new THREE.Vector3(p[0], p[1], p[2]));
      const curveLine = new THREE.Line(
        new THREE.BufferGeometry().setFromPoints(curvePts),
        new THREE.LineBasicMaterial({ color: 0x22d3ee, depthTest: false }),
      );
      curveLine.renderOrder = 17;
      w.overlay.add(curveLine);
    }

    if (airborneWires && airborneWires.length) {
      const wirePalette = [0x22d3ee, 0xe879f9, 0xfacc15, 0x38bdf8, 0xfb923c];
      const immColors = [0x34d399, 0x4ade80, 0xa3e635, 0xfbbf24];
      airborneWires.forEach((wire, wi) => {
        const colorHex = wire.is_tentative
          ? 0xf59e0b
          : wire.is_primary_hazard
            ? 0x22d3ee
            : wirePalette[wi % wirePalette.length];
        if (wire.curve_points_m && wire.curve_points_m.length >= 2) {
          const pts = wire.curve_points_m.map(p => new THREE.Vector3(p[0], p[1], p[2]));
          const mat = wire.is_tentative
            ? new THREE.LineDashedMaterial({ color: colorHex, dashSize: 1.8, gapSize: 0.9, depthTest: false })
            : new THREE.LineBasicMaterial({ color: colorHex, depthTest: false });
          const line = new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), mat);
          if (wire.is_tentative) line.computeLineDistances();
          line.renderOrder = wire.is_primary_hazard ? 18 : 17;
          w.overlay.add(line);
        }
        if (wire.closest_point_sensor_m) {
          const cp = new THREE.Vector3(...wire.closest_point_sensor_m);
          const dot = new THREE.Mesh(
            new THREE.SphereGeometry(wire.is_primary_hazard ? 1.05 : 0.65, 12, 12),
            new THREE.MeshBasicMaterial({ color: wire.is_primary_hazard ? 0xef4444 : colorHex, depthTest: false }),
          );
          dot.position.copy(cp);
          dot.renderOrder = 19;
          w.overlay.add(dot);
          const tagTxt = wire.conservative_clearance_m != null
            ? `${wire.track_id} CLR=${wire.conservative_clearance_m.toFixed(0)}m`
            : wire.track_id;
          const spr = makeLabelSprite(tagTxt, wire.is_primary_hazard ? '#ef4444' : '#38bdf8', !!wire.is_primary_hazard);
          if (spr) {
            spr.scale.set(16, 2.5, 1);
            spr.position.set(cp.x, cp.y, cp.z + 3.2);
            w.overlay.add(spr);
          }
        }
        if (wire.forecast_multistep && wire.forecast_multistep.length) {
          wire.forecast_multistep.forEach((fc, fi) => {
            if (!fc?.endpoints_m || fc.endpoints_m.length !== 2) return;
            const p0 = new THREE.Vector3(...fc.endpoints_m[0]);
            const p1 = new THREE.Vector3(...fc.endpoints_m[1]);
            const col = immColors[fi % immColors.length];
            const seg = new THREE.Line(
              new THREE.BufferGeometry().setFromPoints([p0, p1]),
              new THREE.LineDashedMaterial({ color: col, dashSize: 1.6, gapSize: 0.8, transparent: true, opacity: 0.78, depthTest: false }),
            );
            seg.computeLineDistances();
            seg.renderOrder = 15;
            w.overlay.add(seg);
            const rPerp = Number(fc.conf95_perp_m ?? 0);
            if (Number.isFinite(rPerp) && rPerp > 0.05) {
              const padEnd = Math.max(0, Number(fc.conf95_endpoint_m ?? 0) - rPerp) * 0.5;
              const envCorners = segmentEnvelopeCorners(p0, p1, Math.min(6.0, rPerp), Math.min(4.0, padEnd));
              const envEdges = new THREE.LineSegments(
                new THREE.BufferGeometry().setFromPoints(boxEdgeIdx.map(i => envCorners[i])),
                new THREE.LineBasicMaterial({ color: col, transparent: true, opacity: 0.28, depthTest: false }),
              );
              envEdges.renderOrder = 13;
              w.overlay.add(envEdges);
              const envFill = new THREE.Mesh(
                new THREE.BufferGeometry().setFromPoints(boxFaceIdx.map(i => envCorners[i])),
                new THREE.MeshBasicMaterial({ color: col, transparent: true, opacity: 0.06, depthWrite: false, side: THREE.DoubleSide }),
              );
              envFill.renderOrder = 12;
              w.overlay.add(envFill);
            }
          });
        }
      });
    }

    if (immForecasts && immForecasts.length) {
      const horizonColors = [0x34d399, 0x4ade80, 0xa3e635, 0xfbbf24];
      const ribbonA: THREE.Vector3[] = ropeTrack ? [new THREE.Vector3(...ropeTrack.endpoints_m[0])] : [];
      const ribbonB: THREE.Vector3[] = ropeTrack ? [new THREE.Vector3(...ropeTrack.endpoints_m[1])] : [];
      immForecasts.forEach((fc, idx) => {
        if (!fc?.endpoints_m || fc.endpoints_m.length !== 2) return;
        const p0 = new THREE.Vector3(...fc.endpoints_m[0]);
        const p1 = new THREE.Vector3(...fc.endpoints_m[1]);
        const col = horizonColors[idx % horizonColors.length];
        ribbonA.push(p0);
        ribbonB.push(p1);
        const segLine = new THREE.Line(
          new THREE.BufferGeometry().setFromPoints([p0, p1]),
          new THREE.LineDashedMaterial({ color: col, dashSize: 0.45, gapSize: 0.22, depthTest: false }),
        );
        segLine.computeLineDistances();
        segLine.renderOrder = 15;
        w.overlay.add(segLine);

        // 95% IMM confidence envelope around forecast segment
        const rPerp = Number(fc.conf95_perp_m ?? 0);
        if (Number.isFinite(rPerp) && rPerp > 0.04) {
          const padEnd = Math.max(0, Number(fc.conf95_endpoint_m ?? 0) - rPerp) * 0.5;
          const envCorners = segmentEnvelopeCorners(p0, p1, rPerp, Math.min(2.0, padEnd));
          const envEdges = new THREE.LineSegments(
            new THREE.BufferGeometry().setFromPoints(boxEdgeIdx.map(i => envCorners[i])),
            new THREE.LineBasicMaterial({ color: col, transparent: true, opacity: 0.34, depthTest: false }),
          );
          envEdges.renderOrder = 13;
          w.overlay.add(envEdges);
          const envFill = new THREE.Mesh(
            new THREE.BufferGeometry().setFromPoints(boxFaceIdx.map(i => envCorners[i])),
            new THREE.MeshBasicMaterial({ color: col, transparent: true, opacity: 0.07, depthWrite: false, side: THREE.DoubleSide }),
          );
          envFill.renderOrder = 12;
          w.overlay.add(envFill);
        }
      });
      for (const rib of [ribbonA, ribbonB]) {
        if (rib.length >= 2) {
          const rLine = new THREE.Line(
            new THREE.BufferGeometry().setFromPoints(rib),
            new THREE.LineBasicMaterial({ color: 0x34d399, transparent: true, opacity: 0.5, depthTest: false }),
          );
          rLine.renderOrder = 13;
          w.overlay.add(rLine);
        }
      }
    }

    if (avoidanceClosestPoint) {
      const cp = new THREE.Vector3(...avoidanceClosestPoint);
      const rayLine = new THREE.Line(
        new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(0, 0, 0), cp]),
        new THREE.LineDashedMaterial({ color: 0xf87171, dashSize: 2.5, gapSize: 1.2, depthTest: false }),
      );
      rayLine.computeLineDistances();
      rayLine.renderOrder = 18;
      w.overlay.add(rayLine);
      const sphere = new THREE.Mesh(
        new THREE.SphereGeometry(Math.max(0.45, Math.min(2.2, cp.length() * 0.008)), 14, 14),
        new THREE.MeshBasicMaterial({ color: 0xef4444, depthTest: false }),
      );
      sphere.position.copy(cp);
      sphere.renderOrder = 19;
      w.overlay.add(sphere);
      if (avoidanceRayLabel) {
        const raySpr = makeLabelSprite(avoidanceRayLabel, '#ef4444', true);
        if (raySpr) {
          const mid = cp.clone().multiplyScalar(0.5);
          raySpr.scale.set(22, 3.4, 1);
          raySpr.position.set(mid.x, mid.y, mid.z + 3.5);
          w.overlay.add(raySpr);
        }
      }
    }

    // Trajectory: one polyline per segment. Segments are never joined, because
    // two segments have no measured relative constraint.
    const palette = [0x51d1e0, 0xf0b34c, 0xa78bfa, 0xff7ab6, 0x7bd88f, 0xe0e0e0];
    (trajectory || []).forEach((segment, index) => {
      if (!segment || segment.length < 2) return;
      const geometry = new THREE.BufferGeometry().setFromPoints(segment.map(point => new THREE.Vector3(point[0], point[1], point[2])));
      const line = new THREE.Line(geometry, new THREE.LineBasicMaterial({ color: palette[index % palette.length] }));
      (line.material as THREE.LineBasicMaterial).depthTest = false;
      line.renderOrder = 13; w.overlay.add(line);
    });
    (dashedPaths || []).forEach((entry) => {
      if (!entry?.points || entry.points.length < 2) return;
      const geometry = new THREE.BufferGeometry().setFromPoints(entry.points.map(point => new THREE.Vector3(point[0], point[1], point[2])));
      const mat = new THREE.LineDashedMaterial({ color: entry.color ?? 0x4ade80, dashSize: 0.45, gapSize: 0.25, depthTest: false });
      const line = new THREE.Line(geometry, mat);
      line.computeLineDistances();
      line.renderOrder = 14; w.overlay.add(line);
    });
    if (markers && markers.length) {
      const positions = new Float32Array(markers.length * 3), colors = new Float32Array(markers.length * 3);
      markers.forEach((marker, index) => { positions.set(marker.position, index * 3); colors.set(marker.color, index * 3); });
      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
      geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
      const points = new THREE.Points(geometry, new THREE.PointsMaterial({ size: markerSize, vertexColors: true, sizeAttenuation: false, depthTest: false, transparent: true }));
      points.renderOrder = 14; w.overlay.add(points);
    }
    if (movingObjects && movingObjects.length) {
      const showBoxes = movingObjectOptions?.showBoxes ?? true;
      const showArrows = movingObjectOptions?.showArrows ?? true;
      const showTrails = movingObjectOptions?.showTrails ?? true;
      const showLabels = movingObjectOptions?.showLabels ?? true;
      for (const obj of movingObjects) {
        const isSelected = selectedObjectId != null && obj.object_id === selectedObjectId;
        const baseColor = movingObjectColor(obj);
        const hex = isSelected ? 0x67e8f9 : baseColor.hex;
        const css = isSelected ? '#67e8f9' : baseColor.css;
        const corners = obj.corners_3d && obj.corners_3d.length === 8
          ? obj.corners_3d.map(c => new THREE.Vector3(c[0], c[1], c[2]))
          : null;
        if (showBoxes && corners) {
          const isCoast = obj.track_state === 'COASTING';
          const edgeMat = isCoast && !isSelected
            ? new THREE.LineDashedMaterial({ color: hex, dashSize: 0.28, gapSize: 0.16, depthTest: false })
            : new THREE.LineBasicMaterial({ color: hex, depthTest: false });
          const edges = new THREE.LineSegments(
            new THREE.BufferGeometry().setFromPoints(boxEdgeIdx.map(i => corners[i])),
            edgeMat,
          );
          if (isCoast && !isSelected) edges.computeLineDistances();
          edges.renderOrder = isSelected ? 20 : 16;
          w.overlay.add(edges);

          const fillGeo = new THREE.BufferGeometry().setFromPoints(boxFaceIdx.map(i => corners[i]));
          const fillMat = new THREE.MeshBasicMaterial({
            color: baseColor.hex,
            transparent: true,
            opacity: isSelected ? 0.28 : (isCoast ? 0.08 : 0.14),
            depthWrite: false,
            side: THREE.DoubleSide,
          });
          const fillMesh = new THREE.Mesh(fillGeo, fillMat);
          fillMesh.renderOrder = isSelected ? 19 : 15;
          w.overlay.add(fillMesh);

          if (isSelected) {
            const cVec = new THREE.Vector3(...obj.center_m);
            const zTop = Math.max(...corners.map(c => c.z));
            const pin = new THREE.Line(
              new THREE.BufferGeometry().setFromPoints([cVec, new THREE.Vector3(cVec.x, cVec.y, zTop + 1.2)]),
              new THREE.LineBasicMaterial({ color: 0x67e8f9, depthTest: false }),
            );
            pin.renderOrder = 20;
            w.overlay.add(pin);
          }
        }
        const spd = obj.speed_mps ?? 0;
        if (showArrows && obj.velocity_mps && spd >= 0.35) {
          const dir = new THREE.Vector3(...obj.velocity_mps);
          if (dir.lengthSq() > 1e-6) {
            dir.normalize();
            const arrow = new THREE.ArrowHelper(
              dir,
              new THREE.Vector3(...obj.center_m),
              Math.max(0.6, Math.min(3.5, spd * 0.55)),
              hex,
              0.24,
              0.13,
            );
            arrow.traverse(item => {
              const m = (item as THREE.Object3D & { material?: THREE.Material }).material;
              if (m) m.depthTest = false;
            });
            arrow.renderOrder = 17;
            w.overlay.add(arrow);
          }
        }
        if (showTrails && obj.history_centers_m && obj.history_centers_m.length >= 2) {
          const trailGeo = new THREE.BufferGeometry().setFromPoints(
            obj.history_centers_m.map(p => new THREE.Vector3(p[0], p[1], p[2])),
          );
          const trailLine = new THREE.Line(
            trailGeo,
            new THREE.LineBasicMaterial({ color: hex, transparent: true, opacity: isSelected ? 0.98 : 0.78, depthTest: false }),
          );
          trailLine.renderOrder = isSelected ? 18 : 14;
          w.overlay.add(trailLine);
        }
        if (showLabels || isSelected) {
          const shortTag = obj.semantic_label === 'wire_holder'
            ? 'HLD'
            : obj.semantic_label === 'pedestrian_runner'
              ? (obj.motion_state === 'STOPPED_HUMAN' ? 'STOP_H' : 'RUN')
              : `UNK[${obj.size_tier ?? '?'}]`;
          const hStr = obj.body_height_robust_m != null ? ` H=${obj.body_height_robust_m.toFixed(1)}m` : '';
          const sprite = makeLabelSprite(`${obj.object_id} ${shortTag} ${spd.toFixed(1)}m/s${hStr}`, css, isSelected);
          if (sprite) {
            const zTop = corners ? Math.max(...corners.map(c => c.z)) : obj.center_m[2] + 0.9;
            sprite.position.set(obj.center_m[0], obj.center_m[1], zTop + (isSelected ? 0.95 : 0.55));
            w.overlay.add(sprite);
          }
        }
      }
    }
    if (measurement) {
      const origin = new THREE.Vector3(0, 0, 0);
      const point = new THREE.Vector3(...measurement.point);
      const ground = new THREE.Vector3(point.x, point.y, 0);
      const lineGeometry = new THREE.BufferGeometry().setFromPoints([origin, point]);
      const line = new THREE.Line(lineGeometry, new THREE.LineBasicMaterial({ color: 0x7cf5d4, depthTest: false }));
      line.renderOrder = 16; w.overlay.add(line);
      const components = new THREE.LineSegments(
        new THREE.BufferGeometry().setFromPoints([origin, ground, ground, point]),
        new THREE.LineDashedMaterial({ color: 0xf0b34c, dashSize: .8, gapSize: .45, depthTest: false, transparent: true, opacity: .85 }),
      );
      components.computeLineDistances(); components.renderOrder = 15; w.overlay.add(components);
      const markerGeometry = new THREE.BufferGeometry().setFromPoints([origin, point]);
      const marker = new THREE.Points(markerGeometry, new THREE.PointsMaterial({ color: 0xffffff, size: 9, sizeAttenuation: false, depthTest: false }));
      marker.renderOrder = 17; w.overlay.add(marker);
    }
    if (!settings.showMotion) return;
    const frame = frames.find(item => item.meta.index === focusIndex);
    if (!frame?.motionMeta?.ready) return;
    // Boxes come from the current time slice only. The travelled path is drawn
    // as a separate trail, so a long band never inflates the body-sized box.
    for (const target of frame.motionMeta.targets) {
      const box = new THREE.Box3(new THREE.Vector3(...target.minimum as [number, number, number]), new THREE.Vector3(...target.maximum as [number, number, number]));
      const selected = selectedBand === target.band_id;
      const helper = new THREE.Box3Helper(box, selected ? 0xffd23d : target.status === 'CONFIRMED' ? 0xff3d2e : 0xf0b34c);
      (helper.material as THREE.LineBasicMaterial).depthTest = false; helper.renderOrder = 11; w.overlay.add(helper);
      if (target.speed < .01) continue;
      const direction = new THREE.Vector3(...target.velocity as [number, number, number]);
      if (direction.lengthSq() < 1e-6) continue;
      direction.normalize();
      const arrow = new THREE.ArrowHelper(direction, new THREE.Vector3(...target.position as [number, number, number]), Math.max(.5, Math.min(4, target.speed * 2)), 0xff3d2e, .22, .12);
      arrow.traverse(object => { const item = object as THREE.Object3D & { material?: THREE.Material }; if (item.material) item.material.depthTest = false; });
      arrow.renderOrder = 12; w.overlay.add(arrow);
    }
    if (trail && trail.length > 1) {
      const geometry = new THREE.BufferGeometry().setFromPoints(trail.map(point => new THREE.Vector3(...point as [number, number, number])));
      const line = new THREE.Line(geometry, new THREE.LineBasicMaterial({ color: 0xffd23d, transparent: true, opacity: .9 }));
      (line.material as THREE.LineBasicMaterial).depthTest = false; line.renderOrder = 13; w.overlay.add(line);
    }
  }, [frames, focusIndex, settings.showMotion, selectedBand, trail, trajectory, dashedPaths, markers, markerSize, movingObjects, movingObjectOptions, selectedObjectId, immForecasts, catenaryCurve, airborneWires, rangeRings, sensorOriginMarker, avoidanceClosestPoint, avoidanceRayLabel, measurement, ropeTrack, ropeBoxCorners]);

  // Framing: union of every resident cloud, with the 5%-95% body range driving
  // the default view. Distant returns are kept, never filtered.
  function refit(w: World) {
    if (w.mapBounds && !w.mapBounds.isEmpty()) {
      w.mapBounds.getCenter(w.center);
      w.radius = Math.max(w.mapBounds.getSize(new THREE.Vector3()).length() / 2, 1);
      w.bodyCenter.copy(w.center); w.bodyRadius = w.radius;
      w.grid.position.set(w.center.x, w.center.y, w.mapBounds.min.z - 1);
      if (w.autoFit) { orient(w, 'all'); w.autoFit = false; }
      return;
    }
    const clouds = [...w.chunks.values(), ...(w.map ? [w.map] : [])];
    const bounds = new THREE.Box3(), xs: number[] = [], ys: number[] = [], zs: number[] = [];
    for (const cloud of clouds) {
      bounds.union(cloud.bounds);
      for (const p of cloud.samples) { xs.push(p.x); ys.push(p.y); zs.push(p.z); }
    }
    if (!xs.length) return;
    bounds.getCenter(w.center); w.radius = Math.max(bounds.getSize(new THREE.Vector3()).length()/2, 1);
    const body = new THREE.Box3(new THREE.Vector3(quantile(xs,.05), quantile(ys,.05), quantile(zs,.05)), new THREE.Vector3(quantile(xs,.95), quantile(ys,.95), quantile(zs,.95)));
    body.getCenter(w.bodyCenter); w.bodyRadius = Math.max(body.getSize(new THREE.Vector3()).length()/2, 1);
    w.grid.position.set(w.bodyCenter.x, w.bodyCenter.y, body.min.z - 1);
    if (w.autoFit) { orient(w, 'reset'); w.autoFit = false; }
  }

  return <><div className={`cloud-canvas ${activeTool === 'range' ? 'range-cursor' : ''}`} ref={host} data-testid="cloud-canvas" />
    {error && <div className="canvas-error">{error}</div>}
    {(frames.length > 0 || map) && <div className="legend"><span>{settings.color === 'height' ? '高度 Z · m' : settings.color === 'intensity' ? '反射率' : settings.color === 'support' ? '每体素回波数 · 对数色阶' : '距离 · m'}</span><div className="spectrum"/><div className="legend-values"><span>{legend[0].toFixed(settings.color === 'support' ? 0 : 1)}</span><span>{legend[1].toFixed(settings.color === 'support' ? 0 : 1)}</span></div></div>}
  </>;
});
