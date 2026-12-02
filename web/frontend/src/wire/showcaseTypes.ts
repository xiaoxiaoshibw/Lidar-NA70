export type Vec3 = [number, number, number];
export type Mat3 = [Vec3, Vec3, Vec3];

export type ShowcaseModeOption = {
  id: string;
  label: string;
};

export type ShowcaseSessionItem = {
  key: string;
  title: string;
  short_title: string;
  subtitle: string;
  default_mode: string;
  modes: ShowcaseModeOption[];
  is_synthetic: boolean;
  is_airborne: boolean;
  has_static_context: boolean;
  evidence_label: string;
  recommended: boolean;
  tags: string[];
};

export type ShowcaseCatalogGroup = {
  id: string;
  label: string;
  sessions: ShowcaseSessionItem[];
};

export type ShowcaseCatalog = {
  schema_version: string;
  default_session: string;
  default_mode: string;
  config_hashes: Record<string, string>;
  groups: ShowcaseCatalogGroup[];
  honest_boundaries: string[];
};

export type GroundModelInfo = {
  status: string;
  reason?: string | null;
  normal?: Vec3 | null;
  offset_m?: number | null;
  level_rotation?: Mat3 | null;
  reliable_max_range_m?: number | null;
};

export type ImmForecastItem = {
  horizon_s: number;
  dt_effective_s?: number;
  center_m: Vec3;
  direction?: Vec3;
  endpoints_m: [Vec3, Vec3];
  length_m?: number;
  conf95_perp_m?: number;
  conf95_axial_m?: number;
  conf95_endpoint_m?: number;
};

export type AvoidanceAdvisory = {
  schema_version: string;
  readiness_label: string;
  has_active_wire: boolean;
  status: string;
  evidence_role: string;
  is_current_measurement: boolean;
  ego_motion_status: string;
  ego_motion_verified: boolean;
  closest_point_sensor_m: Vec3 | null;
  closest_range_m: number | null;
  uncertainty_95_m: number | null;
  safety_margin_m: number;
  conservative_clearance_m: number | null;
  closing_speed_mps: number | null;
  conservative_ttc_s: number | null;
  exceeds_200m_detection: boolean;
};

export type HolderCandidate = {
  end_index: number;
  centroid_m: Vec3;
  aabb_min_m?: Vec3;
  aabb_max_m?: Vec3;
  point_count: number;
  vertical_span_m?: number;
  density_ratio?: number;
};

export type MovingObjectItem = {
  object_id: string;
  track_state: string;
  motion_state: string;
  semantic_label: string;
  semantic_confidence: number;
  semantic_is_unknown: boolean;
  semantic_probs?: Record<string, number> | null;
  unknown_reason?: string | null;
  size_tier: string;
  linked_wire_track_id?: string | null;
  center_m: Vec3;
  center_leveled_m?: Vec3;
  range_m: number;
  velocity_mps: Vec3;
  speed_mps: number;
  net_displacement_m?: number;
  bbox_min_m?: Vec3;
  bbox_max_m?: Vec3;
  bbox_3d_leveled?: {
    center_m: Vec3;
    size_lwh_m: Vec3;
    yaw_rad: number;
    z_rel_min_m: number;
    z_rel_max_m: number;
  } | null;
  size_m?: Vec3;
  body_height_robust_m?: number;
  yaw_rad?: number;
  z_rel_min_m?: number;
  z_rel_max_m?: number;
  ground_contact_ratio?: number;
  accumulated_3d_points?: number;
  point_count?: number;
  hits?: number;
  history_centers_m?: Vec3[];
};

export type MovingObjectSummary = {
  total_count: number;
  moving_count: number;
  stopped_human_count?: number;
  quasi_static_count?: number;
  confirmed_count?: number;
  coasting_count?: number;
  suppressed_static_count?: number;
  class_counts?: Record<string, number>;
  moving_class_counts?: Record<string, number>;
};

export type ShowcaseTrackRow = {
  frame: number;
  time_s?: number;
  status: string;
  transition?: string | null;
  evidence_role?: string;
  is_causal?: boolean;
  track_id?: string | null;
  last_direct_frame?: number | null;
  direct_age_frames?: number | null;
  direct_hits?: number;
  miss_count?: number;
  track_confidence?: number | null;
  length_confidence?: number | null;
  locked_length_m?: number | null;
  raw_observed_span_m?: number | null;
  raw_observed_segment_m?: [Vec3, Vec3] | null;
  length_change_diagnosis?: string | null;
  length_constrained?: boolean;
  length_radar_dropout_likely?: boolean;
  center_m?: Vec3 | null;
  velocity_mps?: Vec3 | null;
  speed_mps?: number | null;
  direction?: Vec3 | null;
  span_m?: number | null;
  center_range_m?: number | null;
  nearest_distance_m?: number | null;
  measured_segment_m?: [Vec3, Vec3] | null;
  predicted_segment_m?: [Vec3, Vec3] | null;
  extrapolated_endpoints_m?: [Vec3, Vec3] | null;
  forecast_endpoints_m?: [Vec3, Vec3] | null;
  forecast_target_frame?: number | null;
  forecast_multistep?: ImmForecastItem[] | null;
  imm_enabled?: boolean;
  imm_mode_probs?: [number, number, number] | null;
  imm_omega_rps?: number | null;
  imm_accel_mps2?: Vec3 | null;
  conf95_perp_m?: number | null;
  conf95_axial_m?: number | null;
  conf95_endpoint_m?: number | null;
  curve_model?: string | null;
  catenary_sag_m?: number | null;
  catenary_rms_m?: number | null;
  catenary_apex_m?: Vec3 | null;
  box_corners?: Vec3[] | null;
  rms_orthogonal_m?: number | null;
  p95_orthogonal_m?: number | null;
  sag_amplitude_m?: number | null;
  coverage_fraction?: number | null;
  support_point_count?: number;
  occupied_bins?: number;
  linearity?: number | null;
  holder_candidates?: HolderCandidate[];
  outside_box_count?: number;
  active_track_count?: number;
  tracks?: Array<{
    track_id?: string;
    status: string;
    measured_segment_m?: [Vec3, Vec3] | null;
    predicted_segment_m?: [Vec3, Vec3] | null;
    center_range_m?: number | null;
    span_m?: number | null;
  }>;
  ego_motion_status?: string | null;
  ego_motion_compensated?: boolean;
  window_frames_requested?: number;
  window_frames_actual?: number;
  window_policy_reason?: string | null;
  window_start_frame?: number;
  window_end_frame?: number;
  window_span_s?: number;
  ground_status?: string;
  ground_reliable_max_range_m?: number | null;
  foreground_points?: number;
  background_voxels?: number;
  background_mode?: string;
  radiometry_gamma?: number | null;
  online_static_cells?: number;
  deskew_applied?: boolean;
  deskew_eligible?: boolean;
  deskew_speed_perp_mps?: number | null;
  deskew_mode?: string | null;
  deskew_velocity_refined?: boolean;
  deskew_window_frames?: number;
  deskew_rms_raw_vs_shifted?: {
    raw_rms_m: number | null;
    shifted_rms_m: number | null;
  } | null;
  deskew_fallback_reason?: string | null;
  processing_ms?: number | null;
  scene_objects_ms?: number | null;
  semantics_enabled?: boolean;
  semantic_label?: string | null;
  semantic_confidence?: number | null;
  semantic_smoothed_label?: string | null;
  semantic_smoothed_confidence?: number | null;
  semantic_smoothed_probs?: Record<string, number> | null;
  runner_hijack_guard_active?: boolean;
  tracked_runner_count?: number;
  moving_objects?: MovingObjectItem[];
  moving_object_summary?: MovingObjectSummary | null;
  avoidance?: AvoidanceAdvisory | null;
  reason?: string | null;
  // Client-side causal query annotations
  query_frame?: number;
  source_frame?: number | null;
  display_note?: string | null;
};

export type HighlightKeyframe = {
  tag: string;
  label: string;
  frame: number;
  detail: string;
};

export type ShowcaseTimelineSummary = {
  updates: number;
  measured_count: number;
  predicted_count: number;
  lost_count: number;
  continuity_pct: number;
  range_min_m: number | null;
  range_median_m: number | null;
  range_max_m: number | null;
  span_median_m: number | null;
  unique_moving_tracks: number;
  unique_non_holder_tracks: number;
  max_concurrent_objects: number;
  object_obs_counts: Record<string, number>;
  proc_p50_ms: number | null;
  proc_p95_ms: number | null;
  scene_objects_p50_ms: number | null;
  scene_objects_p95_ms: number | null;
};

export type MapFrameInfo = {
  kind: string;
  label: string;
  basemap_url: string | null;
  bounds: { x_min: number; x_max: number; y_min: number; y_max: number };
  default_view: { cx: number; cy: number; span_m: number };
  R_map_from_sensor: Mat3;
  t_map_from_sensor: Vec3;
  sensor_fov_yaw_rad: number;
  ground_z_offset_m: number;
  legend: Array<{ color: string; label: string }>;
};

export type ShowcaseTimeline = {
  schema_version: string;
  cache_key: string;
  session_key: string;
  mode: string;
  mode_label: string;
  background_mode: string;
  title: string;
  short_title: string;
  subtitle: string;
  is_synthetic: boolean;
  is_airborne: boolean;
  has_static_context: boolean;
  evidence_label: string;
  identity_status: string;
  config_schema_version: string;
  config_sha256: string;
  semantics_config_sha256: string;
  start_frame: number;
  total_frames: number;
  max_direct_age_frames: number;
  ground: GroundModelInfo | null;
  map_frame?: MapFrameInfo | null;
  summary: ShowcaseTimelineSummary;
  highlights: HighlightKeyframe[];
  compute_wall_s: number;
  extra_meta?: Record<string, unknown>;
  rows: ShowcaseTrackRow[];
};

export type EvidenceVideo = {
  id: string;
  title: string;
  description: string;
  evidence_label: string;
  size_mb: number;
  video_url: string;
  poster_url: string | null;
};

export type EvidenceChart = {
  id: string;
  title: string;
  description: string;
  url: string;
};

export type ShowcaseEvidencePayload = {
  schema_version: string;
  human_3d: {
    schema_version?: string;
    environment?: Record<string, unknown>;
    config_hashes?: Record<string, string>;
    synthetic_summary?: Record<string, number | string>;
    synthetic_gates?: Record<string, unknown>;
    synthetic_scenarios?: Array<Record<string, unknown>>;
    real_gates?: Record<string, unknown>;
    latency_summary?: {
      pooled_scene_objects_ms?: Record<string, number>;
      per_session_p95_ms?: Record<string, number>;
    };
    key_sessions_summary?: Record<string, Record<string, unknown>>;
    s1_empty_field_audit?: Record<string, unknown>;
    prefix_causality?: Record<string, unknown>;
  } | null;
  v9_imm_semantics: {
    schema_version?: string;
    config_sha256?: string;
    all_causal_audits_passed?: boolean;
    causal_audit_count?: number;
    m0_replay_mmap?: Record<string, unknown>;
    m1_synthetic_maneuver_ab?: Record<string, unknown>;
    static_multiview_comparison?: Record<string, unknown>;
    claims?: Record<string, unknown>;
  } | null;
  slam_wire_fusion: {
    slam_map_points?: number;
    causal_audit_summary?: Record<string, unknown>;
    sessions?: Record<string, Record<string, unknown>>;
  } | null;
  video_manifest: Array<Record<string, unknown>>;
  videos: EvidenceVideo[];
  charts: EvidenceChart[];
};

export const STATUS_META: Record<string, { label: string; short: string; color: string }> = {
  MEASURED_CURRENT: { label: '当前实测 (MEASURED)', short: '实测锁定', color: '#22c55e' },
  PREDICTED_RECENT: { label: '短期预测 (PREDICTED)', short: '短期外推', color: '#f59e0b' },
  LOST: { label: '失锁 (LOST · 已清空)', short: '失锁', color: '#ef4444' },
  NO_TARGET: { label: '无目标 (NO_TARGET)', short: '无目标', color: '#64748b' },
  TENTATIVE: { label: '待确认 (TENTATIVE)', short: '待确认', color: '#38bdf8' },
  BOOTSTRAP: { label: '背景学习 (BOOTSTRAP)', short: '背景学习', color: '#94a3b8' },
};

export const HUMAN_CLASS_LABEL: Record<string, string> = {
  pedestrian_runner: '行人/跑者',
  wire_holder: '持线人',
  UNKNOWN_MOVING: '未知移动',
};

export const WIRE_SEM_CLASS_LABEL: Record<string, string> = {
  thin_wire: '细线',
  wire_holder: '持线人',
  pedestrian_runner: '行人/跑者',
  goal_pole_frame: '球门/杆体',
  fence_wall_edge: '围栏/墙缘',
  foliage_branch: '树冠/枝叶',
  clutter_noise: '杂波噪声',
  UNKNOWN: '未知拒识',
};

export const LENGTH_DIAG_CN: Record<string, string> = {
  CONSISTENT: '长度一致',
  RADAR_PARTIAL_SCAN_SHORT: '局部漏扫 · 刚体保长',
  CLUTTER_OR_HOLDER_ELONGATION: '端杂点抑制 · 刚体保长',
  INITIAL_FULL_REVEAL_GROWTH: '初捕扫全收敛',
  LATE_FULL_REVEAL_GROWTH: '持续扫全修正',
  INITIAL_CLEAN_REFINEMENT: '初捕去噪收敛',
  COASTING_HOLD_LENGTH: '外推滑行 · 保长',
  INITIALIZING: '初捕建立中',
  LOST: '失锁',
  DISABLED: '未启用长度锁定',
};

export function applyMat3(R: Mat3, p: Vec3): Vec3 {
  return [
    R[0][0] * p[0] + R[0][1] * p[1] + R[0][2] * p[2],
    R[1][0] * p[0] + R[1][1] * p[1] + R[1][2] * p[2],
    R[2][0] * p[0] + R[2][1] * p[1] + R[2][2] * p[2],
  ];
}

export function applyMat3T(R: Mat3, p: Vec3): Vec3 {
  return [
    R[0][0] * p[0] + R[1][0] * p[1] + R[2][0] * p[2],
    R[0][1] * p[0] + R[1][1] * p[1] + R[2][1] * p[2],
    R[0][2] * p[0] + R[1][2] * p[1] + R[2][2] * p[2],
  ];
}

export function buildMovingObjectCorners3D(
  obj: MovingObjectItem,
  level: boolean,
  levelRotation: Mat3 | null,
): Vec3[] | undefined {
  const b3 = obj.bbox_3d_leveled;
  if (b3 && b3.center_m && b3.size_lwh_m) {
    const [cx, cy, cz] = b3.center_m;
    const hl = Math.max(0.15, b3.size_lwh_m[0]) * 0.5;
    const hw = Math.max(0.15, b3.size_lwh_m[1]) * 0.5;
    const hh = Math.max(0.15, b3.size_lwh_m[2]) * 0.5;
    const yaw = Number(b3.yaw_rad ?? obj.yaw_rad ?? 0);
    const cyaw = Math.cos(yaw), syaw = Math.sin(yaw);
    const local: Vec3[] = [
      [-hl, -hw, -hh], [hl, -hw, -hh], [hl, hw, -hh], [-hl, hw, -hh],
      [-hl, -hw, hh], [hl, -hw, hh], [hl, hw, hh], [-hl, hw, hh],
    ];
    return local.map(([lx, ly, lz]) => {
      const rx = lx * cyaw - ly * syaw;
      const ry = lx * syaw + ly * cyaw;
      const pLvl: Vec3 = [rx + cx, ry + cy, lz + cz];
      if (level) return pLvl;
      if (levelRotation) return applyMat3T(levelRotation, pLvl);
      return [rx + obj.center_m[0], ry + obj.center_m[1], lz + obj.center_m[2]];
    });
  }
  if (obj.bbox_min_m && obj.bbox_max_m) {
    const [x0, y0, z0] = obj.bbox_min_m;
    const [x1, y1, z1] = obj.bbox_max_m;
    const raw: Vec3[] = [
      [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
      [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
    ];
    return level && levelRotation ? raw.map(p => applyMat3(levelRotation, p)) : raw;
  }
  return undefined;
}

/** Sample parabolic catenary curve points between endpoints with sag along -upVector. */
export function sampleCatenaryCurve(
  seg: [Vec3, Vec3],
  sagM: number,
  upVec: Vec3 = [0, 0, 1],
  steps = 20,
): Vec3[] {
  const [a, b] = seg;
  const pts: Vec3[] = [];
  for (let i = 0; i <= steps; i++) {
    const t = i / steps;
    const drop = sagM * 4 * t * (1 - t);
    pts.push([
      a[0] + (b[0] - a[0]) * t - upVec[0] * drop,
      a[1] + (b[1] - a[1]) * t - upVec[1] * drop,
      a[2] + (b[2] - a[2]) * t - upVec[2] * drop,
    ]);
  }
  return pts;
}

/** Strictly causal lookup of per-frame state from sorted update rows (never reads frame > queryFrame). */
export function selectCausalRowFromTimeline(
  rows: ShowcaseTrackRow[],
  queryFrame: number,
  maxDirectAgeFrames: number,
): ShowcaseTrackRow | null {
  if (!rows.length) return null;
  let latest: ShowcaseTrackRow | null = null;
  let lastDirect: number | null = null;
  for (const r of rows) {
    if (r.frame > queryFrame) break;
    latest = r;
    if (r.status === 'MEASURED_CURRENT') lastDirect = r.frame;
  }
  if (!latest) {
    return {
      frame: queryFrame,
      query_frame: queryFrame,
      source_frame: null,
      status: 'NO_TARGET',
      is_causal: true,
      direct_age_frames: null,
      moving_objects: [],
      reason: 'NO_UPDATE_YET',
    };
  }
  const st = latest.status;
  if (st === 'BOOTSTRAP' || st === 'NO_TARGET' || st === 'TENTATIVE' || st === 'LOST') {
    return {
      ...latest,
      query_frame: queryFrame,
      source_frame: latest.frame,
      last_direct_frame: lastDirect,
      direct_age_frames: lastDirect == null ? null : queryFrame - lastDirect,
      is_causal: true,
    };
  }
  const age = lastDirect == null ? maxDirectAgeFrames + 1 : queryFrame - lastDirect;
  if (age > maxDirectAgeFrames) {
    return {
      ...latest,
      frame: queryFrame,
      query_frame: queryFrame,
      source_frame: latest.frame,
      status: 'LOST',
      transition: 'EXPIRED',
      last_direct_frame: lastDirect,
      direct_age_frames: age,
      measured_segment_m: null,
      predicted_segment_m: null,
      forecast_endpoints_m: null,
      forecast_multistep: null,
      box_corners: null,
      holder_candidates: [],
      reason: 'DIRECT_AGE_EXCEEDED',
      is_causal: true,
    };
  }
  return {
    ...latest,
    query_frame: queryFrame,
    source_frame: latest.frame,
    last_direct_frame: lastDirect,
    direct_age_frames: age,
    display_note: st === 'MEASURED_CURRENT' && queryFrame > latest.frame ? 'HELD_BETWEEN_UPDATES' : null,
    is_causal: true,
  };
}
