"""Wire detection configuration. Default file is `na70_core/wire/wire_default.yaml`.

Accepts JSON-that-is-YAML or standard YAML. Every detection/validation
threshold lives here; the code never hardcodes a numeric threshold outside
of the schema defaults.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from pathlib import Path


_DEFAULT_PATH = Path(__file__).resolve().parents[1] / "wire_default.yaml"
_PLAYGROUND_DEFAULT_PATH = Path(__file__).resolve().parents[1] / "wire_playground.yaml"
_AIRBORNE_DEFAULT_PATH = Path(__file__).resolve().parents[1] / "wire_airborne_200m.yaml"
SCHEMA_VERSION_CONFIG = "na70-wire-config-v1"
SCHEMA_VERSION_PLAYGROUND_CONFIG_V1 = "na70-wire-playground-config-v1"
SCHEMA_VERSION_PLAYGROUND_CONFIG_V2 = "na70-wire-playground-config-v2"
SCHEMA_VERSION_PLAYGROUND_CONFIG_V3 = "na70-wire-playground-config-v3"
SCHEMA_VERSION_PLAYGROUND_CONFIG_V4 = "na70-wire-playground-config-v4"
SCHEMA_VERSION_PLAYGROUND_CONFIG_V5 = "na70-wire-playground-config-v5"
SCHEMA_VERSION_PLAYGROUND_CONFIG_V6 = "na70-wire-playground-config-v6"
SCHEMA_VERSION_PLAYGROUND_CONFIG_V7 = "na70-wire-playground-config-v7"
SCHEMA_VERSION_PLAYGROUND_CONFIG_V8 = "na70-wire-playground-config-v8"
SCHEMA_VERSION_PLAYGROUND_CONFIG = "na70-wire-playground-config-v9"
SUPPORTED_PLAYGROUND_CONFIG_SCHEMAS = (
    SCHEMA_VERSION_PLAYGROUND_CONFIG_V1,
    SCHEMA_VERSION_PLAYGROUND_CONFIG_V2,
    SCHEMA_VERSION_PLAYGROUND_CONFIG_V3,
    SCHEMA_VERSION_PLAYGROUND_CONFIG_V4,
    SCHEMA_VERSION_PLAYGROUND_CONFIG_V5,
    SCHEMA_VERSION_PLAYGROUND_CONFIG_V6,
    SCHEMA_VERSION_PLAYGROUND_CONFIG_V7,
    SCHEMA_VERSION_PLAYGROUND_CONFIG_V8,
    SCHEMA_VERSION_PLAYGROUND_CONFIG,
)


@dataclass(frozen=True)
class FitConfig:
    thresh_m: float = 0.6
    max_iteration: int = 400
    min_points: int = 6
    fixed_seed: int = 7


@dataclass(frozen=True)
class ProposalConfig:
    # Manual ROI 默认由调用方显式给出完整 AABB；这里没有默认坐标。
    use_manual_roi: bool = True


@dataclass(frozen=True)
class ValidationConfig:
    # Finite-support gates (>= style semantics). Distances in metres.
    min_unique_packets: int = 4
    min_span_m: float = 1.0
    min_coverage_fraction: float = 0.25
    max_internal_gap_m: float = 50.0
    # Lateral spread of support points within a span bin. A wire's support is
    # a thin 1-D manifold; canopy or facade blobs show wide per-bin spread.
    max_bin_lateral_spread_m: float = 1.0
    # Sag amplitude above which the straight-line model must be rejected so a
    # curve model (P4 extension) is required instead of a silent acceptance.
    max_sag_m: float = 1.0
    # Sparse-support gate. A wire re-returns from many distinct positions per
    # accumulation; a handful of loosely-aligned points spread over tens of
    # metres (canopy tops, facade seams) fails this density test.
    min_span_for_density_check_m: float = 25.0
    min_support_density_per_m: float = 1.0
    max_rms_orthogonal_m: float = 0.5
    max_p95_orthogonal_m: float = 1.0
    max_window_age_s: float = 5.0
    span_bin_m: float = 1.0
    require_direction_known: bool = True


@dataclass(frozen=True)
class WireConfig:
    schema_version: str = SCHEMA_VERSION_CONFIG
    fit: FitConfig = field(default_factory=FitConfig)
    proposal: ProposalConfig = field(default_factory=ProposalConfig)
    validation: ValidationConfig = field(default_factory=ValidationConfig)

    def to_dict(self) -> dict:
        return asdict(self)


def _validate_nonnegative(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) \
            or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite non-negative number")


def _validate_positive(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) \
            or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite positive number")


def _validate_int(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _validate_bool(value, name):
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be boolean")


def _validate_fraction(value, name, *, allow_zero=True, allow_one=True):
    if isinstance(value, bool) or not isinstance(value, (int, float)) \
            or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    lo_ok = value >= 0.0 if allow_zero else value > 0.0
    hi_ok = value <= 1.0 if allow_one else value < 1.0
    if not (lo_ok and hi_ok):
        raise ValueError(f"{name} out of valid fraction range")


def _validate_pair(value, name, *, allow_negative=False):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{name} must be a 2-element sequence [lo, hi]")
    lo, hi = value
    for idx, item in enumerate((lo, hi)):
        if isinstance(item, bool) or not isinstance(item, (int, float)) \
                or not math.isfinite(item):
            raise ValueError(f"{name}[{idx}] must be a finite number")
        if not allow_negative and item < 0:
            raise ValueError(f"{name}[{idx}] must be non-negative")
    if lo >= hi:
        raise ValueError(f"{name} lower bound must be strictly less than upper bound")
    return (float(lo), float(hi))


def _merge_fit(base: FitConfig, override: dict | None) -> FitConfig:
    if override is None:
        return base
    return FitConfig(
        thresh_m=override.get("thresh_m", base.thresh_m),
        max_iteration=override.get("max_iteration", base.max_iteration),
        min_points=override.get("min_points", base.min_points),
        fixed_seed=override.get("fixed_seed", base.fixed_seed),
    )


def _merge_proposal(base: ProposalConfig, override: dict | None) -> ProposalConfig:
    if override is None:
        return base
    return ProposalConfig(use_manual_roi=override.get("use_manual_roi", base.use_manual_roi))


def _merge_validation(base: ValidationConfig, override: dict | None) -> ValidationConfig:
    if override is None:
        return base
    return ValidationConfig(**{name: override.get(name, getattr(base, name)) for name in ValidationConfig.__dataclass_fields__})


def validate_wire_config_dict(payload: dict) -> WireConfig:
    if not isinstance(payload, dict):
        raise ValueError("wire config must be a mapping")
    schema = payload.get("schema_version", SCHEMA_VERSION_CONFIG)
    if schema != SCHEMA_VERSION_CONFIG:
        raise ValueError(f"unsupported wire config schema {schema!r}")
    fit = _merge_fit(FitConfig(), payload.get("fit"))
    proposal = _merge_proposal(ProposalConfig(), payload.get("proposal"))
    validation = _merge_validation(ValidationConfig(), payload.get("validation"))
    _validate_positive(fit.thresh_m, "fit.thresh_m")
    _validate_int(fit.max_iteration, "fit.max_iteration", 1)
    _validate_int(fit.min_points, "fit.min_points", 2)
    _validate_int(fit.fixed_seed, "fit.fixed_seed", 0)
    _validate_int(validation.min_unique_packets, "validation.min_unique_packets", 1)
    _validate_positive(validation.min_span_m, "validation.min_span_m")
    if not 0 <= validation.min_coverage_fraction <= 1:
        raise ValueError("validation.min_coverage_fraction must be within [0,1]")
    _validate_positive(validation.max_internal_gap_m, "validation.max_internal_gap_m")
    _validate_positive(validation.max_bin_lateral_spread_m, "validation.max_bin_lateral_spread_m")
    _validate_positive(validation.max_sag_m, "validation.max_sag_m")
    _validate_positive(validation.min_span_for_density_check_m, "validation.min_span_for_density_check_m")
    _validate_positive(validation.min_support_density_per_m, "validation.min_support_density_per_m")
    _validate_positive(validation.max_rms_orthogonal_m, "validation.max_rms_orthogonal_m")
    _validate_positive(validation.max_p95_orthogonal_m, "validation.max_p95_orthogonal_m")
    _validate_positive(validation.max_window_age_s, "validation.max_window_age_s")
    _validate_positive(validation.span_bin_m, "validation.span_bin_m")
    if not isinstance(validation.require_direction_known, bool):
        raise ValueError("validation.require_direction_known must be boolean")
    return WireConfig(schema_version=schema, fit=fit, proposal=proposal, validation=validation)


def load_wire_config(path: Path | None = None) -> WireConfig:
    if path is None:
        return validate_wire_config_dict(json.loads(_DEFAULT_PATH.read_text("utf-8")))
    raw = Path(path).read_text("utf-8")
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        # Allow strict JSON only; YAML superset would silently change types.
        raise ValueError(f"wire config at {path} is not valid JSON-like YAML")
    return validate_wire_config_dict(payload)


DEFAULT_WIRE_CONFIG_PATH = _DEFAULT_PATH
DEFAULT_PLAYGROUND_WIRE_CONFIG_PATH = _PLAYGROUND_DEFAULT_PATH
DEFAULT_AIRBORNE_WIRE_CONFIG_PATH = _AIRBORNE_DEFAULT_PATH


@dataclass(frozen=True)
class PlaygroundBackgroundConfig:
    voxel_size_m: float = 0.28
    dilate_neighbors: int = 1
    bootstrap_frames: int = 50
    min_bootstrap_hits: int = 1
    min_range_m: float = 7.4
    max_range_m: float = 120.0
    online_static_cell_m: float = 0.30
    online_static_min_hits: int = 12
    online_static_min_span_frames: int = 10
    online_static_learn_max_speed_mps: float = 0.35
    unlocked_static_learn_enabled: bool = True
    unlocked_static_min_hits: int = 18
    unlocked_static_min_span_frames: int = 22
    moving_static_learn_enabled: bool = True
    include_online_static_in_adjacency: bool = True
    self_bootstrap_carve_enabled: bool = True
    carve_angle_bin_deg: float = 0.30
    carve_margin_m: float = 2.0
    carve_min_passes: int = 5
    carve_max_range_m: float = 85.0
    carve_min_ground_height_m: float = 0.40
    carve_rebuild_batch: int = 4
    corridor_protect_radius_m: float = 1.6
    corridor_protect_end_pad_m: float = 3.5
    corridor_protect_history: int = 16
    bg_adjacent_cell_m: float = 0.65
    far_bg_adjacent_range_m: float = 85.0
    far_bg_adjacent_xy_cell_m: float = 1.6
    far_bg_adjacent_z_cell_m: float = 0.55
    far_angular_bg_enabled: bool = True
    far_angular_bg_range_m: float = 90.0
    far_angular_bg_bin_deg: float = 0.65
    far_angular_bg_range_tol_m: float = 2.5
    far_angular_bg_dilate_bins: int = 1
    bootstrap_wire_exempt_enabled: bool = True
    bootstrap_wire_exempt_min_range_m: float = 15.0
    bootstrap_wire_exempt_min_height_m: float = 0.45
    bootstrap_wire_exempt_max_height_m: float = 2.60
    bootstrap_wire_exempt_max_range_m: float = 85.0
    bootstrap_wire_exempt_max_hit_ratio: float = 0.35
    bootstrap_wire_exempt_min_extent_m: float = 1.50
    bootstrap_wire_exempt_max_extent_m: float = 10.50
    bootstrap_wire_exempt_max_vspan_m: float = 0.40
    bootstrap_wire_exempt_min_linearity: float = 0.88
    bootstrap_wire_exempt_max_axis_structure_span_m: float = 11.50
    bootstrap_wire_exempt_shell_radius_m: float = 0.65
    bootstrap_wire_exempt_shell_vert_min_m: float = 0.35
    bootstrap_wire_exempt_shell_vert_max_m: float = 1.20
    max_background_voxels: int = 600_000
    max_online_cells: int = 120_000


@dataclass(frozen=True)
class PlaygroundGroundConfig:
    enabled: bool = True
    voxel_downsample_m: float = 0.50
    sample_limit: int = 12_000
    ransac_iterations: int = 300
    inlier_thresh_m: float = 0.15
    min_normal_z: float = 0.70
    min_inlier_count: int = 200
    min_inlier_ratio: float = 0.20
    max_median_residual_m: float = 0.12
    far_check_range_m: float = 60.0
    far_min_inlier_ratio: float = 0.35
    range_bounds_m: tuple[float, float] = (8.0, 95.0)
    profile_max_range_m: float = 120.0
    fixed_seed: int = 7
    soft_height_band_m: tuple[float, float] = (0.25, 3.8)
    ground_clearance_m: float = 0.25
    apply_ground_clearance_when_reliable: bool = True
    # S0.1 INS gravity-aligned Concentric Zone Model (CZM) terrain filter (airborne; off in ground baseline)
    czm_enabled: bool = False
    czm_ring_edges_m: tuple[float, ...] = (7.4, 40.0, 90.0, 160.0, 280.0)
    czm_sector_deg: float = 14.0
    czm_az_half_fov_deg: float = 35.0
    czm_min_zone_points: int = 12
    czm_seed_quantile: float = 0.25
    czm_inlier_thresh_m: float = 0.90
    czm_min_normal_z: float = 0.72
    czm_max_plane_rms_m: float = 0.75
    czm_min_horizontal_extent_m: float = 4.0
    czm_terrain_clearance_m: float = 1.60


@dataclass(frozen=True)
class PlaygroundWindowConfig:
    update_step_frames: int = 5
    init_frames: int = 10
    init_short_fallback_frames: int = 5
    relock_far_frames: int = 15
    relock_far_max_range_m: float = 95.0
    tentative_far_frames: int = 15
    static_far_short_fallback_frames: int = 10
    moving_frames: int = 5
    static_near_frames: int = 5
    static_mid_frames: int = 10
    static_mid_range_m: float = 45.0
    static_far_frames: int = 15
    static_far_range_m: float = 62.0
    moving_speed_thresh_mps: float = 0.35
    min_frames: int = 5
    max_frames: int = 15
    max_buffered_frames: int = 40
    nominal_fps: float = 10.0


@dataclass(frozen=True)
class PlaygroundProposalConfig:
    enable_hough: bool = True
    enable_pca: bool = True
    range_layers_m: tuple[tuple[float, float], ...] = (
        (7.4, 48.0),
        (38.0, 78.0),
        (68.0, 120.0),
    )
    hough_bin_deg: float = 0.35
    hough_threshold: int = 6
    hough_min_line_length_px: int = 5
    hough_max_line_gap_px: int = 4
    hough_dilate_kernel: int = 2
    hough_corridor_px: float = 2.0
    hough_max_proposals_per_layer: int = 16
    pca_cluster_radius_m: float = 1.80
    pca_balance_voxel_m: float = 0.25
    pca_min_points: int = 8
    pca_min_linearity: float = 0.78
    pca_min_extent_m: float = 2.5
    pca_max_proposals: int = 24
    max_vertical_cos: float = 0.55
    max_total_proposals: int = 40
    corridor_expand_m: float = 0.50
    axis_expand_half_len_m: float = 9.0
    far_bridge_enabled: bool = True
    far_bridge_min_range_m: float = 50.0
    far_bridge_max_range_m: float = 95.0
    far_bridge_max_gap_m: float = 4.8
    far_bridge_max_dz_m: float = 0.90
    far_bridge_min_frag_points: int = 3


@dataclass(frozen=True)
class PlaygroundRefineConfig:
    bin_size_m: float = 0.35
    min_occupied_bins: int = 4
    ransac_thresh_m: float = 0.28
    ransac_max_iteration: int = 300
    fixed_seed: int = 7
    corridor_radius_m: float = 0.42
    min_inlier_points: int = 8
    acquire_min_points: int = 14
    acquire_min_density_per_frame: float = 1.4
    catenary_enabled: bool = True
    catenary_min_sag_m: float = 0.08
    catenary_max_sag_m: float = 1.50
    catenary_min_rms_improvement_ratio: float = 0.85
    # S0.2 Two-stage catenary-aware recollection corridor (airborne; off in ground baseline)
    catenary_two_stage_enabled: bool = False
    catenary_recollect_lat_m: float = 0.65
    catenary_recollect_vert_m: float = 6.50
    catenary_curve_inlier_radius_m: float = 0.55
    catenary_min_trigger_sag_m: float = 0.15


@dataclass(frozen=True)
class PlaygroundHolderConfig:
    enabled: bool = True
    endpoint_region_m: float = 1.8
    link_radius_m: float = 0.45
    min_holder_points: int = 6
    min_vertical_span_m: float = 0.55
    density_ratio_thresh: float = 1.6
    holder_exclusion_radius_m: float = 0.65
    adaptive_exclusion_enabled: bool = True
    min_holder_exclusion_radius_m: float = 0.44
    dedup_holder_distance_m: float = 1.0
    body_radius_m: float = 0.38
    body_max_gap_m: float = 3.2
    allow_extrapolation: bool = False


@dataclass(frozen=True)
class PlaygroundSupportConfig:
    min_span_m: float = 1.8
    acquire_min_span_m: float = 3.2
    acquire_short_wire_min_span_m: float = 1.85
    acquire_short_wire_min_holder_span_m: float = 2.6
    acquire_short_wire_max_rms_m: float = 0.16
    acquire_short_wire_max_vspread_m: float = 0.28
    acquire_short_wire_clean_max_rms_m: float = 0.11
    acquire_short_wire_clean_min_linearity: float = 0.94
    acquire_short_wire_clean_min_coverage: float = 0.65
    far_acquire_range_m: float = 60.0
    far_acquire_short_wire_max_vspread_m: float = 0.42
    far_acquire_max_body_vertical_spread_m: float = 0.50
    min_occupied_bins: int = 4
    tracking_min_occupied_bins: int = 3
    min_unique_frames: int = 2
    span_bin_m: float = 0.50
    min_coverage_fraction: float = 0.30
    max_internal_gap_m: float = 3.5
    max_rms_orthogonal_m: float = 0.24
    max_rms_per_m: float = 0.003
    max_p95_orthogonal_m: float = 0.45
    max_bin_lateral_spread_m: float = 0.95
    max_sag_m: float = 1.0
    min_support_density_per_m: float = 1.2
    max_body_vertical_spread_m: float = 0.55
    acquire_max_body_vertical_spread_m: float = 0.44
    min_linearity: float = 0.85
    shell_inner_vert_m: float = 0.32
    shell_outer_vert_m: float = 1.15
    shell_horiz_radius_m: float = 0.65
    max_vertical_shell_ratio: float = 0.30
    tracking_shell_end_pad_m: float = 0.70
    tracking_shell_min_points: int = 4
    max_bg_adjacent_ratio: float = 0.45
    motion_smear_reject_enabled: bool = True
    motion_smear_min_dt_span_s: float = 0.35
    motion_smear_min_unique_frames: int = 3
    motion_smear_min_corr: float = 0.78
    motion_smear_min_speed_mps: float = 1.25
    motion_smear_max_speed_mps: float = 6.50
    motion_smear_max_detrended_span_m: float = 1.45
    motion_smear_max_span_ratio: float = 0.52


@dataclass(frozen=True)
class PlaygroundTrackingConfig:
    confirm_hits: int = 2
    max_direct_age_frames: int = 10
    alpha_pos: float = 0.65
    beta_vel: float = 0.25
    max_speed_mps: float = 3.5
    max_vertical_speed_mps: float = 0.45
    velocity_decay_per_miss: float = 0.15
    velocity_decay_grace_misses: int = 1
    far_coast_range_m: float = 60.0
    far_velocity_decay_grace_misses: int = 2
    local_corridor_radial_min_m: float = 0.90
    local_corridor_radial_per_m: float = 0.03
    local_corridor_vertical_m: float = 0.65
    local_corridor_end_pad_m: float = 2.5
    local_gate_growth_per_miss_m: float = 0.45
    max_assoc_center_jump_m: float = 3.5
    max_assoc_angle_deg: float = 22.0
    tracking_min_span_ratio: float = 0.32
    relock_corridor_search_enabled: bool = True
    relock_memory_frames: int = 100
    relock_gate_min_m: float = 3.0
    relock_gate_per_m: float = 0.06
    relock_growth_per_s: float = 1.2
    relock_max_jump_m: float = 12.0
    relock_min_direction_cos: float = 0.70
    relock_min_span_ratio: float = 0.45
    box_half_width_m: float = 0.15
    box_half_height_m: float = 0.15
    max_tracks: int = 8
    use_kalman_filter: bool = True
    kalman_process_accel_mps2: float = 0.35
    kalman_maneuver_sigma: float = 2.5
    length_lock_enabled: bool = True
    length_lock_confidence: float = 0.65
    length_consistent_tol_m: float = 0.50
    length_consistent_tol_ratio: float = 0.08
    length_end_anchor_tol_m: float = 0.90
    length_clean_rms_m: float = 0.11
    length_init_refine_ratio: float = 0.78
    length_locked_ema_alpha: float = 0.06
    length_unlock_grow_hits: int = 6
    length_late_grow_min_coverage: float = 0.55
    length_late_grow_min_bins: int = 8
    length_holder_anchor_weight: float = 0.35
    length_holder_upper_bound_enabled: bool = True
    length_holder_body_margin_m: float = 0.28
    length_downward_recal_hits: int = 8
    length_downward_recal_ema_alpha: float = 0.25
    tentative_partial_min_span_m: float = 5.0
    tentative_partial_extra_hits: int = 2
    use_imm_predictor: bool = True
    imm_static_vel_damp_rate: float = 8.0
    imm_cv_q_accel_mps2: float = 0.15
    imm_singer_alpha_inv_s: float = 2.8
    imm_singer_sigma_a_mps2: float = 2.4
    imm_max_omega_radps: float = 1.8
    imm_forecast_horizons_s: tuple[float, ...] = (0.2, 0.5, 1.0)
    imm_mahalanobis_gate_sigma: float = 4.5
    confidence_hits_tau: float = 3.0
    confidence_miss_decay: float = 0.22


@dataclass(frozen=True)
class PlaygroundDeskewConfig:
    enabled: bool = True
    window_frames: int = 10
    adaptive_window_enabled: bool = True
    packet_time_enabled: bool = True
    velocity_refine_enabled: bool = True
    velocity_refine_max_delta_mps: float = 0.45
    velocity_refine_min_rms_gain_m: float = 0.025
    velocity_refine_min_dt_span_s: float = 0.40
    far_range_m: float = 60.0
    far_slow_max_speed_mps: float = 1.20
    far_slow_window_frames: int = 14
    far_medium_max_speed_mps: float = 1.65
    far_medium_window_frames: int = 14
    far_medium_min_radial_speed_mps: float = -0.25
    receding_window_enabled: bool = True
    receding_min_radial_speed_mps: float = 0.40
    receding_min_range_m: float = 42.0
    receding_window_frames: int = 12
    sparse_expand_fallback_enabled: bool = True
    sparse_expand_window_frames: int = 14
    sparse_expand_min_range_m: float = 40.0
    fast_speed_mps: float = 1.90
    fast_window_frames: int = 8
    sprint_speed_mps: float = 2.60
    sprint_window_frames: int = 6
    far_min_window_frames: int = 8
    min_direct_hits: int = 2
    max_direct_age_frames: int = 10
    min_speed_mps: float = 0.35
    max_speed_mps: float = 3.5
    axial_vel_weight: float = 0.0
    max_window_span_s: float = 2.0
    dt_mismatch_tol_factor: float = 2.0
    corridor_pad_m: float = 0.50
    fallback_rms_margin_m: float = 0.035
    fallback_rms_ratio: float = 1.35
    min_raw_bins_for_rms_compare: int = 3
    fallback_min_span_ratio: float = 0.65
    coverage_gain_min_bins: int = 2
    coverage_gain_min_span_ratio: float = 1.25
    coverage_gain_max_rms_m: float = 0.18
    sharpening_rms_ratio: float = 0.72
    sharpening_max_rms_m: float = 0.12
    sharpening_min_span_m: float = 1.8
    sharpening_min_bins: int = 4
    min_vel_update_dt_s: float = 0.15
    holder_axial_deskew_enabled: bool = True
    holder_axial_min_speed_mps: float = 0.35
    holder_axial_max_speed_mps: float = 2.5
    holder_axial_min_hits: int = 2
    holder_axial_ema_alpha: float = 0.55
    holder_match_max_jump_m: float = 2.2
    rigid_rotation_deskew_enabled: bool = True
    rigid_rotation_min_omega_radps: float = 0.06
    rigid_rotation_max_omega_radps: float = 1.8
    secondary_tracks_deskew_enabled: bool = True


@dataclass(frozen=True)
class PlaygroundEgoMotionConfig:
    enabled: bool = True
    max_sync_error_s: float = 0.005
    max_pose_rms_m: float = 0.05


@dataclass(frozen=True)
class PlaygroundRadiometryConfig:
    enabled: bool = True
    r_ref_m: float = 30.0
    gamma_default: float = 0.35
    gamma_min: float = 0.0
    gamma_max: float = 2.0
    cos_min: float = 0.25
    ground_band_m: float = 0.25
    fit_min_range_m: float = 8.0
    fit_max_range_m: float = 95.0
    fit_range_bin_m: float = 5.0
    fit_min_points: int = 80
    fit_min_bins: int = 3
    fit_min_range_span_m: float = 15.0
    min_raw_intensity: float = 1.0


@dataclass(frozen=True)
class PlaygroundSemanticsConfig:
    enabled: bool = True
    fg_model_file: str = "fg_gbdt_v1.npz"
    scene_objects_fg_model_file: str = "fg_gbdt_v2.npz"
    feature_scales_m: tuple[float, float, float] = (0.5, 1.5, 3.0)
    unknown_conf_threshold: float = 0.45
    unknown_max_entropy: float = 0.78
    temporal_lambda: float = 0.72
    temporal_max_age_frames: int = 30
    candidate_score_weight: float = 0.45
    wire_min_prob_soft_gate: float = 0.10
    non_wire_hard_reject_prob: float = 0.88
    runner_tracking_enabled: bool = True
    runner_min_prob: float = 0.55
    runner_hijack_dist_m: float = 1.50
    runner_hijack_wire_prob_floor: float = 0.35
    runner_max_age_s: float = 1.5
    static_suppress_enabled: bool = True
    static_suppress_min_prob: float = 0.85
    static_suppress_ttl_frames: int = 15
    scene_objects_enabled: bool = True
    scene_objects_window_frames: int = 5
    scene_objects_min_range_m: float = 7.4
    scene_objects_max_range_m: float = 150.0
    scene_objects_min_ground_height_m: float = 0.15
    scene_objects_cluster_voxel_m: float = 0.38
    scene_objects_cluster_radius_m: float = 1.15
    scene_objects_near_cluster_radius_m: float = 0.64
    scene_objects_near_cluster_range_m: float = 28.0
    scene_objects_split_enabled: bool = True
    scene_objects_split_cell_m: float = 0.22
    scene_objects_split_min_span_m: float = 1.35
    scene_objects_split_min_peak_sep_m: float = 0.65
    scene_objects_split_max_cells: int = 2500
    scene_objects_accum_enabled: bool = True
    scene_objects_accum_window_frames: int = 15
    scene_objects_accum_max_points: int = 256
    scene_objects_deskew_enabled: bool = True
    scene_objects_min_cluster_points: int = 8
    scene_objects_max_clusters_per_frame: int = 32
    scene_objects_wire_exclude_radius_m: float = 1.00
    scene_objects_holder_link_radius_m: float = 1.80
    scene_objects_holder_min_points: int = 5
    scene_objects_holder_endpoint_protect_m: float = 0.65
    scene_objects_confirm_hits: int = 2
    scene_objects_near_track_confirm_hits: int = 3
    scene_objects_max_tracks: int = 36
    scene_objects_max_assoc_dist_m: float = 3.20
    scene_objects_coast_reassoc_bonus_m: float = 1.25
    scene_objects_max_age_s: float = 1.50
    scene_objects_reassoc_max_age_s: float = 2.30
    scene_objects_max_speed_mps: float = 12.0
    scene_objects_moving_speed_mps: float = 0.45
    scene_objects_moving_min_disp_m: float = 1.10
    scene_objects_static_suppress_prob: float = 0.72
    scene_objects_max_moving_bg_adj: float = 0.55
    scene_objects_ped_max_xy_span_m: float = 2.40
    scene_objects_ped_max_height_m: float = 2.65
    scene_objects_ped_min_height_m: float = 0.48
    scene_objects_ped_clipped_min_height_m: float = 0.26
    scene_objects_ped_max_volume_m3: float = 4.20
    scene_objects_human_confirm_prob: float = 0.50
    scene_objects_human_hold_prob: float = 0.28
    scene_objects_pause_hold_s: float = 4.50
    scene_objects_far_range_m: float = 65.0
    scene_objects_far_window_frames: int = 10
    scene_objects_far_min_cluster_points: int = 5
    scene_objects_far_cluster_radius_m: float = 1.35
    scene_objects_far_bg_range_m: float = 85.0
    scene_objects_far_reassoc_max_age_s: float = 3.00


@dataclass(frozen=True)
class PlaygroundAirborneConfig:
    """Airborne 200 m+ intra-frame deskew, multi-wire avoidance, and BIT health thresholds.

    Optional section on ``PlaygroundWireConfig``: omitted from ``wire_playground.yaml`` so
    ground playground configs keep bit-exact identical ``to_dict()`` and ``sha256()``.
    """

    # Intra-frame packet-level SE(3) deskew & 200 Hz INS pose buffer
    intra_frame_deskew_enabled: bool = True
    pose_buffer_max_samples: int = 2000
    pose_buffer_max_interp_gap_s: float = 0.025
    intra_frame_max_offset_span_s: float = 0.20

    # Multi-wire concurrent discovery & 3D cylindrical empty-air lateral shell gate
    multi_wire_discovery_enabled: bool = True
    multi_wire_exclude_radius_m: float = 1.55
    multi_wire_discovery_interval_updates: int = 4
    lateral_shell_check_enabled: bool = True
    lateral_shell_inner_m: float = 1.05
    lateral_shell_outer_m: float = 2.75
    lateral_shell_vert_m: float = 1.60
    max_lateral_shell_ratio: float = 0.35

    # Multi-wire catenary avoidance advisory thresholds
    avoidance_enabled: bool = True
    safety_margin_m: float = 15.0
    min_closing_speed_mps: float = 0.50
    catenary_samples: int = 65
    include_tentative_tracks: bool = True
    advisory_range_m: float = 285.0
    advisory_ttc_s: float = 12.0
    caution_clearance_m: float = 165.0
    caution_ttc_s: float = 5.5
    warning_clearance_m: float = 95.0
    warning_ttc_s: float = 3.2
    # S0.3 3D trajectory CPA / TCPA & safe flyover thresholds
    cpa_horizon_s: float = 15.0
    cpa_turn_min_omega_radps: float = 0.03
    cpa_turn_samples: int = 45
    flyover_safe_margin_m: float = 10.0
    flyover_min_vertical_clearance_m: float = 20.0

    # Causal airborne BIT health & fail-safe degradation monitor
    health_monitor_enabled: bool = True
    require_verified_ego_pose: bool = True
    max_frame_gap_s: float = 0.35
    stream_dropout_s: float = 0.60
    max_time_jump_s: float = 1.00
    near_clutter_range_m: float = 15.0
    near_clutter_degraded_points: int = 600
    near_clutter_unobservable_points: int = 1800
    near_clutter_unobservable_ratio: float = 0.65
    recovery_healthy_frames: int = 2


_GROUND_CZM_OPTIONAL_FIELDS = (
    "czm_enabled",
    "czm_ring_edges_m",
    "czm_sector_deg",
    "czm_az_half_fov_deg",
    "czm_min_zone_points",
    "czm_seed_quantile",
    "czm_inlier_thresh_m",
    "czm_min_normal_z",
    "czm_max_plane_rms_m",
    "czm_min_horizontal_extent_m",
    "czm_terrain_clearance_m",
)
_GROUND_CZM_DEFAULTS = PlaygroundGroundConfig()

_REFINE_TWO_STAGE_OPTIONAL_FIELDS = (
    "catenary_two_stage_enabled",
    "catenary_recollect_lat_m",
    "catenary_recollect_vert_m",
    "catenary_curve_inlier_radius_m",
    "catenary_min_trigger_sag_m",
)
_REFINE_TWO_STAGE_DEFAULTS = PlaygroundRefineConfig()


@dataclass(frozen=True)
class PlaygroundWireConfig:
    schema_version: str = SCHEMA_VERSION_PLAYGROUND_CONFIG
    background: PlaygroundBackgroundConfig = field(default_factory=PlaygroundBackgroundConfig)
    ground: PlaygroundGroundConfig = field(default_factory=PlaygroundGroundConfig)
    window: PlaygroundWindowConfig = field(default_factory=PlaygroundWindowConfig)
    proposal: PlaygroundProposalConfig = field(default_factory=PlaygroundProposalConfig)
    refine: PlaygroundRefineConfig = field(default_factory=PlaygroundRefineConfig)
    holder_separation: PlaygroundHolderConfig = field(default_factory=PlaygroundHolderConfig)
    support: PlaygroundSupportConfig = field(default_factory=PlaygroundSupportConfig)
    tracking: PlaygroundTrackingConfig = field(default_factory=PlaygroundTrackingConfig)
    deskew: PlaygroundDeskewConfig = field(default_factory=PlaygroundDeskewConfig)
    ego_motion: PlaygroundEgoMotionConfig = field(default_factory=PlaygroundEgoMotionConfig)
    radiometry: PlaygroundRadiometryConfig = field(default_factory=PlaygroundRadiometryConfig)
    semantics: PlaygroundSemanticsConfig = field(default_factory=PlaygroundSemanticsConfig)
    airborne: PlaygroundAirborneConfig | None = None

    @property
    def effective_airborne(self) -> PlaygroundAirborneConfig:
        return self.airborne if self.airborne is not None else PlaygroundAirborneConfig()

    def to_dict(self) -> dict:
        data = asdict(self)
        data["ground"]["range_bounds_m"] = list(self.ground.range_bounds_m)
        data["ground"]["soft_height_band_m"] = list(self.ground.soft_height_band_m)
        data["ground"]["czm_ring_edges_m"] = [float(v) for v in self.ground.czm_ring_edges_m]
        if (
            not self.ground.czm_enabled
            and all(
                getattr(self.ground, f) == getattr(_GROUND_CZM_DEFAULTS, f)
                for f in _GROUND_CZM_OPTIONAL_FIELDS
            )
        ):
            for f in _GROUND_CZM_OPTIONAL_FIELDS:
                data["ground"].pop(f, None)
        if (
            not self.refine.catenary_two_stage_enabled
            and all(
                getattr(self.refine, f) == getattr(_REFINE_TWO_STAGE_DEFAULTS, f)
                for f in _REFINE_TWO_STAGE_OPTIONAL_FIELDS
            )
        ):
            for f in _REFINE_TWO_STAGE_OPTIONAL_FIELDS:
                data["refine"].pop(f, None)
        data["proposal"]["range_layers_m"] = [list(pair) for pair in self.proposal.range_layers_m]
        data["tracking"]["imm_forecast_horizons_s"] = [float(h) for h in self.tracking.imm_forecast_horizons_s]
        data["semantics"]["feature_scales_m"] = [float(s) for s in self.semantics.feature_scales_m]
        if self.airborne is None:
            data.pop("airborne", None)
        return data

    def sha256(self) -> str:
        raw = json.dumps(self.to_dict(), sort_keys=True, allow_nan=False).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()


def _merge_section(cls, base, override, section_name: str):
    if override is None:
        return base
    if not isinstance(override, dict):
        raise ValueError(f"{section_name} must be a mapping")
    allowed = set(cls.__dataclass_fields__)
    unknown = set(override) - allowed
    if unknown:
        raise ValueError(f"{section_name} contains unknown fields: {sorted(unknown)}")
    return cls(**{name: override.get(name, getattr(base, name)) for name in cls.__dataclass_fields__})


def validate_playground_wire_config_dict(payload: dict) -> PlaygroundWireConfig:
    if not isinstance(payload, dict):
        raise ValueError("playground wire config must be a mapping")
    allowed_top = {
        "schema_version", "background", "ground", "window", "proposal",
        "refine", "holder_separation", "support", "tracking", "deskew",
        "ego_motion", "radiometry", "semantics", "airborne",
    }
    unknown_top = set(payload) - allowed_top
    if unknown_top:
        raise ValueError(f"playground wire config has unknown sections: {sorted(unknown_top)}")
    schema = payload.get("schema_version", SCHEMA_VERSION_PLAYGROUND_CONFIG)
    if schema not in SUPPORTED_PLAYGROUND_CONFIG_SCHEMAS:
        raise ValueError(f"unsupported playground wire config schema {schema!r}")

    bg = _merge_section(PlaygroundBackgroundConfig, PlaygroundBackgroundConfig(), payload.get("background"), "background")
    grd_raw = _merge_section(PlaygroundGroundConfig, PlaygroundGroundConfig(), payload.get("ground"), "ground")
    win = _merge_section(PlaygroundWindowConfig, PlaygroundWindowConfig(), payload.get("window"), "window")
    prop_raw = _merge_section(PlaygroundProposalConfig, PlaygroundProposalConfig(), payload.get("proposal"), "proposal")
    ref = _merge_section(PlaygroundRefineConfig, PlaygroundRefineConfig(), payload.get("refine"), "refine")
    hld = _merge_section(PlaygroundHolderConfig, PlaygroundHolderConfig(), payload.get("holder_separation"), "holder_separation")
    sup = _merge_section(PlaygroundSupportConfig, PlaygroundSupportConfig(), payload.get("support"), "support")
    trk = _merge_section(PlaygroundTrackingConfig, PlaygroundTrackingConfig(), payload.get("tracking"), "tracking")
    dsk = _merge_section(PlaygroundDeskewConfig, PlaygroundDeskewConfig(), payload.get("deskew"), "deskew")
    ego = _merge_section(PlaygroundEgoMotionConfig, PlaygroundEgoMotionConfig(), payload.get("ego_motion"), "ego_motion")
    rad = _merge_section(PlaygroundRadiometryConfig, PlaygroundRadiometryConfig(), payload.get("radiometry"), "radiometry")
    sem_default = PlaygroundSemanticsConfig(enabled=(schema == SCHEMA_VERSION_PLAYGROUND_CONFIG))
    sem = _merge_section(PlaygroundSemanticsConfig, sem_default, payload.get("semantics"), "semantics")

    # Background validation
    _validate_positive(bg.voxel_size_m, "background.voxel_size_m")
    _validate_int(bg.dilate_neighbors, "background.dilate_neighbors", 0)
    if bg.dilate_neighbors > 2:
        raise ValueError("background.dilate_neighbors must be <= 2")
    _validate_int(bg.bootstrap_frames, "background.bootstrap_frames", 1)
    _validate_int(bg.min_bootstrap_hits, "background.min_bootstrap_hits", 1)
    _validate_nonnegative(bg.min_range_m, "background.min_range_m")
    _validate_positive(bg.max_range_m, "background.max_range_m")
    if bg.min_range_m >= bg.max_range_m:
        raise ValueError("background.min_range_m must be < background.max_range_m")
    _validate_positive(bg.online_static_cell_m, "background.online_static_cell_m")
    _validate_int(bg.online_static_min_hits, "background.online_static_min_hits", 1)
    _validate_int(bg.online_static_min_span_frames, "background.online_static_min_span_frames", 0)
    _validate_nonnegative(bg.online_static_learn_max_speed_mps, "background.online_static_learn_max_speed_mps")
    _validate_bool(bg.unlocked_static_learn_enabled, "background.unlocked_static_learn_enabled")
    _validate_int(bg.unlocked_static_min_hits, "background.unlocked_static_min_hits", 1)
    _validate_int(bg.unlocked_static_min_span_frames, "background.unlocked_static_min_span_frames", 0)
    _validate_bool(bg.moving_static_learn_enabled, "background.moving_static_learn_enabled")
    _validate_bool(bg.include_online_static_in_adjacency, "background.include_online_static_in_adjacency")
    _validate_bool(bg.self_bootstrap_carve_enabled, "background.self_bootstrap_carve_enabled")
    _validate_positive(bg.carve_angle_bin_deg, "background.carve_angle_bin_deg")
    _validate_positive(bg.carve_margin_m, "background.carve_margin_m")
    _validate_int(bg.carve_min_passes, "background.carve_min_passes", 1)
    _validate_positive(bg.carve_max_range_m, "background.carve_max_range_m")
    _validate_nonnegative(bg.carve_min_ground_height_m, "background.carve_min_ground_height_m")
    _validate_int(bg.carve_rebuild_batch, "background.carve_rebuild_batch", 1)
    _validate_positive(bg.corridor_protect_radius_m, "background.corridor_protect_radius_m")
    _validate_nonnegative(bg.corridor_protect_end_pad_m, "background.corridor_protect_end_pad_m")
    _validate_int(bg.corridor_protect_history, "background.corridor_protect_history", 1)
    _validate_positive(bg.bg_adjacent_cell_m, "background.bg_adjacent_cell_m")
    _validate_positive(bg.far_bg_adjacent_range_m, "background.far_bg_adjacent_range_m")
    _validate_positive(bg.far_bg_adjacent_xy_cell_m, "background.far_bg_adjacent_xy_cell_m")
    _validate_positive(bg.far_bg_adjacent_z_cell_m, "background.far_bg_adjacent_z_cell_m")
    _validate_bool(bg.far_angular_bg_enabled, "background.far_angular_bg_enabled")
    _validate_positive(bg.far_angular_bg_range_m, "background.far_angular_bg_range_m")
    _validate_positive(bg.far_angular_bg_bin_deg, "background.far_angular_bg_bin_deg")
    _validate_positive(bg.far_angular_bg_range_tol_m, "background.far_angular_bg_range_tol_m")
    _validate_int(bg.far_angular_bg_dilate_bins, "background.far_angular_bg_dilate_bins", 0)
    if bg.far_angular_bg_dilate_bins > 3:
        raise ValueError("background.far_angular_bg_dilate_bins must be <= 3")
    _validate_bool(bg.bootstrap_wire_exempt_enabled, "background.bootstrap_wire_exempt_enabled")
    _validate_nonnegative(bg.bootstrap_wire_exempt_min_range_m, "background.bootstrap_wire_exempt_min_range_m")
    _validate_nonnegative(bg.bootstrap_wire_exempt_min_height_m, "background.bootstrap_wire_exempt_min_height_m")
    _validate_positive(bg.bootstrap_wire_exempt_max_height_m, "background.bootstrap_wire_exempt_max_height_m")
    if bg.bootstrap_wire_exempt_max_height_m <= bg.bootstrap_wire_exempt_min_height_m:
        raise ValueError("background.bootstrap_wire_exempt_max_height_m must be > bootstrap_wire_exempt_min_height_m")
    _validate_positive(bg.bootstrap_wire_exempt_max_range_m, "background.bootstrap_wire_exempt_max_range_m")
    if bg.bootstrap_wire_exempt_max_range_m <= bg.bootstrap_wire_exempt_min_range_m:
        raise ValueError("background.bootstrap_wire_exempt_max_range_m must be > bootstrap_wire_exempt_min_range_m")
    _validate_fraction(bg.bootstrap_wire_exempt_max_hit_ratio, "background.bootstrap_wire_exempt_max_hit_ratio", allow_zero=False, allow_one=True)
    _validate_positive(bg.bootstrap_wire_exempt_min_extent_m, "background.bootstrap_wire_exempt_min_extent_m")
    _validate_positive(bg.bootstrap_wire_exempt_max_extent_m, "background.bootstrap_wire_exempt_max_extent_m")
    if bg.bootstrap_wire_exempt_max_extent_m <= bg.bootstrap_wire_exempt_min_extent_m:
        raise ValueError("background.bootstrap_wire_exempt_max_extent_m must be > bootstrap_wire_exempt_min_extent_m")
    _validate_positive(bg.bootstrap_wire_exempt_max_vspan_m, "background.bootstrap_wire_exempt_max_vspan_m")
    _validate_fraction(bg.bootstrap_wire_exempt_min_linearity, "background.bootstrap_wire_exempt_min_linearity", allow_zero=False, allow_one=True)
    _validate_positive(bg.bootstrap_wire_exempt_max_axis_structure_span_m, "background.bootstrap_wire_exempt_max_axis_structure_span_m")
    _validate_positive(bg.bootstrap_wire_exempt_shell_radius_m, "background.bootstrap_wire_exempt_shell_radius_m")
    _validate_positive(bg.bootstrap_wire_exempt_shell_vert_min_m, "background.bootstrap_wire_exempt_shell_vert_min_m")
    _validate_positive(bg.bootstrap_wire_exempt_shell_vert_max_m, "background.bootstrap_wire_exempt_shell_vert_max_m")
    if bg.bootstrap_wire_exempt_shell_vert_max_m <= bg.bootstrap_wire_exempt_shell_vert_min_m:
        raise ValueError("background.bootstrap_wire_exempt_shell_vert_max_m must be > bootstrap_wire_exempt_shell_vert_min_m")
    _validate_int(bg.max_background_voxels, "background.max_background_voxels", 100)
    _validate_int(bg.max_online_cells, "background.max_online_cells", 100)

    # Ground validation
    _validate_bool(grd_raw.enabled, "ground.enabled")
    _validate_positive(grd_raw.voxel_downsample_m, "ground.voxel_downsample_m")
    _validate_int(grd_raw.sample_limit, "ground.sample_limit", 10)
    _validate_int(grd_raw.ransac_iterations, "ground.ransac_iterations", 10)
    _validate_positive(grd_raw.inlier_thresh_m, "ground.inlier_thresh_m")
    _validate_fraction(grd_raw.min_normal_z, "ground.min_normal_z", allow_zero=False)
    _validate_int(grd_raw.min_inlier_count, "ground.min_inlier_count", 3)
    _validate_fraction(grd_raw.min_inlier_ratio, "ground.min_inlier_ratio", allow_zero=False)
    _validate_positive(grd_raw.max_median_residual_m, "ground.max_median_residual_m")
    _validate_positive(grd_raw.far_check_range_m, "ground.far_check_range_m")
    _validate_fraction(grd_raw.far_min_inlier_ratio, "ground.far_min_inlier_ratio", allow_zero=True)
    range_bounds = _validate_pair(grd_raw.range_bounds_m, "ground.range_bounds_m", allow_negative=False)
    _validate_positive(grd_raw.profile_max_range_m, "ground.profile_max_range_m")
    if grd_raw.profile_max_range_m < range_bounds[1]:
        raise ValueError("ground.profile_max_range_m must be >= ground.range_bounds_m[1]")
    _validate_int(grd_raw.fixed_seed, "ground.fixed_seed", 0)
    soft_band = _validate_pair(grd_raw.soft_height_band_m, "ground.soft_height_band_m", allow_negative=True)
    _validate_nonnegative(grd_raw.ground_clearance_m, "ground.ground_clearance_m")
    _validate_bool(grd_raw.apply_ground_clearance_when_reliable, "ground.apply_ground_clearance_when_reliable")
    _validate_bool(grd_raw.czm_enabled, "ground.czm_enabled")
    if not isinstance(grd_raw.czm_ring_edges_m, (list, tuple)) or len(grd_raw.czm_ring_edges_m) < 2:
        raise ValueError("ground.czm_ring_edges_m must be a sequence of >= 2 strictly increasing ring edges")
    czm_edges = tuple(float(v) for v in grd_raw.czm_ring_edges_m)
    for ei, ev in enumerate(czm_edges):
        _validate_nonnegative(ev, f"ground.czm_ring_edges_m[{ei}]")
        if ei > 0 and ev <= czm_edges[ei - 1]:
            raise ValueError("ground.czm_ring_edges_m must be strictly increasing")
    _validate_positive(grd_raw.czm_sector_deg, "ground.czm_sector_deg")
    _validate_positive(grd_raw.czm_az_half_fov_deg, "ground.czm_az_half_fov_deg")
    if grd_raw.czm_az_half_fov_deg > 180.0:
        raise ValueError("ground.czm_az_half_fov_deg must be <= 180")
    _validate_int(grd_raw.czm_min_zone_points, "ground.czm_min_zone_points", 3)
    _validate_fraction(grd_raw.czm_seed_quantile, "ground.czm_seed_quantile", allow_zero=False, allow_one=True)
    _validate_positive(grd_raw.czm_inlier_thresh_m, "ground.czm_inlier_thresh_m")
    _validate_fraction(grd_raw.czm_min_normal_z, "ground.czm_min_normal_z", allow_zero=False, allow_one=True)
    _validate_positive(grd_raw.czm_max_plane_rms_m, "ground.czm_max_plane_rms_m")
    _validate_positive(grd_raw.czm_min_horizontal_extent_m, "ground.czm_min_horizontal_extent_m")
    _validate_nonnegative(grd_raw.czm_terrain_clearance_m, "ground.czm_terrain_clearance_m")
    grd = PlaygroundGroundConfig(
        **{
            **asdict(grd_raw),
            "range_bounds_m": range_bounds,
            "soft_height_band_m": soft_band,
            "czm_ring_edges_m": czm_edges,
        }
    )

    # Window validation
    _validate_int(win.update_step_frames, "window.update_step_frames", 1)
    _validate_int(win.init_frames, "window.init_frames", 1)
    _validate_int(win.init_short_fallback_frames, "window.init_short_fallback_frames", 0)
    if win.init_short_fallback_frames > win.max_buffered_frames:
        raise ValueError("window.init_short_fallback_frames must be <= window.max_buffered_frames")
    _validate_int(win.relock_far_frames, "window.relock_far_frames", 1)
    _validate_positive(win.relock_far_max_range_m, "window.relock_far_max_range_m")
    _validate_int(win.tentative_far_frames, "window.tentative_far_frames", 0)
    _validate_int(win.static_far_short_fallback_frames, "window.static_far_short_fallback_frames", 0)
    win_override = payload.get("window") or {}
    if "relock_far_frames" in win_override and win.relock_far_frames > win.max_buffered_frames:
        raise ValueError("window.relock_far_frames must be <= window.max_buffered_frames")
    if "tentative_far_frames" in win_override and win.tentative_far_frames > win.max_buffered_frames:
        raise ValueError("window.tentative_far_frames must be <= window.max_buffered_frames")
    if "static_far_short_fallback_frames" in win_override and win.static_far_short_fallback_frames > win.max_buffered_frames:
        raise ValueError("window.static_far_short_fallback_frames must be <= window.max_buffered_frames")
    if (
        win.relock_far_frames > win.max_buffered_frames
        or win.tentative_far_frames > win.max_buffered_frames
        or win.static_far_short_fallback_frames > win.max_buffered_frames
    ):
        win = PlaygroundWindowConfig(
            **{
                **asdict(win),
                "relock_far_frames": min(win.relock_far_frames, win.max_buffered_frames),
                "tentative_far_frames": min(win.tentative_far_frames, win.max_buffered_frames),
                "static_far_short_fallback_frames": min(win.static_far_short_fallback_frames, win.max_buffered_frames),
            }
        )
    _validate_int(win.moving_frames, "window.moving_frames", 1)
    _validate_int(win.static_near_frames, "window.static_near_frames", 1)
    _validate_int(win.static_mid_frames, "window.static_mid_frames", 1)
    _validate_positive(win.static_mid_range_m, "window.static_mid_range_m")
    _validate_int(win.static_far_frames, "window.static_far_frames", 1)
    _validate_positive(win.static_far_range_m, "window.static_far_range_m")
    _validate_nonnegative(win.moving_speed_thresh_mps, "window.moving_speed_thresh_mps")
    _validate_int(win.min_frames, "window.min_frames", 1)
    _validate_int(win.max_frames, "window.max_frames", win.min_frames)
    _validate_int(win.max_buffered_frames, "window.max_buffered_frames", win.max_frames)
    _validate_positive(win.nominal_fps, "window.nominal_fps")

    # Proposal validation
    _validate_bool(prop_raw.enable_hough, "proposal.enable_hough")
    _validate_bool(prop_raw.enable_pca, "proposal.enable_pca")
    if not (prop_raw.enable_hough or prop_raw.enable_pca):
        raise ValueError("at least one proposal generator (hough or pca) must be enabled")
    if not isinstance(prop_raw.range_layers_m, (list, tuple)) or not prop_raw.range_layers_m:
        raise ValueError("proposal.range_layers_m must be a non-empty list of [lo, hi] pairs")
    layers = tuple(
        _validate_pair(pair, f"proposal.range_layers_m[{idx}]", allow_negative=False)
        for idx, pair in enumerate(prop_raw.range_layers_m)
    )
    _validate_positive(prop_raw.hough_bin_deg, "proposal.hough_bin_deg")
    _validate_int(prop_raw.hough_threshold, "proposal.hough_threshold", 1)
    _validate_int(prop_raw.hough_min_line_length_px, "proposal.hough_min_line_length_px", 1)
    _validate_int(prop_raw.hough_max_line_gap_px, "proposal.hough_max_line_gap_px", 0)
    _validate_int(prop_raw.hough_dilate_kernel, "proposal.hough_dilate_kernel", 0)
    _validate_positive(prop_raw.hough_corridor_px, "proposal.hough_corridor_px")
    _validate_int(prop_raw.hough_max_proposals_per_layer, "proposal.hough_max_proposals_per_layer", 1)
    _validate_positive(prop_raw.pca_cluster_radius_m, "proposal.pca_cluster_radius_m")
    _validate_nonnegative(prop_raw.pca_balance_voxel_m, "proposal.pca_balance_voxel_m")
    _validate_int(prop_raw.pca_min_points, "proposal.pca_min_points", 3)
    _validate_fraction(prop_raw.pca_min_linearity, "proposal.pca_min_linearity", allow_zero=False)
    _validate_positive(prop_raw.pca_min_extent_m, "proposal.pca_min_extent_m")
    _validate_int(prop_raw.pca_max_proposals, "proposal.pca_max_proposals", 1)
    _validate_fraction(prop_raw.max_vertical_cos, "proposal.max_vertical_cos", allow_zero=False)
    _validate_int(prop_raw.max_total_proposals, "proposal.max_total_proposals", 1)
    _validate_positive(prop_raw.corridor_expand_m, "proposal.corridor_expand_m")
    _validate_positive(prop_raw.axis_expand_half_len_m, "proposal.axis_expand_half_len_m")
    _validate_bool(prop_raw.far_bridge_enabled, "proposal.far_bridge_enabled")
    _validate_nonnegative(prop_raw.far_bridge_min_range_m, "proposal.far_bridge_min_range_m")
    _validate_positive(prop_raw.far_bridge_max_range_m, "proposal.far_bridge_max_range_m")
    if prop_raw.far_bridge_max_range_m <= prop_raw.far_bridge_min_range_m:
        raise ValueError("proposal.far_bridge_max_range_m must be > far_bridge_min_range_m")
    _validate_positive(prop_raw.far_bridge_max_gap_m, "proposal.far_bridge_max_gap_m")
    _validate_positive(prop_raw.far_bridge_max_dz_m, "proposal.far_bridge_max_dz_m")
    _validate_int(prop_raw.far_bridge_min_frag_points, "proposal.far_bridge_min_frag_points", 2)
    prop = PlaygroundProposalConfig(**{**asdict(prop_raw), "range_layers_m": layers})

    # Refine validation
    _validate_positive(ref.bin_size_m, "refine.bin_size_m")
    _validate_int(ref.min_occupied_bins, "refine.min_occupied_bins", 2)
    _validate_positive(ref.ransac_thresh_m, "refine.ransac_thresh_m")
    _validate_int(ref.ransac_max_iteration, "refine.ransac_max_iteration", 10)
    _validate_int(ref.fixed_seed, "refine.fixed_seed", 0)
    _validate_positive(ref.corridor_radius_m, "refine.corridor_radius_m")
    _validate_int(ref.min_inlier_points, "refine.min_inlier_points", 3)
    _validate_int(ref.acquire_min_points, "refine.acquire_min_points", ref.min_inlier_points)
    _validate_nonnegative(ref.acquire_min_density_per_frame, "refine.acquire_min_density_per_frame")
    _validate_bool(ref.catenary_enabled, "refine.catenary_enabled")
    _validate_nonnegative(ref.catenary_min_sag_m, "refine.catenary_min_sag_m")
    _validate_positive(ref.catenary_max_sag_m, "refine.catenary_max_sag_m")
    if ref.catenary_max_sag_m <= ref.catenary_min_sag_m:
        raise ValueError("refine.catenary_max_sag_m must be > catenary_min_sag_m")
    _validate_fraction(ref.catenary_min_rms_improvement_ratio, "refine.catenary_min_rms_improvement_ratio", allow_zero=False, allow_one=True)
    _validate_bool(ref.catenary_two_stage_enabled, "refine.catenary_two_stage_enabled")
    _validate_positive(ref.catenary_recollect_lat_m, "refine.catenary_recollect_lat_m")
    _validate_positive(ref.catenary_recollect_vert_m, "refine.catenary_recollect_vert_m")
    _validate_positive(ref.catenary_curve_inlier_radius_m, "refine.catenary_curve_inlier_radius_m")
    _validate_nonnegative(ref.catenary_min_trigger_sag_m, "refine.catenary_min_trigger_sag_m")

    # Holder separation validation
    _validate_bool(hld.enabled, "holder_separation.enabled")
    _validate_positive(hld.endpoint_region_m, "holder_separation.endpoint_region_m")
    _validate_positive(hld.link_radius_m, "holder_separation.link_radius_m")
    _validate_int(hld.min_holder_points, "holder_separation.min_holder_points", 2)
    _validate_positive(hld.min_vertical_span_m, "holder_separation.min_vertical_span_m")
    _validate_positive(hld.density_ratio_thresh, "holder_separation.density_ratio_thresh")
    _validate_positive(hld.holder_exclusion_radius_m, "holder_separation.holder_exclusion_radius_m")
    _validate_bool(hld.adaptive_exclusion_enabled, "holder_separation.adaptive_exclusion_enabled")
    _validate_positive(hld.min_holder_exclusion_radius_m, "holder_separation.min_holder_exclusion_radius_m")
    _validate_nonnegative(hld.dedup_holder_distance_m, "holder_separation.dedup_holder_distance_m")
    hld_override = payload.get("holder_separation") or {}
    if "min_holder_exclusion_radius_m" in hld_override and hld.min_holder_exclusion_radius_m > hld.holder_exclusion_radius_m:
        raise ValueError("holder_separation.min_holder_exclusion_radius_m must be <= holder_exclusion_radius_m")
    if hld.min_holder_exclusion_radius_m > hld.holder_exclusion_radius_m:
        hld = PlaygroundHolderConfig(**{**asdict(hld), "min_holder_exclusion_radius_m": hld.holder_exclusion_radius_m})
    _validate_positive(hld.body_radius_m, "holder_separation.body_radius_m")
    _validate_positive(hld.body_max_gap_m, "holder_separation.body_max_gap_m")
    _validate_bool(hld.allow_extrapolation, "holder_separation.allow_extrapolation")

    # Support validation
    _validate_positive(sup.min_span_m, "support.min_span_m")
    _validate_positive(sup.acquire_min_span_m, "support.acquire_min_span_m")
    if sup.acquire_min_span_m < sup.min_span_m:
        raise ValueError("support.acquire_min_span_m must be >= support.min_span_m")
    _validate_positive(sup.acquire_short_wire_min_span_m, "support.acquire_short_wire_min_span_m")
    sup_override = payload.get("support") or {}
    if "acquire_short_wire_min_span_m" in sup_override and (
        sup.acquire_short_wire_min_span_m < sup.min_span_m
        or sup.acquire_short_wire_min_span_m > sup.acquire_min_span_m
    ):
        raise ValueError("support.acquire_short_wire_min_span_m must be within [min_span_m, acquire_min_span_m]")
    clamped_short = min(sup.acquire_min_span_m, max(sup.min_span_m, sup.acquire_short_wire_min_span_m))
    if clamped_short != sup.acquire_short_wire_min_span_m:
        sup = PlaygroundSupportConfig(**{**asdict(sup), "acquire_short_wire_min_span_m": clamped_short})
    _validate_positive(sup.acquire_short_wire_min_holder_span_m, "support.acquire_short_wire_min_holder_span_m")
    _validate_positive(sup.acquire_short_wire_max_rms_m, "support.acquire_short_wire_max_rms_m")
    _validate_positive(sup.acquire_short_wire_max_vspread_m, "support.acquire_short_wire_max_vspread_m")
    _validate_positive(sup.acquire_short_wire_clean_max_rms_m, "support.acquire_short_wire_clean_max_rms_m")
    _validate_fraction(sup.acquire_short_wire_clean_min_linearity, "support.acquire_short_wire_clean_min_linearity", allow_zero=False)
    _validate_fraction(sup.acquire_short_wire_clean_min_coverage, "support.acquire_short_wire_clean_min_coverage", allow_zero=False)
    _validate_positive(sup.far_acquire_range_m, "support.far_acquire_range_m")
    _validate_positive(sup.far_acquire_short_wire_max_vspread_m, "support.far_acquire_short_wire_max_vspread_m")
    _validate_positive(sup.far_acquire_max_body_vertical_spread_m, "support.far_acquire_max_body_vertical_spread_m")
    _validate_int(sup.min_occupied_bins, "support.min_occupied_bins", 2)
    _validate_int(sup.tracking_min_occupied_bins, "support.tracking_min_occupied_bins", 2)
    _validate_int(sup.min_unique_frames, "support.min_unique_frames", 1)
    _validate_positive(sup.span_bin_m, "support.span_bin_m")
    _validate_fraction(sup.min_coverage_fraction, "support.min_coverage_fraction", allow_zero=False)
    _validate_positive(sup.max_internal_gap_m, "support.max_internal_gap_m")
    _validate_positive(sup.max_rms_orthogonal_m, "support.max_rms_orthogonal_m")
    _validate_nonnegative(sup.max_rms_per_m, "support.max_rms_per_m")
    _validate_positive(sup.max_p95_orthogonal_m, "support.max_p95_orthogonal_m")
    _validate_positive(sup.max_bin_lateral_spread_m, "support.max_bin_lateral_spread_m")
    _validate_positive(sup.max_sag_m, "support.max_sag_m")
    _validate_positive(sup.min_support_density_per_m, "support.min_support_density_per_m")
    _validate_positive(sup.max_body_vertical_spread_m, "support.max_body_vertical_spread_m")
    _validate_positive(sup.acquire_max_body_vertical_spread_m, "support.acquire_max_body_vertical_spread_m")
    _validate_fraction(sup.min_linearity, "support.min_linearity", allow_zero=False)
    _validate_positive(sup.shell_inner_vert_m, "support.shell_inner_vert_m")
    _validate_positive(sup.shell_outer_vert_m, "support.shell_outer_vert_m")
    if sup.shell_outer_vert_m <= sup.shell_inner_vert_m:
        raise ValueError("support.shell_outer_vert_m must be > support.shell_inner_vert_m")
    _validate_positive(sup.shell_horiz_radius_m, "support.shell_horiz_radius_m")
    _validate_nonnegative(sup.max_vertical_shell_ratio, "support.max_vertical_shell_ratio")
    _validate_nonnegative(sup.tracking_shell_end_pad_m, "support.tracking_shell_end_pad_m")
    _validate_int(sup.tracking_shell_min_points, "support.tracking_shell_min_points", 1)
    _validate_fraction(sup.max_bg_adjacent_ratio, "support.max_bg_adjacent_ratio", allow_zero=True)
    _validate_bool(sup.motion_smear_reject_enabled, "support.motion_smear_reject_enabled")
    _validate_nonnegative(sup.motion_smear_min_dt_span_s, "support.motion_smear_min_dt_span_s")
    _validate_int(sup.motion_smear_min_unique_frames, "support.motion_smear_min_unique_frames", 2)
    _validate_fraction(sup.motion_smear_min_corr, "support.motion_smear_min_corr", allow_zero=False, allow_one=True)
    _validate_positive(sup.motion_smear_min_speed_mps, "support.motion_smear_min_speed_mps")
    _validate_positive(sup.motion_smear_max_speed_mps, "support.motion_smear_max_speed_mps")
    if sup.motion_smear_max_speed_mps <= sup.motion_smear_min_speed_mps:
        raise ValueError("support.motion_smear_max_speed_mps must be > support.motion_smear_min_speed_mps")
    _validate_positive(sup.motion_smear_max_detrended_span_m, "support.motion_smear_max_detrended_span_m")
    _validate_fraction(sup.motion_smear_max_span_ratio, "support.motion_smear_max_span_ratio", allow_zero=False, allow_one=True)

    # Tracking validation
    _validate_int(trk.confirm_hits, "tracking.confirm_hits", 1)
    _validate_int(trk.max_direct_age_frames, "tracking.max_direct_age_frames", 1)
    _validate_fraction(trk.alpha_pos, "tracking.alpha_pos", allow_zero=False)
    _validate_fraction(trk.beta_vel, "tracking.beta_vel", allow_zero=True)
    _validate_positive(trk.max_speed_mps, "tracking.max_speed_mps")
    _validate_nonnegative(trk.max_vertical_speed_mps, "tracking.max_vertical_speed_mps")
    _validate_fraction(trk.velocity_decay_per_miss, "tracking.velocity_decay_per_miss", allow_zero=True)
    _validate_int(trk.velocity_decay_grace_misses, "tracking.velocity_decay_grace_misses", 0)
    _validate_positive(trk.far_coast_range_m, "tracking.far_coast_range_m")
    _validate_int(trk.far_velocity_decay_grace_misses, "tracking.far_velocity_decay_grace_misses", 0)
    _validate_positive(trk.local_corridor_radial_min_m, "tracking.local_corridor_radial_min_m")
    _validate_nonnegative(trk.local_corridor_radial_per_m, "tracking.local_corridor_radial_per_m")
    _validate_positive(trk.local_corridor_vertical_m, "tracking.local_corridor_vertical_m")
    _validate_nonnegative(trk.local_corridor_end_pad_m, "tracking.local_corridor_end_pad_m")
    _validate_nonnegative(trk.local_gate_growth_per_miss_m, "tracking.local_gate_growth_per_miss_m")
    _validate_positive(trk.max_assoc_center_jump_m, "tracking.max_assoc_center_jump_m")
    _validate_positive(trk.max_assoc_angle_deg, "tracking.max_assoc_angle_deg")
    if trk.max_assoc_angle_deg > 90.0:
        raise ValueError("tracking.max_assoc_angle_deg must be <= 90")
    _validate_fraction(trk.tracking_min_span_ratio, "tracking.tracking_min_span_ratio", allow_zero=False)
    _validate_bool(trk.relock_corridor_search_enabled, "tracking.relock_corridor_search_enabled")
    _validate_int(trk.relock_memory_frames, "tracking.relock_memory_frames", 0)
    _validate_positive(trk.relock_gate_min_m, "tracking.relock_gate_min_m")
    _validate_nonnegative(trk.relock_gate_per_m, "tracking.relock_gate_per_m")
    _validate_nonnegative(trk.relock_growth_per_s, "tracking.relock_growth_per_s")
    _validate_positive(trk.relock_max_jump_m, "tracking.relock_max_jump_m")
    _validate_fraction(trk.relock_min_direction_cos, "tracking.relock_min_direction_cos", allow_zero=False)
    _validate_fraction(trk.relock_min_span_ratio, "tracking.relock_min_span_ratio", allow_zero=False)
    _validate_positive(trk.box_half_width_m, "tracking.box_half_width_m")
    _validate_positive(trk.box_half_height_m, "tracking.box_half_height_m")
    _validate_int(trk.max_tracks, "tracking.max_tracks", 1)
    _validate_bool(trk.use_kalman_filter, "tracking.use_kalman_filter")
    _validate_positive(trk.kalman_process_accel_mps2, "tracking.kalman_process_accel_mps2")
    _validate_positive(trk.kalman_maneuver_sigma, "tracking.kalman_maneuver_sigma")
    _validate_bool(trk.length_lock_enabled, "tracking.length_lock_enabled")
    _validate_fraction(trk.length_lock_confidence, "tracking.length_lock_confidence", allow_zero=False, allow_one=True)
    _validate_positive(trk.length_consistent_tol_m, "tracking.length_consistent_tol_m")
    _validate_fraction(trk.length_consistent_tol_ratio, "tracking.length_consistent_tol_ratio", allow_zero=True, allow_one=False)
    _validate_positive(trk.length_end_anchor_tol_m, "tracking.length_end_anchor_tol_m")
    _validate_positive(trk.length_clean_rms_m, "tracking.length_clean_rms_m")
    _validate_fraction(trk.length_init_refine_ratio, "tracking.length_init_refine_ratio", allow_zero=False, allow_one=True)
    _validate_fraction(trk.length_locked_ema_alpha, "tracking.length_locked_ema_alpha", allow_zero=True, allow_one=False)
    _validate_int(trk.length_unlock_grow_hits, "tracking.length_unlock_grow_hits", 1)
    _validate_fraction(trk.length_late_grow_min_coverage, "tracking.length_late_grow_min_coverage", allow_zero=False, allow_one=True)
    _validate_int(trk.length_late_grow_min_bins, "tracking.length_late_grow_min_bins", 1)
    _validate_fraction(trk.length_holder_anchor_weight, "tracking.length_holder_anchor_weight", allow_zero=True, allow_one=True)
    _validate_bool(trk.length_holder_upper_bound_enabled, "tracking.length_holder_upper_bound_enabled")
    _validate_nonnegative(trk.length_holder_body_margin_m, "tracking.length_holder_body_margin_m")
    _validate_int(trk.length_downward_recal_hits, "tracking.length_downward_recal_hits", 2)
    _validate_fraction(trk.length_downward_recal_ema_alpha, "tracking.length_downward_recal_ema_alpha", allow_zero=False, allow_one=True)
    _validate_nonnegative(trk.tentative_partial_min_span_m, "tracking.tentative_partial_min_span_m")
    _validate_int(trk.tentative_partial_extra_hits, "tracking.tentative_partial_extra_hits", 0)
    _validate_bool(trk.use_imm_predictor, "tracking.use_imm_predictor")
    _validate_positive(trk.imm_static_vel_damp_rate, "tracking.imm_static_vel_damp_rate")
    _validate_positive(trk.imm_cv_q_accel_mps2, "tracking.imm_cv_q_accel_mps2")
    _validate_positive(trk.imm_singer_alpha_inv_s, "tracking.imm_singer_alpha_inv_s")
    _validate_positive(trk.imm_singer_sigma_a_mps2, "tracking.imm_singer_sigma_a_mps2")
    _validate_positive(trk.imm_max_omega_radps, "tracking.imm_max_omega_radps")
    if not isinstance(trk.imm_forecast_horizons_s, (list, tuple)) or len(trk.imm_forecast_horizons_s) == 0:
        raise ValueError("tracking.imm_forecast_horizons_s must be a non-empty sequence of positive numbers")
    imm_horizons = tuple(float(h) for h in trk.imm_forecast_horizons_s)
    for hi_idx, h_val in enumerate(imm_horizons):
        _validate_positive(h_val, f"tracking.imm_forecast_horizons_s[{hi_idx}]")
    _validate_positive(trk.imm_mahalanobis_gate_sigma, "tracking.imm_mahalanobis_gate_sigma")
    trk = PlaygroundTrackingConfig(**{**asdict(trk), "imm_forecast_horizons_s": imm_horizons})
    _validate_positive(trk.confidence_hits_tau, "tracking.confidence_hits_tau")
    _validate_nonnegative(trk.confidence_miss_decay, "tracking.confidence_miss_decay")

    # Deskew validation
    _validate_bool(dsk.enabled, "deskew.enabled")
    _validate_int(dsk.window_frames, "deskew.window_frames", 2)
    if dsk.window_frames > win.max_buffered_frames:
        raise ValueError("deskew.window_frames must be <= window.max_buffered_frames")
    _validate_bool(dsk.adaptive_window_enabled, "deskew.adaptive_window_enabled")
    _validate_bool(dsk.packet_time_enabled, "deskew.packet_time_enabled")
    _validate_bool(dsk.velocity_refine_enabled, "deskew.velocity_refine_enabled")
    _validate_nonnegative(dsk.velocity_refine_max_delta_mps, "deskew.velocity_refine_max_delta_mps")
    _validate_nonnegative(dsk.velocity_refine_min_rms_gain_m, "deskew.velocity_refine_min_rms_gain_m")
    _validate_positive(dsk.velocity_refine_min_dt_span_s, "deskew.velocity_refine_min_dt_span_s")
    _validate_positive(dsk.far_range_m, "deskew.far_range_m")
    _validate_positive(dsk.far_slow_max_speed_mps, "deskew.far_slow_max_speed_mps")
    _validate_int(dsk.far_slow_window_frames, "deskew.far_slow_window_frames", 2)
    if dsk.far_slow_window_frames > win.max_buffered_frames:
        raise ValueError("deskew.far_slow_window_frames must be <= window.max_buffered_frames")
    _validate_positive(dsk.far_medium_max_speed_mps, "deskew.far_medium_max_speed_mps")
    _validate_int(dsk.far_medium_window_frames, "deskew.far_medium_window_frames", 2)
    if (
        isinstance(dsk.far_medium_min_radial_speed_mps, bool)
        or not isinstance(dsk.far_medium_min_radial_speed_mps, (int, float))
        or not math.isfinite(dsk.far_medium_min_radial_speed_mps)
    ):
        raise ValueError("deskew.far_medium_min_radial_speed_mps must be a finite number")
    _validate_bool(dsk.receding_window_enabled, "deskew.receding_window_enabled")
    _validate_nonnegative(dsk.receding_min_radial_speed_mps, "deskew.receding_min_radial_speed_mps")
    _validate_positive(dsk.receding_min_range_m, "deskew.receding_min_range_m")
    _validate_int(dsk.receding_window_frames, "deskew.receding_window_frames", 2)
    _validate_bool(dsk.sparse_expand_fallback_enabled, "deskew.sparse_expand_fallback_enabled")
    _validate_int(dsk.sparse_expand_window_frames, "deskew.sparse_expand_window_frames", 2)
    _validate_positive(dsk.sparse_expand_min_range_m, "deskew.sparse_expand_min_range_m")
    dsk_override = payload.get("deskew") or {}
    for w_field in ("far_medium_window_frames", "receding_window_frames", "sparse_expand_window_frames"):
        w_val = getattr(dsk, w_field)
        if w_field in dsk_override and w_val > win.max_buffered_frames:
            raise ValueError(f"deskew.{w_field} must be <= window.max_buffered_frames")
    _validate_positive(dsk.fast_speed_mps, "deskew.fast_speed_mps")
    _validate_int(dsk.fast_window_frames, "deskew.fast_window_frames", 2)
    if dsk.fast_window_frames > win.max_buffered_frames:
        raise ValueError("deskew.fast_window_frames must be <= window.max_buffered_frames")
    _validate_positive(dsk.sprint_speed_mps, "deskew.sprint_speed_mps")
    _validate_int(dsk.sprint_window_frames, "deskew.sprint_window_frames", 2)
    if dsk.sprint_window_frames > win.max_buffered_frames:
        raise ValueError("deskew.sprint_window_frames must be <= window.max_buffered_frames")
    _validate_int(dsk.far_min_window_frames, "deskew.far_min_window_frames", 2)
    if dsk.far_min_window_frames > win.max_buffered_frames:
        raise ValueError("deskew.far_min_window_frames must be <= window.max_buffered_frames")
    _validate_int(dsk.min_direct_hits, "deskew.min_direct_hits", 1)
    _validate_int(dsk.max_direct_age_frames, "deskew.max_direct_age_frames", 0)
    _validate_nonnegative(dsk.min_speed_mps, "deskew.min_speed_mps")
    _validate_positive(dsk.max_speed_mps, "deskew.max_speed_mps")
    if dsk.max_speed_mps <= dsk.min_speed_mps:
        raise ValueError("deskew.max_speed_mps must be > deskew.min_speed_mps")
    if dsk.adaptive_window_enabled:
        if dsk.fast_speed_mps >= dsk.sprint_speed_mps:
            raise ValueError("deskew.fast_speed_mps must be < deskew.sprint_speed_mps")
        if dsk.far_slow_max_speed_mps > dsk.fast_speed_mps:
            raise ValueError("deskew.far_slow_max_speed_mps must be <= deskew.fast_speed_mps")
        if "far_medium_max_speed_mps" in dsk_override and dsk.far_medium_max_speed_mps > dsk.fast_speed_mps:
            raise ValueError("deskew.far_medium_max_speed_mps must be <= deskew.fast_speed_mps")
    clamped_dsk_updates = {}
    if dsk.far_medium_window_frames > win.max_buffered_frames:
        clamped_dsk_updates["far_medium_window_frames"] = win.max_buffered_frames
    if dsk.receding_window_frames > win.max_buffered_frames:
        clamped_dsk_updates["receding_window_frames"] = win.max_buffered_frames
    if dsk.sparse_expand_window_frames > win.max_buffered_frames:
        clamped_dsk_updates["sparse_expand_window_frames"] = win.max_buffered_frames
    if dsk.adaptive_window_enabled and dsk.far_medium_max_speed_mps > dsk.fast_speed_mps:
        clamped_dsk_updates["far_medium_max_speed_mps"] = dsk.fast_speed_mps
    if clamped_dsk_updates:
        dsk = PlaygroundDeskewConfig(**{**asdict(dsk), **clamped_dsk_updates})
    _validate_fraction(dsk.axial_vel_weight, "deskew.axial_vel_weight", allow_zero=True, allow_one=True)
    if dsk.axial_vel_weight > 0.25:
        raise ValueError("deskew.axial_vel_weight must be <= 0.25 to prevent un-damped axial aperture jitter")
    _validate_positive(dsk.max_window_span_s, "deskew.max_window_span_s")
    _validate_positive(dsk.dt_mismatch_tol_factor, "deskew.dt_mismatch_tol_factor")
    if dsk.dt_mismatch_tol_factor < 1.0:
        raise ValueError("deskew.dt_mismatch_tol_factor must be >= 1.0")
    _validate_nonnegative(dsk.corridor_pad_m, "deskew.corridor_pad_m")
    _validate_nonnegative(dsk.fallback_rms_margin_m, "deskew.fallback_rms_margin_m")
    _validate_positive(dsk.fallback_rms_ratio, "deskew.fallback_rms_ratio")
    if dsk.fallback_rms_ratio < 1.0:
        raise ValueError("deskew.fallback_rms_ratio must be >= 1.0")
    _validate_int(dsk.min_raw_bins_for_rms_compare, "deskew.min_raw_bins_for_rms_compare", 1)
    _validate_fraction(dsk.fallback_min_span_ratio, "deskew.fallback_min_span_ratio", allow_zero=False, allow_one=True)
    _validate_int(dsk.coverage_gain_min_bins, "deskew.coverage_gain_min_bins", 1)
    _validate_positive(dsk.coverage_gain_min_span_ratio, "deskew.coverage_gain_min_span_ratio")
    if dsk.coverage_gain_min_span_ratio < 1.0:
        raise ValueError("deskew.coverage_gain_min_span_ratio must be >= 1.0")
    _validate_positive(dsk.coverage_gain_max_rms_m, "deskew.coverage_gain_max_rms_m")
    _validate_fraction(dsk.sharpening_rms_ratio, "deskew.sharpening_rms_ratio", allow_zero=False, allow_one=True)
    _validate_positive(dsk.sharpening_max_rms_m, "deskew.sharpening_max_rms_m")
    _validate_positive(dsk.sharpening_min_span_m, "deskew.sharpening_min_span_m")
    _validate_int(dsk.sharpening_min_bins, "deskew.sharpening_min_bins", 1)
    _validate_positive(dsk.min_vel_update_dt_s, "deskew.min_vel_update_dt_s")
    _validate_bool(dsk.holder_axial_deskew_enabled, "deskew.holder_axial_deskew_enabled")
    _validate_nonnegative(dsk.holder_axial_min_speed_mps, "deskew.holder_axial_min_speed_mps")
    _validate_positive(dsk.holder_axial_max_speed_mps, "deskew.holder_axial_max_speed_mps")
    if dsk.holder_axial_max_speed_mps <= dsk.holder_axial_min_speed_mps:
        raise ValueError("deskew.holder_axial_max_speed_mps must be > deskew.holder_axial_min_speed_mps")
    _validate_int(dsk.holder_axial_min_hits, "deskew.holder_axial_min_hits", 1)
    _validate_fraction(dsk.holder_axial_ema_alpha, "deskew.holder_axial_ema_alpha", allow_zero=False, allow_one=True)
    _validate_positive(dsk.holder_match_max_jump_m, "deskew.holder_match_max_jump_m")
    _validate_bool(dsk.rigid_rotation_deskew_enabled, "deskew.rigid_rotation_deskew_enabled")
    _validate_nonnegative(dsk.rigid_rotation_min_omega_radps, "deskew.rigid_rotation_min_omega_radps")
    _validate_positive(dsk.rigid_rotation_max_omega_radps, "deskew.rigid_rotation_max_omega_radps")
    _validate_bool(dsk.secondary_tracks_deskew_enabled, "deskew.secondary_tracks_deskew_enabled")

    _validate_bool(ego.enabled, "ego_motion.enabled")
    _validate_positive(ego.max_sync_error_s, "ego_motion.max_sync_error_s")
    _validate_positive(ego.max_pose_rms_m, "ego_motion.max_pose_rms_m")

    _validate_bool(rad.enabled, "radiometry.enabled")
    _validate_positive(rad.r_ref_m, "radiometry.r_ref_m")
    _validate_nonnegative(rad.gamma_min, "radiometry.gamma_min")
    _validate_nonnegative(rad.gamma_max, "radiometry.gamma_max")
    if rad.gamma_max < rad.gamma_min:
        raise ValueError("radiometry.gamma_max must be >= radiometry.gamma_min")
    _validate_nonnegative(rad.gamma_default, "radiometry.gamma_default")
    if not (rad.gamma_min <= rad.gamma_default <= rad.gamma_max):
        raise ValueError("radiometry.gamma_default must be within [gamma_min, gamma_max]")
    _validate_fraction(rad.cos_min, "radiometry.cos_min", allow_zero=False, allow_one=True)
    _validate_positive(rad.ground_band_m, "radiometry.ground_band_m")
    _validate_nonnegative(rad.fit_min_range_m, "radiometry.fit_min_range_m")
    _validate_positive(rad.fit_max_range_m, "radiometry.fit_max_range_m")
    if rad.fit_min_range_m >= rad.fit_max_range_m:
        raise ValueError("radiometry.fit_min_range_m must be < radiometry.fit_max_range_m")
    _validate_positive(rad.fit_range_bin_m, "radiometry.fit_range_bin_m")
    _validate_int(rad.fit_min_points, "radiometry.fit_min_points", 3)
    _validate_int(rad.fit_min_bins, "radiometry.fit_min_bins", 2)
    _validate_positive(rad.fit_min_range_span_m, "radiometry.fit_min_range_span_m")
    _validate_nonnegative(rad.min_raw_intensity, "radiometry.min_raw_intensity")

    # Semantics validation
    _validate_bool(sem.enabled, "semantics.enabled")
    if not isinstance(sem.fg_model_file, str) or not sem.fg_model_file.strip():
        raise ValueError("semantics.fg_model_file must be a non-empty string")
    if not isinstance(sem.scene_objects_fg_model_file, str) or not sem.scene_objects_fg_model_file.strip():
        raise ValueError("semantics.scene_objects_fg_model_file must be a non-empty string")
    if not isinstance(sem.feature_scales_m, (list, tuple)) or len(sem.feature_scales_m) != 3:
        raise ValueError("semantics.feature_scales_m must be a 3-element positive sequence")
    sem_scales = tuple(float(s) for s in sem.feature_scales_m)
    for si, sv in enumerate(sem_scales):
        _validate_positive(sv, f"semantics.feature_scales_m[{si}]")
    _validate_fraction(sem.unknown_conf_threshold, "semantics.unknown_conf_threshold", allow_zero=True, allow_one=True)
    _validate_fraction(sem.unknown_max_entropy, "semantics.unknown_max_entropy", allow_zero=False, allow_one=True)
    _validate_fraction(sem.temporal_lambda, "semantics.temporal_lambda", allow_zero=True, allow_one=True)
    _validate_int(sem.temporal_max_age_frames, "semantics.temporal_max_age_frames", 1)
    _validate_fraction(sem.candidate_score_weight, "semantics.candidate_score_weight", allow_zero=True, allow_one=True)
    _validate_fraction(sem.wire_min_prob_soft_gate, "semantics.wire_min_prob_soft_gate", allow_zero=True, allow_one=True)
    _validate_fraction(sem.non_wire_hard_reject_prob, "semantics.non_wire_hard_reject_prob", allow_zero=False, allow_one=True)
    _validate_bool(sem.runner_tracking_enabled, "semantics.runner_tracking_enabled")
    _validate_fraction(sem.runner_min_prob, "semantics.runner_min_prob", allow_zero=False, allow_one=True)
    _validate_positive(sem.runner_hijack_dist_m, "semantics.runner_hijack_dist_m")
    _validate_fraction(sem.runner_hijack_wire_prob_floor, "semantics.runner_hijack_wire_prob_floor", allow_zero=True, allow_one=True)
    _validate_positive(sem.runner_max_age_s, "semantics.runner_max_age_s")
    _validate_bool(sem.static_suppress_enabled, "semantics.static_suppress_enabled")
    _validate_fraction(sem.static_suppress_min_prob, "semantics.static_suppress_min_prob", allow_zero=False, allow_one=True)
    _validate_int(sem.static_suppress_ttl_frames, "semantics.static_suppress_ttl_frames", 1)
    _validate_bool(sem.scene_objects_enabled, "semantics.scene_objects_enabled")
    _validate_int(sem.scene_objects_window_frames, "semantics.scene_objects_window_frames", 1)
    sem_override = payload.get("semantics") or {}
    if "scene_objects_window_frames" in sem_override and sem.scene_objects_window_frames > win.max_buffered_frames:
        raise ValueError("semantics.scene_objects_window_frames must be <= window.max_buffered_frames")
    scene_win_clamped = min(sem.scene_objects_window_frames, win.max_buffered_frames)
    _validate_nonnegative(sem.scene_objects_min_range_m, "semantics.scene_objects_min_range_m")
    _validate_positive(sem.scene_objects_max_range_m, "semantics.scene_objects_max_range_m")
    if sem.scene_objects_min_range_m >= sem.scene_objects_max_range_m:
        raise ValueError("semantics.scene_objects_min_range_m must be < semantics.scene_objects_max_range_m")
    _validate_nonnegative(sem.scene_objects_min_ground_height_m, "semantics.scene_objects_min_ground_height_m")
    _validate_positive(sem.scene_objects_cluster_voxel_m, "semantics.scene_objects_cluster_voxel_m")
    _validate_positive(sem.scene_objects_cluster_radius_m, "semantics.scene_objects_cluster_radius_m")
    _validate_positive(sem.scene_objects_near_cluster_radius_m, "semantics.scene_objects_near_cluster_radius_m")
    _validate_positive(sem.scene_objects_near_cluster_range_m, "semantics.scene_objects_near_cluster_range_m")
    _validate_bool(sem.scene_objects_split_enabled, "semantics.scene_objects_split_enabled")
    _validate_positive(sem.scene_objects_split_cell_m, "semantics.scene_objects_split_cell_m")
    _validate_positive(sem.scene_objects_split_min_span_m, "semantics.scene_objects_split_min_span_m")
    _validate_positive(sem.scene_objects_split_min_peak_sep_m, "semantics.scene_objects_split_min_peak_sep_m")
    _validate_int(sem.scene_objects_split_max_cells, "semantics.scene_objects_split_max_cells", 100)
    _validate_bool(sem.scene_objects_accum_enabled, "semantics.scene_objects_accum_enabled")
    _validate_int(sem.scene_objects_accum_window_frames, "semantics.scene_objects_accum_window_frames", 1)
    _validate_int(sem.scene_objects_accum_max_points, "semantics.scene_objects_accum_max_points", 16)
    _validate_bool(sem.scene_objects_deskew_enabled, "semantics.scene_objects_deskew_enabled")
    _validate_int(sem.scene_objects_min_cluster_points, "semantics.scene_objects_min_cluster_points", 3)
    _validate_int(sem.scene_objects_max_clusters_per_frame, "semantics.scene_objects_max_clusters_per_frame", 1)
    _validate_nonnegative(sem.scene_objects_wire_exclude_radius_m, "semantics.scene_objects_wire_exclude_radius_m")
    _validate_nonnegative(sem.scene_objects_holder_link_radius_m, "semantics.scene_objects_holder_link_radius_m")
    _validate_int(sem.scene_objects_holder_min_points, "semantics.scene_objects_holder_min_points", 3)
    _validate_nonnegative(sem.scene_objects_holder_endpoint_protect_m, "semantics.scene_objects_holder_endpoint_protect_m")
    _validate_int(sem.scene_objects_confirm_hits, "semantics.scene_objects_confirm_hits", 1)
    _validate_int(sem.scene_objects_near_track_confirm_hits, "semantics.scene_objects_near_track_confirm_hits", 1)
    _validate_int(sem.scene_objects_max_tracks, "semantics.scene_objects_max_tracks", 1)
    _validate_positive(sem.scene_objects_max_assoc_dist_m, "semantics.scene_objects_max_assoc_dist_m")
    _validate_nonnegative(sem.scene_objects_coast_reassoc_bonus_m, "semantics.scene_objects_coast_reassoc_bonus_m")
    _validate_positive(sem.scene_objects_max_age_s, "semantics.scene_objects_max_age_s")
    _validate_positive(sem.scene_objects_reassoc_max_age_s, "semantics.scene_objects_reassoc_max_age_s")
    _validate_positive(sem.scene_objects_max_speed_mps, "semantics.scene_objects_max_speed_mps")
    _validate_nonnegative(sem.scene_objects_moving_speed_mps, "semantics.scene_objects_moving_speed_mps")
    if sem.scene_objects_max_speed_mps < sem.scene_objects_moving_speed_mps:
        raise ValueError("semantics.scene_objects_max_speed_mps must be >= semantics.scene_objects_moving_speed_mps")
    _validate_nonnegative(sem.scene_objects_moving_min_disp_m, "semantics.scene_objects_moving_min_disp_m")
    _validate_fraction(sem.scene_objects_static_suppress_prob, "semantics.scene_objects_static_suppress_prob", allow_zero=True, allow_one=True)
    _validate_fraction(sem.scene_objects_max_moving_bg_adj, "semantics.scene_objects_max_moving_bg_adj", allow_zero=True, allow_one=True)
    _validate_positive(sem.scene_objects_ped_max_xy_span_m, "semantics.scene_objects_ped_max_xy_span_m")
    _validate_positive(sem.scene_objects_ped_max_height_m, "semantics.scene_objects_ped_max_height_m")
    _validate_nonnegative(sem.scene_objects_ped_min_height_m, "semantics.scene_objects_ped_min_height_m")
    _validate_nonnegative(sem.scene_objects_ped_clipped_min_height_m, "semantics.scene_objects_ped_clipped_min_height_m")
    _validate_positive(sem.scene_objects_ped_max_volume_m3, "semantics.scene_objects_ped_max_volume_m3")
    _validate_fraction(sem.scene_objects_human_confirm_prob, "semantics.scene_objects_human_confirm_prob", allow_zero=True, allow_one=True)
    _validate_fraction(sem.scene_objects_human_hold_prob, "semantics.scene_objects_human_hold_prob", allow_zero=True, allow_one=True)
    if sem.scene_objects_human_hold_prob > sem.scene_objects_human_confirm_prob:
        raise ValueError("semantics.scene_objects_human_hold_prob must be <= semantics.scene_objects_human_confirm_prob")
    _validate_nonnegative(sem.scene_objects_pause_hold_s, "semantics.scene_objects_pause_hold_s")
    _validate_positive(sem.scene_objects_far_range_m, "semantics.scene_objects_far_range_m")
    _validate_int(sem.scene_objects_far_window_frames, "semantics.scene_objects_far_window_frames", 1)
    if "scene_objects_far_window_frames" in sem_override and sem.scene_objects_far_window_frames > win.max_buffered_frames:
        raise ValueError("semantics.scene_objects_far_window_frames must be <= window.max_buffered_frames")
    scene_far_win_clamped = min(sem.scene_objects_far_window_frames, win.max_buffered_frames)
    _validate_int(sem.scene_objects_far_min_cluster_points, "semantics.scene_objects_far_min_cluster_points", 3)
    _validate_positive(sem.scene_objects_far_cluster_radius_m, "semantics.scene_objects_far_cluster_radius_m")
    _validate_positive(sem.scene_objects_far_bg_range_m, "semantics.scene_objects_far_bg_range_m")
    _validate_positive(sem.scene_objects_far_reassoc_max_age_s, "semantics.scene_objects_far_reassoc_max_age_s")
    sem = PlaygroundSemanticsConfig(
        **{
            **asdict(sem),
            "feature_scales_m": sem_scales,
            "scene_objects_window_frames": scene_win_clamped,
            "scene_objects_far_window_frames": scene_far_win_clamped,
        }
    )

    airborne: PlaygroundAirborneConfig | None = None
    if payload.get("airborne") is not None:
        ab = _merge_section(PlaygroundAirborneConfig, PlaygroundAirborneConfig(), payload.get("airborne"), "airborne")
        _validate_bool(ab.intra_frame_deskew_enabled, "airborne.intra_frame_deskew_enabled")
        _validate_int(ab.pose_buffer_max_samples, "airborne.pose_buffer_max_samples", 10)
        _validate_positive(ab.pose_buffer_max_interp_gap_s, "airborne.pose_buffer_max_interp_gap_s")
        _validate_positive(ab.intra_frame_max_offset_span_s, "airborne.intra_frame_max_offset_span_s")
        _validate_bool(ab.multi_wire_discovery_enabled, "airborne.multi_wire_discovery_enabled")
        _validate_positive(ab.multi_wire_exclude_radius_m, "airborne.multi_wire_exclude_radius_m")
        _validate_int(ab.multi_wire_discovery_interval_updates, "airborne.multi_wire_discovery_interval_updates", 1)
        _validate_bool(ab.lateral_shell_check_enabled, "airborne.lateral_shell_check_enabled")
        _validate_positive(ab.lateral_shell_inner_m, "airborne.lateral_shell_inner_m")
        _validate_positive(ab.lateral_shell_outer_m, "airborne.lateral_shell_outer_m")
        if ab.lateral_shell_outer_m <= ab.lateral_shell_inner_m:
            raise ValueError("airborne.lateral_shell_outer_m must be > airborne.lateral_shell_inner_m")
        _validate_positive(ab.lateral_shell_vert_m, "airborne.lateral_shell_vert_m")
        _validate_nonnegative(ab.max_lateral_shell_ratio, "airborne.max_lateral_shell_ratio")
        _validate_bool(ab.avoidance_enabled, "airborne.avoidance_enabled")
        _validate_nonnegative(ab.safety_margin_m, "airborne.safety_margin_m")
        _validate_nonnegative(ab.min_closing_speed_mps, "airborne.min_closing_speed_mps")
        _validate_int(ab.catenary_samples, "airborne.catenary_samples", 5)
        _validate_bool(ab.include_tentative_tracks, "airborne.include_tentative_tracks")
        _validate_positive(ab.advisory_range_m, "airborne.advisory_range_m")
        _validate_positive(ab.advisory_ttc_s, "airborne.advisory_ttc_s")
        _validate_positive(ab.caution_clearance_m, "airborne.caution_clearance_m")
        _validate_positive(ab.caution_ttc_s, "airborne.caution_ttc_s")
        _validate_positive(ab.warning_clearance_m, "airborne.warning_clearance_m")
        _validate_positive(ab.warning_ttc_s, "airborne.warning_ttc_s")
        if ab.warning_clearance_m >= ab.caution_clearance_m:
            raise ValueError("airborne.warning_clearance_m must be < airborne.caution_clearance_m")
        if ab.warning_ttc_s >= ab.caution_ttc_s:
            raise ValueError("airborne.warning_ttc_s must be < airborne.caution_ttc_s")
        if ab.caution_ttc_s >= ab.advisory_ttc_s:
            raise ValueError("airborne.caution_ttc_s must be < airborne.advisory_ttc_s")
        _validate_positive(ab.cpa_horizon_s, "airborne.cpa_horizon_s")
        _validate_positive(ab.cpa_turn_min_omega_radps, "airborne.cpa_turn_min_omega_radps")
        _validate_int(ab.cpa_turn_samples, "airborne.cpa_turn_samples", 5)
        _validate_nonnegative(ab.flyover_safe_margin_m, "airborne.flyover_safe_margin_m")
        _validate_nonnegative(ab.flyover_min_vertical_clearance_m, "airborne.flyover_min_vertical_clearance_m")
        _validate_bool(ab.health_monitor_enabled, "airborne.health_monitor_enabled")
        _validate_bool(ab.require_verified_ego_pose, "airborne.require_verified_ego_pose")
        _validate_positive(ab.max_frame_gap_s, "airborne.max_frame_gap_s")
        _validate_positive(ab.stream_dropout_s, "airborne.stream_dropout_s")
        if ab.stream_dropout_s < ab.max_frame_gap_s:
            raise ValueError("airborne.stream_dropout_s must be >= airborne.max_frame_gap_s")
        _validate_positive(ab.max_time_jump_s, "airborne.max_time_jump_s")
        _validate_positive(ab.near_clutter_range_m, "airborne.near_clutter_range_m")
        _validate_int(ab.near_clutter_degraded_points, "airborne.near_clutter_degraded_points", 1)
        _validate_int(ab.near_clutter_unobservable_points, "airborne.near_clutter_unobservable_points", ab.near_clutter_degraded_points)
        _validate_fraction(ab.near_clutter_unobservable_ratio, "airborne.near_clutter_unobservable_ratio", allow_zero=False, allow_one=True)
        _validate_int(ab.recovery_healthy_frames, "airborne.recovery_healthy_frames", 1)
        airborne = ab

    return PlaygroundWireConfig(
        schema_version=schema,
        background=bg,
        ground=grd,
        window=win,
        proposal=prop,
        refine=ref,
        holder_separation=hld,
        support=sup,
        tracking=trk,
        deskew=dsk,
        ego_motion=ego,
        radiometry=rad,
        semantics=sem,
        airborne=airborne,
    )


def load_playground_wire_config(
    path: Path | None = None,
    overrides: dict | None = None,
) -> PlaygroundWireConfig:
    target = _PLAYGROUND_DEFAULT_PATH if path is None else Path(path)
    raw = target.read_text("utf-8")
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"playground wire config at {target} is not valid JSON-like YAML") from exc
    if overrides:
        if not isinstance(overrides, dict):
            raise ValueError("overrides must be a mapping")
        merged = dict(payload)
        for key, value in overrides.items():
            if isinstance(value, dict) and isinstance(merged.get(key), dict):
                merged[key] = {**merged[key], **value}
            else:
                merged[key] = value
        payload = merged
    return validate_playground_wire_config_dict(payload)


def load_airborne_wire_config(
    path: Path | None = None,
    overrides: dict | None = None,
) -> PlaygroundWireConfig:
    """Load the airborne 200 m+ open-air wire obstacle-avoidance preset (same v9 schema)."""
    target = _AIRBORNE_DEFAULT_PATH if path is None else Path(path)
    return load_playground_wire_config(path=target, overrides=overrides)


def playground_config_sha256(cfg: PlaygroundWireConfig) -> str:
    return cfg.sha256()
