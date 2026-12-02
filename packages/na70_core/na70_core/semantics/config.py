"""Configuration schema and canonical semantic class vocabularies for `na70_core.semantics`."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path


SCHEMA_VERSION_SEMANTICS_CONFIG = "na70-semantics-config-v1"
DEFAULT_SEMANTICS_CONFIG_PATH = Path(__file__).resolve().parent / "semantics_default.yaml"
DEFAULT_MODELS_DIR = Path(__file__).resolve().parent / "models"

UNKNOWN_LABEL = "UNKNOWN"
UNKNOWN_CLASS_ID = -1
UNKNOWN_MOVING_LABEL = "UNKNOWN_MOVING"

# Pure-geometry coarse scale tiers (explicitly non-semantic)
SIZE_TIER_SMALL = "SMALL"
SIZE_TIER_MEDIUM_UPRIGHT = "MEDIUM_UPRIGHT"
SIZE_TIER_LARGE = "LARGE"
SIZE_TIER_ELONGATED = "ELONGATED"
SIZE_TIERS: tuple[str, ...] = (
    SIZE_TIER_SMALL,
    SIZE_TIER_MEDIUM_UPRIGHT,
    SIZE_TIER_LARGE,
    SIZE_TIER_ELONGATED,
)

# Online dynamic foreground 7-class taxonomy (Plan §4.1)
FG_CLASS_NAMES: tuple[str, ...] = (
    "thin_wire",
    "wire_holder",
    "pedestrian_runner",
    "goal_pole_frame",
    "fence_wall_edge",
    "foliage_branch",
    "clutter_noise",
)
FG_CLASS_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(FG_CLASS_NAMES)}

# Static 3D scene 7-class taxonomy (site-independent replacement for hardcoded playground box)
STATIC_CLASS_NAMES: tuple[str, ...] = (
    "grass_infield",
    "track_apron",
    "goal_structure",
    "perimeter_fence",
    "stand_canopy",
    "foliage_tree",
    "building_facade",
)
STATIC_CLASS_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(STATIC_CLASS_NAMES)}

# Foreground classes representing static structural false-positive sources
FG_STATIC_SUPPRESS_CLASSES: tuple[str, ...] = (
    "goal_pole_frame",
    "fence_wall_edge",
    "foliage_branch",
)
MOVING_OBJECT_STATIC_CLASSES: tuple[str, ...] = (
    "goal_pole_frame",
    "fence_wall_edge",
    "foliage_branch",
    "clutter_noise",
)

# Canonical 30-D site-independent feature names
FEATURE_NAMES_30D: tuple[str, ...] = (
    # Group A: 3-scale (0.5 / 1.5 / 3.0 m) local covariance features (12D)
    "lin_s05", "pla_s05", "sph_s05", "e1_vert_s05",
    "lin_s15", "pla_s15", "sph_s15", "e3_vert_s15",
    "lin_s30", "pla_s30", "sph_s30", "e1_vert_s30",
    # Group B: Radiometrically normalized intensity features (6D)
    "i_norm_mean", "i_norm_p10", "i_norm_p50", "i_norm_p90", "i_norm_std", "i_norm_hi_lo_ratio",
    # Group C: Geometry morphology & context features (7D)
    "z_rel_mean", "z_rel_min", "z_rel_max", "vertical_thickness_m",
    "aspect_ratio_log", "vertical_shell_ratio", "bg_adjacent_ratio",
    # Group D: Spatio-temporal dynamics features (5D)
    "abs_corr_st", "detrended_span_ratio", "unique_frame_coverage",
    "est_speed_mps", "nearby_upright_count",
)
assert len(FEATURE_NAMES_30D) == 30

# Canonical 38-D site-independent 2.5D/3D human & scene foreground features (H2)
# Strips `nearby_upright_count` shortcut and adds 8 SE(2)-invariant 2.5D/3D morphology cues.
FEATURE_NAMES_38D: tuple[str, ...] = (
    # Slots 0..28: 3-scale covariance (12D) + normalized intensity (6D) + morphology/context (7D) + dynamics (4D)
    *FEATURE_NAMES_30D[:29],
    # Slot 29: replaces nearby_upright_count shortcut with deskewed horizontal compact span
    "compact_xy_span_m",
    # Slots 30..37: 2.5D/3D accumulated micro-cloud morphology (strictly SE(2) invariant)
    "accum_body_height_robust_m",
    "track_peak_height_m",
    "area_height_ratio_25d",
    "ground_contact_ratio",
    "vprof_bin0_legs",
    "vprof_bin1_hip_low_torso",
    "vprof_bin2_upper_torso",
    "vprof_bin3_head_shoulder",
)
assert len(FEATURE_NAMES_38D) == 38


@dataclass(frozen=True)
class SemanticsConfig:
    """YAML-backed thresholds for Stage A GBDT semantics and prediction x semantics loop."""

    schema_version: str = SCHEMA_VERSION_SEMANTICS_CONFIG
    enabled: bool = True
    feature_scales_m: tuple[float, float, float] = (0.5, 1.5, 3.0)
    unknown_conf_threshold: float = 0.45
    unknown_max_entropy: float = 0.78
    temporal_lambda: float = 0.72
    temporal_max_age_frames: int = 30
    candidate_score_weight: float = 0.45
    wire_min_prob_soft_gate: float = 0.12
    non_wire_hard_reject_prob: float = 0.88
    runner_tracking_enabled: bool = True
    runner_min_prob: float = 0.55
    runner_hijack_dist_m: float = 1.50
    runner_hijack_wire_prob_floor: float = 0.35
    runner_max_age_s: float = 1.5
    static_suppress_enabled: bool = True
    static_suppress_min_prob: float = 0.82
    static_suppress_ttl_frames: int = 15
    fg_model_file: str = "fg_gbdt_v1.npz"
    scene_objects_fg_model_file: str = "fg_gbdt_v2.npz"
    static_model_file: str = "static_gbdt_v1.npz"
    # Full-FOV scene moving objects & causal multi-object tracking (Plan 2026-11-28)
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
    scene_objects_min_cluster_points: int = 8
    scene_objects_max_clusters_per_frame: int = 32
    scene_objects_wire_exclude_radius_m: float = 1.00
    scene_objects_holder_link_radius_m: float = 1.80
    scene_objects_confirm_hits: int = 2
    scene_objects_near_track_confirm_hits: int = 3
    scene_objects_max_tracks: int = 36
    scene_objects_max_assoc_dist_m: float = 3.20
    scene_objects_max_age_s: float = 1.50
    scene_objects_reassoc_max_age_s: float = 2.30
    scene_objects_max_speed_mps: float = 12.0
    scene_objects_moving_speed_mps: float = 0.45
    scene_objects_moving_min_disp_m: float = 1.10
    scene_objects_static_suppress_prob: float = 0.72
    scene_objects_max_moving_bg_adj: float = 0.55
    scene_objects_ped_max_xy_span_m: float = 2.40
    scene_objects_ped_max_height_m: float = 2.65
    # 2.5D/3D human perception upgrades (Plan 2026-11-28 H1/H2)
    scene_objects_split_max_cells: int = 2500
    scene_objects_accum_enabled: bool = True
    scene_objects_accum_window_frames: int = 15
    scene_objects_accum_max_points: int = 256
    scene_objects_deskew_enabled: bool = True
    scene_objects_ped_min_height_m: float = 0.48
    scene_objects_ped_clipped_min_height_m: float = 0.26
    scene_objects_ped_max_volume_m3: float = 4.20
    scene_objects_human_confirm_prob: float = 0.50
    scene_objects_human_hold_prob: float = 0.28
    scene_objects_pause_hold_s: float = 4.50
    scene_objects_holder_min_points: int = 5
    scene_objects_holder_endpoint_protect_m: float = 0.65
    scene_objects_coast_reassoc_bonus_m: float = 1.25
    # Far-range opposite-track coverage (65-150 m) without degrading near/mid or thin-wire
    scene_objects_far_range_m: float = 65.0
    scene_objects_far_window_frames: int = 10
    scene_objects_far_min_cluster_points: int = 5
    scene_objects_far_cluster_radius_m: float = 1.35
    scene_objects_far_bg_range_m: float = 85.0
    scene_objects_far_reassoc_max_age_s: float = 3.00

    def to_dict(self) -> dict:
        d = asdict(self)
        d["feature_scales_m"] = [float(v) for v in self.feature_scales_m]
        return d

    def sha256(self) -> str:
        raw = json.dumps(self.to_dict(), sort_keys=True, allow_nan=False).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def resolve_model_path(self, filename: str) -> Path:
        p = Path(filename)
        if p.is_absolute():
            return p
        return DEFAULT_MODELS_DIR / p


def validate_semantics_config_dict(payload: dict) -> SemanticsConfig:
    if not isinstance(payload, dict):
        raise ValueError("semantics config must be a mapping")
    allowed = set(SemanticsConfig.__dataclass_fields__)
    unknown = set(payload) - allowed
    if unknown:
        raise ValueError(f"semantics config has unknown fields: {sorted(unknown)}")
    base = SemanticsConfig()
    merged = {k: payload.get(k, getattr(base, k)) for k in SemanticsConfig.__dataclass_fields__}
    if merged["schema_version"] != SCHEMA_VERSION_SEMANTICS_CONFIG:
        raise ValueError(f"unsupported semantics config schema {merged['schema_version']!r}")
    scales = merged["feature_scales_m"]
    if not isinstance(scales, (list, tuple)) or len(scales) != 3:
        raise ValueError("feature_scales_m must be a 3-element positive sequence")
    scales_t = tuple(float(v) for v in scales)
    if any((not math.isfinite(v) or v <= 0.0) for v in scales_t):
        raise ValueError("feature_scales_m values must be finite positive")
    merged["feature_scales_m"] = scales_t

    for bkey in (
        "enabled", "runner_tracking_enabled", "static_suppress_enabled", "scene_objects_enabled",
        "scene_objects_split_enabled", "scene_objects_accum_enabled", "scene_objects_deskew_enabled",
    ):
        if not isinstance(merged[bkey], bool):
            raise ValueError(f"{bkey} must be boolean")
    for fkey in (
        "unknown_conf_threshold", "unknown_max_entropy", "temporal_lambda",
        "candidate_score_weight", "wire_min_prob_soft_gate", "non_wire_hard_reject_prob",
        "runner_min_prob", "runner_hijack_wire_prob_floor", "static_suppress_min_prob",
        "scene_objects_static_suppress_prob", "scene_objects_max_moving_bg_adj",
        "scene_objects_human_confirm_prob", "scene_objects_human_hold_prob",
    ):
        val = merged[fkey]
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or not (0.0 <= val <= 1.0):
            raise ValueError(f"{fkey} must be in [0, 1]")
    if merged["scene_objects_human_hold_prob"] > merged["scene_objects_human_confirm_prob"]:
        raise ValueError("scene_objects_human_hold_prob must be <= scene_objects_human_confirm_prob")
    for pkey in (
        "runner_hijack_dist_m", "runner_max_age_s",
        "scene_objects_max_range_m", "scene_objects_cluster_voxel_m",
        "scene_objects_cluster_radius_m", "scene_objects_near_cluster_radius_m",
        "scene_objects_near_cluster_range_m", "scene_objects_split_cell_m",
        "scene_objects_split_min_span_m", "scene_objects_split_min_peak_sep_m",
        "scene_objects_max_assoc_dist_m",
        "scene_objects_max_age_s", "scene_objects_reassoc_max_age_s", "scene_objects_max_speed_mps",
        "scene_objects_ped_max_xy_span_m", "scene_objects_ped_max_height_m",
        "scene_objects_ped_max_volume_m3",
        "scene_objects_far_range_m", "scene_objects_far_cluster_radius_m",
        "scene_objects_far_bg_range_m", "scene_objects_far_reassoc_max_age_s",
    ):
        val = merged[pkey]
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"{pkey} must be finite positive")
    for nkey in (
        "scene_objects_min_range_m", "scene_objects_min_ground_height_m",
        "scene_objects_wire_exclude_radius_m", "scene_objects_holder_link_radius_m",
        "scene_objects_moving_speed_mps", "scene_objects_moving_min_disp_m",
        "scene_objects_ped_min_height_m", "scene_objects_ped_clipped_min_height_m",
        "scene_objects_pause_hold_s",
        "scene_objects_holder_endpoint_protect_m", "scene_objects_coast_reassoc_bonus_m",
    ):
        val = merged[nkey]
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val < 0.0:
            raise ValueError(f"{nkey} must be finite non-negative")
    if merged["scene_objects_min_range_m"] >= merged["scene_objects_max_range_m"]:
        raise ValueError("scene_objects_min_range_m must be < scene_objects_max_range_m")
    if merged["scene_objects_max_speed_mps"] < merged["scene_objects_moving_speed_mps"]:
        raise ValueError("scene_objects_max_speed_mps must be >= scene_objects_moving_speed_mps")
    for ikey in (
        "temporal_max_age_frames", "static_suppress_ttl_frames",
        "scene_objects_window_frames", "scene_objects_far_window_frames",
        "scene_objects_max_clusters_per_frame",
        "scene_objects_confirm_hits", "scene_objects_near_track_confirm_hits", "scene_objects_max_tracks",
        "scene_objects_accum_window_frames",
    ):
        val = merged[ikey]
        if isinstance(val, bool) or not isinstance(val, int) or val < 1:
            raise ValueError(f"{ikey} must be integer >= 1")
    for ikey, lo in (
        ("scene_objects_min_cluster_points", 3),
        ("scene_objects_far_min_cluster_points", 3),
        ("scene_objects_holder_min_points", 3),
        ("scene_objects_split_max_cells", 100),
        ("scene_objects_accum_max_points", 16),
    ):
        val = merged[ikey]
        if isinstance(val, bool) or not isinstance(val, int) or val < lo:
            raise ValueError(f"{ikey} must be integer >= {lo}")
    return SemanticsConfig(**merged)


def load_semantics_config(path: Path | None = None, overrides: dict | None = None) -> SemanticsConfig:
    target = DEFAULT_SEMANTICS_CONFIG_PATH if path is None else Path(path)
    payload = json.loads(target.read_text("utf-8"))
    if overrides:
        payload = {**payload, **overrides}
    return validate_semantics_config_dict(payload)
