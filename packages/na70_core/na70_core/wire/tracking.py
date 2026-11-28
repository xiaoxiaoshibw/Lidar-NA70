"""Stage: multi-window line association, track lifecycle and marks.

The tracker consumes *detections* (candidate dicts produced by a detection
window) and keeps a stable identity per geometric line. It deliberately does
not upgrade a prediction into a measurement:

  * MEASURED_CURRENT - the line had raw support in the latest window and its
    age is inside the measurement-hold window;
  * PREDICTED_RECENT - no current support, but the last measured geometry is
    still inside ``max_prediction_age_s``; distance and geometry are copied
    verbatim and carry an age;
  * EXPIRED_HISTORY - older entries kept for review only.

Association is one-to-one (Hungarian assignment) so two candidates in the
same window can never update the same track. This is the core of "lock and
mark": detection can be slow, display can be 10 Hz, but the evidence role is
always explicit.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math

import numpy as np
from scipy.optimize import linear_sum_assignment

from .config import PlaygroundTrackingConfig, PlaygroundWindowConfig
from .imm_predictor import (
    IMMConfig,
    RigidWireIMMPredictor,
    estimate_holder_angular_rate,
)


SCHEMA_VERSION = "na70-wire-tracking-v1"
TRACK_SCHEMA_VERSION = "na70-wire-track-output-v1"

STATE_TENTATIVE = "TENTATIVE"
STATE_CONFIRMED = "CONFIRMED"
STATE_COASTING = "COASTING"
STATE_EXPIRED = "EXPIRED"

ROLE_MEASURED = "MEASURED_CURRENT"
ROLE_PREDICTED = "PREDICTED_RECENT"
ROLE_EXPIRED = "EXPIRED_HISTORY"


@dataclass(frozen=True)
class TrackGeometry:
    direction: tuple
    point_on_line: tuple
    segment_endpoints: tuple | None
    nearest_distance_m: float | None

    @classmethod
    def from_candidate(cls, candidate: dict) -> "TrackGeometry":
        seg = candidate.get("segment_endpoints_sensor_m")
        return cls(
            direction=tuple(float(v) for v in candidate["direction"]),
            point_on_line=tuple(float(v) for v in candidate["point_on_line"]),
            segment_endpoints=tuple(tuple(float(v) for v in p) for p in seg) if seg else None,
            nearest_distance_m=candidate.get("nearest_distance_m"),
        )

    @property
    def midpoint(self) -> tuple:
        if self.segment_endpoints:
            a, b = self.segment_endpoints
            return tuple((float(a[i]) + float(b[i])) / 2.0 for i in range(3))
        return tuple(self.point_on_line)


@dataclass
class TrackEntry:
    track_id: str
    geometry: TrackGeometry
    last_measured_time_s: float
    observation_count: int = 1
    source_window_ids: list = field(default_factory=list)
    state: str = STATE_TENTATIVE
    first_measured_time_s: float | None = None
    last_update_time_s: float | None = None
    miss_count: int = 0

    def __post_init__(self):
        if self.first_measured_time_s is None:
            self.first_measured_time_s = self.last_measured_time_s
        if self.last_update_time_s is None:
            self.last_update_time_s = self.last_measured_time_s

    def signature(self) -> str:
        payload = {
            "direction": self.geometry.direction,
            "point_on_line": self.geometry.point_on_line,
            "segment": self.geometry.segment_endpoints,
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


@dataclass(frozen=True)
class AssociationGates:
    max_point_distance_m: float = 5.0
    max_direction_angle_deg: float = 10.0
    max_prediction_age_s: float = 5.0
    max_association_age_s: float = 10.0
    max_midpoint_distance_m: float = 8.0


@dataclass(frozen=True)
class TrackOutput:
    track_id: str
    state: str
    evidence_role: str
    geometry: TrackGeometry
    age_s: float
    observation_count: int
    miss_count: int
    last_measured_time_s: float
    last_window_id: str | None
    box_corners: tuple

    def to_dict(self) -> dict:
        return {
            "schema_version": TRACK_SCHEMA_VERSION,
            "track_id": self.track_id,
            "state": self.state,
            "evidence_role": self.evidence_role,
            "geometry_class": "LINE_STRUCTURE",
            "identity_status": "NOT_EVALUATED",
            "direction": list(self.geometry.direction),
            "point_on_line": list(self.geometry.point_on_line),
            "segment_endpoints_sensor_m": [list(p) for p in self.geometry.segment_endpoints]
            if self.geometry.segment_endpoints else None,
            "nearest_distance_m": self.geometry.nearest_distance_m,
            "box_corners": [list(p) for p in self.box_corners],
            "age_s": float(self.age_s),
            "observation_count": int(self.observation_count),
            "miss_count": int(self.miss_count),
            "last_measured_time_s": float(self.last_measured_time_s),
            "last_window_id": self.last_window_id,
        }


def _unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else v


def _angle_deg(a, b) -> float:
    a = _unit(a)
    b = _unit(b)
    if float(np.linalg.norm(a)) < 1e-9 or float(np.linalg.norm(b)) < 1e-9:
        return 90.0
    return float(np.degrees(np.arccos(min(1.0, abs(float(a @ b))))))

def _box_corners(geometry: TrackGeometry, half_width_m: float,
                 half_height_m: float) -> tuple:
    """8 corners of a thin 3-D box around the measured segment."""
    d = _unit(geometry.direction)
    if float(np.linalg.norm(d)) < 1e-9:
        d = np.array([0.0, 1.0, 0.0])
    if geometry.segment_endpoints:
        p0 = np.asarray(geometry.segment_endpoints[0], dtype=float)
        p1 = np.asarray(geometry.segment_endpoints[1], dtype=float)
    else:
        p = np.asarray(geometry.point_on_line, dtype=float)
        p0, p1 = p - d * 1.0, p + d * 1.0
    up = np.array([0.0, 0.0, 1.0])
    if float(np.linalg.norm(np.cross(d, up))) < 1e-6:
        up = np.array([0.0, 1.0, 0.0])
    side = _unit(np.cross(d, up))
    vert = _unit(np.cross(side, d))
    corners = []
    for p in (p0, p1):
        for sw in (-1.0, 1.0):
            for vh in (-1.0, 1.0):
                corners.append(tuple(float(v) for v in p + side * (sw * half_width_m)
                                     + vert * (vh * half_height_m)))
    return tuple(corners)


class MultiTargetTracker:
    """One-to-one multi-line tracker with explicit evidence freshness."""

    def __init__(self, gates: AssociationGates | None = None, *,
                 confirm_hits: int = 3,
                 tentative_max_age_s: float = 1.5,
                 measurement_hold_s: float = 0.4,
                 max_coast_s: float | None = None,
                 box_half_width_m: float = 0.15,
                 box_half_height_m: float = 0.15,
                 duplicate_gate_m: float = 2.5,
                 reacquire_distance_m: float = 10.0):
        if confirm_hits < 1:
            raise ValueError("confirm_hits must be >= 1")
        self.gates = gates or AssociationGates()
        self.confirm_hits = int(confirm_hits)
        self.tentative_max_age_s = float(tentative_max_age_s)
        self.measurement_hold_s = float(measurement_hold_s)
        self.max_coast_s = float(self.gates.max_prediction_age_s
                                 if max_coast_s is None else max_coast_s)
        self.box_half_width_m = float(box_half_width_m)
        self.box_half_height_m = float(box_half_height_m)
        self.duplicate_gate_m = float(duplicate_gate_m)
        self.reacquire_distance_m = float(reacquire_distance_m)
        self.entries: list[TrackEntry] = []
        self._next_id = 0
        self.last_window_id: str | None = None

    def _new_id(self) -> str:
        value = f"trk-{self._next_id:04d}"
        self._next_id += 1
        return value

    def _cost(self, entry: TrackEntry, geometry: TrackGeometry) -> float | None:
        point_gap = math.dist(geometry.point_on_line, entry.geometry.point_on_line)
        if point_gap > self.gates.max_point_distance_m:
            return None
        angle = _angle_deg(geometry.direction, entry.geometry.direction)
        if angle > self.gates.max_direction_angle_deg:
            return None
        mid_gap = 0.0
        if geometry.segment_endpoints and entry.geometry.segment_endpoints:
            mid_gap = math.dist(geometry.midpoint, entry.geometry.midpoint)
            if mid_gap > self.gates.max_midpoint_distance_m:
                return None
        return (0.55 * point_gap / max(self.gates.max_point_distance_m, 1e-6)
                + 0.30 * angle / max(self.gates.max_direction_angle_deg, 1e-6)
                + 0.15 * mid_gap / max(self.gates.max_midpoint_distance_m, 1e-6))

    def update(self, candidates: list[dict] | tuple, measured_time_s: float,
               window_id: str) -> list[TrackEntry]:
        """Associate a whole detection window with existing tracks.

        Each candidate may match at most one track and each track may receive
        at most one candidate. Unmatched candidates create new tracks.
        """
        geometries = [TrackGeometry.from_candidate(c) for c in candidates]
        active = [e for e in self.entries
                  if measured_time_s - e.last_measured_time_s <= self.gates.max_association_age_s]
        if active and geometries:
            cost = np.full((len(active), len(geometries)), 1e9, dtype=float)
            for i, entry in enumerate(active):
                for j, geometry in enumerate(geometries):
                    value = self._cost(entry, geometry)
                    if value is not None:
                        cost[i, j] = value
            rows, cols = linear_sum_assignment(cost)
            matches = [(i, j) for i, j in zip(rows, cols) if cost[i, j] < 1.0]
        else:
            matches = []

        matched_tracks = set()
        matched_candidates = set()
        for i, j in matches:
            entry = active[i]
            entry.geometry = geometries[j]
            entry.last_measured_time_s = measured_time_s
            entry.last_update_time_s = measured_time_s
            entry.observation_count += 1
            entry.miss_count = 0
            entry.state = STATE_CONFIRMED if entry.observation_count >= self.confirm_hits \
                else STATE_TENTATIVE
            if window_id not in entry.source_window_ids:
                entry.source_window_ids.append(window_id)
            matched_tracks.add(id(entry))
            matched_candidates.add(j)

        for i, entry in enumerate(active):
            if id(entry) in matched_tracks:
                continue
            entry.miss_count += 1
            if entry.observation_count >= self.confirm_hits:
                age = measured_time_s - entry.last_measured_time_s
                entry.state = STATE_COASTING if age <= self.max_coast_s else STATE_EXPIRED
            else:
                age = measured_time_s - entry.last_measured_time_s
                entry.state = STATE_TENTATIVE if age <= self.tentative_max_age_s else STATE_EXPIRED

        for j, geometry in enumerate(geometries):
            if j in matched_candidates:
                continue
            # A duplicate proposal on a line already measured in this window
            # must not spawn a second track.
            if any(e.observation_count >= self.confirm_hits
                   and e.state == STATE_CONFIRMED
                   and math.dist(geometry.point_on_line, e.geometry.point_on_line)
                   <= self.duplicate_gate_m for e in self.entries):
                continue
            # Re-acquire a coasting/expired track after a short detection gap
            # instead of minting a new ID. This keeps "lock" continuous for a
            # single line, while a parallel second line remains separated by
            # the normal duplicate gate.
            candidates_to_revive = [
                e for e in self.entries
                if e.state in (STATE_COASTING, STATE_EXPIRED)
                and measured_time_s - e.last_measured_time_s <= self.gates.max_association_age_s
                and math.dist(geometry.point_on_line, e.geometry.point_on_line)
                <= self.reacquire_distance_m
                and _angle_deg(geometry.direction, e.geometry.direction)
                <= self.gates.max_direction_angle_deg
            ]
            if len(candidates_to_revive) == 1:
                entry = candidates_to_revive[0]
                entry.geometry = geometry
                entry.last_measured_time_s = measured_time_s
                entry.last_update_time_s = measured_time_s
                entry.observation_count += 1
                entry.miss_count = 0
                entry.state = STATE_CONFIRMED
                if window_id not in entry.source_window_ids:
                    entry.source_window_ids.append(window_id)
                continue
            entry = TrackEntry(self._new_id(), geometry, measured_time_s, 1, [window_id])
            entry.state = STATE_CONFIRMED if self.confirm_hits <= 1 else STATE_TENTATIVE
            self.entries.append(entry)

        self.last_window_id = window_id
        return self.entries

    def _refresh_states(self, now_s: float, current_window_id: str | None) -> None:
        for entry in self.entries:
            age = now_s - entry.last_measured_time_s
            if age < -1e-6:
                raise ValueError("track last-measured time is in the future")
            if age > self.gates.max_association_age_s:
                entry.state = STATE_EXPIRED
                continue
            if entry.observation_count >= self.confirm_hits:
                if age <= self.measurement_hold_s and (
                        current_window_id is None
                        or current_window_id in entry.source_window_ids):
                    entry.state = STATE_CONFIRMED
                elif age <= self.max_coast_s:
                    entry.state = STATE_COASTING
                else:
                    entry.state = STATE_EXPIRED
            else:
                if age <= self.tentative_max_age_s:
                    entry.state = STATE_TENTATIVE
                else:
                    entry.state = STATE_EXPIRED

    def step(self, now_s: float, current_window_id: str | None = None) -> list[TrackOutput]:
        """Refresh lifecycle and return markable outputs for this display tick."""
        self._refresh_states(now_s, current_window_id)
        outputs: list[TrackOutput] = []
        for entry in self.entries:
            age = now_s - entry.last_measured_time_s
            if age <= self.measurement_hold_s and (
                    current_window_id is None
                    or current_window_id in entry.source_window_ids):
                role = ROLE_MEASURED
            elif age <= self.max_coast_s:
                role = ROLE_PREDICTED
            else:
                role = ROLE_EXPIRED
            if role == ROLE_EXPIRED:
                continue  # keep expiry in self.entries for audit, not in live marks
            outputs.append(TrackOutput(
                track_id=entry.track_id,
                state=entry.state,
                evidence_role=role,
                geometry=entry.geometry,
                age_s=age,
                observation_count=entry.observation_count,
                miss_count=entry.miss_count,
                last_measured_time_s=entry.last_measured_time_s,
                last_window_id=entry.source_window_ids[-1]
                if entry.source_window_ids else None,
                box_corners=_box_corners(entry.geometry, self.box_half_width_m,
                                          self.box_half_height_m),
            ))
        outputs.sort(key=lambda item: item.track_id)
        return outputs

    def all_outputs(self, now_s: float,
                    current_window_id: str | None = None) -> list[TrackOutput]:
        """Like ``step`` but keeps expired entries for offline review."""
        self._refresh_states(now_s, current_window_id)
        outputs = []
        for entry in self.entries:
            age = now_s - entry.last_measured_time_s
            if age <= self.measurement_hold_s and (
                    current_window_id is None
                    or current_window_id in entry.source_window_ids):
                role = ROLE_MEASURED
            elif age <= self.max_coast_s:
                role = ROLE_PREDICTED
            else:
                role = ROLE_EXPIRED
            outputs.append(TrackOutput(
                track_id=entry.track_id, state=entry.state,
                evidence_role=role, geometry=entry.geometry, age_s=age,
                observation_count=entry.observation_count,
                miss_count=entry.miss_count,
                last_measured_time_s=entry.last_measured_time_s,
                last_window_id=entry.source_window_ids[-1]
                if entry.source_window_ids else None,
                box_corners=_box_corners(entry.geometry, self.box_half_width_m,
                                          self.box_half_height_m)))
        outputs.sort(key=lambda item: item.track_id)
        return outputs


def associate_candidate(entries: list[TrackEntry], candidate: dict,
                        measured_time_s: float, window_id: str,
                        gates: AssociationGates) -> list[TrackEntry]:
    """Backward-compatible single-candidate helper.

    New code should use :class:`MultiTargetTracker`; this helper is kept for
    the W5 evidence contract tests and for callers that process one candidate
    per window.
    """
    geometry = TrackGeometry.from_candidate(candidate)
    best = None
    best_gap = None
    for entry in entries:
        if measured_time_s - entry.last_measured_time_s > gates.max_prediction_age_s * 4:
            continue  # keep long-dead tracks out of association entirely
        point_gap = math.dist(geometry.point_on_line, entry.geometry.point_on_line)
        angle = _angle_deg(geometry.direction, entry.geometry.direction)
        if point_gap <= gates.max_point_distance_m and angle <= gates.max_direction_angle_deg:
            if best_gap is None or point_gap < best_gap:
                best = entry
                best_gap = point_gap
    if best is not None:
        best.geometry = geometry
        best.last_measured_time_s = measured_time_s
        best.last_update_time_s = measured_time_s
        best.observation_count += 1
        best.miss_count = 0
        if window_id not in best.source_window_ids:
            best.source_window_ids.append(window_id)
        return entries
    new_id = f"trk-{len(entries):03d}-{geometry.direction[0]:+.3f}"
    entries.append(TrackEntry(new_id, geometry, measured_time_s, 1, [window_id]))
    return entries


def bucket_outputs(entries: list[TrackEntry], current_window_id: str,
                   now_s: float, gates: AssociationGates) -> dict:
    """Backward-compatible three-bucket view of track entries.

    The multi-target tracker has the richer ``step``/``all_outputs`` API; this
    function remains the contract used by existing evidence tests.
    """
    measured, predicted, expired = [], [], []
    for entry in entries:
        age = now_s - entry.last_measured_time_s
        if age < 0:
            raise ValueError("track last-measured time is in the future")
        if current_window_id in entry.source_window_ids and age <= 1e-6:
            measured.append(entry)
        elif age <= gates.max_prediction_age_s:
            predicted.append(entry)
        else:
            expired.append(entry)
    measured.sort(key=lambda e: e.track_id)
    predicted.sort(key=lambda e: e.track_id)
    expired.sort(key=lambda e: e.track_id)
    return {"MEASURED_CURRENT": measured,
            "PREDICTED_RECENT": predicted,
            "EXPIRED_HISTORY": expired}


# ---------------------------------------------------------------------------
# Prior-free causal velocity-filtered playground tracker (M3)
# ---------------------------------------------------------------------------

PLAYGROUND_TRACKER_SCHEMA = "na70-wire-playground-track-v1"

PLAYGROUND_STATUS_BOOTSTRAP = "BOOTSTRAP"
PLAYGROUND_STATUS_NO_TARGET = "NO_TARGET"
PLAYGROUND_STATUS_TENTATIVE = "TENTATIVE"
PLAYGROUND_STATUS_MEASURED = "MEASURED_CURRENT"
PLAYGROUND_STATUS_PREDICTED = "PREDICTED_RECENT"
PLAYGROUND_STATUS_LOST = "LOST"

LENGTH_DIAG_DISABLED = "DISABLED"
LENGTH_DIAG_INITIALIZING = "INITIALIZING"
LENGTH_DIAG_CONSISTENT = "CONSISTENT"
LENGTH_DIAG_RADAR_PARTIAL_SHORT = "RADAR_PARTIAL_SCAN_SHORT"
LENGTH_DIAG_CLUTTER_ELONGATION = "CLUTTER_OR_HOLDER_ELONGATION"
LENGTH_DIAG_INIT_FULL_REVEAL = "INITIAL_FULL_REVEAL_GROWTH"
LENGTH_DIAG_LATE_FULL_REVEAL = "LATE_FULL_REVEAL_GROWTH"
LENGTH_DIAG_INIT_CLEAN_REFINE = "INITIAL_CLEAN_REFINEMENT"
LENGTH_DIAG_COASTING_HOLD = "COASTING_HOLD_LENGTH"
LENGTH_DIAG_HOLDER_BOUND_RECAL = "HOLDER_BOUND_RECALIBRATION"


def select_dynamic_window_with_reason(
    cfg: PlaygroundWindowConfig,
    *,
    is_locked: bool,
    speed_mps: float = 0.0,
    range_m: float | None = None,
    fixed_window_frames: int | None = None,
    deskew_active: bool = False,
    deskew_target_frames: int | None = None,
    deskew_policy_reason: str | None = None,
    relock_range_m: float | None = None,
    tentative_range_m: float | None = None,
) -> tuple[int, str]:
    """Choose causal sliding-window size and human-readable policy reason."""
    if fixed_window_frames is not None:
        return max(1, int(fixed_window_frames)), "FIXED_OVERRIDE"
    far_max_r = float(getattr(cfg, "relock_far_max_range_m", 95.0))
    if not is_locked:
        if (
            relock_range_m is not None
            and np.isfinite(relock_range_m)
            and cfg.static_far_range_m <= float(relock_range_m) <= far_max_r
            and int(getattr(cfg, "relock_far_frames", cfg.init_frames)) > cfg.init_frames
        ):
            chosen = int(getattr(cfg, "relock_far_frames", cfg.init_frames))
            reason = "RELOCK_FAR"
        elif (
            relock_range_m is None
            and tentative_range_m is not None
            and np.isfinite(tentative_range_m)
            and cfg.static_far_range_m <= float(tentative_range_m) <= far_max_r
            and int(getattr(cfg, "tentative_far_frames", 0)) > cfg.init_frames
        ):
            chosen = int(getattr(cfg, "tentative_far_frames", cfg.init_frames))
            reason = "TENTATIVE_FAR"
        else:
            chosen = cfg.init_frames
            reason = "UNLOCKED_INIT"
    elif deskew_active:
        chosen = int(deskew_target_frames) if deskew_target_frames is not None else cfg.max_frames
        reason = deskew_policy_reason or "DESKEW_ACTIVE"
    elif np.isfinite(speed_mps) and abs(speed_mps) >= cfg.moving_speed_thresh_mps:
        chosen = cfg.moving_frames
        reason = "MOVING_RAW"
    elif range_m is not None and np.isfinite(range_m) and range_m >= cfg.static_far_range_m:
        chosen = cfg.static_far_frames
        reason = "STATIC_FAR"
    elif range_m is not None and np.isfinite(range_m) and range_m >= cfg.static_mid_range_m:
        chosen = cfg.static_mid_frames
        reason = "STATIC_MID"
    else:
        chosen = cfg.static_near_frames
        reason = "STATIC_NEAR"
    return int(max(cfg.min_frames, min(cfg.max_frames, chosen))), reason


def select_dynamic_window_frames(
    cfg: PlaygroundWindowConfig,
    *,
    is_locked: bool,
    speed_mps: float = 0.0,
    range_m: float | None = None,
    fixed_window_frames: int | None = None,
    deskew_active: bool = False,
    deskew_target_frames: int | None = None,
    deskew_policy_reason: str | None = None,
) -> int:
    """Choose causal sliding-window size from estimated motion speed, deskew state, & range."""
    chosen, _ = select_dynamic_window_with_reason(
        cfg,
        is_locked=is_locked,
        speed_mps=speed_mps,
        range_m=range_m,
        fixed_window_frames=fixed_window_frames,
        deskew_active=deskew_active,
        deskew_target_frames=deskew_target_frames,
        deskew_policy_reason=deskew_policy_reason,
    )
    return chosen


def _canonical_unit(vec) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float64)
    n = float(np.linalg.norm(arr))
    if n < 1e-12 or not np.isfinite(n):
        return np.array([1.0, 0.0, 0.0], dtype=np.float64)
    u = arr / n
    if u[0] < 0 or (abs(u[0]) < 1e-6 and u[1] < 0):
        u = -u
    return u


def _align_direction(new_dir: np.ndarray, ref_dir: np.ndarray) -> np.ndarray:
    u = new_dir / max(float(np.linalg.norm(new_dir)), 1e-12)
    if float(u @ ref_dir) < 0.0:
        u = -u
    return u


def _box_corners_from_endpoints(
    p0: np.ndarray,
    p1: np.ndarray,
    half_width_m: float,
    half_height_m: float,
    up_vector: np.ndarray | None = None,
) -> list[list[float]]:
    axis = p1 - p0
    length = float(np.linalg.norm(axis))
    if length < 1e-6:
        d = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        d = axis / length
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64) if up_vector is None else np.asarray(up_vector, dtype=np.float64)
    up = up / max(float(np.linalg.norm(up)), 1e-12)
    if float(np.linalg.norm(np.cross(d, up))) < 1e-5:
        up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    lat = np.cross(d, up)
    lat /= max(float(np.linalg.norm(lat)), 1e-12)
    vert = np.cross(lat, d)
    vert /= max(float(np.linalg.norm(vert)), 1e-12)
    # Vertex order matches CloudView.tsx indices:
    # bottom face (0,1,2,3) -> top face (4,5,6,7)
    base = [
        p0 - half_width_m * lat,
        p1 - half_width_m * lat,
        p1 + half_width_m * lat,
        p0 + half_width_m * lat,
    ]
    out = [pt - half_height_m * vert for pt in base] + [pt + half_height_m * vert for pt in base]
    return [[float(v) for v in corner] for corner in out]


def _segment_nearest_range(p0: np.ndarray, p1: np.ndarray) -> float:
    """Exact shortest Euclidean distance from sensor origin to 3D segment [p0, p1]."""
    ab = p1 - p0
    denom = float(ab @ ab)
    if denom <= 1e-12:
        return float(np.linalg.norm(p0))
    t = float(np.clip(-float(p0 @ ab) / denom, 0.0, 1.0))
    return float(np.linalg.norm(p0 + t * ab))


@dataclass
class PlaygroundTrackState:
    track_id: str
    filtered_center_m: np.ndarray
    velocity_mps: np.ndarray
    direction: np.ndarray
    span_m: float
    measured_segment_m: tuple[tuple[float, float, float], tuple[float, float, float]]
    extrapolated_endpoints_m: tuple[tuple[float, float, float], tuple[float, float, float]] | None
    center_range_m: float
    nearest_distance_m: float
    last_direct_frame: int
    last_direct_time_s: float
    last_update_frame: int
    last_update_time_s: float
    direct_hits: int = 1
    miss_count: int = 0
    confirmed: bool = False
    rms_orthogonal_m: float = 0.0
    p95_orthogonal_m: float = 0.0
    sag_amplitude_m: float | None = None
    coverage_fraction: float = 0.0
    largest_internal_gap_m: float = 0.0
    support_point_count: int = 0
    occupied_bins: int = 0
    linearity: float = 0.0
    holder_candidates: tuple[dict, ...] = ()
    outside_box_count: int = 0
    state_time_s: float | None = None
    last_direct_measurement_time_s: float | None = None
    kf_p_pp: float = 0.08
    kf_p_pv: float = 0.0
    kf_p_vv: float = 2.0
    raw_observed_span_m: float | None = None
    raw_observed_segment_m: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None
    locked_length_m: float | None = None
    length_confidence: float = 0.0
    track_confidence: float = 0.0
    length_change_diagnosis: str = LENGTH_DIAG_INITIALIZING
    length_constrained: bool = False
    length_radar_dropout_likely: bool = False
    length_consistent_hits: int = 1
    length_clean_grow_streak: int = 0
    length_clean_grow_samples: tuple[float, ...] = ()
    length_short_recal_streak: int = 0
    length_short_recal_samples: tuple[float, ...] = ()
    length_best_rms_m: float = 0.25
    length_peak_bins: int = 0
    length_peak_points: int = 0
    length_peak_holders: int = 0
    holder_axial_vel_mps: float = 0.0
    holder_axial_hits: int = 0
    last_holder_centroids_m: tuple[tuple[float, float, float], ...] = ()
    last_holder_time_s: float | None = None
    imm: RigidWireIMMPredictor | None = None
    omega_radps: float = 0.0
    accel_mps2: tuple[float, float, float] = (0.0, 0.0, 0.0)
    imm_mode_probs: tuple[float, float, float] = (0.4, 0.4, 0.2)
    conf95_perp_m: float | None = None
    conf95_axial_m: float | None = None
    conf95_endpoint_m: float | None = None
    curve_model: str = "STRAIGHT"
    catenary_sag_m: float = 0.0
    catenary_rms_m: float | None = None
    catenary_apex_m: tuple[float, float, float] | None = None
    catenary_coeffs: tuple[float, float, float] | None = None

    def __post_init__(self) -> None:
        if self.state_time_s is None:
            self.state_time_s = float(self.last_update_time_s)
        if self.last_direct_measurement_time_s is None:
            self.last_direct_measurement_time_s = float(self.last_direct_time_s)
        if self.raw_observed_span_m is None:
            self.raw_observed_span_m = float(self.span_m)
        if self.raw_observed_segment_m is None:
            self.raw_observed_segment_m = self.measured_segment_m
        if self.locked_length_m is None:
            self.locked_length_m = float(self.span_m)

    @property
    def speed_mps(self) -> float:
        return float(np.linalg.norm(self.velocity_mps))


class CausalVelocityWireTracker:
    """Strictly causal multi-track Kalman/alpha-beta velocity tracker with hard direct-age expiry.

    Supports up to ``cfg.max_tracks`` concurrent active/tentative/lost tracks via
    Hungarian 1-to-1 association while keeping backward-compatible single-primary
    properties (``active``, ``tentative``, ``lost``) and output schema.

    Hard invariants:
      * Only accepts updates in non-decreasing frame order (no future leakage).
      * ``PREDICTED_RECENT`` never resets ``last_direct_frame`` or ``miss_count``.
      * When ``frame_index - last_direct_frame > max_direct_age_frames``, an
        active track MUST transition to ``LOST`` (display segment cleared).
      * Returning from ``LOST`` requires a fresh direct measurement passing
        relock geometry gates and emits ``transition = "REACQUIRED"``.
    """

    def __init__(
        self,
        cfg: PlaygroundTrackingConfig | None = None,
        *,
        nominal_fps: float = 10.0,
        min_vel_update_dt_s: float = 0.15,
        holder_axial_ema_alpha: float = 0.55,
        holder_axial_max_speed_mps: float = 2.5,
        holder_match_max_jump_m: float = 2.2,
        holder_axial_min_hits: int = 2,
    ):
        self.cfg = cfg or PlaygroundTrackingConfig()
        self.nominal_fps = float(nominal_fps)
        self.min_vel_update_dt_s = float(min_vel_update_dt_s)
        self.holder_axial_ema_alpha = float(holder_axial_ema_alpha)
        self.holder_axial_max_speed_mps = float(holder_axial_max_speed_mps)
        self.holder_match_max_jump_m = float(holder_match_max_jump_m)
        self.holder_axial_min_hits = int(holder_axial_min_hits)
        self.active_tracks: list[PlaygroundTrackState] = []
        self.tentative_tracks: list[PlaygroundTrackState] = []
        self.lost_tracks: list[PlaygroundTrackState] = []
        self._primary_track_id: str | None = None
        self.last_frame_seen: int | None = None
        self._next_id = 1
        self._imm_cfg = IMMConfig(
            enabled=bool(getattr(self.cfg, "use_imm_predictor", True)),
            static_vel_damp_rate=float(getattr(self.cfg, "imm_static_vel_damp_rate", 2.2)),
            cv_q_accel_mps2=float(getattr(self.cfg, "imm_cv_q_accel_mps2", 0.28)),
            singer_alpha_inv_s=float(getattr(self.cfg, "imm_singer_alpha_inv_s", 1.2)),
            singer_sigma_a_mps2=float(getattr(self.cfg, "imm_singer_sigma_a_mps2", 1.8)),
            max_speed_mps=float(self.cfg.max_speed_mps),
            max_vertical_speed_mps=float(getattr(self.cfg, "max_vertical_speed_mps", 0.45)),
            max_omega_radps=float(getattr(self.cfg, "imm_max_omega_radps", 1.8)),
            forecast_horizons_s=tuple(float(h) for h in getattr(self.cfg, "imm_forecast_horizons_s", (0.2, 0.5, 1.0))),
            mahalanobis_gate_sigma=float(getattr(self.cfg, "imm_mahalanobis_gate_sigma", 3.8)),
        )

    def apply_ego_pose_delta(self, R_dst_from_src: np.ndarray, t_dst_from_src: np.ndarray) -> None:
        """Transform stored track states from previous sensor frame into current sensor frame."""
        R = np.asarray(R_dst_from_src, dtype=np.float64)
        t = np.asarray(t_dst_from_src, dtype=np.float64)
        if R.shape != (3, 3) or t.shape != (3,):
            return

        def _xform_pt(p) -> tuple[float, float, float]:
            v = R @ np.asarray(p, dtype=np.float64) + t
            return (float(v[0]), float(v[1]), float(v[2]))

        for bucket in (self.active_tracks, self.tentative_tracks, self.lost_tracks):
            for trk in bucket:
                if trk.imm is not None:
                    trk.imm.apply_rigid_transform(R, t)
                    trk.accel_mps2 = tuple(float(v) for v in trk.imm.accel_mps2)
                trk.filtered_center_m = R @ trk.filtered_center_m + t
                trk.velocity_mps = R @ trk.velocity_mps
                d_rot = R @ trk.direction
                d_new = _canonical_unit(d_rot)
                if float(d_rot @ d_new) < 0.0:
                    trk.holder_axial_vel_mps = -float(trk.holder_axial_vel_mps)
                trk.direction = d_new
                p0, p1 = trk.measured_segment_m
                trk.measured_segment_m = (_xform_pt(p0), _xform_pt(p1))
                if trk.raw_observed_segment_m is not None:
                    rp0, rp1 = trk.raw_observed_segment_m
                    trk.raw_observed_segment_m = (_xform_pt(rp0), _xform_pt(rp1))
                if trk.extrapolated_endpoints_m is not None:
                    e0, e1 = trk.extrapolated_endpoints_m
                    trk.extrapolated_endpoints_m = (_xform_pt(e0), _xform_pt(e1))
                if trk.last_holder_centroids_m:
                    trk.last_holder_centroids_m = tuple(_xform_pt(hc) for hc in trk.last_holder_centroids_m)
                trk.center_range_m = float(np.linalg.norm(trk.filtered_center_m))

    def _pick_primary(self, tracks: list[PlaygroundTrackState]) -> PlaygroundTrackState | None:
        if not tracks:
            return None
        if self._primary_track_id is not None:
            for trk in tracks:
                if trk.track_id == self._primary_track_id:
                    return trk
        return max(
            tracks,
            key=lambda t: (
                t.direct_hits,
                round(float(t.track_confidence), 2),
                -round(float(t.rms_orthogonal_m), 3),
                t.span_m,
                -t.miss_count,
            ),
        )

    @property
    def active(self) -> PlaygroundTrackState | None:
        return self._pick_primary(self.active_tracks)

    @active.setter
    def active(self, value: PlaygroundTrackState | None) -> None:
        if value is None:
            self.active_tracks.clear()
        else:
            self.active_tracks = [value]
            self._primary_track_id = value.track_id

    @property
    def tentative(self) -> PlaygroundTrackState | None:
        return self._pick_primary(self.tentative_tracks)

    @tentative.setter
    def tentative(self, value: PlaygroundTrackState | None) -> None:
        if value is None:
            self.tentative_tracks.clear()
        else:
            self.tentative_tracks = [value]

    @property
    def lost(self) -> PlaygroundTrackState | None:
        return self._pick_primary(self.lost_tracks)

    @lost.setter
    def lost(self, value: PlaygroundTrackState | None) -> None:
        if value is None:
            self.lost_tracks.clear()
        else:
            self.lost_tracks = [value]

    def reset(self) -> None:
        self.active_tracks.clear()
        self.tentative_tracks.clear()
        self.lost_tracks.clear()
        self._primary_track_id = None
        self.last_frame_seen = None
        self._next_id = 1

    def _mint_id(self) -> str:
        tid = f"pw-{self._next_id:04d}"
        self._next_id += 1
        return tid

    def _safe_dt(self, now_frame: int, now_time_s: float, prev_frame: int, prev_time_s: float) -> float:
        df = now_frame - prev_frame
        if df <= 0:
            return 0.0
        dt_t = now_time_s - prev_time_s
        if np.isfinite(dt_t) and 0.01 <= dt_t <= max(2.0, df / self.nominal_fps * 3.0):
            return float(dt_t)
        return float(df) / self.nominal_fps

    def _safe_target_dt(self, track: PlaygroundTrackState, frame_index: int, target_time_s: float) -> float:
        """Compute time delta from ``track.state_time_s`` to ``target_time_s`` with rollback/jump guards."""
        base_t = track.state_time_s if track.state_time_s is not None else track.last_update_time_s
        dt_raw = float(target_time_s) - float(base_t)
        df = max(0, int(frame_index) - int(track.last_update_frame))
        fps = max(self.nominal_fps, 1e-6)
        max_dt = max(2.0, (float(df) / fps) * 3.0 + 1.5)
        if math.isfinite(dt_raw) and -1.0 <= dt_raw <= max_dt:
            return dt_raw
        return float(df) / fps

    def _clamp_velocity(self, v: np.ndarray) -> np.ndarray:
        speed = float(np.linalg.norm(v))
        if not np.isfinite(speed):
            return np.zeros(3, dtype=np.float64)
        if speed > self.cfg.max_speed_mps:
            return v * (self.cfg.max_speed_mps / speed)
        return v

    def predict_center(
        self,
        track: PlaygroundTrackState,
        frame_index: int,
        time_s: float,
        *,
        target_time_s: float | None = None,
    ) -> np.ndarray:
        t_tgt = float(time_s) if target_time_s is None else float(target_time_s)
        dt = self._safe_target_dt(track, frame_index, t_tgt)
        if dt == 0.0:
            return track.filtered_center_m.copy()
        if dt < 0.0:
            decay = 1.0
        else:
            far_grace = int(getattr(self.cfg, "far_velocity_decay_grace_misses", self.cfg.velocity_decay_grace_misses))
            far_rng = float(getattr(self.cfg, "far_coast_range_m", 60.0))
            grace = (
                max(int(self.cfg.velocity_decay_grace_misses), far_grace)
                if (math.isfinite(float(track.center_range_m)) and float(track.center_range_m) >= far_rng)
                else int(self.cfg.velocity_decay_grace_misses)
            )
            decay = (
                1.0
                if track.miss_count <= grace
                else max(0.0, 1.0 - self.cfg.velocity_decay_per_miss * (track.miss_count - grace))
            )
        if getattr(self.cfg, "use_imm_predictor", False) and track.imm is not None and dt > 0.0:
            x_p, _, _ = track.imm.predict_state(dt * decay)
            return x_p[0:3].copy()
        return track.filtered_center_m + track.velocity_mps * (dt * decay)

    def predict_direction(
        self,
        track: PlaygroundTrackState,
        frame_index: int,
        time_s: float,
        *,
        target_time_s: float | None = None,
    ) -> np.ndarray:
        if getattr(self.cfg, "use_imm_predictor", False) and track.imm is not None:
            t_tgt = float(time_s) if target_time_s is None else float(target_time_s)
            dt = self._safe_target_dt(track, frame_index, t_tgt)
            if dt > 0.0:
                _, _, d_p = track.imm.predict_state(dt)
                return _canonical_unit(d_p)
        return track.direction.copy()

    def enforce_direct_age(self, frame_index: int, time_s: float) -> bool:
        """Expire any active track whose direct observation age exceeds limit."""
        primary_before = self.active
        primary_expired = False
        kept_active: list[PlaygroundTrackState] = []
        for trk in self.active_tracks:
            age = frame_index - trk.last_direct_frame
            if age > self.cfg.max_direct_age_frames:
                self.lost_tracks.append(trk)
                if primary_before is not None and trk.track_id == primary_before.track_id:
                    primary_expired = True
            else:
                kept_active.append(trk)
        self.active_tracks = kept_active
        # Prune stale tentative & expired lost tracks cleanly.
        self.tentative_tracks = [
            t for t in self.tentative_tracks
            if (frame_index - t.last_direct_frame) <= self.cfg.max_direct_age_frames
        ]
        self.lost_tracks = [
            t for t in self.lost_tracks
            if (frame_index - t.last_direct_frame) <= self.cfg.relock_memory_frames
        ][-self.cfg.max_tracks:]
        return primary_expired

    def _corridor_for_track(
        self,
        trk: PlaygroundTrackState,
        frame_index: int,
        time_s: float,
        *,
        target_time_s: float | None = None,
    ) -> dict:
        pred_center = self.predict_center(trk, frame_index, time_s, target_time_s=target_time_s)
        pred_dir = self.predict_direction(trk, frame_index, time_s, target_time_s=target_time_s)
        pred_range = float(np.linalg.norm(pred_center))
        base_lat = max(self.cfg.local_corridor_radial_min_m, self.cfg.local_corridor_radial_per_m * pred_range)
        # Covariance-informed corridor expansion during high-uncertainty maneuvers (bounded)
        if getattr(self.cfg, "use_imm_predictor", False) and trk.conf95_perp_m is not None:
            base_lat = max(base_lat, min(2.8, float(trk.conf95_perp_m) * 0.95))
        gate_lat = base_lat + self.cfg.local_gate_growth_per_miss_m * trk.miss_count
        gate_vert = self.cfg.local_corridor_vertical_m + self.cfg.local_gate_growth_per_miss_m * trk.miss_count
        half_len = max(4.5, trk.span_m * 0.5 + self.cfg.local_corridor_end_pad_m)
        return {
            "track_id": trk.track_id,
            "center_m": pred_center,
            "direction": pred_dir,
            "gate_lat_m": float(gate_lat),
            "gate_vert_m": float(gate_vert),
            "half_len_m": float(half_len),
            "prev_span_m": float(trk.span_m),
            "miss_count": int(trk.miss_count),
        }

    def local_corridor_spec(
        self,
        frame_index: int,
        time_s: float,
        *,
        target_time_s: float | None = None,
    ) -> dict | None:
        """Return orientation-free predicted search corridor for the primary active track."""
        trk = self.active
        if trk is None:
            return None
        return self._corridor_for_track(trk, frame_index, time_s, target_time_s=target_time_s)

    def all_local_corridor_specs(
        self,
        frame_index: int,
        time_s: float,
        *,
        target_time_s: float | None = None,
    ) -> list[dict]:
        """Return predicted search corridors for all active tracks."""
        return [
            self._corridor_for_track(trk, frame_index, time_s, target_time_s=target_time_s)
            for trk in self.active_tracks
        ]

    def _relock_spec_for_track(self, trk: PlaygroundTrackState, frame_index: int, time_s: float) -> dict | None:
        age = frame_index - trk.last_direct_frame
        if age > self.cfg.relock_memory_frames:
            return None
        dt = min(max(0.0, self._safe_target_dt(trk, frame_index, time_s)), 3.0)
        pred_center = trk.filtered_center_m + trk.velocity_mps * dt
        pred_range = float(np.linalg.norm(pred_center))
        gate = (
            max(self.cfg.relock_gate_min_m, self.cfg.relock_gate_per_m * pred_range)
            + self.cfg.relock_growth_per_s * (age / self.nominal_fps)
        )
        return {
            "track_id": trk.track_id,
            "center_m": pred_center,
            "pred_range_m": pred_range,
            "direction": trk.direction.copy(),
            "gate_m": float(gate),
            "prev_span_m": float(trk.span_m),
            "age_frames": int(age),
        }

    def relock_corridor_spec(self, frame_index: int, time_s: float) -> dict | None:
        """Return widened search envelope if a primary LOST track is still within relock memory."""
        trk = self.lost
        if trk is None:
            return None
        spec = self._relock_spec_for_track(trk, frame_index, time_s)
        if spec is None:
            self.lost_tracks = [t for t in self.lost_tracks if t.track_id != trk.track_id]
        return spec

    def _matches_track(self, trk: PlaygroundTrackState, cand: dict, frame_index: int, time_s: float) -> tuple[bool, float]:
        meas_t = cand.get("measurement_time_s")
        target_t = float(meas_t) if (meas_t is not None and math.isfinite(float(meas_t))) else None
        pred_c = self.predict_center(trk, frame_index, time_s, target_time_s=target_t)
        pred_d = self.predict_direction(trk, frame_index, time_s, target_time_s=target_t)
        c_meas = np.asarray(cand["center_m"], dtype=np.float64)
        d_meas = _canonical_unit(cand["direction"])
        diff = c_meas - pred_c
        # Decompose innovation into perpendicular (strict) vs axial (wire-aperture tolerant):
        # non-repetitive scan petals illuminate shifting sub-segments along a 1-D wire.
        along_jump = abs(float(diff @ pred_d))
        perp_jump = float(np.linalg.norm(diff - (diff @ pred_d) * pred_d))
        growth = self.cfg.local_gate_growth_per_miss_m * trk.miss_count
        max_perp = max(1.5, self.cfg.max_assoc_center_jump_m * 0.65) + growth
        max_along = self.cfg.max_assoc_center_jump_m + 0.35 * trk.span_m + growth
        if perp_jump > max_perp or along_jump > max_along:
            return False, float("inf")
        angle = min(_angle_deg(d_meas, pred_d), _angle_deg(d_meas, trk.direction))
        max_ang = self.cfg.max_assoc_angle_deg
        # Anti-crossover runner hijack guard (active ONLY when semantics.enabled=True and
        # an independently tracked pedestrian_runner is within runner_hijack_dist_m).
        if cand.get("_runner_hijack_guard_active"):
            max_ang = max_ang * 0.70
            p_wire_c = cand.get("semantic_p_wire")
            p_floor = float(cand.get("_runner_hijack_wire_prob_floor", 0.35))
            if p_wire_c is not None and float(p_wire_c) < p_floor:
                return False, float("inf")
        if angle > max_ang:
            return False, float("inf")
        if trk.span_m > 2.0 and cand["span_m"] < trk.span_m * self.cfg.tracking_min_span_ratio:
            return False, float("inf")
        score = (
            perp_jump / max(max_perp, 1e-6)
            + 0.25 * along_jump / max(max_along, 1e-6)
            + 0.5 * angle / max(self.cfg.max_assoc_angle_deg, 1e-6)
        )
        if getattr(self.cfg, "use_imm_predictor", False) and trk.imm is not None:
            t_tgt = float(time_s) if target_t is None else target_t
            dt_m = max(0.0, self._safe_target_dt(trk, frame_index, t_tgt))
            maha = trk.imm.mahalanobis_distance(c_meas, d_meas, dt_m)
            score = 0.75 * score + 0.25 * (maha / max(float(getattr(self.cfg, "imm_mahalanobis_gate_sigma", 3.8)), 1.0))
        if "semantic_p_wire" in cand and cand["semantic_p_wire"] is not None:
            w_sem = float(cand.get("_semantic_score_weight", 0.30))
            p_w = float(np.clip(cand["semantic_p_wire"], 0.0, 1.0))
            score = score * (1.0 + w_sem * (1.0 - p_w))
        return True, score

    def _matches_active(self, cand: dict, frame_index: int, time_s: float) -> tuple[bool, float]:
        trk = self.active
        if trk is None:
            return False, float("inf")
        return self._matches_track(trk, cand, frame_index, time_s)

    def _matches_relock_track(self, trk: PlaygroundTrackState, cand: dict, spec: dict) -> tuple[bool, float]:
        c_meas = np.asarray(cand["center_m"], dtype=np.float64)
        d_meas = _canonical_unit(cand["direction"])
        pred_c = spec["center_m"]
        dist_center = float(np.linalg.norm(c_meas - pred_c))
        if dist_center > spec["gate_m"] + self.cfg.relock_max_jump_m * 0.5:
            return False, float("inf")
        if abs(float(cand["center_range_m"]) - spec["pred_range_m"]) > self.cfg.relock_max_jump_m:
            return False, float("inf")
        cos = abs(float(d_meas @ trk.direction))
        if cos < self.cfg.relock_min_direction_cos:
            return False, float("inf")
        if cand["span_m"] < trk.span_m * self.cfg.relock_min_span_ratio:
            return False, float("inf")
        return True, dist_center

    def _matches_relock(self, cand: dict, spec: dict) -> tuple[bool, float]:
        trk = self.lost
        if trk is None:
            return False, float("inf")
        return self._matches_relock_track(trk, cand, spec)

    def _matches_tentative_track(self, trk: PlaygroundTrackState, cand: dict, frame_index: int, time_s: float) -> tuple[bool, float]:
        if frame_index - trk.last_direct_frame > self.cfg.max_direct_age_frames:
            return False, float("inf")
        c_meas = np.asarray(cand["center_m"], dtype=np.float64)
        d_meas = _canonical_unit(cand["direction"])
        jump = float(np.linalg.norm(c_meas - trk.filtered_center_m))
        angle = _angle_deg(d_meas, trk.direction)
        if jump <= self.cfg.max_assoc_center_jump_m * 1.3 and angle <= self.cfg.max_assoc_angle_deg * 1.25:
            return True, jump
        return False, float("inf")

    def _matches_tentative(self, cand: dict, frame_index: int, time_s: float) -> bool:
        trk = self.tentative
        if trk is None:
            return False
        ok, _ = self._matches_tentative_track(trk, cand, frame_index, time_s)
        return ok

    def _compute_track_confidence(
        self,
        *,
        direct_hits: int,
        rms: float,
        linearity: float,
        occupied_bins: int,
        coverage_fraction: float,
        length_confidence: float,
        prev_conf: float,
        length_diag: str,
    ) -> float:
        """Strictly causal [0, 1] lock confidence combining persistence, geometry, support, & length lock."""
        c_hits = 1.0 - math.exp(-float(max(direct_hits, 1)) / max(self.cfg.confidence_hits_tau, 0.5))
        c_geom = (
            0.65 * float(np.clip(1.0 - float(rms) / 0.30, 0.25, 1.0))
            + 0.35 * float(np.clip((float(linearity) - 0.80) / 0.16, 0.25, 1.0))
        )
        c_sup = (
            0.55 * float(np.clip(float(occupied_bins) / 8.0, 0.35, 1.0))
            + 0.45 * float(np.clip(float(coverage_fraction) / 0.65, 0.35, 1.0))
        )
        c_len = 0.40 + 0.60 * float(np.clip(length_confidence, 0.0, 1.0))
        inst = c_hits * (0.40 * c_geom + 0.25 * c_sup + 0.35 * c_len)
        if prev_conf > 0.0:
            if length_diag == LENGTH_DIAG_RADAR_PARTIAL_SHORT:
                inst = max(inst, prev_conf * 0.94)
            elif length_diag == LENGTH_DIAG_CLUTTER_ELONGATION:
                inst = max(inst * 0.96, prev_conf * 0.92)
            conf = 0.55 * inst + 0.45 * prev_conf
        else:
            conf = inst
        return float(np.clip(conf, 0.0, 0.999))

    def _resolve_inextensible_length(
        self,
        prev: PlaygroundTrackState,
        cand: dict,
        *,
        raw_seg: tuple[tuple[float, float, float], tuple[float, float, float]],
        d_aligned: np.ndarray,
        pred_center: np.ndarray,
    ) -> dict:
        """Enforce causal physical rope-length constancy & diagnose partial radar scans vs clutter.

        Physical principles:
          1. A real rope does not stretch longer after lock (suppresses unstripped-holder / clutter spikes).
          2. A real rope does not shrink shorter after lock (never abruptly shrinks on radar petal dropout).
          3. When observed span deviates from locked length, prioritize diagnosing radar partial scan
             (endpoint inset, subset of predicted span, wide holders, or scan sparsity) and anchor the
             constant-length segment onto the current frame's directly measured 3D line.
        """
        rp0 = np.asarray(raw_seg[0], dtype=np.float64)
        rp1 = np.asarray(raw_seg[1], dtype=np.float64)
        if float((rp1 - rp0) @ d_aligned) < 0.0:
            rp0, rp1 = rp1, rp0
        raw_center = 0.5 * (rp0 + rp1)
        raw_vec = rp1 - rp0
        raw_norm = float(np.linalg.norm(raw_vec))
        d_line = raw_vec / raw_norm if raw_norm > 1e-9 else d_aligned.copy()
        l_obs = max(float(cand["span_m"]), raw_norm, 1e-6)
        rms = float(cand.get("rms_orthogonal_m", 0.1))
        cov = float(cand.get("coverage_fraction", 0.5))
        bins = int(cand.get("occupied_bins", 4))
        pts = int(cand.get("support_point_count", 10))
        gap = float(cand.get("largest_internal_gap_m", 0.0))
        rng = float(cand.get("center_range_m", 40.0))
        holders = cand.get("holder_candidates") or ()
        n_holders = len(holders)

        l_lock_prev = float(prev.locked_length_m if prev.locked_length_m is not None else prev.span_m)
        l_conf_prev = float(prev.length_confidence)
        grow_streak = int(prev.length_clean_grow_streak)
        grow_samples = list(prev.length_clean_grow_samples)
        short_recal_streak = int(getattr(prev, "length_short_recal_streak", 0))
        short_recal_samples = list(getattr(prev, "length_short_recal_samples", ()))
        consistent_hits = int(prev.length_consistent_hits)

        if not self.cfg.length_lock_enabled:
            return {
                "seg": (tuple(float(v) for v in rp0), tuple(float(v) for v in rp1)),
                "center": raw_center,
                "span_m": l_obs,
                "locked_length_m": l_obs,
                "length_confidence": min(0.99, l_conf_prev + 0.15 * (1.0 - l_conf_prev)),
                "diagnosis": LENGTH_DIAG_DISABLED,
                "constrained": False,
                "radar_dropout_likely": False,
                "consistent_hits": consistent_hits + 1,
                "grow_streak": 0,
                "grow_samples": (),
                "short_recal_streak": 0,
                "short_recal_samples": (),
                "raw_span_stable": abs(l_obs - prev.span_m) <= max(1.2, 0.25 * prev.span_m),
            }

        tol_m = max(self.cfg.length_consistent_tol_m, self.cfg.length_consistent_tol_ratio * l_lock_prev)
        is_clean = rms <= self.cfg.length_clean_rms_m
        is_locked = l_conf_prev >= self.cfg.length_lock_confidence

        pred_s_mid = float((pred_center - raw_center) @ d_line)
        pred_s_lo = pred_s_mid - 0.5 * l_lock_prev
        pred_s_hi = pred_s_mid + 0.5 * l_lock_prev
        obs_s_lo = -0.5 * l_obs
        obs_s_hi = +0.5 * l_obs

        holder_s_vals = sorted(
            float((np.asarray(h["centroid_m"], dtype=np.float64) - raw_center) @ d_line)
            for h in holders
            if isinstance(h, dict) and h.get("centroid_m") is not None
        )
        holder_span_m = (holder_s_vals[-1] - holder_s_vals[0]) if len(holder_s_vals) >= 2 else None
        holder_mid_s = (0.5 * (holder_s_vals[0] + holder_s_vals[-1])) if len(holder_s_vals) >= 2 else None
        holder_upper_m = (
            max(1.8, float(holder_span_m) - 2.0 * float(getattr(self.cfg, "length_holder_body_margin_m", 0.28)))
            if (getattr(self.cfg, "length_holder_upper_bound_enabled", True) and holder_span_m is not None and holder_span_m >= 2.0)
            else None
        )

        recess_lo = obs_s_lo - pred_s_lo
        recess_hi = pred_s_hi - obs_s_hi
        end_tol = self.cfg.length_end_anchor_tol_m
        one_end_anchored = (
            (abs(recess_lo) <= end_tol and recess_hi > tol_m * 0.5)
            or (abs(recess_hi) <= end_tol and recess_lo > tol_m * 0.5)
        )
        subset_of_pred = (recess_lo >= -end_tol) and (recess_hi >= -end_tol)
        holders_confirm_full = holder_span_m is not None and holder_span_m >= l_lock_prev * 0.85
        sparse_scan = (
            cov < 0.85
            or gap >= 1.2
            or bins < max(4, int(prev.length_peak_bins * 0.85))
            or pts < max(15, int(prev.length_peak_points * 0.75))
            or rng >= 45.0
        )

        delta_m = l_obs - l_lock_prev
        l_lock_new = l_lock_prev
        l_conf_new = l_conf_prev
        diagnosis = LENGTH_DIAG_CONSISTENT
        constrained = False
        radar_dropout_likely = False
        raw_span_stable = abs(delta_m) <= tol_m

        if delta_m < -tol_m:
            # Observed SHORTER than locked physical length.
            grow_streak = 0
            grow_samples = []
            # During early low-confidence initialization ONLY, allow a much cleaner
            # near-full observation (>= length_init_refine_ratio) to trim an initially
            # noisy/cluttered acquisition overshoot; never allow partial-scan drops!
            cleaner_init_refine = (
                (not is_locked)
                and (l_obs >= l_lock_prev * self.cfg.length_init_refine_ratio)
                and (
                    (rms <= prev.length_best_rms_m * 0.85 and rms <= self.cfg.length_clean_rms_m * 1.20)
                    or (
                        n_holders >= 2
                        and prev.length_peak_holders < 2
                        and rms <= self.cfg.length_clean_rms_m
                        and l_obs >= l_lock_prev * 0.80
                    )
                )
            )
            # Controlled downward recalibration ONLY when BOTH holders consistently bracket
            # a clean shorter physical net span across K >= length_downward_recal_hits updates.
            dual_holder_shorter = (
                is_locked
                and holder_upper_m is not None
                and is_clean
                and cov >= 0.55
                and holder_upper_m < l_lock_prev - tol_m * 0.85
            )
            if dual_holder_shorter:
                recal_target = max(l_obs, min(holder_upper_m, l_lock_prev - 0.10))
                short_recal_streak += 1
                short_recal_samples.append(recal_target)
                recal_k = int(getattr(self.cfg, "length_downward_recal_hits", 8))
                if len(short_recal_samples) > recal_k:
                    short_recal_samples = short_recal_samples[-recal_k:]
            else:
                short_recal_streak = 0
                short_recal_samples = []

            if cleaner_init_refine:
                target_ref = min(l_obs, holder_upper_m) if holder_upper_m is not None else l_obs
                l_lock_new = 0.35 * l_lock_prev + 0.65 * target_ref
                l_conf_new = min(self.cfg.length_lock_confidence - 0.05, l_conf_prev + 0.14)
                diagnosis = LENGTH_DIAG_INIT_CLEAN_REFINE
                constrained = abs(l_lock_new - l_obs) > 0.05
                radar_dropout_likely = False
            elif dual_holder_shorter and short_recal_streak >= int(getattr(self.cfg, "length_downward_recal_hits", 8)):
                recal_alpha = float(getattr(self.cfg, "length_downward_recal_ema_alpha", 0.25))
                med_bound = float(np.median(short_recal_samples))
                l_lock_new = (1.0 - recal_alpha) * l_lock_prev + recal_alpha * med_bound
                l_conf_new = max(self.cfg.length_lock_confidence, l_conf_prev * 0.96)
                diagnosis = LENGTH_DIAG_HOLDER_BOUND_RECAL
                constrained = abs(l_lock_new - l_obs) > 0.05
                radar_dropout_likely = False
                short_recal_streak = 0
                short_recal_samples = []
            else:
                # Priority diagnosis: radar partial scan / dropout -> DO NOT shrink locked rope!
                l_lock_new = l_lock_prev
                diagnosis = LENGTH_DIAG_RADAR_PARTIAL_SHORT
                constrained = True
                radar_dropout_likely = bool(
                    one_end_anchored or subset_of_pred or holders_confirm_full or sparse_scan
                )
                # Preserve lock confidence floor so intermittent petal dropouts never unlock length.
                floor_c = min(l_conf_prev, self.cfg.length_lock_confidence) if is_locked else l_conf_prev * 0.96
                l_conf_new = max(floor_c, l_conf_prev * 0.99)
        elif delta_m > tol_m:
            # Observed LONGER than locked physical length.
            short_recal_streak = 0
            short_recal_samples = []
            if not is_locked:
                good_reveal = (
                    (rms <= max(self.cfg.length_clean_rms_m * 1.45, prev.length_best_rms_m * 2.2 + 0.04))
                    and (bins >= max(5, prev.length_peak_bins - 1))
                    and (cov >= 0.35)
                )
                if good_reveal:
                    # Initial hits only caught a partial span; radar has now revealed the full rope.
                    # During unconfirmed TENTATIVE, jump immediately (blend=1.0) so partial fragments
                    # never drag down the first confirmed lock.
                    obs_capped = (
                        min(l_obs, holder_upper_m + 0.35)
                        if (holder_upper_m is not None and is_clean and holder_upper_m >= l_lock_prev)
                        else l_obs
                    )
                    blend = 1.0 if (not prev.confirmed or l_conf_prev <= 0.35) else 0.85
                    l_lock_new = (1.0 - blend) * l_lock_prev + blend * obs_capped
                    noisy_reveal = rms > self.cfg.length_clean_rms_m * 1.20
                    max_reveal_c = 0.32 if noisy_reveal else 0.48
                    l_conf_new = max(
                        0.24,
                        min(max_reveal_c, 0.20 + 0.022 * bins + (0.10 if (n_holders >= 2 and not noisy_reveal) else 0.0)),
                    )
                    consistent_hits = 1
                    grow_streak = 0
                    grow_samples = []
                    diagnosis = LENGTH_DIAG_INIT_FULL_REVEAL
                    constrained = abs(l_lock_new - l_obs) > 0.05
                else:
                    l_lock_new = l_lock_prev
                    diagnosis = LENGTH_DIAG_CLUTTER_ELONGATION
                    constrained = True
            else:
                # Already confidently locked -> inextensible rope does not grow on clutter/holder leakage.
                clean_late_grow = (
                    is_clean
                    and cov >= self.cfg.length_late_grow_min_coverage
                    and bins >= self.cfg.length_late_grow_min_bins
                    and (prev.length_peak_holders < 2 or n_holders >= 2)
                )
                if clean_late_grow:
                    grow_streak += 1
                    obs_g = min(l_obs, holder_upper_m + 0.35) if (holder_upper_m is not None and holder_upper_m >= l_lock_prev) else l_obs
                    grow_samples.append(obs_g)
                    if len(grow_samples) > self.cfg.length_unlock_grow_hits:
                        grow_samples = grow_samples[-self.cfg.length_unlock_grow_hits:]
                else:
                    grow_streak = 0
                    grow_samples = []

                if grow_streak >= self.cfg.length_unlock_grow_hits:
                    l_lock_new = float(np.median(grow_samples))
                    l_conf_new = float(self.cfg.length_lock_confidence)
                    consistent_hits = 2
                    grow_streak = 0
                    grow_samples = []
                    diagnosis = LENGTH_DIAG_LATE_FULL_REVEAL
                    constrained = abs(l_lock_new - l_obs) > 0.05
                else:
                    l_lock_new = l_lock_prev
                    diagnosis = LENGTH_DIAG_CLUTTER_ELONGATION
                    constrained = True
        else:
            # Consistent with locked length: reinforce confidence and freeze length gently.
            grow_streak = 0
            grow_samples = []
            short_recal_streak = 0
            short_recal_samples = []
            consistent_hits += 1
            noisy_frame = rms > self.cfg.length_clean_rms_m * 1.20
            if noisy_frame:
                gain = 0.08
                step_bonus = 0.03
            else:
                gain = (
                    0.18
                    + (0.06 if is_clean else 0.0)
                    + (0.06 if bins >= 8 else 0.0)
                    + (0.06 if n_holders >= 2 else 0.0)
                )
                step_bonus = 0.06
            l_conf_new = min(0.99, l_conf_prev + gain * (1.0 - l_conf_prev) + step_bonus)
            # Do not prematurely lock length from noisy high-RMS frames alone unless
            # >= 5 consistent frames confirm that the far-range wire itself is noisy.
            if (not is_locked) and noisy_frame and consistent_hits < 5:
                l_conf_new = min(l_conf_new, self.cfg.length_lock_confidence - 0.08)
            if not is_locked:
                alpha_l = 0.30 if is_clean else (0.08 if noisy_frame else 0.18)
            elif l_conf_prev >= 0.90:
                alpha_l = self.cfg.length_locked_ema_alpha * 0.25
            else:
                alpha_l = self.cfg.length_locked_ema_alpha
            obs_c = min(l_obs, holder_upper_m + 0.35) if (holder_upper_m is not None and is_clean and l_obs > holder_upper_m + 0.35) else l_obs
            l_lock_new = (1.0 - alpha_l) * l_lock_prev + alpha_l * obs_c
            diagnosis = LENGTH_DIAG_CONSISTENT
            constrained = abs(l_lock_new - l_obs) > 0.05

        # Use a short-span-damped axis direction when reconstructing endpoints so a 2-3 m
        # partial-scan fragment's ~2 deg angular noise does not lever-arm whip the far end.
        if diagnosis == LENGTH_DIAG_RADAR_PARTIAL_SHORT and l_obs < 0.70 * l_lock_new:
            span_frac = float(np.clip(l_obs / max(l_lock_new, 1e-6), 0.20, 0.70))
            dir_w = 0.20 + 0.55 * ((span_frac - 0.20) / 0.50)
            d_axis = _canonical_unit(dir_w * d_line + (1.0 - dir_w) * prev.direction)
            if float(d_axis @ d_line) < 0.0:
                d_axis = -d_axis
        else:
            d_axis = _canonical_unit(0.75 * d_line + 0.25 * prev.direction)
            if float(d_axis @ d_line) < 0.0:
                d_axis = -d_axis

        pred_s_mid_ax = float((pred_center - raw_center) @ d_axis)
        holder_mid_ax = None
        if len(holders) >= 2:
            hs_ax = sorted(
                float((np.asarray(h["centroid_m"], dtype=np.float64) - raw_center) @ d_axis)
                for h in holders
                if isinstance(h, dict) and h.get("centroid_m") is not None
            )
            if len(hs_ax) >= 2:
                holder_mid_ax = 0.5 * (hs_ax[0] + hs_ax[-1])

        # Closed-form endpoint-anchored placement of [out_s_lo, out_s_hi] with exact length l_lock_new:
        # - When l_obs <= l_lock_new (partial scan): covers all directly observed points while staying
        #   closest to the predicted/holder-anchored interval.
        # - When l_obs > l_lock_new (clutter elongation): stays contained inside observed span closest
        #   to the predicted/holder-anchored interval, trimming the contaminated end automatically.
        anchor_mid = pred_s_mid_ax
        if holder_mid_ax is not None and self.cfg.length_holder_anchor_weight > 0.0:
            w_h = float(self.cfg.length_holder_anchor_weight)
            anchor_mid = (1.0 - w_h) * pred_s_mid_ax + w_h * holder_mid_ax
        anchor_s_lo = anchor_mid - 0.5 * l_lock_new
        a = obs_s_lo
        b = obs_s_hi - l_lock_new
        out_s_lo = float(np.clip(anchor_s_lo, min(a, b), max(a, b)))
        out_s_hi = out_s_lo + l_lock_new
        out_p0 = raw_center + out_s_lo * d_axis
        out_p1 = raw_center + out_s_hi * d_axis
        out_center = 0.5 * (out_p0 + out_p1)
        out_seg = (
            (float(out_p0[0]), float(out_p0[1]), float(out_p0[2])),
            (float(out_p1[0]), float(out_p1[1]), float(out_p1[2])),
        )
        return {
            "seg": out_seg,
            "center": out_center,
            "direction": _canonical_unit(d_axis),
            "span_m": float(l_lock_new),
            "locked_length_m": float(l_lock_new),
            "length_confidence": float(np.clip(l_conf_new, 0.0, 0.99)),
            "diagnosis": diagnosis,
            "constrained": bool(constrained),
            "radar_dropout_likely": bool(radar_dropout_likely),
            "consistent_hits": int(consistent_hits),
            "grow_streak": int(grow_streak),
            "grow_samples": tuple(float(v) for v in grow_samples),
            "short_recal_streak": int(short_recal_streak),
            "short_recal_samples": tuple(float(v) for v in short_recal_samples),
            "raw_span_stable": bool(raw_span_stable),
        }

    def _extract_holder_centroids(
        self,
        holders: tuple[dict, ...],
    ) -> tuple[tuple[float, float, float], ...]:
        out: list[tuple[float, float, float]] = []
        for h in holders:
            if isinstance(h, dict) and h.get("centroid_m") is not None:
                c = h["centroid_m"]
                if len(c) == 3 and all(math.isfinite(float(v)) for v in c):
                    out.append((float(c[0]), float(c[1]), float(c[2])))
        return tuple(out)

    def _update_holder_axial_velocity(
        self,
        prev: PlaygroundTrackState,
        cur_holders: tuple[tuple[float, float, float], ...],
        d_smooth: np.ndarray,
        meas_t: float,
        *,
        is_reacquire: bool = False,
    ) -> tuple[float, int, tuple[tuple[float, float, float], ...], float | None, bool, bool]:
        """Strictly causal holder-anchored axial velocity update.

        Returns `(vel_mps, hits, next_centroids, next_time_s, matched_now, pair_consistent)`.
        """
        if is_reacquire:
            return (
                0.0,
                0,
                cur_holders,
                meas_t if cur_holders else None,
                False,
                False,
            )

        sign = -1.0 if float(d_smooth @ prev.direction) < 0.0 else 1.0
        prev_ax = sign * float(prev.holder_axial_vel_mps)
        prev_hits = int(prev.holder_axial_hits)
        prev_holders = prev.last_holder_centroids_m
        prev_t = prev.last_holder_time_s

        if not cur_holders:
            decayed = prev_ax * 0.75
            next_hits = max(0, prev_hits - 1) if abs(decayed) < 0.15 else prev_hits
            # Keep previous holder centroids briefly so a single missed-holder update can bridge.
            if prev_t is not None and math.isfinite(float(prev_t)) and 0.0 <= (meas_t - float(prev_t)) <= 1.8:
                return decayed, next_hits, prev_holders, prev_t, False, False
            return decayed, 0, (), None, False, False

        if not prev_holders or prev_t is None or not math.isfinite(float(prev_t)):
            return prev_ax * 0.75, 0, cur_holders, meas_t, False, False

        dt_h = float(meas_t) - float(prev_t)
        if not math.isfinite(dt_h) or dt_h < self.min_vel_update_dt_s or dt_h > 1.8:
            # Time rollback or stale holder memory: refresh anchor without velocity spike.
            next_ax = prev_ax if (math.isfinite(dt_h) and dt_h < self.min_vel_update_dt_s) else prev_ax * 0.5
            next_h = prev_hits if (math.isfinite(dt_h) and dt_h < self.min_vel_update_dt_s) else 0
            return next_ax, next_h, cur_holders, meas_t, False, False

        prev_arr = np.asarray(prev_holders, dtype=np.float64)
        cur_arr = np.asarray(cur_holders, dtype=np.float64)
        # Predict prior perpendicular + axial shift so fast running/axial holders stay matched 1-to-1.
        v_pred = prev.velocity_mps - float(prev.velocity_mps @ d_smooth) * d_smooth + prev_ax * d_smooth
        pred_arr = prev_arr + v_pred[None, :] * dt_h

        max_jump = self.holder_match_max_jump_m * max(1.0, dt_h / 0.6)
        cost = np.full((len(prev_arr), len(cur_arr)), 1e9, dtype=np.float64)
        for i in range(len(prev_arr)):
            for j in range(len(cur_arr)):
                raw_d = float(np.linalg.norm(cur_arr[j] - prev_arr[i]))
                pred_d = float(np.linalg.norm(cur_arr[j] - pred_arr[i]))
                if raw_d <= max_jump and pred_d <= max_jump:
                    cost[i, j] = pred_d

        r_idx, c_idx = linear_sum_assignment(cost)
        ds_list: list[float] = []
        for i, j in zip(r_idx, c_idx):
            if cost[i, j] < 1e8:
                ds_list.append(float((cur_arr[j] - prev_arr[i]) @ d_smooth))

        if not ds_list:
            return prev_ax * 0.5, 0, cur_holders, meas_t, False, False

        pair_consistent = False
        if len(ds_list) >= 2:
            if abs(ds_list[0] - ds_list[1]) > 1.2:
                # Holders moved inconsistently (e.g. passing bystander next to one end) -> ignore update.
                return prev_ax * 0.7, max(0, prev_hits - 1), cur_holders, meas_t, False, False
            pair_consistent = True
            raw_v = float(np.mean(ds_list)) / dt_h
            alpha = self.holder_axial_ema_alpha
        else:
            raw_v = ds_list[0] / dt_h
            alpha = self.holder_axial_ema_alpha * 0.70

        if not math.isfinite(raw_v) or abs(raw_v) > self.holder_axial_max_speed_mps * 1.4:
            return prev_ax * 0.7, max(0, prev_hits - 1), cur_holders, meas_t, False, False

        raw_v = float(np.clip(raw_v, -self.holder_axial_max_speed_mps, self.holder_axial_max_speed_mps))
        if prev_hits == 0:
            new_ax = alpha * raw_v
        else:
            new_ax = (1.0 - alpha) * prev_ax + alpha * raw_v
        new_ax = float(np.clip(new_ax, -self.holder_axial_max_speed_mps, self.holder_axial_max_speed_mps))
        return new_ax, prev_hits + 1, cur_holders, meas_t, True, pair_consistent

    def _apply_direct_measurement(
        self,
        prev: PlaygroundTrackState | None,
        cand: dict,
        frame_index: int,
        time_s: float,
        *,
        is_reacquire: bool = False,
        up_vector: np.ndarray | None = None,
    ) -> PlaygroundTrackState:
        c_meas_raw = np.asarray(cand["center_m"], dtype=np.float64)
        d_meas = _canonical_unit(cand["direction"])
        raw_seg = tuple(tuple(float(v) for v in pt) for pt in cand["measured_segment_m"])
        raw_span_m = float(cand["span_m"])
        ext = (
            tuple(tuple(float(v) for v in pt) for pt in cand["extrapolated_endpoints_m"])
            if cand.get("extrapolated_endpoints_m") is not None else None
        )
        meas_t_raw = cand.get("measurement_time_s")
        meas_t = float(meas_t_raw) if (meas_t_raw is not None and math.isfinite(float(meas_t_raw))) else float(time_s)
        rms_val = float(cand["rms_orthogonal_m"])
        bins_val = int(cand["occupied_bins"])
        pts_val = int(cand["support_point_count"])
        cov_val = float(cand["coverage_fraction"])
        lin_val = float(cand["linearity"])
        holders_val = tuple(cand.get("holder_candidates", ()))
        n_holders = len(holders_val)
        cur_holder_centroids = self._extract_holder_centroids(holders_val)
        curve_model_val = str(cand.get("curve_model", "STRAIGHT"))
        cat_sag_val = float(cand.get("catenary_sag_m", 0.0) or 0.0)
        cat_rms_val = None if cand.get("catenary_rms_m") is None else float(cand["catenary_rms_m"])
        cat_apex_raw = cand.get("catenary_apex_m")
        cat_apex_val = tuple(float(v) for v in cat_apex_raw) if (cat_apex_raw is not None and len(cat_apex_raw) == 3) else None
        cat_coeff_raw = cand.get("catenary_coeffs")
        cat_coeff_val = tuple(float(v) for v in cat_coeff_raw) if (cat_coeff_raw is not None and len(cat_coeff_raw) == 3) else None

        if prev is None:
            init_imm = (
                RigidWireIMMPredictor(c_meas_raw, d_meas, cfg=self._imm_cfg)
                if getattr(self.cfg, "use_imm_predictor", False)
                else None
            )
            init_l_conf = min(
                0.45,
                0.18
                + (0.08 if rms_val <= self.cfg.length_clean_rms_m else 0.0)
                + (0.08 if bins_val >= 8 else 0.0)
                + (0.10 if n_holders >= 2 else 0.0),
            )
            init_diag = LENGTH_DIAG_INITIALIZING if self.cfg.length_lock_enabled else LENGTH_DIAG_DISABLED
            init_t_conf = self._compute_track_confidence(
                direct_hits=1,
                rms=rms_val,
                linearity=lin_val,
                occupied_bins=bins_val,
                coverage_fraction=cov_val,
                length_confidence=init_l_conf,
                prev_conf=0.0,
                length_diag=init_diag,
            )
            return PlaygroundTrackState(
                track_id=self._mint_id(),
                filtered_center_m=c_meas_raw.copy(),
                velocity_mps=np.zeros(3, dtype=np.float64),
                direction=d_meas,
                span_m=raw_span_m,
                measured_segment_m=raw_seg,
                extrapolated_endpoints_m=ext,
                center_range_m=float(cand["center_range_m"]),
                nearest_distance_m=float(cand["nearest_distance_m"]),
                last_direct_frame=int(frame_index),
                last_direct_time_s=float(time_s),
                last_update_frame=int(frame_index),
                last_update_time_s=float(time_s),
                direct_hits=1,
                miss_count=0,
                confirmed=self.cfg.confirm_hits <= 1,
                rms_orthogonal_m=rms_val,
                p95_orthogonal_m=float(cand["p95_orthogonal_m"]),
                sag_amplitude_m=None if cand.get("sag_amplitude_m") is None else float(cand["sag_amplitude_m"]),
                coverage_fraction=cov_val,
                largest_internal_gap_m=float(cand["largest_internal_gap_m"]),
                support_point_count=pts_val,
                occupied_bins=bins_val,
                linearity=lin_val,
                holder_candidates=holders_val,
                outside_box_count=int(cand.get("outside_box_count", 0)),
                state_time_s=meas_t,
                last_direct_measurement_time_s=meas_t,
                raw_observed_span_m=raw_span_m,
                raw_observed_segment_m=raw_seg,
                locked_length_m=raw_span_m,
                length_confidence=init_l_conf,
                track_confidence=init_t_conf,
                length_change_diagnosis=init_diag,
                length_constrained=False,
                length_radar_dropout_likely=False,
                length_consistent_hits=1,
                length_clean_grow_streak=0,
                length_clean_grow_samples=(),
                length_short_recal_streak=0,
                length_short_recal_samples=(),
                length_best_rms_m=rms_val,
                length_peak_bins=bins_val,
                length_peak_points=pts_val,
                length_peak_holders=n_holders,
                holder_axial_vel_mps=0.0,
                holder_axial_hits=0,
                last_holder_centroids_m=cur_holder_centroids,
                last_holder_time_s=meas_t if cur_holder_centroids else None,
                imm=init_imm,
                omega_radps=0.0,
                accel_mps2=(0.0, 0.0, 0.0),
                imm_mode_probs=init_imm.mode_probs if init_imm is not None else (0.4, 0.4, 0.2),
                curve_model=curve_model_val,
                catenary_sag_m=cat_sag_val,
                catenary_rms_m=cat_rms_val,
                catenary_apex_m=cat_apex_val,
                catenary_coeffs=cat_coeff_val,
            )

        dt_pred = self._safe_target_dt(prev, frame_index, meas_t)
        base_dir_t = (
            prev.last_direct_measurement_time_s
            if prev.last_direct_measurement_time_s is not None
            else prev.last_direct_time_s
        )
        df_dir = max(0, int(frame_index) - int(prev.last_direct_frame))
        fps = max(self.nominal_fps, 1e-6)
        dt_vel_raw = meas_t - float(base_dir_t)
        dt_vel_max = max(2.5, (float(df_dir) / fps) * 3.0 + 1.5)
        if math.isfinite(dt_vel_raw) and self.min_vel_update_dt_s <= dt_vel_raw <= dt_vel_max:
            dt_vel = float(dt_vel_raw)
        elif math.isfinite(dt_vel_raw) and dt_vel_raw < self.min_vel_update_dt_s:
            # Switching from deskewed (t_latest) back to un-deskewed (t_mid) can yield
            # near-zero or negative measurement_time_s difference; freeze velocity rather
            # than dividing by tiny dt and creating a false velocity spike.
            dt_vel = 0.0
        else:
            dt_nom = float(df_dir) / fps
            dt_vel = dt_nom if dt_nom >= self.min_vel_update_dt_s else 0.0

        p_pp, p_pv, p_vv = float(prev.kf_p_pp), float(prev.kf_p_pv), float(prev.kf_p_vv)
        d_aligned = _align_direction(d_meas, prev.direction)
        d_smooth = _canonical_unit(0.75 * d_aligned + 0.25 * prev.direction)

        # Resolve causal inextensible wire length & endpoint-anchored segment BEFORE Kalman update
        # so single-end radar dropouts never inject fake 2-4 m axial center jumps into velocity.
        pred_anchor_c = self.predict_center(prev, frame_index, time_s, target_time_s=meas_t)
        len_res = self._resolve_inextensible_length(
            prev,
            cand,
            raw_seg=raw_seg,
            d_aligned=d_aligned,
            pred_center=pred_anchor_c,
        )
        seg = len_res["seg"]
        c_meas = len_res["center"]
        if len_res.get("direction") is not None:
            d_smooth = len_res["direction"]
        span_out = float(len_res["span_m"])
        out_p0 = np.asarray(seg[0], dtype=np.float64)
        out_p1 = np.asarray(seg[1], dtype=np.float64)
        center_range_out = float(np.linalg.norm(c_meas))
        if self.cfg.length_lock_enabled:
            nearest_out = min(float(cand["nearest_distance_m"]), _segment_nearest_range(out_p0, out_p1))
        else:
            nearest_out = float(cand["nearest_distance_m"])

        (
            holder_ax_vel,
            holder_ax_hits,
            next_holder_centroids,
            next_holder_time_s,
            holder_ax_matched,
            holder_pair_consistent,
        ) = self._update_holder_axial_velocity(
            prev,
            cur_holder_centroids,
            d_smooth,
            meas_t,
            is_reacquire=is_reacquire,
        )
        holder_axial_trusted = (
            holder_ax_matched
            and abs(holder_ax_vel) >= 0.25
            and (holder_ax_hits >= self.holder_axial_min_hits or holder_pair_consistent)
        )

        next_imm: RigidWireIMMPredictor | None = None
        omega_out = 0.0
        accel_out = (0.0, 0.0, 0.0)
        mode_probs_out = (0.4, 0.4, 0.2)
        conf95_perp_out: float | None = None
        conf95_axial_out: float | None = None
        conf95_end_out: float | None = None

        use_imm = bool(getattr(self.cfg, "use_imm_predictor", False))
        if use_imm:
            imm_inst = (
                prev.imm.copy()
                if prev.imm is not None
                else RigidWireIMMPredictor(
                    prev.filtered_center_m,
                    prev.direction,
                    cfg=self._imm_cfg,
                    init_velocity_mps=prev.velocity_mps,
                )
            )
            dt_h_om = (
                float(meas_t) - float(prev.last_holder_time_s)
                if (prev.last_holder_time_s is not None and math.isfinite(float(prev.last_holder_time_s)))
                else 0.0
            )
            holder_omega = (
                estimate_holder_angular_rate(
                    prev.last_holder_centroids_m,
                    cur_holder_centroids,
                    d_smooth,
                    dt_h_om,
                    up_vector=up_vector,
                    max_omega_radps=self._imm_cfg.max_omega_radps,
                )
                if (not is_reacquire and len(prev.last_holder_centroids_m) >= 2 and len(cur_holder_centroids) >= 2)
                else None
            )
            prev_was_deskewed = (
                prev.last_direct_measurement_time_s is not None
                and math.isfinite(float(prev.last_direct_measurement_time_s))
                and abs(float(prev.last_direct_time_s) - float(prev.last_direct_measurement_time_s)) < 0.08
            )
            cur_is_deskewed = abs(float(time_s) - float(meas_t)) < 0.08
            deskew_to_raw_switch = prev_was_deskewed and (not cur_is_deskewed) and (not is_reacquire)
            if (
                prev.direct_hits == 1
                and not is_reacquire
                and dt_vel >= self.min_vel_update_dt_s
            ):
                # Immediate two-hit velocity seeding for CV/CA branches eliminates multi-step
                # ramp-up lag on fast moving wires while keeping static wires in Model 0.
                disp_1 = c_meas - prev.filtered_center_m
                al_1 = float(disp_1 @ d_smooth) * d_smooth
                perp_1 = disp_1 - al_1
                ax_s1 = 0.35 if bool(len_res["raw_span_stable"]) else 0.05
                v_seed1 = self._clamp_velocity(0.85 * (perp_1 + ax_s1 * al_1) / dt_vel)
                if float(np.linalg.norm(v_seed1)) >= 0.35:
                    imm_inst.xs[1][3:6] = v_seed1
                    imm_inst.xs[2][3:6] = v_seed1
                    imm_inst.mu = np.array([0.10, 0.72, 0.18], dtype=np.float64)
                    imm_inst._combine()
            dt_imm = dt_pred if dt_vel >= self.min_vel_update_dt_s else 0.0
            imm_inst.update(
                dt=dt_imm,
                meas_center_m=c_meas,
                meas_direction=d_smooth,
                rms_orthogonal_m=rms_val,
                center_range_m=center_range_out,
                occupied_bins=bins_val,
                obs_span_m=raw_span_m,
                raw_span_stable=bool(len_res["raw_span_stable"]),
                holder_axial_trusted=holder_axial_trusted,
                refined_velocity_mps=cand.get("refined_velocity_mps"),
                refined_vel_includes_axial=bool(cand.get("refined_vel_includes_axial", False)),
                holder_axial_vel_mps=holder_ax_vel if holder_axial_trusted else None,
                holder_pair_consistent=holder_pair_consistent,
                holder_omega_radps=holder_omega,
                up_vector=up_vector,
                is_reacquire=is_reacquire,
            )
            next_imm = imm_inst
            c_filt = imm_inst.center_m
            v_new = imm_inst.velocity_mps
            omega_out = float(imm_inst.omega_radps)
            accel_out = tuple(float(v) for v in imm_inst.accel_mps2)
            mode_probs_out = imm_inst.mode_probs
            fc_now = imm_inst.forecast_horizon(0.5, span_out)
            conf95_perp_out = float(fc_now["conf95_perp_m"])
            conf95_axial_out = float(fc_now["conf95_axial_m"])
            conf95_end_out = float(fc_now["conf95_endpoint_m"])
        elif df_dir > 0 or abs(dt_pred) > 1e-6:
            # 1-D line aperture decomposition: perpendicular displacement is directly
            # observable; axial midpoint shifts under non-repetitive scan petal flicker
            # are damped unless the observed span stays consistent or holder anchors confirm axial motion.
            def _decompose(vec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
                al = float(vec @ d_smooth) * d_smooth
                return vec - al, al

            span_stable = bool(len_res["raw_span_stable"])
            axial_vel_scale = 0.35 if span_stable else 0.05
            axial_pos_scale = 0.85 if holder_axial_trusted else (0.65 if span_stable else 0.25)

            if is_reacquire:
                dt_re = max(dt_pred, dt_vel)
                if dt_re >= self.min_vel_update_dt_s:
                    disp_p, disp_a = _decompose(c_meas - prev.filtered_center_m)
                    v_disp = (disp_p + axial_vel_scale * disp_a) / dt_re
                    v_new = self._clamp_velocity(0.5 * prev.velocity_mps + 0.5 * v_disp)
                else:
                    v_new = prev.velocity_mps.copy()
                c_filt = c_meas.copy()
                p_pp, p_pv, p_vv = 0.08, 0.0, 1.8
            elif prev.direct_hits == 1:
                if dt_vel >= self.min_vel_update_dt_s:
                    disp_p, disp_a = _decompose(c_meas - prev.filtered_center_m)
                    init_gain = 0.80 if self.cfg.use_kalman_filter else 0.60
                    v_new = self._clamp_velocity(init_gain * (disp_p + axial_vel_scale * disp_a) / dt_vel)
                    c_filt = prev.filtered_center_m + self.cfg.alpha_pos * (disp_p + axial_pos_scale * disp_a)
                    p_pp, p_pv, p_vv = 0.04, 0.08, 0.85
                else:
                    c_filt = c_meas.copy()
                    v_new = prev.velocity_mps.copy()
            elif self.cfg.use_kalman_filter:
                c_pred = prev.filtered_center_m + prev.velocity_mps * dt_pred
                res_p, res_a = _decompose(c_meas - c_pred)
                dt_k = max(0.05, abs(dt_pred)) if abs(dt_pred) > 1e-4 else max(0.05, float(df_dir) / fps)
                q_var = float(self.cfg.kalman_process_accel_mps2) ** 2
                # Predict 2x2 perpendicular state covariance
                p_pp_m = p_pp + 2.0 * dt_k * p_pv + (dt_k * dt_k) * p_vv + 0.25 * (dt_k ** 4) * q_var
                p_pv_m = p_pv + dt_k * p_vv + 0.5 * (dt_k ** 3) * q_var
                p_vv_m = p_vv + (dt_k * dt_k) * q_var

                rms_m = max(0.08, float(cand.get("rms_orthogonal_m", 0.08)))
                rng_m = max(10.0, float(cand.get("center_range_m", 40.0)))
                occ_b = max(3.0, float(cand.get("occupied_bins", 6)))
                r_meas = min(0.25, max(0.014, (rms_m * rms_m) * (1.0 + 0.02 * rng_m) * (6.0 / occ_b)))
                s_inn = p_pp_m + r_meas

                # Innovation-gated maneuver detection (abrupt stop / reversal / acceleration):
                # inflate velocity covariance only when perpendicular innovation exceeds threshold.
                inn_sigma = float(np.linalg.norm(res_p)) / math.sqrt(max(s_inn, 1e-9))
                if inn_sigma > self.cfg.kalman_maneuver_sigma:
                    p_vv_m = max(p_vv_m, 2.2)
                    p_pv_m = max(p_pv_m, 0.6 * dt_k * p_vv_m)
                    p_pp_m = max(p_pp_m, (dt_k * dt_k) * p_vv_m * 0.5)
                    s_inn = p_pp_m + r_meas

                k_p = float(np.clip(p_pp_m / max(s_inn, 1e-9), 0.45, 0.90))
                k_v = float(np.clip(p_pv_m / max(s_inn, 1e-9), 0.20, 1.85))
                c_filt = c_pred + k_p * res_p + (self.cfg.alpha_pos * axial_pos_scale) * res_a

                if dt_vel >= self.min_vel_update_dt_s:
                    v_raw = prev.velocity_mps + k_v * res_p + (self.cfg.beta_vel / dt_vel) * (axial_vel_scale * res_a)
                    vp, va = _decompose(v_raw)
                    v_new = self._clamp_velocity(vp + (0.85 if span_stable else 0.45) * va)
                    # Joseph-safe scalar covariance update
                    p_pp = max(1e-4, (1.0 - k_p) * p_pp_m)
                    p_pv = (1.0 - k_p) * p_pv_m
                    p_vv = max(0.02, p_vv_m - k_v * p_pv_m)
                else:
                    v_new = prev.velocity_mps.copy()
                    p_pp = max(1e-4, (1.0 - k_p) * p_pp_m)
            else:
                c_pred = prev.filtered_center_m + prev.velocity_mps * dt_pred
                res_p, res_a = _decompose(c_meas - c_pred)
                c_filt = c_pred + self.cfg.alpha_pos * (res_p + axial_pos_scale * res_a)
                if dt_vel >= self.min_vel_update_dt_s:
                    v_raw = prev.velocity_mps + (self.cfg.beta_vel / dt_vel) * (res_p + axial_vel_scale * res_a)
                    # Gently damp residual axial drift when span fluctuates.
                    vp, va = _decompose(v_raw)
                    v_new = self._clamp_velocity(vp + (0.85 if span_stable else 0.45) * va)
                else:
                    v_new = prev.velocity_mps.copy()

            if holder_axial_trusted and not is_reacquire:
                vp_h, _ = _decompose(v_new)
                v_new = self._clamp_velocity(vp_h + holder_ax_vel * d_smooth)
        else:
            c_filt = c_meas.copy()
            v_new = prev.velocity_mps.copy()

        max_v_up = float(getattr(self.cfg, "max_vertical_speed_mps", 0.0))
        if up_vector is not None and max_v_up > 0.0:
            up_arr = np.asarray(up_vector, dtype=np.float64)
            up_norm = float(np.linalg.norm(up_arr))
            if up_arr.shape == (3,) and math.isfinite(up_norm) and up_norm > 1e-9:
                up_u = up_arr / up_norm
                v_up = float(v_new @ up_u)
                if math.isfinite(v_up) and abs(v_up) > max_v_up:
                    v_new = v_new + (float(np.clip(v_up, -max_v_up, max_v_up)) - v_up) * up_u

        hits = prev.direct_hits + 1
        t_conf = self._compute_track_confidence(
            direct_hits=hits,
            rms=rms_val,
            linearity=lin_val,
            occupied_bins=bins_val,
            coverage_fraction=cov_val,
            length_confidence=len_res["length_confidence"],
            prev_conf=0.0 if is_reacquire else prev.track_confidence,
            length_diag=len_res["diagnosis"],
        )
        return PlaygroundTrackState(
            track_id=prev.track_id,
            filtered_center_m=c_filt,
            velocity_mps=v_new,
            direction=d_smooth,
            span_m=span_out,
            measured_segment_m=seg,
            extrapolated_endpoints_m=ext,
            center_range_m=center_range_out,
            nearest_distance_m=nearest_out,
            last_direct_frame=int(frame_index),
            last_direct_time_s=float(time_s),
            last_update_frame=int(frame_index),
            last_update_time_s=float(time_s),
            direct_hits=hits,
            miss_count=0,
            confirmed=prev.confirmed or (hits >= self.cfg.confirm_hits),
            rms_orthogonal_m=rms_val,
            p95_orthogonal_m=float(cand["p95_orthogonal_m"]),
            sag_amplitude_m=None if cand.get("sag_amplitude_m") is None else float(cand["sag_amplitude_m"]),
            coverage_fraction=cov_val,
            largest_internal_gap_m=float(cand["largest_internal_gap_m"]),
            support_point_count=pts_val,
            occupied_bins=bins_val,
            linearity=lin_val,
            holder_candidates=holders_val,
            outside_box_count=int(cand.get("outside_box_count", 0)),
            state_time_s=meas_t,
            last_direct_measurement_time_s=meas_t,
            kf_p_pp=p_pp,
            kf_p_pv=p_pv,
            kf_p_vv=p_vv,
            raw_observed_span_m=raw_span_m,
            raw_observed_segment_m=raw_seg,
            locked_length_m=len_res["locked_length_m"],
            length_confidence=len_res["length_confidence"],
            track_confidence=t_conf,
            length_change_diagnosis=len_res["diagnosis"],
            length_constrained=len_res["constrained"],
            length_radar_dropout_likely=len_res["radar_dropout_likely"],
            length_consistent_hits=len_res["consistent_hits"],
            length_clean_grow_streak=len_res["grow_streak"],
            length_clean_grow_samples=len_res["grow_samples"],
            length_short_recal_streak=len_res.get("short_recal_streak", 0),
            length_short_recal_samples=len_res.get("short_recal_samples", ()),
            # Track reference RMS of length-setting observations (not tiny partial-scan fragments).
            length_best_rms_m=(
                rms_val
                if len_res["diagnosis"] in (LENGTH_DIAG_INIT_FULL_REVEAL, LENGTH_DIAG_INIT_CLEAN_REFINE, LENGTH_DIAG_LATE_FULL_REVEAL)
                else min(float(prev.length_best_rms_m), rms_val)
                if len_res["diagnosis"] == LENGTH_DIAG_CONSISTENT
                else float(prev.length_best_rms_m)
            ),
            length_peak_bins=max(int(prev.length_peak_bins), bins_val),
            length_peak_points=max(int(prev.length_peak_points), pts_val),
            length_peak_holders=max(int(prev.length_peak_holders), n_holders),
            holder_axial_vel_mps=float(holder_ax_vel),
            holder_axial_hits=int(holder_ax_hits),
            last_holder_centroids_m=next_holder_centroids,
            last_holder_time_s=next_holder_time_s,
            imm=next_imm,
            omega_radps=omega_out,
            accel_mps2=accel_out,
            imm_mode_probs=mode_probs_out,
            conf95_perp_m=conf95_perp_out,
            conf95_axial_m=conf95_axial_out,
            conf95_endpoint_m=conf95_end_out,
            curve_model=curve_model_val,
            catenary_sag_m=cat_sag_val,
            catenary_rms_m=cat_rms_val,
            catenary_apex_m=cat_apex_val,
            catenary_coeffs=cat_coeff_val,
        )

    def _build_record(
        self,
        *,
        frame_index: int,
        time_s: float,
        status: str,
        transition: str | None,
        track: PlaygroundTrackState | None,
        up_vector: np.ndarray | None,
        predicted_segment_m: tuple | None = None,
        forecast_segment_m: tuple | None = None,
        forecast_target_frame: int | None = None,
        forecast_multistep: list[dict] | None = None,
    ) -> dict:
        row: dict = {
            "schema_version": PLAYGROUND_TRACKER_SCHEMA,
            "frame": int(frame_index),
            "time_s": round(float(time_s), 6),
            "status": status,
            "transition": transition,
            "evidence_role": (
                "MEASURED_CURRENT" if status == PLAYGROUND_STATUS_MEASURED
                else "PREDICTED_RECENT" if status == PLAYGROUND_STATUS_PREDICTED
                else "UNKNOWN"
            ),
            "geometry_class": "UNKNOWN_LINE" if status in (PLAYGROUND_STATUS_MEASURED, PLAYGROUND_STATUS_PREDICTED) else None,
            "identity_status": "NOT_EVALUATED",
        }
        if track is None or status in (PLAYGROUND_STATUS_NO_TARGET, PLAYGROUND_STATUS_LOST, PLAYGROUND_STATUS_TENTATIVE):
            if track is not None:
                row["track_id"] = track.track_id
                row["last_direct_frame"] = int(track.last_direct_frame)
                row["direct_age_frames"] = int(frame_index - track.last_direct_frame)
                row["miss_count"] = int(track.miss_count)
                row["track_confidence"] = 0.0 if status == PLAYGROUND_STATUS_LOST else round(float(track.track_confidence), 4)
                row["length_confidence"] = round(float(track.length_confidence), 4)
                row["locked_length_m"] = None if track.locked_length_m is None else round(float(track.locked_length_m), 4)
                row["raw_observed_span_m"] = (
                    round(float(track.raw_observed_span_m), 4)
                    if (status == PLAYGROUND_STATUS_TENTATIVE and track.raw_observed_span_m is not None)
                    else None
                )
                row["length_change_diagnosis"] = "LOST" if status == PLAYGROUND_STATUS_LOST else track.length_change_diagnosis
                row["length_constrained"] = False
                row["length_radar_dropout_likely"] = False
            else:
                row["track_id"] = None
                row["last_direct_frame"] = None
                row["direct_age_frames"] = None
                row["miss_count"] = 0
                row["track_confidence"] = 0.0
                row["length_confidence"] = 0.0
                row["locked_length_m"] = None
                row["raw_observed_span_m"] = None
                row["length_change_diagnosis"] = None
                row["length_constrained"] = False
                row["length_radar_dropout_likely"] = False
            row["measurement_time_s"] = None
            return row

        active_seg = predicted_segment_m if (status == PLAYGROUND_STATUS_PREDICTED and predicted_segment_m is not None) else track.measured_segment_m
        p0 = np.asarray(active_seg[0], dtype=np.float64)
        p1 = np.asarray(active_seg[1], dtype=np.float64)
        seg_center = 0.5 * (p0 + p1)
        row.update({
            "track_id": track.track_id,
            "last_direct_frame": int(track.last_direct_frame),
            "last_direct_time_s": round(float(track.last_direct_time_s), 6),
            "measurement_time_s": round(float(track.state_time_s), 6) if track.state_time_s is not None else round(float(time_s), 6),
            "direct_age_frames": int(frame_index - track.last_direct_frame),
            "direct_hits": int(track.direct_hits),
            "miss_count": int(track.miss_count),
            "track_confidence": round(float(track.track_confidence), 4),
            "length_confidence": round(float(track.length_confidence), 4),
            "locked_length_m": None if track.locked_length_m is None else round(float(track.locked_length_m), 4),
            "raw_observed_span_m": (
                round(float(track.raw_observed_span_m), 4)
                if (status == PLAYGROUND_STATUS_MEASURED and track.raw_observed_span_m is not None)
                else None
            ),
            "raw_observed_segment_m": (
                [list(track.raw_observed_segment_m[0]), list(track.raw_observed_segment_m[1])]
                if (status == PLAYGROUND_STATUS_MEASURED and track.raw_observed_segment_m is not None)
                else None
            ),
            "length_change_diagnosis": track.length_change_diagnosis,
            "length_constrained": bool(track.length_constrained),
            "length_radar_dropout_likely": bool(track.length_radar_dropout_likely),
            "center_m": [float(v) for v in seg_center],
            "filtered_center_m": [float(v) for v in track.filtered_center_m],
            "velocity_mps": [float(v) for v in track.velocity_mps],
            "speed_mps": round(float(track.speed_mps), 4),
            "direction": [float(v) for v in track.direction],
            "span_m": round(float(track.span_m), 4),
            "center_range_m": round(float(np.linalg.norm(seg_center)), 4),
            "nearest_distance_m": round(float(track.nearest_distance_m), 4) if status == PLAYGROUND_STATUS_MEASURED else None,
            "measured_segment_m": [list(track.measured_segment_m[0]), list(track.measured_segment_m[1])] if status == PLAYGROUND_STATUS_MEASURED else None,
            "predicted_segment_m": [list(active_seg[0]), list(active_seg[1])] if status == PLAYGROUND_STATUS_PREDICTED else None,
            "extrapolated_endpoints_m": [list(track.extrapolated_endpoints_m[0]), list(track.extrapolated_endpoints_m[1])] if track.extrapolated_endpoints_m else None,
            "forecast_endpoints_m": [list(forecast_segment_m[0]), list(forecast_segment_m[1])] if forecast_segment_m else None,
            "forecast_target_frame": int(forecast_target_frame) if forecast_target_frame is not None else None,
            "forecast_multistep": forecast_multistep,
            "imm_enabled": bool(track.imm is not None),
            "imm_mode_probs": [round(float(p), 4) for p in track.imm_mode_probs] if track.imm is not None else None,
            "imm_omega_rps": round(float(track.omega_radps), 5) if track.imm is not None else None,
            "imm_accel_mps2": [round(float(v), 4) for v in track.accel_mps2] if track.imm is not None else None,
            "conf95_perp_m": None if track.conf95_perp_m is None else round(float(track.conf95_perp_m), 4),
            "conf95_axial_m": None if track.conf95_axial_m is None else round(float(track.conf95_axial_m), 4),
            "conf95_endpoint_m": None if track.conf95_endpoint_m is None else round(float(track.conf95_endpoint_m), 4),
            "curve_model": track.curve_model,
            "catenary_sag_m": round(float(track.catenary_sag_m), 4),
            "catenary_rms_m": None if track.catenary_rms_m is None else round(float(track.catenary_rms_m), 4),
            "catenary_apex_m": list(track.catenary_apex_m) if track.catenary_apex_m is not None else None,
            "box_corners": _box_corners_from_endpoints(
                p0, p1, self.cfg.box_half_width_m, self.cfg.box_half_height_m, up_vector=up_vector
            ),
            "rms_orthogonal_m": round(float(track.rms_orthogonal_m), 4),
            "p95_orthogonal_m": round(float(track.p95_orthogonal_m), 4),
            "sag_amplitude_m": None if track.sag_amplitude_m is None else round(float(track.sag_amplitude_m), 4),
            "coverage_fraction": round(float(track.coverage_fraction), 4),
            "largest_internal_gap_m": round(float(track.largest_internal_gap_m), 4),
            "support_point_count": int(track.support_point_count),
            "occupied_bins": int(track.occupied_bins),
            "linearity": round(float(track.linearity), 4),
            "holder_candidates": list(track.holder_candidates),
            "outside_box_count": int(track.outside_box_count),
        })
        return row

    def _forecast_for_track(
        self,
        trk: PlaygroundTrackState,
        frame_index: int,
        time_s: float,
        forecast_step_frames: int,
    ) -> tuple[tuple | None, int | None, list[dict] | None]:
        if trk.direct_hits < 2 or forecast_step_frames <= 0:
            return None, None, None
        base_state_t = float(trk.state_time_s) if trk.state_time_s is not None else float(time_s)
        lag_compensate_s = max(0.0, min(1.0, float(time_s) - base_state_t))
        horizon_step_s = float(forecast_step_frames) / max(self.nominal_fps, 1e-6)
        if getattr(self.cfg, "use_imm_predictor", False) and trk.imm is not None:
            multistep = trk.imm.forecast_multistep(trk.span_m, base_lag_s=lag_compensate_s)
            fc_step = trk.imm.forecast_horizon(horizon_step_s, trk.span_m, base_lag_s=lag_compensate_s)
            ep = fc_step["endpoints_m"]
            # Anchor rigid displacement onto measured_segment_m center so zero-horizon
            # continuity matches the current measured wire smoothly while applying
            # exact IMM rigid translation + rotation.
            p0_m = np.asarray(trk.measured_segment_m[0], dtype=np.float64)
            p1_m = np.asarray(trk.measured_segment_m[1], dtype=np.float64)
            c_meas_cur = 0.5 * (p0_m + p1_m)
            c_shift = np.asarray(fc_step["center_m"], dtype=np.float64) - trk.imm.center_m
            c_fc = c_meas_cur + c_shift
            d_fc = np.asarray(fc_step["direction"], dtype=np.float64)
            if float(d_fc @ (p1_m - p0_m)) < 0.0:
                d_fc = -d_fc
            half_l = 0.5 * max(0.2, float(trk.span_m))
            fp0 = c_fc - half_l * d_fc
            fp1 = c_fc + half_l * d_fc
            seg_out = (tuple(float(v) for v in fp0), tuple(float(v) for v in fp1))
            return seg_out, frame_index + forecast_step_frames, multistep

        dt_f = horizon_step_s + lag_compensate_s
        shift = trk.velocity_mps * dt_f
        p0 = np.asarray(trk.measured_segment_m[0], dtype=np.float64) + shift
        p1 = np.asarray(trk.measured_segment_m[1], dtype=np.float64) + shift
        return (tuple(float(v) for v in p0), tuple(float(v) for v in p1)), frame_index + forecast_step_frames, None

    def step(
        self,
        frame_index: int,
        time_s: float,
        candidates: list[dict] | tuple[dict, ...],
        *,
        up_vector: np.ndarray | None = None,
        forecast_step_frames: int = 5,
        just_expired_hint: bool = False,
    ) -> dict:
        """Advance multi-track state strictly causally by one detection window."""
        if self.last_frame_seen is not None and frame_index < self.last_frame_seen:
            raise ValueError(f"non-causal frame order: {frame_index} < {self.last_frame_seen}")
        self.last_frame_seen = int(frame_index)

        # Enforce hard direct-observation age ceiling BEFORE attempting update.
        just_expired = bool(just_expired_hint) or self.enforce_direct_age(frame_index, time_s)
        cand_list = list(candidates)
        used_cands: set[int] = set()
        active_records: dict[str, dict] = {}
        newly_expired_records: list[dict] = []

        # Step 1: One-to-one Hungarian association for all active confirmed tracks.
        if self.active_tracks and cand_list:
            n_t, n_c = len(self.active_tracks), len(cand_list)
            cost = np.full((n_t, n_c), 1e9, dtype=np.float64)
            for i, trk in enumerate(self.active_tracks):
                for j, cand in enumerate(cand_list):
                    ok, val = self._matches_track(trk, cand, frame_index, time_s)
                    if ok:
                        cost[i, j] = val
            rows_idx, cols_idx = linear_sum_assignment(cost)
            matched_active: dict[int, int] = {
                int(i): int(j) for i, j in zip(rows_idx, cols_idx) if cost[i, j] < 1e8
            }
        else:
            matched_active = {}

        next_active: list[PlaygroundTrackState] = []
        for i, trk in enumerate(self.active_tracks):
            if i in matched_active:
                j = matched_active[i]
                used_cands.add(j)
                updated = self._apply_direct_measurement(
                    trk, cand_list[j], frame_index, time_s, up_vector=up_vector
                )
                next_active.append(updated)
                fc_seg, fc_frame, fc_multi = self._forecast_for_track(updated, frame_index, time_s, forecast_step_frames)
                active_records[updated.track_id] = self._build_record(
                    frame_index=frame_index, time_s=time_s,
                    status=PLAYGROUND_STATUS_MEASURED, transition="TRACKING",
                    track=updated, up_vector=up_vector,
                    forecast_segment_m=fc_seg, forecast_target_frame=fc_frame,
                    forecast_multistep=fc_multi,
                )
            else:
                trk.miss_count += 1
                age = frame_index - trk.last_direct_frame
                if age > self.cfg.max_direct_age_frames:
                    self.lost_tracks.append(trk)
                    newly_expired_records.append(self._build_record(
                        frame_index=frame_index, time_s=time_s,
                        status=PLAYGROUND_STATUS_LOST, transition="LOST",
                        track=trk, up_vector=up_vector,
                    ))
                else:
                    dt_coast = max(0.0, self._safe_target_dt(trk, frame_index, float(time_s)))
                    if getattr(self.cfg, "use_imm_predictor", False) and trk.imm is not None and dt_coast > 0.0:
                        c_before = trk.imm.center_m
                        trk.imm.predict_in_place(dt_coast, up_vector=up_vector)
                        pred_c = trk.imm.center_m
                        delta = pred_c - c_before
                        trk.filtered_center_m = pred_c
                        trk.velocity_mps = trk.imm.velocity_mps
                        trk.omega_radps = float(trk.imm.omega_radps)
                        trk.accel_mps2 = tuple(float(v) for v in trk.imm.accel_mps2)
                        trk.imm_mode_probs = trk.imm.mode_probs
                        d_coast = _align_direction(trk.imm.direction, trk.direction)
                        trk.direction = _canonical_unit(d_coast)
                        p0_prev = np.asarray(trk.measured_segment_m[0], dtype=np.float64)
                        p1_prev = np.asarray(trk.measured_segment_m[1], dtype=np.float64)
                        c_seg_new = 0.5 * (p0_prev + p1_prev) + delta
                        if float(d_coast @ (p1_prev - p0_prev)) < 0.0:
                            d_coast = -d_coast
                        half_l = 0.5 * max(0.2, float(trk.span_m))
                        p0 = c_seg_new - half_l * d_coast
                        p1 = c_seg_new + half_l * d_coast
                        fc_c = trk.imm.forecast_horizon(0.5, trk.span_m)
                        trk.conf95_perp_m = float(fc_c["conf95_perp_m"])
                        trk.conf95_axial_m = float(fc_c["conf95_axial_m"])
                        trk.conf95_endpoint_m = float(fc_c["conf95_endpoint_m"])
                    else:
                        pred_c = self.predict_center(trk, frame_index, time_s, target_time_s=float(time_s))
                        delta = pred_c - trk.filtered_center_m
                        trk.filtered_center_m = pred_c
                        p0 = np.asarray(trk.measured_segment_m[0], dtype=np.float64) + delta
                        p1 = np.asarray(trk.measured_segment_m[1], dtype=np.float64) + delta
                    trk.last_update_frame = int(frame_index)
                    trk.last_update_time_s = float(time_s)
                    trk.state_time_s = float(time_s)
                    pred_seg = (tuple(float(v) for v in p0), tuple(float(v) for v in p1))
                    trk.measured_segment_m = pred_seg
                    trk.track_confidence = float(
                        np.clip(trk.track_confidence * math.exp(-self.cfg.confidence_miss_decay), 0.05, 0.999)
                    )
                    trk.length_change_diagnosis = LENGTH_DIAG_COASTING_HOLD
                    trk.length_constrained = True
                    trk.length_radar_dropout_likely = True
                    next_active.append(trk)
                    fc_seg_c, fc_fr_c, fc_mu_c = self._forecast_for_track(trk, frame_index, time_s, forecast_step_frames)
                    active_records[trk.track_id] = self._build_record(
                        frame_index=frame_index, time_s=time_s,
                        status=PLAYGROUND_STATUS_PREDICTED, transition="COASTING",
                        track=trk, up_vector=up_vector,
                        predicted_segment_m=pred_seg,
                        forecast_segment_m=fc_seg_c, forecast_target_frame=fc_fr_c,
                        forecast_multistep=fc_mu_c,
                    )
        self.active_tracks = next_active

        # Step 2: Controlled relock for recently LOST tracks using unmatched candidates.
        rem_idx = [j for j in range(len(cand_list)) if j not in used_cands]
        valid_lost_specs: list[tuple[int, PlaygroundTrackState, dict]] = []
        kept_lost: list[PlaygroundTrackState] = []
        for l_idx, trk in enumerate(self.lost_tracks):
            spec = self._relock_spec_for_track(trk, frame_index, time_s)
            if spec is not None:
                valid_lost_specs.append((len(kept_lost), trk, spec))
                kept_lost.append(trk)
        self.lost_tracks = kept_lost

        if valid_lost_specs and rem_idx and len(self.active_tracks) < self.cfg.max_tracks:
            cost_l = np.full((len(valid_lost_specs), len(rem_idx)), 1e9, dtype=np.float64)
            for ri, (_, trk, spec) in enumerate(valid_lost_specs):
                for ci, cj in enumerate(rem_idx):
                    ok, dist = self._matches_relock_track(trk, cand_list[cj], spec)
                    if ok:
                        cost_l[ri, ci] = dist
            r_l, c_l = linear_sum_assignment(cost_l)
            reacquired_ids: set[str] = set()
            for ri, ci in zip(r_l, c_l):
                if cost_l[ri, ci] >= 1e8 or len(self.active_tracks) >= self.cfg.max_tracks:
                    continue
                _, trk, _ = valid_lost_specs[int(ri)]
                cj = rem_idx[int(ci)]
                used_cands.add(cj)
                revived = self._apply_direct_measurement(
                    trk, cand_list[cj], frame_index, time_s, is_reacquire=True, up_vector=up_vector
                )
                revived.confirmed = True
                self.active_tracks.append(revived)
                reacquired_ids.add(revived.track_id)
                active_records[revived.track_id] = self._build_record(
                    frame_index=frame_index, time_s=time_s,
                    status=PLAYGROUND_STATUS_MEASURED, transition="REACQUIRED",
                    track=revived, up_vector=up_vector,
                )
            if reacquired_ids:
                self.lost_tracks = [t for t in self.lost_tracks if t.track_id not in reacquired_ids]

        # Step 3: Associate remaining candidates with TENTATIVE tracks via Hungarian assignment
        # so a transient clutter blob can never overwrite an emerging real wire.
        rem_idx = [j for j in range(len(cand_list)) if j not in used_cands]
        # Only spawn/promote tentative tracks when no active track is currently locked OR
        # multiple tracks are allowed and candidate is spatially separated from existing tracks.
        def _is_near_existing(cand: dict, pool: list[PlaygroundTrackState]) -> bool:
            cc = np.asarray(cand["center_m"], dtype=np.float64)
            cd = _canonical_unit(cand["direction"])
            for t in pool:
                diff = cc - t.filtered_center_m
                al = abs(float(diff @ t.direction))
                perp = float(np.linalg.norm(diff - float(diff @ t.direction) * t.direction))
                # Reject duplicate proposals belonging to the same wire corridor
                # (while preserving genuinely separated parallel wires >= 3.0 m apart).
                if abs(float(cd @ t.direction)) >= 0.85 and perp <= 2.8 and al <= max(4.5, 0.75 * t.span_m):
                    return True
                if float(np.linalg.norm(diff)) <= 2.5:
                    return True
            return False

        self.tentative_tracks = [
            t for t in self.tentative_tracks
            if (frame_index - t.last_direct_frame) <= self.cfg.max_direct_age_frames
        ]
        if self.tentative_tracks and rem_idx:
            cost_t = np.full((len(self.tentative_tracks), len(rem_idx)), 1e9, dtype=np.float64)
            for ti, trk in enumerate(self.tentative_tracks):
                for ci, cj in enumerate(rem_idx):
                    if _is_near_existing(cand_list[cj], self.active_tracks):
                        continue
                    ok, dist = self._matches_tentative_track(trk, cand_list[cj], frame_index, time_s)
                    if ok:
                        cost_t[ti, ci] = dist
            r_t, c_t = linear_sum_assignment(cost_t)
            matched_tent: dict[int, int] = {
                int(ti): rem_idx[int(ci)] for ti, ci in zip(r_t, c_t) if cost_t[ti, ci] < 1e8
            }
        else:
            matched_tent = {}

        next_tent: list[PlaygroundTrackState] = []
        partial_min_span = float(getattr(self.cfg, "tentative_partial_min_span_m", 5.0))
        partial_extra = int(getattr(self.cfg, "tentative_partial_extra_hits", 2))
        for ti, trk in enumerate(self.tentative_tracks):
            if ti in matched_tent:
                cj = matched_tent[ti]
                used_cands.add(cj)
                promoted = self._apply_direct_measurement(
                    trk, cand_list[cj], frame_index, time_s, up_vector=up_vector
                )
                # Causal full-reveal maturity guard: a 1-holder partial fragment (<5 m)
                # of a longer wire waits up to `partial_extra` extra hits while TENTATIVE
                # so the full physical wire span reveals before locking & confirming.
                # Dual-holder short ropes (e.g. 1125 3.45 m) and clean unheld wires confirm immediately.
                need_more_reveal = (
                    partial_extra > 0
                    and promoted.span_m < partial_min_span
                    and len(promoted.holder_candidates) == 1
                    and promoted.direct_hits < (self.cfg.confirm_hits + partial_extra)
                )
                if promoted.confirmed and (not need_more_reveal) and len(self.active_tracks) < self.cfg.max_tracks:
                    self.active_tracks.append(promoted)
                    active_records[promoted.track_id] = self._build_record(
                        frame_index=frame_index, time_s=time_s,
                        status=PLAYGROUND_STATUS_MEASURED, transition="ACQUIRED",
                        track=promoted, up_vector=up_vector,
                    )
                else:
                    promoted.confirmed = False
                    next_tent.append(promoted)
            else:
                next_tent.append(trk)
        self.tentative_tracks = next_tent

        # Step 4: Spawn new tentative (or immediate active if confirm_hits<=1) tracks from remaining candidates.
        rem_cands = [
            cand_list[j] for j in range(len(cand_list))
            if j not in used_cands
            and not _is_near_existing(cand_list[j], self.active_tracks)
            and not _is_near_existing(cand_list[j], self.tentative_tracks)
        ]
        if rem_cands:
            def _rank(c: dict) -> float:
                n_h = len(c.get("holder_candidates") or ())
                h_bonus = 1.45 if n_h >= 2 else (1.15 if n_h == 1 else 1.0)
                rms_c = max(float(c["rms_orthogonal_m"]), 0.03)
                return float(c["occupied_bins"]) * float(c["span_m"]) * h_bonus / (rms_c ** 1.3)

            def _is_near_lost_relock(c: dict) -> bool:
                if not valid_lost_specs:
                    return False
                cc = np.asarray(c["center_m"], dtype=np.float64)
                for _, l_trk, l_spec in valid_lost_specs:
                    rad = float(l_spec["gate_m"]) + self.cfg.relock_max_jump_m + max(6.0, float(l_trk.span_m))
                    if float(np.linalg.norm(cc - l_spec["center_m"])) <= rad:
                        return True
                return False

            rem_cands.sort(key=_rank, reverse=True)
            for cand in rem_cands:
                if len(self.active_tracks) + len(self.tentative_tracks) >= self.cfg.max_tracks:
                    break
                # When a lost track is awaiting controlled relock and no active track exists,
                # do not immediately hijack into a fresh tentative ID if the candidate lies
                # inside any lost track's relock envelope; allow spawning far-away wires.
                if not self.active_tracks and self.lost_tracks and _is_near_lost_relock(cand):
                    continue
                new_trk = self._apply_direct_measurement(
                    None, cand, frame_index, time_s, up_vector=up_vector
                )
                if new_trk.confirmed and len(self.active_tracks) < self.cfg.max_tracks:
                    self.active_tracks.append(new_trk)
                    active_records[new_trk.track_id] = self._build_record(
                        frame_index=frame_index, time_s=time_s,
                        status=PLAYGROUND_STATUS_MEASURED, transition="ACQUIRED",
                        track=new_trk, up_vector=up_vector,
                    )
                else:
                    self.tentative_tracks.append(new_trk)

        # Build sorted multi-track payload for callers/UI while keeping primary row 100% compatible.
        multi_tracks_out = [active_records[tid] for tid in sorted(active_records)]

        primary_active = self.active
        if primary_active is not None and primary_active.track_id in active_records:
            prev_primary_id = self._primary_track_id
            candidate_row = active_records[primary_active.track_id]
            switched = prev_primary_id is not None and prev_primary_id != primary_active.track_id
            # Never silently hand off primary view from an expired track to a
            # secondary track that is currently COASTING (not directly measured),
            # whether the primary expired in enforce_direct_age() or in the loop.
            if switched and candidate_row["status"] != PLAYGROUND_STATUS_MEASURED and (newly_expired_records or just_expired):
                self._primary_track_id = None
                rec = (
                    dict(newly_expired_records[0])
                    if newly_expired_records
                    else self._build_record(
                        frame_index=frame_index, time_s=time_s,
                        status=PLAYGROUND_STATUS_LOST, transition="LOST",
                        track=self.lost, up_vector=up_vector,
                    )
                )
                rec["active_track_count"] = len(self.active_tracks)
                rec["tracks"] = multi_tracks_out
                return rec
            if prev_primary_id is None and candidate_row["status"] != PLAYGROUND_STATUS_MEASURED and self.lost is not None:
                rec = self._build_record(
                    frame_index=frame_index, time_s=time_s,
                    status=PLAYGROUND_STATUS_LOST, transition=None,
                    track=self.lost, up_vector=up_vector,
                )
                rec["active_track_count"] = len(self.active_tracks)
                rec["tracks"] = multi_tracks_out
                return rec
            self._primary_track_id = primary_active.track_id
            primary_row = dict(candidate_row)
            if (switched or prev_primary_id is None) and primary_row["status"] == PLAYGROUND_STATUS_MEASURED and primary_row.get("transition") == "TRACKING":
                primary_row["transition"] = "ACQUIRED"
            primary_row["active_track_count"] = len(self.active_tracks)
            primary_row["tracks"] = multi_tracks_out
            return primary_row

        if newly_expired_records:
            self._primary_track_id = None
            rec = dict(newly_expired_records[0])
            rec["active_track_count"] = 0
            rec["tracks"] = []
            return rec

        primary_lost = self.lost
        if primary_lost is not None:
            rec = self._build_record(
                frame_index=frame_index, time_s=time_s,
                status=PLAYGROUND_STATUS_LOST, transition="LOST" if just_expired else None,
                track=primary_lost, up_vector=up_vector,
            )
            rec["active_track_count"] = 0
            rec["tracks"] = []
            return rec

        primary_tent = self.tentative
        if primary_tent is not None and primary_tent.last_direct_frame == int(frame_index):
            rec = self._build_record(
                frame_index=frame_index, time_s=time_s,
                status=PLAYGROUND_STATUS_TENTATIVE, transition="TENTATIVE",
                track=primary_tent, up_vector=up_vector,
            )
            rec["active_track_count"] = 0
            rec["tracks"] = []
            return rec

        rec = self._build_record(
            frame_index=frame_index, time_s=time_s,
            status=PLAYGROUND_STATUS_NO_TARGET, transition=None,
            track=None, up_vector=up_vector,
        )
        rec["active_track_count"] = 0
        rec["tracks"] = []
        return rec
