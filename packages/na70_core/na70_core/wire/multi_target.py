"""Multi-window line association, track lifecycle, and dynamic window selection.

Extracted verbatim from ``na70_core.wire.tracking`` (Stage S3 modular refactor)
with zero behavioral drift. All symbols remain re-exported from ``tracking.py``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math

import numpy as np
from scipy.optimize import linear_sum_assignment

from .config import PlaygroundWindowConfig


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
