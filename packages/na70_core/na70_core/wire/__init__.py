"""Wire detection algorithm layered on RayBatch + PacketWindowRing.

The pipeline is staged: proposals (manual ROI or future full-FOV), fitting,
then finite-support validation. Every output references raw rays only via
their global NA70 source identity; no candidate carries only library-local
indices. All thresholds live in a YAML-loaded config passed in explicitly -
this package never touches web backend / solver configuration files itself.
"""

from .constants import (STATUS_MEASURED_CURRENT, STATUS_NO_CURRENT_MEASUREMENT,
                        STATUS_PREDICTED_RECENT, STATUS_UNOBSERVABLE,
                        STATUS_UNKNOWN, STATUS_UNVERIFIED, GEOMETRY_LINE,
                        GEOMETRY_UNKNOWN_LINE, REJECT_CODES, SCHEMA_VERSION)
from .avoidance import (AVOIDANCE_READINESS_LABEL, AVOIDANCE_SCHEMA_VERSION,
                        closest_point_on_segment_to_origin,
                        summarize_wire_avoidance)
from .config import (DEFAULT_AIRBORNE_WIRE_CONFIG_PATH,
                     DEFAULT_PLAYGROUND_WIRE_CONFIG_PATH,
                     DEFAULT_WIRE_CONFIG_PATH,
                     FitConfig, PlaygroundBackgroundConfig, PlaygroundDeskewConfig,
                     PlaygroundEgoMotionConfig, PlaygroundGroundConfig,
                     PlaygroundHolderConfig,
                     PlaygroundProposalConfig, PlaygroundRadiometryConfig,
                     PlaygroundRefineConfig, PlaygroundSemanticsConfig,
                     PlaygroundSupportConfig, PlaygroundTrackingConfig,
                     PlaygroundWindowConfig, PlaygroundWireConfig,
                     ProposalConfig, SCHEMA_VERSION_PLAYGROUND_CONFIG,
                     SCHEMA_VERSION_PLAYGROUND_CONFIG_V1,
                     SCHEMA_VERSION_PLAYGROUND_CONFIG_V2,
                     SCHEMA_VERSION_PLAYGROUND_CONFIG_V3,
                     SCHEMA_VERSION_PLAYGROUND_CONFIG_V4,
                     SCHEMA_VERSION_PLAYGROUND_CONFIG_V5,
                     SCHEMA_VERSION_PLAYGROUND_CONFIG_V6,
                     SCHEMA_VERSION_PLAYGROUND_CONFIG_V7,
                     SCHEMA_VERSION_PLAYGROUND_CONFIG_V8,
                     ValidationConfig, WireConfig,
                     load_airborne_wire_config,
                     load_playground_wire_config, load_wire_config,
                     playground_config_sha256, validate_playground_wire_config_dict,
                     validate_wire_config_dict)
from .deskew import (DeskewEligibility, choose_deskew_or_raw_candidate,
                     compute_deskew_target_window, compute_packet_time_offsets,
                     compute_safe_frame_dts, deskew_window_points,
                     evaluate_deskew_eligibility, refine_deskew_velocity_4d)
from .ego_motion import (EGO_STATUS_COMPENSATED, EGO_STATUS_FIXED,
                         EGO_STATUS_UNOBS_BUDGET, EGO_STATUS_UNOBS_EXTRINSIC,
                         EGO_STATUS_UNOBS_PARTIAL, EGO_STATUS_UNOBS_POSE,
                         EGO_STATUS_UNOBS_TIME, EgoPoseSample,
                         transform_points_between_poses,
                         validate_ego_pose_sample)
from .background import (CorridorAnchor, ForegroundFilterStats, OnlineStaticMap,
                         OnlineVoxelBackground, corridor_protect_3d)
from .ground import (GROUND_DEGRADED_FAR, GROUND_RELIABLE, GROUND_UNKNOWN,
                     GroundModel, fit_candidate_ground)
from .holder_separation import (HolderCandidate, HolderSeparationResult,
                                separate_holders_and_body)
from .proposals import Proposal, make_manual_roi_proposal
from .fitting import (CatenaryFitResult, FitResult, MedianRidgeFitResult,
                      fit_catenary_parabola, fit_line_median_ridge,
                      fit_line_ransac, recompute_inliers)
from .imm_predictor import (IMMConfig, RigidWireIMMPredictor,
                            estimate_holder_angular_rate)
from .validation import (FiniteSupportReport, MotionSmearReport,
                         PlaygroundSupportReport, evaluate_finite_support,
                         evaluate_motion_smear, evaluate_playground_wire_support)
from .pipeline import (DetectionBatchOutput, DetectionOutput, PlaygroundWireEngine,
                       WindowInputs, detect_playground_foreground_candidates,
                       run_detection_window, run_detection_window_multi)
from .proposal_full_fov import FullFovConfig, propose_full_fov
from .proposal_hough import (ForegroundProposal, HoughConfig, propose_hough,
                             propose_hough_foreground)
from .proposal_pca import (PcaConfig, PcaReport, propose_pca,
                           propose_pca_foreground, propose_prior_free_foreground)
from .synthetic import (PLAYGROUND_SCENARIO_BUILDERS, PlaygroundSyntheticSequence,
                        SCENARIO_BUILDERS, SyntheticScene,
                        build_playground_scenario, build_scenario)
from .tracking import (AssociationGates, CausalVelocityWireTracker,
                       LENGTH_DIAG_CLUTTER_ELONGATION,
                       LENGTH_DIAG_COASTING_HOLD,
                       LENGTH_DIAG_CONSISTENT,
                       LENGTH_DIAG_DISABLED,
                       LENGTH_DIAG_HOLDER_BOUND_RECAL,
                       LENGTH_DIAG_INIT_CLEAN_REFINE,
                       LENGTH_DIAG_INIT_FULL_REVEAL,
                       LENGTH_DIAG_INITIALIZING,
                       LENGTH_DIAG_LATE_FULL_REVEAL,
                       LENGTH_DIAG_RADAR_PARTIAL_SHORT,
                       MultiTargetTracker, PLAYGROUND_STATUS_BOOTSTRAP,
                       PLAYGROUND_STATUS_LOST, PLAYGROUND_STATUS_MEASURED,
                       PLAYGROUND_STATUS_NO_TARGET, PLAYGROUND_STATUS_PREDICTED,
                       PLAYGROUND_STATUS_TENTATIVE, PLAYGROUND_TRACKER_SCHEMA,
                       PlaygroundTrackState, TrackEntry, TrackGeometry,
                       TrackOutput, associate_candidate, bucket_outputs,
                       select_dynamic_window_frames,
                       select_dynamic_window_with_reason, STATE_TENTATIVE,
                       STATE_CONFIRMED, STATE_COASTING, STATE_EXPIRED,
                       ROLE_MEASURED, ROLE_PREDICTED, ROLE_EXPIRED)

__all__ = ["DetectionBatchOutput", "DetectionOutput", "FiniteSupportReport", "FitConfig",
           "FitResult", "FullFovConfig", "GEOMETRY_LINE", "GEOMETRY_UNKNOWN_LINE",
           "HoughConfig", "PcaConfig", "PcaReport", "Proposal", "ProposalConfig",
           "REJECT_CODES", "SCENARIO_BUILDERS", "SCHEMA_VERSION",
           "STATUS_MEASURED_CURRENT", "STATUS_NO_CURRENT_MEASUREMENT",
           "STATUS_PREDICTED_RECENT", "STATUS_UNKNOWN", "STATUS_UNOBSERVABLE",
           "STATUS_UNVERIFIED", "SyntheticScene", "TrackEntry", "TrackGeometry",
           "AssociationGates", "ValidationConfig", "WireConfig",
           "MultiTargetTracker", "TrackOutput", "STATE_TENTATIVE",
           "STATE_CONFIRMED", "STATE_COASTING", "STATE_EXPIRED",
           "ROLE_MEASURED", "ROLE_PREDICTED", "ROLE_EXPIRED",
           "WindowInputs", "associate_candidate", "bucket_outputs", "build_scenario",
           "evaluate_finite_support", "fit_line_ransac",
           "load_wire_config", "make_manual_roi_proposal", "propose_full_fov",
           "propose_hough", "propose_pca", "recompute_inliers",
           "run_detection_window", "run_detection_window_multi",
           "validate_wire_config_dict"]
