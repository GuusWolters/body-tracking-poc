// ─── Compensation detection constants ────────────────────────────────────────

// How much a shoulder must rise above its calibrated resting position
// (normalised by torso height) to be flagged as compensation.
const ELEVATION_DELTA_THRESHOLD = 0.08;

// Arm elevation angle (degrees from resting-at-side) above which shoulder
// shrugging is expected and should NOT be flagged as compensation.
const ARM_ELEVATION_GATE_DEG = 70;

// Minimum duration for an event to be recorded (filters noise blips).
const MIN_EVENT_DURATION_S = 0.5;

// Frames to hold in the rolling-vote smoothing buffer per side.
const SMOOTHING_FRAMES = 8;

// How many frames to collect for the baseline (at ~30 fps ≈ 3 seconds).
const CALIBRATION_FRAMES = 90;

// ─── Shoulder compensation types ─────────────────────────────────────────────

export type ShoulderSide = "left" | "right";

export type ShoulderCompensationEvent = {
  side: ShoulderSide;
  startTimeInSeconds: number;
  endTimeInSeconds: number;
};
