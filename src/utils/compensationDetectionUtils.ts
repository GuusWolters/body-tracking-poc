import type { NormalizedLandmark } from "@mediapipe/pose";
const ARM_ELEVATION_GATE_DEG = 70;
const ELEVATION_DELTA_THRESHOLD = 0.08;

export function calculateAverage(arr: number[]): number {
  return arr.length === 0 ? 0 : arr.reduce((a, b) => a + b, 0) / arr.length;
}

export function calculateTorsoMetrics(
  leftShoulder: NormalizedLandmark,
  rightShoulder: NormalizedLandmark,
  leftHip: NormalizedLandmark,
  rightHip: NormalizedLandmark,
) {
  const hipCenterY = (leftHip.y + rightHip.y) / 2;

  const torsoHeight = Math.abs(
    (leftShoulder.y + rightShoulder.y) / 2 - hipCenterY,
  );

  return { hipCenterY, torsoHeight };
}

/**
 * Compute the elevation angle of the upper arm relative to resting (arm at side).
 *
 * In MediaPipe normalised coords Y increases downward, so "down" is +Y.
 * The resting arm vector points straight down from the shoulder: (0, +1).
 * We compare that to the actual shoulder→elbow vector and return the angle (0–180°).
 * 0° = arm hanging at side. 90° = arm parallel to ground. 180° = arm straight up.
 */
export function calculateArmElevationAngleInDegrees(
  shoulder: NormalizedLandmark,
  elbow: NormalizedLandmark,
): number | null {
  if (shoulder.visibility < 0.5 || elbow.visibility < 0.5) return null;

  // Upper-arm vector (shoulder → elbow)
  const dx = elbow.x - shoulder.x;
  const dy = elbow.y - shoulder.y;
  const mag = Math.sqrt(dx * dx + dy * dy);
  if (mag < 1e-6) return null;

  // Resting vector = straight down = (0, 1) in normalised coords
  // dot product with (0,1) = dy / mag
  const cosAngle = Math.max(-1, Math.min(1, dy / mag));
  return (Math.acos(cosAngle) * 180) / Math.PI;
}

/**
 * Detect shoulder compensation for one side.
 *
 * Returns true when the shoulder is elevated above its baseline AND
 * the arm is below the 70° elevation gate (elevation is not expected).
 */
export function isShoulderCompensating(
  shoulderY: number,
  hipMidY: number,
  torsoHeight: number,
  baselineElevNorm: number,
  armElevAngle: number | null,
): boolean {
  // If arm is raised ≥ 70° from resting, shrugging is biomechanically expected
  if (armElevAngle !== null && armElevAngle >= ARM_ELEVATION_GATE_DEG)
    return false;

  // Current shoulder elevation normalised by torso height
  const currentElevNorm = (shoulderY - hipMidY) / torsoHeight;

  // Positive delta = shoulder rose above baseline
  // (Y decreases going up in MediaPipe, so baseline - current > 0 means shoulder rose)
  const delta = baselineElevNorm - currentElevNorm;

  return delta > ELEVATION_DELTA_THRESHOLD;
}

export function detectShoulderCompensationForFrame({
  leftShoulder,
  rightShoulder,
  leftElbow,
  rightElbow,
  hipCenterY,
  torsoHeight,
  baseline,
}: {
  leftShoulder: NormalizedLandmark;
  rightShoulder: NormalizedLandmark;
  leftElbow: NormalizedLandmark;
  rightElbow: NormalizedLandmark;
  hipCenterY: number;
  torsoHeight: number;
  baseline: {
    leftShoulderElevationNormalized: number;
    rightShoulderElevationNormalized: number;
  };
}) {
  const leftArmAngle = calculateArmElevationAngleInDegrees(
    leftShoulder,
    leftElbow,
  );
  const rightArmAngle = calculateArmElevationAngleInDegrees(
    rightShoulder,
    rightElbow,
  );

  const leftCompensating = isShoulderCompensating(
    leftShoulder.y,
    hipCenterY,
    torsoHeight,
    baseline.leftShoulderElevationNormalized,
    leftArmAngle,
  );

  const rightCompensating = isShoulderCompensating(
    rightShoulder.y,
    hipCenterY,
    torsoHeight,
    baseline.rightShoulderElevationNormalized,
    rightArmAngle,
  );

  return { leftCompensating, rightCompensating };
}
