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
  if (!shoulder.visibility || !elbow.visibility || shoulder.visibility < 0.5 || elbow.visibility < 0.5) return null;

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

// Estimate torso rotation (yaw) based on shoulder positions

export function getTorsoUpVector(
  leftHip: NormalizedLandmark,
  rightHip: NormalizedLandmark,
  leftShoulder: NormalizedLandmark,
  rightShoulder: NormalizedLandmark,
) {
  const hipMid = {
    x: (leftHip.x + rightHip.x) / 2,
    y: (leftHip.y + rightHip.y) / 2,
  };

  const shoulderMid = {
    x: (leftShoulder.x + rightShoulder.x) / 2,
    y: (leftShoulder.y + rightShoulder.y) / 2,
  };

  const vx = shoulderMid.x - hipMid.x;
  const vy = shoulderMid.y - hipMid.y;
  const mag = Math.sqrt(vx * vx + vy * vy);

  return {
    hipMid,
    torsoUp: { x: vx / mag, y: vy / mag },
  };
}

export function projectOntoTorsoAxis(
  shoulder: NormalizedLandmark,
  hipMid: { x: number; y: number },
  torsoUp: { x: number; y: number },
) {
  const dx = shoulder.x - hipMid.x;
  const dy = shoulder.y - hipMid.y;
  return dx * torsoUp.x + dy * torsoUp.y;
}

/**
 * Detect shoulder compensation for one side.
 *
 * Returns true when the shoulder is elevated above its baseline AND
 * the arm is below the 70° elevation gate (elevation is not expected).
 */
export function isShoulderCompensating(
  shoulderElevTorso: number,          // result
  baselineElevTorso: number,          // baseline
  armElevAngle: number | null,
): boolean {
  // If arm is raised ≥ 70°, shrugging is expected
  if (armElevAngle !== null && armElevAngle >= ARM_ELEVATION_GATE_DEG) {
    return false;
  }

  const delta = baselineElevTorso - shoulderElevTorso;

  return delta > ELEVATION_DELTA_THRESHOLD;
}

export function detectShoulderCompensationForFrame({
  leftShoulder,
  rightShoulder,
  leftElbow,
  rightElbow,
  leftHip,
  rightHip,
  baseline,
}: {
  leftShoulder: NormalizedLandmark;
  rightShoulder: NormalizedLandmark;
  leftElbow: NormalizedLandmark;
  rightElbow: NormalizedLandmark;
  leftHip: NormalizedLandmark;
  rightHip: NormalizedLandmark;
  baseline: {
    leftShoulderElevationNormalized: number;
    rightShoulderElevationNormalized: number;
  };
}) {
  const { hipMid, torsoUp } = getTorsoUpVector(
    leftHip,
    rightHip,
    leftShoulder,
    rightShoulder,
  );

  const leftElev = projectOntoTorsoAxis(leftShoulder, hipMid, torsoUp);
  const rightElev = projectOntoTorsoAxis(rightShoulder, hipMid, torsoUp);

  const leftArmAngle = calculateArmElevationAngleInDegrees(
    leftShoulder,
    leftElbow,
  );
  const rightArmAngle = calculateArmElevationAngleInDegrees(
    rightShoulder,
    rightElbow,
  );

  const leftCompensating = isShoulderCompensating(
  leftElev,
  baseline.leftShoulderElevationNormalized,
  leftArmAngle,
);

const rightCompensating = isShoulderCompensating(
  rightElev,
  baseline.rightShoulderElevationNormalized,
  rightArmAngle,
);

  return { leftCompensating, rightCompensating };
}
