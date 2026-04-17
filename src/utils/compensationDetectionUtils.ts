import type { Landmark } from "@mediapipe/pose";

const ARM_ELEVATION_GATE_DEG = 70;
// Dynamic threshold: A typical shrug raises the shoulder by roughly 10-15% 
// of the patient's bi-acromial (shoulder-to-shoulder) width.
const SHRUG_THRESHOLD_RATIO = 0.12;

// ─────────────────────────────────────────────────────────────
// Basic vector math helpers (3D)
// ─────────────────────────────────────────────────────────────

type Vec3 = { x: number; y: number; z: number };

function sub(a: Vec3, b: Vec3): Vec3 {
  return { x: a.x - b.x, y: a.y - b.y, z: a.z - b.z };
}

function dot(a: Vec3, b: Vec3): number {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

function mag(v: Vec3): number {
  return Math.sqrt(dot(v, v));
}

function normalize(v: Vec3): Vec3 {
  const m = mag(v);
  return { x: v.x / m, y: v.y / m, z: v.z / m };
}

// ─────────────────────────────────────────────────────────────
// Arm elevation angle in 3D (degrees between upper arm and vertical axis)
// ─────────────────────────────────────────────────────────────

export function calculateAverage(values: number[]): number {
  return values.reduce((a, b) => a + b, 0) / values.length;
}

export function calculateArmElevationAngleInDegrees(
  shoulder: Landmark,
  elbow: Landmark,
): number | null {
  const upperArm = normalize(sub(elbow, shoulder));

  // Resting arm direction = torso down direction (approx world +Y)
  const down: Vec3 = { x: 0, y: 1, z: 0 };

  const cosAngle = Math.max(-1, Math.min(1, dot(upperArm, down)));
  return (Math.acos(cosAngle) * 180) / Math.PI;
}

// ─────────────────────────────────────────────────────────────
// Compute torso vertical axis in 3D (hips → shoulders)
// ─────────────────────────────────────────────────────────────

export function getTorsoUpVector(
  leftHip: Landmark,
  rightHip: Landmark,
  leftShoulder: Landmark,
  rightShoulder: Landmark,
) {
  const hipMid: Vec3 = {
    x: (leftHip.x + rightHip.x) / 2,
    y: (leftHip.y + rightHip.y) / 2,
    z: (leftHip.z + rightHip.z) / 2,
  };

  const shoulderMid: Vec3 = {
    x: (leftShoulder.x + rightShoulder.x) / 2,
    y: (leftShoulder.y + rightShoulder.y) / 2,
    z: (leftShoulder.z + rightShoulder.z) / 2,
  };

  const torsoUp = normalize(sub(shoulderMid, hipMid));

  return { hipMid, torsoUp };
}

// ─────────────────────────────────────────────────────────────
// Project shoulder onto torso axis
// ─────────────────────────────────────────────────────────────

export function projectOntoTorsoAxis(
  shoulder: Landmark,
  hipMid: Vec3,
  torsoUp: Vec3,
): number {
  const v = sub(shoulder, hipMid);
  return dot(v, torsoUp); // meters
}

// ─────────────────────────────────────────────────────────────
// Public function used during calibration
// ─────────────────────────────────────────────────────────────

export function computeShoulderElevationTorsoSpace(
  leftShoulder: Landmark,
  rightShoulder: Landmark,
  leftHip: Landmark,
  rightHip: Landmark,
) {
  const { hipMid, torsoUp } = getTorsoUpVector(
    leftHip,
    rightHip,
    leftShoulder,
    rightShoulder,
  );

  return {
    leftElev: projectOntoTorsoAxis(leftShoulder, hipMid, torsoUp),
    rightElev: projectOntoTorsoAxis(rightShoulder, hipMid, torsoUp),
  };
}

// ─────────────────────────────────────────────────────────────
// compensation rule
// ─────────────────────────────────────────────────────────────

export function isShoulderCompensating(
  currentElev: number,
  baselineElev: number,
  threshold: number,
  armAngle: number | null,
): boolean {
  if (armAngle !== null && armAngle >= ARM_ELEVATION_GATE_DEG) {
    return false;
  }

  const delta = currentElev - baselineElev;
  return delta > threshold;
}

// ─────────────────────────────────────────────────────────────
// Main detection entry point
// ─────────────────────────────────────────────────────────────

export function detectShoulderCompensationForFrame({
  leftShoulder,
  rightShoulder,
  leftElbow,
  rightElbow,
  leftHip,
  rightHip,
  baseline,
}: {
  leftShoulder: Landmark;
  rightShoulder: Landmark;
  leftElbow: Landmark;
  rightElbow: Landmark;
  leftHip: Landmark;
  rightHip: Landmark;
  baseline: {
    leftElev: number;
    rightElev: number;
    shoulderWidthMeters: number;
  };
}) {
  const { leftElev, rightElev } = computeShoulderElevationTorsoSpace(
    leftShoulder,
    rightShoulder,
    leftHip,
    rightHip,
  );

  const threshold = baseline.shoulderWidthMeters * SHRUG_THRESHOLD_RATIO;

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
    baseline.leftElev,
    threshold,
    leftArmAngle,
  );

  const rightCompensating = isShoulderCompensating(
    rightElev,
    baseline.rightElev,
    threshold,
    rightArmAngle,
  );

  return { leftCompensating, rightCompensating };
}