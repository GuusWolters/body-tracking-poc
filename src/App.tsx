import React, { useEffect, useRef, useState, useCallback } from "react";
import Webcam from "react-webcam";
import { Camera } from "@mediapipe/camera_utils";
import {
  POSE_CONNECTIONS,
  Pose,
  Results,
  NormalizedLandmark,
} from "@mediapipe/pose";
import "./App.css";
import { drawConnectors } from "@mediapipe/drawing_utils";

const isMobile = /iPhone|iPad|iPod|Android/i.test(navigator.userAgent);

// ─── Depth visualisation (unchanged) ─────────────────────────────────────────

function zToDepth(z: number): number {
  const clamped = Math.max(-0.5, Math.min(0.5, z));
  return Math.round(((clamped + 0.5) / 1.0) * 100);
}

function depthToColor(depth: number): string {
  const t = depth / 100;
  if (t < 0.5) {
    const r = 255;
    const g = Math.round(255 * (t * 2));
    return `rgb(${r},${g},0)`;
  } else {
    const r = Math.round(255 * (1 - (t - 0.5) * 2));
    const b = Math.round(255 * ((t - 0.5) * 2));
    return `rgb(${r},0,${b})`;
  }
}

function drawDepthLandmarks(
  ctx: CanvasRenderingContext2D,
  landmarks: { x: number; y: number; z: number }[] | undefined,
  w: number,
  h: number,
  radius: number,
) {
  if (!landmarks) return;
  for (const lm of landmarks) {
    const depth = zToDepth(lm.z);
    const color = depthToColor(depth);
    ctx.beginPath();
    ctx.arc(lm.x * w, lm.y * h, radius, 0, 2 * Math.PI);
    ctx.fillStyle = color;
    ctx.fill();
    ctx.strokeStyle = "#000";
    ctx.lineWidth = 1;
    ctx.stroke();
  }
}

// ─── Types ───────────────────────────────────────────────────────────────────

type BodyPart = "left shoulder" | "right shoulder";
type CompensationType = "Shoulder Elevation";

type ShoulderCompensationEvent = {
  bodyPart: BodyPart;
  startTime: string;
  endTime: string;
  compensationType: CompensationType;
};

// ─── Detection constants ──────────────────────────────────────────────────────

const ELEVATION_DELTA_THRESHOLD = 0.04;
const ARM_ELEVATION_GATE_DEG = 70;
const MIN_EVENT_DURATION_S = 0.5;
const SMOOTHING_FRAMES = 8;
const VOTE_THRESHOLD = 0.4;
const CALIBRATION_FRAMES = 90;

// Time limit for calibration phase before reset (ms)- 10 seconds.
const CALIBRATION_TIMEOUT_MS = 10000;

// ─── Geometry helpers ─────────────────────────────────────────────────────────
// ─── Helpers ──────────────────────────────────────────────────────────────────

function avg(arr: number[]): number {
  return arr.length === 0 ? 0 : arr.reduce((a, b) => a + b, 0) / arr.length;
}

/**
 * Compute the elevation angle of the upper arm relative to the body's own
 * "down" axis — NOT the camera's vertical.
 *
 * Why this matters when seated:
 *   When standing, the body axis is roughly (0, +1) in camera space, so
 *   measuring against the camera vertical works fine.
 *   When seated, the torso may lean forward and the camera may be positioned
 *   differently, so "straight down relative to the body" is no longer (0, +1).
 *   We derive the body's down axis from the shoulder→hip vector (standing) or
 *   a perpendicular to the shoulder line (seated), then measure the arm against
 *   that body-relative axis. This gives consistent 70° gating in both postures.
 *
 * bodyDownX/Y — the unit vector pointing "down" along the body axis.
 *               Derived from the shoulder→hip direction when hips are visible,
 *               or from a perpendicular to the shoulder line when seated.
 *
 * Returns degrees 0–180: 0 = arm along body-down, 90 = perpendicular, 180 = up.
 */
function armElevationRelativeToBody(
  shoulder: NormalizedLandmark,
  elbow: NormalizedLandmark,
  bodyDownX: number,
  bodyDownY: number,
): number | null {
  if (shoulder.visibility < 0.5 || elbow.visibility < 0.5) return null;

  // Upper-arm vector: shoulder → elbow
  const ax = elbow.x - shoulder.x;
  const ay = elbow.y - shoulder.y;
  const mag = Math.sqrt(ax * ax + ay * ay);
  if (mag < 1e-6) return null;

  // Dot with body-down unit vector (already normalised by caller)
  const dot = (ax * bodyDownX + ay * bodyDownY) / mag;
  return (Math.acos(Math.max(-1, Math.min(1, dot))) * 180) / Math.PI;
}

/**
 * Derive the body's "down" unit vector from available landmarks.
 *
 * STANDING (hips visible):
 *   Use the average shoulder midpoint → hip midpoint vector. This is the true
 *   torso axis and handles any camera tilt or patient lean perfectly.
 *
 * SEATED (hips not visible):
 *   The shoulder line is roughly horizontal. Rotating it 90° clockwise gives
 *   a "down" direction relative to the shoulder axis — consistent regardless
 *   of how the patient is oriented toward the camera.
 */
function getBodyDownVector(
  lShoulder: NormalizedLandmark,
  rShoulder: NormalizedLandmark,
  lHip: NormalizedLandmark,
  rHip: NormalizedLandmark,
  hipsVisible: boolean,
): { x: number; y: number } {
  if (hipsVisible) {
    // Shoulder midpoint → hip midpoint
    const sx = (lShoulder.x + rShoulder.x) / 2;
    const sy = (lShoulder.y + rShoulder.y) / 2;
    const hx = (lHip.x + rHip.x) / 2;
    const hy = (lHip.y + rHip.y) / 2;
    const dx = hx - sx;
    const dy = hy - sy;
    const mag = Math.sqrt(dx * dx + dy * dy);
    if (mag > 1e-6) return { x: dx / mag, y: dy / mag };
  }

  // Seated fallback: rotate shoulder vector 90° clockwise
  // Shoulder vector: left → right = (rShoulder - lShoulder)
  // 90° clockwise rotation of (vx, vy) = (vy, -vx)
  const vx = rShoulder.x - lShoulder.x;
  const vy = rShoulder.y - lShoulder.y;
  // 90° CW: (vy, -vx) — but in MediaPipe Y is down, so this points downward
  const mag = Math.sqrt(vx * vx + vy * vy);
  if (mag < 1e-6) return { x: 0, y: 1 }; // fallback to camera vertical
  return { x: vy / mag, y: -vx / mag };
}

/**
 * Returns true when the shoulder is elevated above its baseline AND
 * the arm has not been raised past the 70° body-relative gate.
 */
function isShoulderCompensating(
  shoulderElevNorm: number,
  baselineElevNorm: number,
  armAngle: number | null,
): boolean {
  // Gate: if the arm is raised ≥ 70° from body-down, shrugging is expected
  if (armAngle !== null && armAngle >= ARM_ELEVATION_GATE_DEG) return false;

  // Y increases downward in MediaPipe → baseline - current > 0 = shoulder rose
  return baselineElevNorm - shoulderElevNorm > ELEVATION_DELTA_THRESHOLD;
}

// ─── Component ───────────────────────────────────────────────────────────────

function App() {
  const webcamRef = useRef<Webcam>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);

  // ── Detection state (all in refs to avoid stale closures in onResults) ────

  // Calibration buffer
  const calibrationStartTimeRef = useRef<number | null>(null);

  // Calibration
  // All detection state in refs — no stale closures in onResults
  const calibFramesRef = useRef<{ lElev: number; rElev: number }[]>([]);
  const baselineRef = useRef<{
    leftElevNorm: number;
    rightElevNorm: number;
  } | null>(null);
  const isCalibrated = useRef(false);
  const sessionStartMs = useRef<number>(0);

  const lCompBuf = useRef<number[]>([]);
  const rCompBuf = useRef<number[]>([]);

  const lOngoing = useRef<ShoulderCompensationEvent | null>(null);
  const rOngoing = useRef<ShoulderCompensationEvent | null>(null);
  const eventsRef = useRef<ShoulderCompensationEvent[]>([]);

  // React display state
  const [calibrated, setCalibrated] = useState(false);
  const [leftComp, setLeftComp] = useState(false);
  const [rightComp, setRightComp] = useState(false);
  const [eventCount, setEventCount] = useState(0);

  // Stable setter refs
  const setLeftCompRef = useRef(setLeftComp);
  const setRightCompRef = useRef(setRightComp);
  const setCalibratedRef = useRef(setCalibrated);
  const setEventCountRef = useRef(setEventCount);
  const prevLStable = useRef(false);
  const prevRStable = useRef(false);
  useEffect(() => {
    setLeftCompRef.current = setLeftComp;
    setRightCompRef.current = setRightComp;
    setCalibratedRef.current = setCalibrated;
    setEventCountRef.current = setEventCount;
  });

  // ── onResults ─────────────────────────────────────────────────────────────

  const onResults = useCallback((results: Results) => {
    const video = webcamRef.current?.video;
    const canvas = canvasRef.current;
    if (!video || !canvas) return;

    const w = video.videoWidth;
    const h = video.videoHeight;
    canvas.width = w;
    canvas.height = h;

    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    ctx.save();
    ctx.clearRect(0, 0, w, h);
    ctx.globalCompositeOperation = "source-in";
    ctx.fillRect(0, 0, w, h);
    ctx.globalCompositeOperation = "destination-atop";
    ctx.drawImage(results.image, 0, 0, w, h);
    ctx.globalCompositeOperation = "source-over";

    drawConnectors(ctx, results.poseLandmarks, POSE_CONNECTIONS, {
      color: "#00FF0066",
      lineWidth: isMobile ? 2 : 3,
    });
    drawDepthLandmarks(ctx, results.poseLandmarks, w, h, isMobile ? 4 : 6);
    ctx.restore();

    if (!results.poseLandmarks) return;
    const lm = results.poseLandmarks;

    const lShoulder = lm[11],
      rShoulder = lm[12];
    const lElbow = lm[13],
      rElbow = lm[14];
    const lHip = lm[23],
      rHip = lm[24];

    if (lShoulder.visibility < 0.5 || rShoulder.visibility < 0.5) return;

    // ── Seated-aware reference geometry ──────────────────────────────────

    const shoulderWidth = Math.abs(lShoulder.x - rShoulder.x);
    if (shoulderWidth < 0.01) return;

    const hipsVisible = lHip.visibility >= 0.5 && rHip.visibility >= 0.5;

    let referenceY: number;
    let referenceLength: number;

    if (hipsVisible) {
      referenceY = (lHip.y + rHip.y) / 2;
      referenceLength = Math.abs((lShoulder.y + rShoulder.y) / 2 - referenceY);
      if (referenceLength < 0.01) return;
    } else {
      // Seated: anchor one shoulder-width below the shoulder midpoint
      referenceY = (lShoulder.y + rShoulder.y) / 2 + shoulderWidth;
      referenceLength = shoulderWidth;
    }

    const lElevNorm = (lShoulder.y - referenceY) / referenceLength;
    const rElevNorm = (rShoulder.y - referenceY) / referenceLength;

    // ── Phase 1: Buffer and Calibration ─────────────────────────────────────────────
    // ── Body-relative down vector ─────────────────────────────────────────
    //
    // Used for arm elevation gating. By measuring arm angle against the
    // body's own axis rather than the camera vertical, the 70° gate works
    // identically whether the patient is standing, seated upright, or seated
    // with a forward lean.

    const bodyDown = getBodyDownVector(
      lShoulder,
      rShoulder,
      lHip,
      rHip,
      hipsVisible,
    );

    // ── Calibration ───────────────────────────────────────────────────────

    if (!isCalibrated.current) {
      const now = performance.now();
      if (!calibrationStartTimeRef.current) {
        calibrationStartTimeRef.current = now;
        console.log("Starting calibration buffer...");
        return;
      }

      const elapsed = now - calibrationStartTimeRef.current;

      if (elapsed < CALIBRATION_TIMEOUT_MS) {
        return;
      }

      calibFramesRef.current.push({ lElev: lElevNorm, rElev: rElevNorm });

      if (calibFramesRef.current.length >= CALIBRATION_FRAMES) {
        const s = calibFramesRef.current;
        baselineRef.current = {
          leftElevNorm: avg(s.map((f) => f.lElev)),
          rightElevNorm: avg(s.map((f) => f.rElev)),
        };
        isCalibrated.current = true;
        sessionStartMs.current = performance.now();
        lCompBuf.current = [];
        rCompBuf.current = [];
        setCalibratedRef.current(true);
        console.log("Shoulder baseline captured:", baselineRef.current);
      }
      return;
    }

    // ── Detection ─────────────────────────────────────────────────────────

    const baseline = baselineRef.current!;
    const now = new Date().toISOString(); // UTC timestamp

    // Arm elevation relative to body axis — consistent in standing and seated
    const lArmAngle = armElevationRelativeToBody(
      lShoulder,
      lElbow,
      bodyDown.x,
      bodyDown.y,
    );
    const rArmAngle = armElevationRelativeToBody(
      rShoulder,
      rElbow,
      bodyDown.x,
      bodyDown.y,
    );

    const lRaw = isShoulderCompensating(
      lElevNorm,
      baseline.leftElevNorm,
      lArmAngle,
    );
    const rRaw = isShoulderCompensating(
      rElevNorm,
      baseline.rightElevNorm,
      rArmAngle,
    );

    lCompBuf.current.push(lRaw ? 1 : 0);
    rCompBuf.current.push(rRaw ? 1 : 0);
    if (lCompBuf.current.length > SMOOTHING_FRAMES) lCompBuf.current.shift();
    if (rCompBuf.current.length > SMOOTHING_FRAMES) rCompBuf.current.shift();

    const lStable = avg(lCompBuf.current) > VOTE_THRESHOLD;
    const rStable = avg(rCompBuf.current) > VOTE_THRESHOLD;

    // Only re-render when state actually changes
    if (lStable !== prevLStable.current) {
      prevLStable.current = lStable;
      setLeftCompRef.current(lStable);
    }
    if (rStable !== prevRStable.current) {
      prevRStable.current = rStable;
      setRightCompRef.current(rStable);
    }

    // ── Event logging ─────────────────────────────────────────────────────

    function updateEvent(
      stable: boolean,
      ongoing: React.MutableRefObject<ShoulderCompensationEvent | null>,
      side: BodyPart,
    ) {
      const now = new Date().toISOString();

      if (stable) {
        if (!ongoing.current) {
          ongoing.current = {
            bodyPart: side,
            startTime: now,
            endTime: now,
            compensationType: "Shoulder Elevation",
          };
        } else {
          ongoing.current.endTime = now;
        }
      } else if (ongoing.current) {
        const dur =
          (Date.parse(ongoing.current.endTime) -
            Date.parse(ongoing.current.startTime)) /
          1000;

        if (dur >= MIN_EVENT_DURATION_S) {
          eventsRef.current.push({ ...ongoing.current });
          setEventCountRef.current(eventsRef.current.length);
        }

        ongoing.current = null;
      }
    }

    updateEvent(lStable, lOngoing, "left shoulder");
    updateEvent(rStable, rOngoing, "right shoulder");
  }, []); // stable — all state via refs

  // ── Pose + Camera setup ───────────────────────────────────────────────────

  useEffect(() => {
    const pose = new Pose({
      locateFile: (file: string) =>
        `https://cdn.jsdelivr.net/npm/@mediapipe/pose/${file}`,
    });

    pose.setOptions({
      selfieMode: true,
      modelComplexity: isMobile ? 0 : 1,
      smoothLandmarks: true,
      enableSegmentation: false,
      smoothSegmentation: false,
      minDetectionConfidence: 0.5,
      minTrackingConfidence: 0.5,
    });

    pose.onResults(onResults);

    if (webcamRef.current?.video) {
      const camera = new Camera(webcamRef.current.video, {
        onFrame: async () => {
          if (!webcamRef.current?.video) return;
          await pose.send({ image: webcamRef.current.video });
        },
        width: isMobile ? 480 : 640,
        height: isMobile ? 360 : 480,
      });
      camera.start();
    }
  }, [onResults]);

  // ─────────────────────────────────────────────────────────────────────────
  // Render
  // ─────────────────────────────────────────────────────────────────────────

  return (
    <div className="App">
      <Webcam ref={webcamRef} videoConstraints={{ facingMode: "user" }} />
      <canvas ref={canvasRef} />

      <div style={ui.overlay}>
        {!calibrated ? (
          <div style={ui.pill("#64748b")}>
            Calibrating… hold still with arms at sides
          </div>
        ) : (
          <div style={ui.row}>
            <div style={ui.pill(leftComp ? "#f59e0b" : "#22c55e")}>
              {leftComp ? "⚠ Left Shoulder" : "✓ Left OK"}
            </div>
            <div style={ui.pill(rightComp ? "#f59e0b" : "#22c55e")}>
              {rightComp ? "⚠ Right Shoulder" : "✓ Right OK"}
            </div>
            <div
              style={{ ...ui.pill("#334155"), cursor: "pointer" }}
              onClick={() =>
                console.log("Shoulder Compensation Events:", eventsRef.current)
              }
            >
              {eventCount} event{eventCount !== 1 ? "s" : ""}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

// ─── Styles ───────────────────────────────────────────────────────────────────

const ui = {
  overlay: {
    position: "fixed" as const,
    bottom: 24,
    left: "50%",
    transform: "translateX(-50%)",
    zIndex: 10,
    display: "flex",
    flexDirection: "column" as const,
    alignItems: "center",
    gap: 8,
    pointerEvents: "none" as const,
  },
  row: {
    display: "flex",
    gap: 8,
    pointerEvents: "auto" as const,
  },
  pill: (color: string): React.CSSProperties => ({
    background: color,
    color: "#fff",
    fontFamily: "system-ui, sans-serif",
    fontSize: 13,
    fontWeight: 600,
    padding: "7px 14px",
    borderRadius: 99,
    whiteSpace: "nowrap",
    cursor: "default",
    boxShadow: "0 2px 8px rgba(0,0,0,0.35)",
    userSelect: "none",
  }),
};

export default App;
