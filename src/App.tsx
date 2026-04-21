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

// ─── Shoulder compensation types ─────────────────────────────────────────────

type BodyPart = "left shoulder" | "right shoulder";

type CompensationType = "Shoulder Elevation";

type ShoulderCompensationEvent = {
  bodyPart: BodyPart;
  startTime: number;
  endTime: number;
  compensationType: CompensationType;
};

// ─── Compensation detection constants ────────────────────────────────────────

// How much a shoulder must rise above its calibrated resting position
// (normalised by the reference length) to be flagged as compensation.
// 0.04 catches subtle 1-2 cm shrugs; raise toward 0.08 if too sensitive.
const ELEVATION_DELTA_THRESHOLD = 0.04;

// Arm elevation angle (degrees from resting-at-side) above which shoulder
// shrugging is expected and should NOT be flagged as compensation.
const ARM_ELEVATION_GATE_DEG = 70;

// Minimum duration for an event to be recorded (filters noise blips).
const MIN_EVENT_DURATION_S = 0.5;

// Frames to hold in the rolling-vote smoothing buffer per side.
const SMOOTHING_FRAMES = 8;

// Majority-vote threshold: fraction of buffer frames that must show
// compensation before we call it stable. 0.4 = 40% majority.
// Lower = catches subtler/briefer shrugs; raise if too many false positives.
const VOTE_THRESHOLD = 0.4;

// How many frames to collect for the baseline (at ~30 fps ≈ 3 seconds).
const CALIBRATION_FRAMES = 90;

// Time limit for calibration phase before reset (ms)- 10 seconds.
const CALIBRATION_TIMEOUT_MS = 10000;

// ─── Geometry helpers ─────────────────────────────────────────────────────────

function avg(arr: number[]): number {
  return arr.length === 0 ? 0 : arr.reduce((a, b) => a + b, 0) / arr.length;
}

/**
 * Compute the elevation angle of the upper arm relative to resting (arm at side).
 *
 * In MediaPipe normalised coords Y increases downward, so "down" is +Y.
 * The resting arm vector points straight down from the shoulder: (0, +1).
 * We compare that to the actual shoulder→elbow vector and return the angle (0–180°).
 * 0° = arm hanging at side. 90° = arm parallel to ground. 180° = arm straight up.
 */
function armElevationDeg(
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
 * shoulderElevNorm  — (shoulderY - referenceY) / referenceLength for this frame
 * baselineElevNorm  — same value captured during calibration at rest
 * armElevAngle      — degrees from resting-at-side (null if elbow not visible)
 *
 * Returns true when the shoulder is elevated above its baseline AND
 * the arm is below the 70° elevation gate (elevation is not expected).
 */
function isShoulderCompensating(
  shoulderElevNorm: number,
  baselineElevNorm: number,
  armElevAngle: number | null,
): boolean {
  // If arm is raised ≥ 70° from resting, shrugging is biomechanically expected
  if (armElevAngle !== null && armElevAngle >= ARM_ELEVATION_GATE_DEG)
    return false;

  // In MediaPipe Y increases downward, so a risen shoulder has a smaller Y.
  // baseline - current > 0 means the shoulder is currently higher than at rest.
  const delta = baselineElevNorm - shoulderElevNorm;
  return delta > ELEVATION_DELTA_THRESHOLD;
}

// ─── Component ───────────────────────────────────────────────────────────────

function App() {
  const webcamRef = useRef<Webcam>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);

  // ── Detection state (all in refs to avoid stale closures in onResults) ────

  // Calibration buffer
  const calibrationStartTimeRef = useRef<number | null>(null);

  // Calibration
  const calibFramesRef = useRef<{ lElev: number; rElev: number }[]>([]);
  const baselineRef = useRef<{
    leftElevNorm: number;
    rightElevNorm: number;
  } | null>(null);
  const isCalibrated = useRef(false);
  const sessionStartMs = useRef<number>(0);

  // Per-side smoothing buffers (boolean → number 0/1 for avg)
  const lCompBuf = useRef<number[]>([]);
  const rCompBuf = useRef<number[]>([]);

  // Ongoing events
  const lOngoing = useRef<ShoulderCompensationEvent | null>(null);
  const rOngoing = useRef<ShoulderCompensationEvent | null>(null);
  const eventsRef = useRef<ShoulderCompensationEvent[]>([]);

  // ── React display state ───────────────────────────────────────────────────
  const [calibrated, setCalibrated] = useState(false);
  const [leftComp, setLeftComp] = useState(false);
  const [rightComp, setRightComp] = useState(false);
  const [eventCount, setEventCount] = useState(0);

  // Keep setState refs stable so onResults never closes over stale setters
  const setLeftCompRef = useRef(setLeftComp);
  const setRightCompRef = useRef(setRightComp);
  const setCalibratedRef = useRef(setCalibrated);
  const setEventCountRef = useRef(setEventCount);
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

    const r = isMobile ? 4 : 6;
    drawDepthLandmarks(ctx, results.poseLandmarks, w, h, r);

    ctx.restore();

    // ── Compensation detection ───────────────────────────────────────────
    if (!results.poseLandmarks) return;
    const lm = results.poseLandmarks;

    const lShoulder = lm[11],
      rShoulder = lm[12];
    const lElbow = lm[13],
      rElbow = lm[14];
    const lHip = lm[23],
      rHip = lm[24];

    // Shoulders must always be visible
    if (lShoulder.visibility < 0.5 || rShoulder.visibility < 0.5) return;

    // ── Seated-aware reference geometry ──────────────────────────────────
    //
    // When sitting at a table the hips are often occluded. We use two modes:
    //
    //  STANDING — hips visible: reference point = hip midpoint, reference
    //    length = torso height (shoulder mid → hip mid). Most stable.
    //
    //  SEATED   — hips not visible: reference point = shoulder midpoint Y
    //    shifted down by one shoulder-width (keeps the normalised values in
    //    a similar range to standing so the same threshold applies).
    //    Reference length = shoulder width.
    //
    // In both cases we compute:
    //   elevNorm = (shoulderY - referenceY) / referenceLength
    // A more negative value = shoulder higher in space.

    const shoulderWidth = Math.abs(lShoulder.x - rShoulder.x);
    if (shoulderWidth < 0.01) return; // degenerate frame

    const hipsVisible = lHip.visibility >= 0.5 && rHip.visibility >= 0.5;

    let referenceY: number;
    let referenceLength: number;

    if (hipsVisible) {
      referenceY = (lHip.y + rHip.y) / 2;
      referenceLength = Math.abs((lShoulder.y + rShoulder.y) / 2 - referenceY);
      if (referenceLength < 0.01) return;
    } else {
      // Seated fallback: anchor one shoulder-width below the shoulder midpoint
      const shoulderMidY = (lShoulder.y + rShoulder.y) / 2;
      referenceY = shoulderMidY + shoulderWidth;
      referenceLength = shoulderWidth;
    }

    const lElevNorm = (lShoulder.y - referenceY) / referenceLength;
    const rElevNorm = (rShoulder.y - referenceY) / referenceLength;

    // ── Phase 1: Buffer and Calibration ─────────────────────────────────────────────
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
      return; // don't detect until calibrated
    }

    // ── Phase 2: Detection ───────────────────────────────────────────────
    const baseline = baselineRef.current!;
    const now = (performance.now() - sessionStartMs.current) / 1000;

    // Arm elevation angles — null if elbow not visible
    const lArmAngle = armElevationDeg(lShoulder, lElbow);
    const rArmAngle = armElevationDeg(rShoulder, rElbow);

    // Per-side raw compensation signal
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

    // Smooth with rolling buffer
    lCompBuf.current.push(lRaw ? 1 : 0);
    rCompBuf.current.push(rRaw ? 1 : 0);
    if (lCompBuf.current.length > SMOOTHING_FRAMES) lCompBuf.current.shift();
    if (rCompBuf.current.length > SMOOTHING_FRAMES) rCompBuf.current.shift();

    // Stable signal: vote threshold (fraction of buffer frames compensating)
    const lStable = avg(lCompBuf.current) > VOTE_THRESHOLD;
    const rStable = avg(rCompBuf.current) > VOTE_THRESHOLD;

    setLeftCompRef.current(lStable);
    setRightCompRef.current(rStable);

    // ── Event logging ────────────────────────────────────────────────────

    function updateEvent(
      stable: boolean,
      ongoing: React.MutableRefObject<ShoulderCompensationEvent | null>,
      side: BodyPart,
    ) {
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
      } else {
        if (ongoing.current) {
          const dur = ongoing.current.endTime - ongoing.current.startTime;
          if (dur >= MIN_EVENT_DURATION_S) {
            eventsRef.current.push({ ...ongoing.current });
            setEventCountRef.current(eventsRef.current.length);
          }
          ongoing.current = null;
        }
      }
    }

    updateEvent(lStable, lOngoing, "left shoulder");
    updateEvent(rStable, rOngoing, "right shoulder");
  }, []); // stable — everything accessed via refs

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

  // ── Expose events via console for now ────────────────────────────────────

  const logEvents = () => {
    console.log("Shoulder Compensation Events:", eventsRef.current);
  };

  // ─────────────────────────────────────────────────────────────────────────
  // Render
  // ─────────────────────────────────────────────────────────────────────────

  return (
    <div className="App">
      <Webcam ref={webcamRef} videoConstraints={{ facingMode: "user" }} />
      <canvas ref={canvasRef} />

      {/* ── Status overlay ── */}
      <div style={ui.overlay}>
        {!calibrated ? (
          <div style={ui.pill("#64748b")}>
            Calibrating… stand with arms at sides
          </div>
        ) : (
          <div style={ui.row}>
            <div style={ui.pill(leftComp ? "#f59e0b" : "#22c55e")}>
              {leftComp ? "⚠ Left Shoulder" : "✓ Left OK"}
            </div>
            <div style={ui.pill(rightComp ? "#f59e0b" : "#22c55e")}>
              {rightComp ? "⚠ Right Shoulder" : "✓ Right OK"}
            </div>
            <div style={ui.pill("#334155")} onClick={logEvents}>
              {eventCount} event{eventCount !== 1 ? "s" : ""}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

// ─── Minimal inline UI styles ─────────────────────────────────────────────────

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
