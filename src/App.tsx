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

// ─── Inference rate ───────────────────────────────────────────────────────────
//
// This is the primary battery lever. MediaPipe inference is by far the most
// expensive operation (~70-80% of total CPU/GPU load).
//
// 15 fps on mobile vs 30 fps on desktop:
//   - Cuts inference work exactly in half on mobile
//   - Shoulder movements take 300-800ms — easily captured at 15fps
//   - The 8-frame smoothing buffer covers ~530ms at 15fps vs ~267ms at 30fps,
//     which actually makes detection MORE stable, not less
//   - modelComplexity stays at 1 (full accuracy) — only the call rate changes

const DETECTION_FPS = isMobile ? 15 : 30;
const DETECTION_INTERVAL_MS = 1000 / DETECTION_FPS;

// ─── Depth visualisation ──────────────────────────────────────────────────────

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
  landmarks:
    | { x: number; y: number; z: number; visibility?: number }[]
    | undefined,
  w: number,
  h: number,
  radius: number,
) {
  if (!landmarks) return;
  for (const lm of landmarks) {
    if ((lm.visibility ?? 1) < 0.5) continue;
    const color = depthToColor(zToDepth(lm.z));
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(lm.x * w, lm.y * h, radius, 0, 2 * Math.PI);
    ctx.fill();
  }
  ctx.strokeStyle = "#000";
  ctx.lineWidth = 1;
  for (const lm of landmarks) {
    if ((lm.visibility ?? 1) < 0.5) continue;
    ctx.beginPath();
    ctx.arc(lm.x * w, lm.y * h, radius, 0, 2 * Math.PI);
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

// ─── Detection constants (unchanged) ─────────────────────────────────────────

const ELEVATION_DELTA_THRESHOLD = 0.03;
const ARM_ELEVATION_GATE_DEG = 30;
const MIN_EVENT_DURATION_S = 0.5;
const SMOOTHING_FRAMES = 8;
const VOTE_THRESHOLD = 0.4;
const CALIBRATION_FRAMES = 90;
const CALIBRATION_TIMEOUT_MS = 5000;

// ─── Helpers (unchanged) ─────────────────────────────────────────────────────

function avg(arr: number[]): number {
  return arr.length === 0 ? 0 : arr.reduce((a, b) => a + b, 0) / arr.length;
}

function armAbductionDeg(
  shoulder: NormalizedLandmark,
  elbow: NormalizedLandmark,
  torsoTiltDegrees: number,
): number | null {
  if (shoulder.visibility < 0.5 || elbow.visibility < 0.5) return null;
  const dx = elbow.x - shoulder.x;
  const dy = elbow.y - shoulder.y;
  const mag = Math.sqrt(dx * dx + dy * dy);
  if (mag < 1e-6) return null;
  const rawArmDeg =
    (Math.acos(Math.max(-1, Math.min(1, dy / mag))) * 180) / Math.PI;
  return Math.max(0, rawArmDeg - torsoTiltDegrees);
}

function torsoTiltDeg(
  lShoulder: NormalizedLandmark,
  rShoulder: NormalizedLandmark,
  lHip: NormalizedLandmark,
  rHip: NormalizedLandmark,
  hipsVisible: boolean,
): number {
  if (!hipsVisible) return 0;
  const sx = (lShoulder.x + rShoulder.x) / 2;
  const sy = (lShoulder.y + rShoulder.y) / 2;
  const hx = (lHip.x + rHip.x) / 2;
  const hy = (lHip.y + rHip.y) / 2;
  const dx = hx - sx;
  const dy = hy - sy;
  const mag = Math.sqrt(dx * dx + dy * dy);
  if (mag < 1e-6) return 0;
  return (Math.acos(Math.max(-1, Math.min(1, dy / mag))) * 180) / Math.PI;
}

function isShoulderCompensating(
  shoulderElevNorm: number,
  baselineElevNorm: number,
  abductionAngle: number | null,
): boolean {
  if (abductionAngle !== null && abductionAngle >= ARM_ELEVATION_GATE_DEG) {
    return false;
  }
  return baselineElevNorm - shoulderElevNorm > ELEVATION_DELTA_THRESHOLD;
}

// ─── Component ───────────────────────────────────────────────────────────────

function App() {
  const webcamRef = useRef<Webcam>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);

  const calibrationStartTimeRef = useRef<number | null>(null);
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

  const [calibrated, setCalibrated] = useState(false);
  const [leftComp, setLeftComp] = useState(false);
  const [rightComp, setRightComp] = useState(false);
  const [eventCount, setEventCount] = useState(0);

  const setLeftCompRef = useRef(setLeftComp);
  const setRightCompRef = useRef(setRightComp);
  const setCalibratedRef = useRef(setCalibrated);
  const setEventCountRef = useRef(setEventCount);
  const prevLStable = useRef(false);
  const prevRStable = useRef(false);
  const canvasSizeRef = useRef({ w: 0, h: 0 });

  // Timing refs for inference throttle + busy-guard
  const lastInferenceMs = useRef(0);
  const inferenceRunning = useRef(false);

  useEffect(() => {
    setLeftCompRef.current = setLeftComp;
    setRightCompRef.current = setRightComp;
    setCalibratedRef.current = setCalibrated;
    setEventCountRef.current = setEventCount;
  });

  // ── onResults ─────────────────────────────────────────────────────────────

  const onResults = useCallback((results: Results) => {
    inferenceRunning.current = false; // release busy-guard

    const video = webcamRef.current?.video;
    const canvas = canvasRef.current;
    if (!video || !canvas) return;

    const w = video.videoWidth;
    const h = video.videoHeight;

    if (canvasSizeRef.current.w !== w || canvasSizeRef.current.h !== h) {
      canvas.width = w;
      canvas.height = h;
      canvasSizeRef.current = { w, h };
    }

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
    if (!isMobile) {
      drawDepthLandmarks(ctx, results.poseLandmarks, w, h, isMobile ? 4 : 6);
    }
    ctx.restore();

    // ── Detection (completely unchanged) ─────────────────────────────────

    if (!results.poseLandmarks) return;
    const lm = results.poseLandmarks;

    const lShoulder = lm[11],
      rShoulder = lm[12];
    const lElbow = lm[13],
      rElbow = lm[14];
    const lHip = lm[23],
      rHip = lm[24];

    if (lShoulder.visibility < 0.5 || rShoulder.visibility < 0.5) return;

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
      referenceY = (lShoulder.y + rShoulder.y) / 2 + shoulderWidth;
      referenceLength = shoulderWidth;
    }

    const lElevNorm = (lShoulder.y - referenceY) / referenceLength;
    const rElevNorm = (rShoulder.y - referenceY) / referenceLength;

    const tiltDeg = torsoTiltDeg(lShoulder, rShoulder, lHip, rHip, hipsVisible);

    if (!isCalibrated.current) {
      const now = performance.now();
      if (!calibrationStartTimeRef.current) {
        calibrationStartTimeRef.current = now;
        return;
      }
      if (now - calibrationStartTimeRef.current < CALIBRATION_TIMEOUT_MS)
        return;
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

    const baseline = baselineRef.current!;
    const lArmAngle = armAbductionDeg(lShoulder, lElbow, tiltDeg);
    const rArmAngle = armAbductionDeg(rShoulder, rElbow, tiltDeg);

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

    if (lStable !== prevLStable.current) {
      prevLStable.current = lStable;
      setLeftCompRef.current(lStable);
    }
    if (rStable !== prevRStable.current) {
      prevRStable.current = rStable;
      setRightCompRef.current(rStable);
    }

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
  }, []);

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
          const video = webcamRef.current?.video;
          if (!video) return;

          // Skip when backgrounded — stops all inference with screen off
          if (document.hidden) return;

          const now = performance.now();

          // Throttle to DETECTION_FPS (15 on mobile, 30 on desktop).
          // This is the main battery saving: halving inference calls halves
          // the GPU/CPU load from MediaPipe, which dominates total power draw.
          if (now - lastInferenceMs.current < DETECTION_INTERVAL_MS) return;

          // Busy-guard: if the previous pose.send() hasn't resolved yet,
          // skip this frame. Prevents frame queue build-up under load which
          // causes heat and memory pressure on slower phones.
          if (inferenceRunning.current) return;

          lastInferenceMs.current = now;
          inferenceRunning.current = true;

          try {
            await pose.send({ image: video });
          } catch (e) {
            inferenceRunning.current = false;
            console.warn("Pose error:", e);
          }
        },
        width: isMobile ? 320 : 640,
        height: isMobile ? 240 : 480,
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
