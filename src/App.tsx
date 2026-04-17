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
import { drawDepthLandmarks } from "./utils/depthVisualization";
import {
  calculateAverage,
  getTorsoUpVector,
  projectOntoTorsoAxis,
} from "./utils/compensationDetectionUtils";
import type {
  ShoulderCompensationEvent,
  ShoulderSide,
} from "./types/compensationDetectionTypes";
import { isLandmarkVisible } from "./utils/landmarkUtils";
import { detectShoulderCompensationForFrame } from "./utils/compensationDetectionUtils";

const isMobile = /iPhone|iPad|iPod|Android/i.test(navigator.userAgent);

// Minimum duration for an event to be recorded (filters noise blips).
const MIN_EVENT_DURATION_S = 0.5;

// Frames to hold in the rolling-vote smoothing buffer per side.
const SMOOTHING_FRAMES = 8;

// How many frames to collect for the baseline (at ~30 fps ≈ 3 seconds).
const CALIBRATION_FRAMES = 90;

// ─── Component ───────────────────────────────────────────────────────────────

function App() {
  const webcamRef = useRef<Webcam>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);

  // Calibration
  const calibFramesRef = useRef<
    { leftElevation: number; rightElevation: number; shoulderWidth: number }[]
  >([]);
  const baselineRef = useRef<{
    leftShoulderElevationNormalized: number;
    rightShoulderElevationNormalized: number;
    shoulderWidthMeters: number;
  } | null>(null);
  const isCalibrated = useRef(false);
  const sessionStartMs = useRef<number>(0);

  // Per-side smoothing buffers (boolean → number 0/1 for avg)
  const leftCompensationBuffer = useRef<number[]>([]);
  const rightCompensationBuffer = useRef<number[]>([]);

  // Ongoing events
  const activeLeftShoulderCompensationEvent =
    useRef<ShoulderCompensationEvent | null>(null);

  const activeRightShoulderCompensationEvent =
    useRef<ShoulderCompensationEvent | null>(null);

  const eventsRef = useRef<ShoulderCompensationEvent[]>([]);

  // ── React display state ───────────────────────────────────────────────────
  const [calibrated, setCalibrated] = useState(false);
  const [leftCompensation, setLeftCompensation] = useState(false);
  const [rightCompensation, setRightCompensation] = useState(false);
  const [eventCount, setEventCount] = useState(0);

  // Keep setState refs stable so onResults never closes over stale setters
  const setLeftCompensationRef = useRef(setLeftCompensation);
  const setRightCompensationRef = useRef(setRightCompensation);
  const setCalibratedRef = useRef(setCalibrated);
  const setEventCountRef = useRef(setEventCount);
  useEffect(() => {
    setLeftCompensationRef.current = setLeftCompensation;
    setRightCompensationRef.current = setRightCompensation;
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
    const poseLandmarks = results.poseLandmarks;

    const leftShoulder = poseLandmarks[11];
    const rightShoulder = poseLandmarks[12];

    const leftElbow = poseLandmarks[13];
    const rightElbow = poseLandmarks[14];

    const leftHip = poseLandmarks[23];
    const rightHip = poseLandmarks[24];

    // Need shoulders + hips visible for reliable torso measurement
    if (
      !isLandmarkVisible(leftShoulder) ||
      !isLandmarkVisible(rightShoulder) ||
      !isLandmarkVisible(leftHip) ||
      !isLandmarkVisible(rightHip)
    )
      return;

    const { hipMid, torsoUp } = getTorsoUpVector(
      leftHip,
      rightHip,
      leftShoulder,
      rightShoulder,
    );

    const leftShoulderElevationNormalized = projectOntoTorsoAxis(leftShoulder, hipMid, torsoUp);

    const rightShoulderElevationNormalized =projectOntoTorsoAxis(rightShoulder, hipMid, torsoUp);

    // ── Phase 1: Calibration ─────────────────────────────────────────────
    if (!isCalibrated.current) {
      const shoulderWidth =
        Math.sqrt(
          (leftShoulder.x - rightShoulder.x) ** 2 +
          (leftShoulder.y - rightShoulder.y) ** 2 +
          (leftShoulder.z - rightShoulder.z) ** 2
        );

      calibFramesRef.current.push({
          leftElevation: leftShoulderElevationNormalized,
          rightElevation: rightShoulderElevationNormalized,
          shoulderWidth,
        });

      if (calibFramesRef.current.length >= CALIBRATION_FRAMES) {
        const s = calibFramesRef.current;
        baselineRef.current = {
          leftShoulderElevationNormalized: calculateAverage(
            s.map((f) => f.leftElevation),
          ),
          rightShoulderElevationNormalized: calculateAverage(
            s.map((f) => f.rightElevation),
          ),
          shoulderWidthMeters: calculateAverage(s.map(f => f.shoulderWidth)),
        };
        isCalibrated.current = true;
        sessionStartMs.current = performance.now();
        leftCompensationBuffer.current = [];
        rightCompensationBuffer.current = [];
        setCalibratedRef.current(true);
        console.log("Shoulder baseline captured:", baselineRef.current);
      }
      return;
    }

    // ── Phase 2: Detection ───────────────────────────────────────────────
    const baseline = baselineRef.current!;
    const now = (performance.now() - sessionStartMs.current) / 1000;

    // Per-side raw compensation signal
    const { leftCompensating, rightCompensating } =
      detectShoulderCompensationForFrame({
        leftShoulder,
        rightShoulder,
        leftElbow,
        rightElbow,
        leftHip,
        rightHip,
        baseline: {
          leftElev: baseline.leftShoulderElevationNormalized,
          rightElev: baseline.rightShoulderElevationNormalized,
          shoulderWidthMeters: baseline.shoulderWidthMeters,
        },
      });

    // Smooth with rolling buffer
    leftCompensationBuffer.current.push(leftCompensating ? 1 : 0);
    rightCompensationBuffer.current.push(rightCompensating ? 1 : 0);
    if (leftCompensationBuffer.current.length > SMOOTHING_FRAMES)
      leftCompensationBuffer.current.shift();
    if (rightCompensationBuffer.current.length > SMOOTHING_FRAMES)
      rightCompensationBuffer.current.shift();

    // Stable signal: majority vote (> 50% of frames in buffer = compensating)
    const leftShoulderStable =
      calculateAverage(leftCompensationBuffer.current) > 0.5;
    const rightShoulderStable =
      calculateAverage(rightCompensationBuffer.current) > 0.5;

    setLeftCompensationRef.current(leftShoulderStable);
    setRightCompensationRef.current(rightShoulderStable);

    // ── Event logging ────────────────────────────────────────────────────

    function updateEvent(
      stable: boolean,
      ongoing: React.MutableRefObject<ShoulderCompensationEvent | null>,
      side: ShoulderSide,
    ) {
      if (stable) {
        if (!ongoing.current) {
          ongoing.current = {
            side,
            startTimeInSeconds: now,
            endTimeInSeconds: now,
          };
        } else {
          ongoing.current.endTimeInSeconds = now;
        }
      } else {
        if (ongoing.current) {
          const dur =
            ongoing.current.endTimeInSeconds -
            ongoing.current.startTimeInSeconds;
          if (dur >= MIN_EVENT_DURATION_S) {
            eventsRef.current.push({ ...ongoing.current });
            setEventCountRef.current(eventsRef.current.length);
          }
          ongoing.current = null;
        }
      }
    }

    updateEvent(
      leftShoulderStable,
      activeLeftShoulderCompensationEvent,
      "left",
    );
    updateEvent(
      rightShoulderStable,
      activeRightShoulderCompensationEvent,
      "right",
    );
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
            <div style={ui.pill(leftCompensation ? "#f59e0b" : "#22c55e")}>
              {leftCompensation ? "⚠ Left Shoulder" : "✓ Left OK"}
            </div>
            <div style={ui.pill(rightCompensation ? "#f59e0b" : "#22c55e")}>
              {rightCompensation ? "⚠ Right Shoulder" : "✓ Right OK"}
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
