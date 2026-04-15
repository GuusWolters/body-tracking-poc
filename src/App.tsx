import React, {useEffect, useRef} from 'react';
import Webcam from "react-webcam";
import {Camera} from "@mediapipe/camera_utils";
import {POSE_CONNECTIONS, Pose, Results} from '@mediapipe/pose';
import './App.css';
import {drawConnectors} from '@mediapipe/drawing_utils'

const isMobile = /iPhone|iPad|iPod|Android/i.test(navigator.userAgent);

// Map z to 0 (dichtbij) – 100 (ver weg). Z range is roughly -0.5..0.5
function zToDepth(z: number): number {
  const clamped = Math.max(-0.5, Math.min(0.5, z));
  return Math.round(((clamped + 0.5) / 1.0) * 100);
}

// Interpolate red (0) → yellow (50) → blue (100)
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
  landmarks: {x: number; y: number; z: number}[] | undefined,
  w: number, h: number, radius: number
) {
  if (!landmarks) return;

  for (const lm of landmarks) {
    const depth = zToDepth(lm.z);
    const color = depthToColor(depth);
    const x = lm.x * w;
    const y = lm.y * h;

    ctx.beginPath();
    ctx.arc(x, y, radius, 0, 2 * Math.PI);
    ctx.fillStyle = color;
    ctx.fill();
    ctx.strokeStyle = '#000';
    ctx.lineWidth = 1;
    ctx.stroke();
  }
}

function App() {
  const webcamRef = useRef<Webcam>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);

  const onResults = (results: Results) => {
    if (!webcamRef.current?.video || !canvasRef.current) return
    const videoWidth = webcamRef.current.video.videoWidth;
    const videoHeight = webcamRef.current.video.videoHeight;
    canvasRef.current.width = videoWidth;
    canvasRef.current.height = videoHeight;

    const canvasElement = canvasRef.current;
    const canvasCtx = canvasElement.getContext("2d");
    if (canvasCtx == null) throw new Error('Could not get context');
    canvasCtx.save();
    canvasCtx.clearRect(0, 0, canvasElement.width, canvasElement.height);

    // Only overwrite existing pixels.
    canvasCtx.globalCompositeOperation = 'source-in';
    canvasCtx.fillRect(0, 0, canvasElement.width, canvasElement.height);

    // Only overwrite missing pixels.
    canvasCtx.globalCompositeOperation = 'destination-atop';
    canvasCtx.drawImage(
      results.image, 0, 0, canvasElement.width, canvasElement.height);

    canvasCtx.globalCompositeOperation = 'source-over';

    // Draw connections first (underneath the depth dots)
    drawConnectors(canvasCtx, results.poseLandmarks, POSE_CONNECTIONS,
      {color: '#00FF0066', lineWidth: isMobile ? 2 : 3});

    // Draw depth-colored landmarks
    const r = isMobile ? 4 : 6;
    drawDepthLandmarks(canvasCtx, results.poseLandmarks, canvasElement.width, canvasElement.height, r);

    canvasCtx.restore();
  }

  useEffect(() => {
    const pose = new Pose({
      locateFile: (file: string) => {
        return `https://cdn.jsdelivr.net/npm/@mediapipe/pose/${file}`;
      }
    });
    pose.setOptions({
      selfieMode: true,
      modelComplexity: isMobile ? 0 : 1,
      smoothLandmarks: true,
      enableSegmentation: false,
      smoothSegmentation: false,
      minDetectionConfidence: 0.5,
      minTrackingConfidence: 0.5
    });
    pose.onResults(onResults);

    if (
      typeof webcamRef.current !== "undefined" &&
      webcamRef.current !== null
    ) {
      if (!webcamRef.current?.video) return
      const camera = new Camera(webcamRef.current.video, {
        onFrame: async () => {
          if (!webcamRef.current?.video) return
          await pose.send({image: webcamRef.current.video});
        },
        width: isMobile ? 480 : 640,
        height: isMobile ? 360 : 480,
      });
      camera.start();
    }
  }, [])
  return (
    <div className="App">
      <Webcam
        ref={webcamRef}
        videoConstraints={{facingMode: 'user'}}
      />
      <canvas ref={canvasRef} />
    </div>
  );
}

export default App;
