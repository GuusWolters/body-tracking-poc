import { NormalizedLandmark } from "@mediapipe/pose";
import { useState } from "react";

export function useShoulderCompensation() {
  const [leftCompensating, setLeftCompensating] = useState(false);
  const [rightCompensating, setRightCompensating] = useState(false);
  const [calibrated, setCalibrated] = useState(false);

  const processFrame = (landmarks: NormalizedLandmark[]) => {
    // calibration
    // detection
    // smoothing
    // event logging
  };

  return {
    calibrated,
    leftCompensating,
    rightCompensating,
    processFrame,
  };
}
