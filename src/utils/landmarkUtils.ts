import { NormalizedLandmark } from "@mediapipe/pose";

export function isLandmarkVisible(
  landmark?: NormalizedLandmark,
  threshold = 0.5,
) {
  return (landmark?.visibility ?? 0) >= threshold;
}
