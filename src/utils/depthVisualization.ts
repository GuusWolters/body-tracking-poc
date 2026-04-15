export function zToDepth(z: number): number {
  const clamped = Math.max(-0.5, Math.min(0.5, z));
  return Math.round(((clamped + 0.5) / 1.0) * 100);
}

export function depthToColor(depth: number): string {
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

export function drawDepthLandmarks(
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
