/** 9-point gaze calibration: features (pupils, eyelids, head direction) -> screen pixels, ridge-regularised linear fit. */
export type GazeFeatures = [number, number, number, number, number];   // gx, gy, lid, yaw, pitch
export type GazeModel = { wx: number[]; wy: number[] };
export type Point = { x: number; y: number };

export const featuresOf = (s: { gx?: number; gy?: number; lid?: number; yaw?: number; pitch?: number }): GazeFeatures | null =>
  [s.gx, s.gy, s.lid, s.yaw, s.pitch].every(v => typeof v === "number" && Number.isFinite(v)) ? [s.gx!, s.gy!, s.lid!, s.yaw!, s.pitch!] : null;

/** Calibration targets as fractions of the viewport (kept off the very edge). */
export const CAL_POINTS: Point[] = [
  { x: .1, y: .12 }, { x: .5, y: .12 }, { x: .9, y: .12 },
  { x: .1, y: .5 },  { x: .5, y: .5 },  { x: .9, y: .5 },
  { x: .1, y: .88 }, { x: .5, y: .88 }, { x: .9, y: .88 },
];

function solve(A: number[][], b: number[]): number[] {            // Gauss-Jordan, small systems only
  const n = b.length; const M = A.map((row, i) => [...row, b[i]]);
  for (let c = 0; c < n; c++) {
    let p = c; for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    [M[c], M[p]] = [M[p], M[c]];
    const d = M[c][c] || 1e-9;
    for (let k = c; k <= n; k++) M[c][k] /= d;
    for (let r = 0; r < n; r++) if (r !== c) { const f = M[r][c]; for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k]; }
  }
  return M.map(row => row[n]);
}

const median = (v: number[]) => { const s = [...v].sort((a, b) => a - b); return s[Math.floor(s.length / 2)]; };

/** samples[i] = raw feature vectors recorded while the user looked at CAL_POINTS[i]. Returns the model and mean pixel error. */
export function fitGaze(samples: GazeFeatures[][], width: number, height: number, lambda = 0.002) {
  const X: number[][] = []; const Yx: number[] = []; const Yy: number[] = [];
  samples.forEach((group, i) => {
    if (group.length < 5) return;
    const f = [0, 1, 2, 3, 4].map(k => median(group.map(g => g[k])));
    X.push([...f, 1]); Yx.push(CAL_POINTS[i].x * width); Yy.push(CAL_POINTS[i].y * height);
  });
  if (X.length < 7) return null;
  const d = 6;
  const A = Array.from({ length: d }, (_, i) => Array.from({ length: d }, (_, j) => X.reduce((s, r) => s + r[i] * r[j], 0) + (i === j && i < 5 ? lambda : 0)));
  const bx = Array.from({ length: d }, (_, i) => X.reduce((s, r, k) => s + r[i] * Yx[k], 0));
  const by = Array.from({ length: d }, (_, i) => X.reduce((s, r, k) => s + r[i] * Yy[k], 0));
  const model: GazeModel = { wx: solve(A, bx), wy: solve(A, by) };
  const err = X.reduce((s, r, k) => { const p = predict(model, r.slice(0, 5) as GazeFeatures); return s + Math.hypot(p.x - Yx[k], p.y - Yy[k]); }, 0) / X.length;
  return { model, meanErrorPx: err, points: X.length };
}

export function predict(model: GazeModel, f: GazeFeatures): Point {
  const v = [...f, 1];
  return { x: v.reduce((s, a, i) => s + a * model.wx[i], 0), y: v.reduce((s, a, i) => s + a * model.wy[i], 0) };
}

/** Exponential smoothing that resists single-frame jumps. */
export class GazeSmoother {
  private p: Point | null = null;
  push(next: Point, alpha = .2): Point {
    this.p = this.p ? { x: this.p.x + alpha * (next.x - this.p.x), y: this.p.y + alpha * (next.y - this.p.y) } : next;
    return this.p;
  }
  reset() { this.p = null; }
}
