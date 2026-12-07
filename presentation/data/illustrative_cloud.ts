// The ILLUSTRATIVE point cloud of slides 13-14: 60 synthetic "documents" described by three readable features.
// Seeded, so it is identical on every run. Nothing here is research data: the values are drawn from a correlated
// normal distribution chosen to make the geometry easy to see (one long axis, one medium, one thin).
// The PCA on slide 14 is computed exactly from these points (utils/geom3d.ts), not from the generating parameters.
import { gauss, rng } from '../utils/chart'
import type { V3 } from '../utils/geom3d'

export const FEATURES = [
  { name: 'average sentence length', short: 'sentence length', unit: 'words', mean: 20, sd: 5, max: 36 },
  { name: 'punctuation', short: 'punctuation', unit: 'marks per 100 words', mean: 11, sd: 3, max: 20 },
  { name: 'nouns', short: 'nouns', unit: 'per 100 words', mean: 25, sd: 4, max: 45 },
] as const

// generating correlation (illustrative): longer sentences carry more commas; noun-heavy prose is a little terser
const CORR = [[1, 0.72, -0.38], [0.72, 1, -0.3], [-0.38, -0.3, 1]]

function cholesky(A: number[][]): number[][] {
  const L = A.map(r => r.map(() => 0))
  for (let i = 0; i < A.length; i++) {
    for (let j = 0; j <= i; j++) {
      let s = A[i][j]
      for (let k = 0; k < j; k++) s -= L[i][k] * L[j][k]
      L[i][j] = i === j ? Math.sqrt(s) : s / L[j][j]
    }
  }
  return L
}

export const N_DOCS = 60
const L = cholesky(CORR)
const r = rng(1314)
/** Raw feature values, one row per synthetic document. Row 0 is "document A", the one built up feature by feature. */
export const RAW: V3[] = Array.from({ length: N_DOCS }, () => {
  const n = [gauss(r), gauss(r), gauss(r)]
  const z = L.map(row => row.reduce((s, v, k) => s + v * n[k], 0))
  return FEATURES.map((f, i) => f.mean + f.sd * z[i]) as V3
})

/** Scene coordinates for the raw view: each axis 0..max mapped to -0.5..0.5 (a unit cube centred on the origin). */
export const rawScene = (v: V3): V3 => v.map((x, i) => x / FEATURES[i].max - 0.5) as V3
/** Where the raw axes start (feature value 0) in scene coordinates. */
export const RAW_ORIGIN: V3 = [-0.5, -0.5, -0.5]

/** Camera at the end of slide 13 = start of slide 14, so the two slides join seamlessly. */
export const CAM_HANDOFF = { yaw: -0.98, pitch: 0.4 }
/** Shared placement of the 3-D plot on slides 13 and 14 (SVG units of the 1280 x 544 stage). */
export const PLOT3D = { cx: 860, cy: 284, scale: 316 }
