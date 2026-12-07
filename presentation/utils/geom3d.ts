// Small 3-D toolkit for the PCA slides (13, 14): vectors, an exact symmetric eigen-decomposition (Jacobi), rotations
// as quaternions (so camera moves can be interpolated smoothly) and an orthographic camera.
// World axes: x to the right, y up, z towards the viewer. A camera is a rotation R (world -> camera coordinates);
// screen x = cx + s * (R p).x, screen y = cy - s * (R p).y, depth = (R p).z (larger = nearer).

export type V3 = [number, number, number]
export type M3 = [V3, V3, V3]
export type Quat = [number, number, number, number] // w, x, y, z

export const dot = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
export const add = (a: V3, b: V3): V3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
export const sub = (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
export const mul = (a: V3, k: number): V3 => [a[0] * k, a[1] * k, a[2] * k]
export const lerp3 = (a: V3, b: V3, t: number): V3 => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]
export const norm = (a: V3) => Math.sqrt(dot(a, a))
export const unit = (a: V3): V3 => mul(a, 1 / norm(a))
export const cross = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
export const apply = (R: M3, v: V3): V3 => [dot(R[0], v), dot(R[1], v), dot(R[2], v)]
export const quadForm = (S: M3, u: V3) => dot(u, apply(S, u))

/** Sample mean and covariance (n - 1 denominator) of row vectors. */
export function meanCov(X: V3[]): { mean: V3; cov: M3 } {
  const n = X.length
  const mean: V3 = [0, 0, 0]
  X.forEach(x => [0, 1, 2].forEach(i => (mean[i] += x[i] / n)))
  const cov: M3 = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
  X.forEach((x) => {
    const d = sub(x, mean)
    for (let i = 0; i < 3; i++)
      for (let j = 0; j < 3; j++) cov[i][j] += (d[i] * d[j]) / (n - 1)
  })
  return { mean, cov }
}

/** Eigen-decomposition of a symmetric 3x3 matrix by cyclic Jacobi rotations; eigenvalues sorted descending. */
export function eigSym(S: M3): { values: number[]; vectors: V3[] } {
  const A = S.map(r => [...r]) as number[][]
  const V = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
  for (let sweep = 0; sweep < 60; sweep++) {
    const off = A[0][1] ** 2 + A[0][2] ** 2 + A[1][2] ** 2
    if (off < 1e-22)
      break
    for (const [p, q] of [[0, 1], [0, 2], [1, 2]]) {
      if (Math.abs(A[p][q]) < 1e-15)
        continue
      const theta = (A[q][q] - A[p][p]) / (2 * A[p][q])
      const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1))
      const c = 1 / Math.sqrt(t * t + 1)
      const s = t * c
      for (let k = 0; k < 3; k++) { // A <- J^T A J
        const akp = A[k][p]
        const akq = A[k][q]
        A[k][p] = c * akp - s * akq
        A[k][q] = s * akp + c * akq
      }
      for (let k = 0; k < 3; k++) {
        const apk = A[p][k]
        const aqk = A[q][k]
        A[p][k] = c * apk - s * aqk
        A[q][k] = s * apk + c * aqk
      }
      for (let k = 0; k < 3; k++) {
        const vkp = V[k][p]
        const vkq = V[k][q]
        V[k][p] = c * vkp - s * vkq
        V[k][q] = s * vkp + c * vkq
      }
    }
  }
  const order = [0, 1, 2].sort((i, j) => A[j][j] - A[i][i])
  return { values: order.map(i => A[i][i]), vectors: order.map(i => [V[0][i], V[1][i], V[2][i]] as V3) }
}

// -- rotations ---------------------------------------------------------------------------------------------------

export function rotYawPitch(yaw: number, pitch: number): M3 {
  const [cy, sy, cp, sp] = [Math.cos(yaw), Math.sin(yaw), Math.cos(pitch), Math.sin(pitch)]
  const Ry: M3 = [[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]
  const Rx: M3 = [[1, 0, 0], [0, cp, -sp], [0, sp, cp]]
  return matMul(Rx, Ry)
}

export function matMul(A: M3, B: M3): M3 {
  const C: M3 = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
  for (let i = 0; i < 3; i++)
    for (let j = 0; j < 3; j++) C[i][j] = A[i][0] * B[0][j] + A[i][1] * B[1][j] + A[i][2] * B[2][j]
  return C
}

export function quatFromMat(R: M3): Quat {
  const tr = R[0][0] + R[1][1] + R[2][2]
  let q: Quat
  if (tr > 0) {
    const s = Math.sqrt(tr + 1) * 2
    q = [0.25 * s, (R[2][1] - R[1][2]) / s, (R[0][2] - R[2][0]) / s, (R[1][0] - R[0][1]) / s]
  }
  else if (R[0][0] > R[1][1] && R[0][0] > R[2][2]) {
    const s = Math.sqrt(1 + R[0][0] - R[1][1] - R[2][2]) * 2
    q = [(R[2][1] - R[1][2]) / s, 0.25 * s, (R[0][1] + R[1][0]) / s, (R[0][2] + R[2][0]) / s]
  }
  else if (R[1][1] > R[2][2]) {
    const s = Math.sqrt(1 + R[1][1] - R[0][0] - R[2][2]) * 2
    q = [(R[0][2] - R[2][0]) / s, (R[0][1] + R[1][0]) / s, 0.25 * s, (R[1][2] + R[2][1]) / s]
  }
  else {
    const s = Math.sqrt(1 + R[2][2] - R[0][0] - R[1][1]) * 2
    q = [(R[1][0] - R[0][1]) / s, (R[0][2] + R[2][0]) / s, (R[1][2] + R[2][1]) / s, 0.25 * s]
  }
  const n = Math.hypot(...q)
  return q.map(v => v / n) as Quat
}

export function matFromQuat([w, x, y, z]: Quat): M3 {
  return [
    [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
    [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
    [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
  ]
}

export function slerp(a: Quat, b: Quat, t: number): Quat {
  let d = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
  const bb = [...b] as Quat
  if (d < 0) { d = -d; bb.forEach((v, i) => (bb[i] = -v)) }
  if (d > 0.9995)
    return a.map((v, i) => v + (bb[i] - v) * t) as Quat
  const th = Math.acos(d)
  const s = Math.sin(th)
  const wa = Math.sin((1 - t) * th) / s
  const wb = Math.sin(t * th) / s
  return a.map((v, i) => wa * v + wb * bb[i]) as Quat
}

/** Unit vector interpolated along the great circle from a to b (both unit). */
export function slerpVec(a: V3, b: V3, t: number): V3 {
  const d = Math.max(-1, Math.min(1, dot(a, b)))
  const th = Math.acos(d)
  if (th < 1e-6)
    return a
  const s = Math.sin(th)
  return add(mul(a, Math.sin((1 - t) * th) / s), mul(b, Math.sin(t * th) / s))
}

/** A unit vector moving along a path of unit vectors, t in [0, 1] spread evenly over the segments. */
export function pathVec(path: V3[], t: number): V3 {
  const segs = path.length - 1
  const x = Math.max(0, Math.min(1, t)) * segs
  const i = Math.min(segs - 1, Math.floor(x))
  return slerpVec(path[i], path[i + 1], x - i)
}
