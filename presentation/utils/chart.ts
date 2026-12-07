// Small, dependency-free helpers for the hand-built SVG charts.

export type Scale = ((v: number) => number) & { domain: [number, number]; range: [number, number] }

export function linear(domain: [number, number], range: [number, number]): Scale {
  const [d0, d1] = domain
  const [r0, r1] = range
  const f = ((v: number) => r0 + ((v - d0) / (d1 - d0)) * (r1 - r0)) as Scale
  f.domain = domain
  f.range = range
  return f
}

export function ticks(min: number, max: number, step: number): number[] {
  const out: number[] = []
  for (let v = Math.ceil(min / step - 1e-9) * step; v <= max + 1e-9; v += step)
    out.push(Math.round(v * 1e6) / 1e6)
  return out
}

export const polyline = (pts: [number, number][]) => pts.map((p, i) => `${i ? 'L' : 'M'}${p[0].toFixed(2)},${p[1].toFixed(2)}`).join('')

/** Closed polygon between an upper and a lower polyline (CI band). */
export function band(xs: number[], lo: number[], hi: number[]): string {
  const up = xs.map((x, i) => [x, hi[i]] as [number, number])
  const dn = xs.map((x, i) => [x, lo[i]] as [number, number]).reverse()
  return `${polyline([...up, ...dn])}Z`
}

export const segLen = (a: [number, number], b: [number, number]) => Math.hypot(b[0] - a[0], b[1] - a[1])

export const fmt = (v: number | null | undefined, d = 2) => (v == null ? '–' : v.toFixed(d))
export const pct = (v: number | null | undefined, d = 0) => (v == null ? '–' : `${(v * 100).toFixed(d)}%`)

/** Deterministic PRNG (mulberry32) so "random" orders and illustrative clouds are identical on every run. */
export function rng(seed: number) {
  let a = seed >>> 0
  return () => {
    a = (a + 0x6D2B79F5) >>> 0
    let t = a
    t = Math.imul(t ^ (t >>> 15), t | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

export function shuffle<T>(xs: T[], seed: number): T[] {
  const r = rng(seed)
  const a = xs.slice()
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(r() * (i + 1))
    ;[a[i], a[j]] = [a[j], a[i]]
  }
  return a
}

/** Standard normal via Box-Muller from a seeded uniform source. */
export function gauss(r: () => number) {
  const u = Math.max(r(), 1e-12)
  const v = r()
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v)
}

/** Sequential single-hue ramp (navy surface -> gold) for heatmaps; t in [0,1]. */
export function goldRamp(t: number): string {
  const c = Math.max(0, Math.min(1, t))
  const a = [27, 39, 64] // #1b2740
  const b = [242, 193, 78] // #f2c14e
  const m = a.map((v, i) => Math.round(v + (b[i] - v) * c))
  return `rgb(${m[0]},${m[1]},${m[2]})`
}
