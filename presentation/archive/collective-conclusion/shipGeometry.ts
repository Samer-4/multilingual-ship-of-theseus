// The ship of the intro and the Part I conclusion (components/intro/ShipScene.vue), as a reusable module, so the
// collective conclusion draws the very same ship in the very same place. The numbers are copied from ShipScene.vue
// (which is left untouched); keep them in step if that ship is ever redrawn.
import { C } from '../../theme/tokens'
import { polyline, shuffle } from '../../utils/chart'

export const X0 = 560
export const X1 = 1190
export const SC = 1
export const BASE = 360
export const xAt = (u: number) => X0 + (X1 - X0) * u
export const topY = (u: number) => BASE + SC * (22 * (1 - (2 * u - 1) ** 2) - 38 * u ** 4)
export const depth = (u: number) => SC * 150 * Math.sin(Math.PI * (0.1 + 0.9 * u)) ** 0.55
const STRAKES = 5
const PER = 8

export interface Plank { id: number; d: string; old: string; neu: string }
export const planks: Plank[] = []
for (let k = 0; k < STRAKES; k++) {
  const off = k % 2 ? 0.5 : 0
  const cuts = [0]
  for (let j = 1; j <= PER; j++) {
    const c = (j - off) / PER
    if (c > 0 && c < 1)
      cuts.push(c)
  }
  cuts.push(1)
  for (let j = 0; j < cuts.length - 1; j++) {
    const a = cuts[j]
    const b = cuts[j + 1]
    const m = 10
    const top: [number, number][] = []
    const bot: [number, number][] = []
    for (let t = 0; t <= m; t++) {
      const u = a + ((b - a) * t) / m
      top.push([xAt(u), topY(u) + (depth(u) * k) / STRAKES])
      bot.push([xAt(u), topY(u) + (depth(u) * (k + 1)) / STRAKES])
    }
    const id = planks.length
    planks.push({
      id,
      d: `${polyline([...top, ...bot.reverse()])}Z`,
      old: (id * 7) % 3 ? C.oldWood : C.oldWood2,
      neu: (id * 5) % 3 ? C.newWood : C.newWood2,
    })
  }
}
export const N = planks.length // 42
export const plankOrder = shuffle(planks.map(p => p.id), 6120)

export const hullOutline = (() => {
  const top: [number, number][] = []
  const bot: [number, number][] = []
  for (let t = 0; t <= 60; t++) {
    const u = t / 60
    top.push([xAt(u), topY(u)])
    bot.push([xAt(u), topY(u) + depth(u)])
  }
  return `${polyline([...top, ...bot.reverse()])}Z`
})()
export const deck = (() => {
  const pts: [number, number][] = []
  for (let t = 0; t <= 60; t++)
    pts.push([xAt(t / 60), topY(t / 60) - 3])
  return polyline(pts)
})()
const mastU = 0.47
export const mastX = xAt(mastU)
export const mastTop = topY(mastU) - SC * 250
export const deckAtMast = topY(mastU)
export const sail = `M${mastX - SC * 120},${mastTop + SC * 28} Q${mastX - SC * 2},${mastTop + SC * 4} ${mastX + SC * 120},${mastTop + SC * 28}
  L${mastX + SC * 132},${deckAtMast - SC * 46} Q${mastX + SC * 6},${deckAtMast - SC * 28} ${mastX - SC * 130},${deckAtMast - SC * 46}Z`
export const jib = `M${mastX + SC * 6},${mastTop + SC * 12} L${xAt(1.07)},${topY(1) - SC * 6} L${mastX + SC * 10},${deckAtMast - SC * 40}Z`
export const flag = (dx = 0) => `M${mastX + dx},${mastTop - SC * 30} q${SC * 22},${-SC * 8} ${SC * 44},0 t${SC * 44},0 l0,${SC * 26} q${-SC * 22},${SC * 8} ${-SC * 44},0 t${-SC * 44},0Z`
export const waves = [0, 1, 2].map((i) => {
  const y = 535 + i * 22
  let d = `M${X0 - 120},${y}`
  for (let x = X0 - 120; x < X1 + 80; x += 40)
    d += ` q10,-6 20,0 t20,0`
  return { d, o: 0.5 - i * 0.14 }
})

// the rewriter's flag of the Part I conclusion: muted gold field with a minimal fingerprint whorl
export const FLAG_NEW = '#c8a55e'
const fcx = mastX + 44 * SC
const fcy = mastTop - 17 * SC
export const prints = [2.6, 5, 7.4, 9.8].map((ry, k) => {
  const rx = ry * 0.78
  const gap = 0.9 + k * 1.3
  const a0 = gap + 0.45
  const a1 = gap + 2 * Math.PI - 0.45
  const pt = (a: number) => `${(fcx + rx * Math.cos(a)).toFixed(2)},${(fcy + ry * Math.sin(a)).toFixed(2)}`
  const mid = (a0 + a1) / 2
  return `M${pt(a0)} A${rx},${ry} 0 0,1 ${pt(mid)} A${rx},${ry} 0 0,1 ${pt(a1)}`
})
