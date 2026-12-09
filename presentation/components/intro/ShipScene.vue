<script setup lang="ts">
// Slide 1 (mode="intro"): an original SVG ship whose 42 hull planks are replaced in three rounds (T1-T3).
// Slide 13 (mode="finale", the Part I conclusion): the same ship, same place, every plank replaced. Three short findings appear one by one:
// the hull outline is traced (meaning survives), the original flag comes down (the source's identity fades) and a new,
// neutral flag goes up (the paraphraser's fingerprint). The closing sentence then stays on screen with the ship.
// The finale deliberately shows no numbers; the speaker notes carry the qualified results.
import { ref } from 'vue'
import { gsap } from 'gsap'
import { countTo, useStepTimeline } from '../../composables/useStepTimeline'
import { C } from '../../theme/tokens'
import { polyline, shuffle } from '../../utils/chart'

const props = withDefaults(defineProps<{ mode?: 'intro' | 'finale' }>(), { mode: 'intro' })
const root = ref<SVGSVGElement>()
const counter = ref<SVGTSpanElement>()

// ---- geometry (viewBox 1280 x 720) -------------------------------------------------------------------------
const finale = props.mode === 'finale'
const X0 = 560 // the finale reuses slide 1's geometry so the ship returns exactly where it was
const X1 = 1190
const SC = 1
const BASE = 360
const xAt = (u: number) => X0 + (X1 - X0) * u
const topY = (u: number) => BASE + SC * (22 * (1 - (2 * u - 1) ** 2) - 38 * u ** 4)
const depth = (u: number) => SC * 150 * Math.sin(Math.PI * (0.1 + 0.9 * u)) ** 0.55
const STRAKES = 5
const PER = 8

interface Plank { id: number; d: string; old: string; neu: string }
const planks: Plank[] = []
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
const N = planks.length // 42
const order = shuffle(planks.map(p => p.id), 6120)
const groups = [order.slice(0, 14), order.slice(14, 28), order.slice(28)]

const hullOutline = (() => {
  const top: [number, number][] = []
  const bot: [number, number][] = []
  for (let t = 0; t <= 60; t++) {
    const u = t / 60
    top.push([xAt(u), topY(u)])
    bot.push([xAt(u), topY(u) + depth(u)])
  }
  return `${polyline([...top, ...bot.reverse()])}Z`
})()
const deck = (() => {
  const pts: [number, number][] = []
  for (let t = 0; t <= 60; t++)
    pts.push([xAt(t / 60), topY(t / 60) - 3])
  return polyline(pts)
})()
const mastU = 0.47
const mastX = xAt(mastU)
const mastTop = topY(mastU) - SC * 250
const deckAtMast = topY(mastU)
const sail = `M${mastX - SC * 120},${mastTop + SC * 28} Q${mastX - SC * 2},${mastTop + SC * 4} ${mastX + SC * 120},${mastTop + SC * 28}
  L${mastX + SC * 132},${deckAtMast - SC * 46} Q${mastX + SC * 6},${deckAtMast - SC * 28} ${mastX - SC * 130},${deckAtMast - SC * 46}Z`
const jib = `M${mastX + SC * 6},${mastTop + SC * 12} L${xAt(1.07)},${topY(1) - SC * 6} L${mastX + SC * 10},${deckAtMast - SC * 40}Z`
const flag = (dx = 0) => `M${mastX + dx},${mastTop - SC * 30} q${SC * 22},${-SC * 8} ${SC * 44},0 t${SC * 44},0 l0,${SC * 26} q${-SC * 22},${SC * 8} ${-SC * 44},0 t${-SC * 44},0Z`
const waves = [0, 1, 2].map((i) => {
  const y = 535 + i * 22
  let d = `M${X0 - 120},${y}`
  for (let x = X0 - 120; x < X1 + 80; x += 40)
    d += ` q10,-6 20,0 t20,0`
  return { d, o: 0.5 - i * 0.14 }
})

// new flag: muted gold field with a minimal fingerprint whorl (nested ellipses, each broken by a small gap);
// deliberately unlike any national, political, religious or movement flag
const FLAG_NEW = '#c8a55e'
const fcx = mastX + 44 * SC
const fcy = mastTop - 17 * SC
const prints = [2.6, 5, 7.4, 9.8].map((ry, k) => {
  const rx = ry * 0.78
  const gap = 0.9 + k * 1.3 // where each ring is broken, radians
  const a0 = gap + 0.45
  const a1 = gap + 2 * Math.PI - 0.45
  const pt = (a: number) => `${(fcx + rx * Math.cos(a)).toFixed(2)},${(fcy + ry * Math.sin(a)).toFixed(2)}`
  const mid = (a0 + a1) / 2
  return `M${pt(a0)} A${rx},${ry} 0 0,1 ${pt(mid)} A${rx},${ry} 0 0,1 ${pt(a1)}`
})

// ---- animation ----------------------------------------------------------------------------------------------
useStepTimeline(root, (tl) => {
  const q = (s: string) => root.value!.querySelectorAll(s)
  if (!finale) {
    groups.forEach((g, gi) => {
      const olds = g.map(id => root.value!.querySelector(`[data-old="${id}"]`))
      const news = g.map(id => root.value!.querySelector(`[data-new="${id}"]`))
      const at = `s${gi}`
      tl.to(olds, { y: 70, opacity: 0, duration: 0.7, ease: 'power2.in', stagger: 0.035 }, at)
      tl.to(news, { y: 0, opacity: 1, duration: 0.75, ease: 'power3.out', stagger: 0.035 }, `${at}+=0.35`)
      tl.to(q(`.tick-${gi + 1}`), { opacity: 1, scale: 1, duration: 0.4, transformOrigin: '50% 50%' }, at)
      countTo(tl, counter.value!, N - 14 * (gi + 1), { from: N - 14 * gi, at, duration: 1.1 })
      tl.addLabel(`s${gi + 1}`)
    })
    tl.to(q('.question'), { opacity: 1, y: 0, duration: 0.9, stagger: 0.15, ease: 'power3.out' })
    tl.addLabel('s4')
  }
  else {
    // 1 meaning survives: the shape of the hull is traced
    tl.to(q('.f-rq1'), { opacity: 1, x: 0, duration: 0.7, ease: 'power3.out' })
    tl.to(q('.hull-outline, .hull-glow'), { opacity: 1, duration: 0.6 }, '<')
    tl.to(q('.hull-outline, .hull-glow'), { strokeDashoffset: 0, duration: 1.6, ease: 'power1.inOut' }, '<')
    tl.addLabel('s1')
    // 2 the original style fades: the original flag comes down
    tl.to(q('.f-rq2'), { opacity: 1, x: 0, duration: 0.7, ease: 'power3.out' })
    tl.to(q('.flag-old'), { y: SC * 150, opacity: 0, duration: 1.3, ease: 'power2.in' }, '<')
    tl.addLabel('s2')
    // 3 new fingerprints emerge: the paraphraser's flag goes up
    tl.to(q('.f-rq3'), { opacity: 1, x: 0, duration: 0.7, ease: 'power3.out' })
    tl.to(q('.flag-new'), { y: 0, opacity: 1, duration: 1.4, ease: 'power2.out' }, '<')
    tl.addLabel('s3')
    // 4 the closing sentence, which then stays
    tl.to(q('.f-rq1, .f-rq2, .f-rq3, .f-head'), { opacity: 0.4, duration: 0.6 })
    tl.to(q('.hull-glow'), { opacity: 0, duration: 0.6 }, '<')
    tl.to(q('.message'), { opacity: 1, y: 0, duration: 1.1, ease: 'power3.out' }, '<0.1')
    tl.addLabel('s4')
  }
}, {
  init: () => {
    const q = (s: string) => root.value!.querySelectorAll(s)
    if (!finale) {
      gsap.set(q('.plank-new'), { y: -70, opacity: 0 })
      gsap.set(q('.tick-1, .tick-2, .tick-3'), { opacity: 0.25, scale: 0.6, transformOrigin: '50% 50%' })
      gsap.set(q('.question'), { opacity: 0, y: 16 })
      if (counter.value)
        counter.value.textContent = String(N)
    }
    else {
      gsap.set(q('.f-rq1, .f-rq2, .f-rq3'), { opacity: 0, x: -24 })
      gsap.set(q('.flag-new'), { y: SC * 150, opacity: 0 })
      q('.hull-outline, .hull-glow').forEach((el: any) => { const L = el.getTotalLength(); gsap.set(el, { opacity: 0, strokeDasharray: `${L} ${L + 8}`, strokeDashoffset: L + 4 }) })
      gsap.set(q('.message'), { opacity: 0, y: 18 })
    }
  },
})
</script>

<template>
  <svg ref="root" class="ship" viewBox="0 0 1280 720" width="100%" height="100%">
    <!-- water -->
    <path v-for="(w, i) in waves" :key="i" :d="w.d" fill="none" :stroke="C.sky" :stroke-opacity="w.o" stroke-width="1.6" />
    <!-- rig -->
    <line :x1="mastX" :y1="mastTop - 34 * SC" :x2="mastX" :y2="deckAtMast" stroke="#8a6a4c" stroke-width="5" stroke-linecap="round" />
    <line :x1="xAt(0.92)" :y1="topY(0.92) - 4" :x2="xAt(1.07)" :y2="topY(1) - 6 * SC" stroke="#8a6a4c" stroke-width="3" stroke-linecap="round" />
    <path :d="sail" :fill="C.ivory" fill-opacity="0.92" :stroke="C.ivory" stroke-width="1" />
    <path :d="jib" :fill="C.ivory" fill-opacity="0.75" />
    <line :x1="mastX - 124 * SC" :y1="mastTop + 28 * SC" :x2="mastX + 124 * SC" :y2="mastTop + 28 * SC" stroke="#8a6a4c" stroke-width="3" stroke-linecap="round" />
    <!-- flags (finale swaps them) -->
    <path class="flag-old" :d="flag()" :fill="C.ivory" />
    <g v-if="finale" class="flag-new">
      <path :d="flag()" :fill="FLAG_NEW" />
      <path v-for="(d, k) in prints" :key="k" :d="d" fill="none" :stroke="C.bg" stroke-width="1.5" stroke-linecap="round" />
    </g>
    <!-- hull planks: old under, new over -->
    <g class="hull">
      <path v-for="p in planks" :key="`o${p.id}`" class="plank-old" :data-old="p.id" :d="p.d"
            :fill="finale ? p.neu : p.old" :stroke="C.bg" stroke-width="1.6" stroke-linejoin="round" />
      <template v-if="!finale">
        <path v-for="p in planks" :key="`n${p.id}`" class="plank-new" :data-new="p.id" :d="p.d"
              :fill="p.neu" :stroke="C.bg" stroke-width="1.6" stroke-linejoin="round" />
      </template>
    </g>
    <path :d="deck" fill="none" stroke="#5b4027" stroke-width="5" stroke-linecap="round" />
    <template v-if="finale">
      <path class="hull-glow" :d="hullOutline" fill="none" :stroke="C.gold" stroke-width="12" stroke-opacity="0.18" stroke-linejoin="round" />
      <path class="hull-outline" :d="hullOutline" fill="none" :stroke="C.gold" stroke-width="3.5" stroke-linejoin="round" />
    </template>

    <!-- intro: title, counter, rounds, question -->
    <g v-if="!finale">
      <text x="64" y="118" class="t-ink3" font-size="14" letter-spacing="2.4">CS 6120 · NATURAL LANGUAGE PROCESSING</text>
      <text x="64" y="186" class="t-ink t-serif" font-size="60" font-weight="500">The Ship of Theseus</text>
      <text x="64" y="236" class="t-serif" font-size="27" font-style="italic" fill="#aab5c7">What remains of a text after it is rewritten?</text>
      <text x="64" y="292" font-size="17" fill="#aab5c7">Sam Wong<tspan fill="#6f7d94" dx="10" dy="0">·</tspan><tspan dx="10">Samer Ahmed</tspan><tspan fill="#6f7d94" dx="10">·</tspan><tspan dx="10">Shushruth Vijay Kallutla</tspan></text>

      <text x="64" y="440" font-size="15" fill="#6f7d94" letter-spacing="1.5">ORIGINAL PLANKS REMAINING</text>
      <text x="64" y="512" class="t-ink num t-serif" font-size="72"><tspan ref="counter">42</tspan><tspan font-size="22" fill="#6f7d94" dx="10">/ {{ N }}</tspan></text>
      <g transform="translate(64,560)">
        <g v-for="i in 4" :key="i" :transform="`translate(${(i - 1) * 74},0)`">
          <line v-if="i > 1" x1="-62" y1="0" x2="-12" y2="0" stroke="#2a3854" stroke-width="1.5" />
          <circle :class="i > 1 ? `tick-${i - 1}` : ''" r="9" :fill="i === 1 ? C.oldWood : C.newWood" />
          <text y="34" text-anchor="middle" font-size="15" class="t-mono">T{{ i - 1 }}</text>
        </g>
      </g>
      <g class="question">
        <text x="64" y="650" class="t-ink t-serif" font-size="26">Every plank replaced. Is it still the same ship?</text>
      </g>
      <text class="question" x="1216" y="648" text-anchor="end" font-size="13" fill="#6f7d94">after Plutarch, <tspan font-style="italic">Life of Theseus</tspan> 23</text>
    </g>

    <!-- finale: three findings, then one sentence -->
    <g v-else>
      <g class="f-head">
        <text x="64" y="118" class="t-ink3" font-size="14" letter-spacing="2.4">PART I · CONCLUSION</text>
        <text x="64" y="176" class="t-ink t-serif" font-size="44" font-weight="500">What remains of the ship?</text>
        <text x="64" y="214" font-size="17" fill="#6f7d94">Every plank replaced: 0 of {{ N }} originals remain</text>
      </g>
      <g transform="translate(64,268)"><g class="f-rq1">
        <text font-size="13" letter-spacing="2.2" class="t-gold">RQ1</text>
        <text y="44" class="t-ink t-serif" font-size="38">Meaning survives.</text>
      </g></g>
      <g transform="translate(64,358)"><g class="f-rq2">
        <text font-size="13" letter-spacing="2.2" fill="#efe6d2">RQ2</text>
        <text y="44" class="t-ink t-serif" font-size="38">Original style fades.</text>
      </g></g>
      <g transform="translate(64,448)"><g class="f-rq3">
        <text font-size="13" letter-spacing="2.2" :fill="FLAG_NEW">RQ3</text>
        <text y="44" class="t-ink t-serif" font-size="38">New fingerprints emerge.</text>
      </g></g>
      <g class="message">
        <text x="640" y="668" text-anchor="middle" class="t-ink t-serif" font-size="32" font-style="italic">
          A document can preserve what it says while losing the identity of who said it.
        </text>
      </g>
    </g>
  </svg>
</template>

<style scoped>
.ship { display: block; }
</style>
