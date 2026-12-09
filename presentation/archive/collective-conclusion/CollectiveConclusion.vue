<script setup lang="ts">
// The collective conclusion (pages/collective-conclusion.md): the ship of the intro, same place, same planks, now
// read along three dimensions that the two investigations separate.
//   1 MEANING  (the hull's shape):  every plank is replaced and the shape holds.            Part I (paraphrasing)
//   2 IDENTITY (the flag):          the original flag comes down, the rewriter's goes up.   Part I
//   3 FIDELITY (the compass):       a heading set by the original; the needle drifts while
//                                   flag and hull stay as they are.                         Part II (translation)
//   4 all three together, and the takeaway: they can come apart.
// Concepts only: no scores, no comparison of the two pathways, no claim about which rewriting keeps the claims.
// "Fidelity" = consistency with what the ORIGINAL asserts (Shushruth checks sentences against the original with an
// NLI judge), not real-world truth. Self-contained (no slide numbers), so the slide can move as Part II is inserted.
import { ref } from 'vue'
import { gsap } from 'gsap'
import { useStepTimeline } from '../../composables/useStepTimeline'
import { C } from '../../theme/tokens'
import {
  deck, deckAtMast, FLAG_NEW, flag, hullOutline, jib, mastTop, mastX, plankOrder, planks, prints, sail, SC, topY,
  waves, xAt,
} from './shipGeometry'

const root = ref<SVGSVGElement>()
// compass on the sail: the bearing (gold mark) is the original's heading; the needle drifts off it in step 3
const CX = mastX
const CY = 250
const R = 46
const DRIFT = 38 // degrees, illustrative
const rad = (deg: number) => (deg * Math.PI) / 180
const at = (deg: number, r: number) => [CX + r * Math.sin(rad(deg)), CY - r * Math.cos(rad(deg))] as const
const ticks = Array.from({ length: 16 }, (_, i) => {
  const a = i * 22.5
  const [x1, y1] = at(a, R - (i % 4 ? 5 : 10))
  const [x2, y2] = at(a, R)
  return { x1, y1, x2, y2, major: !(i % 4) }
})
const [ax, ay] = at(0, R + 9)
const [bx, by] = at(DRIFT, R + 9)
const driftArc = `M${ax.toFixed(2)},${ay.toFixed(2)} A${R + 9},${R + 9} 0 0,1 ${bx.toFixed(2)},${by.toFixed(2)}`
const needleN = `M${CX},${CY - (R - 7)} L${CX - 6},${CY} L${CX + 6},${CY}Z`
const needleS = `M${CX},${CY + (R - 15)} L${CX - 6},${CY} L${CX + 6},${CY}Z`
const OFF = '#e57373'

const ROWS = [
  { k: 'meaning', tag: 'MEANING', what: 'what it communicates', line: 'The shape can hold.', part: 'PART I', color: C.gold },
  { k: 'identity', tag: 'IDENTITY', what: 'whose signature it carries', line: 'The flag can change.', part: 'PART I', color: FLAG_NEW },
  { k: 'fidelity', tag: 'FIDELITY', what: 'do its claims still agree with the original?', line: 'The heading can drift.', part: 'PART II', color: C.sky },
]

useStepTimeline(root, (tl) => {
  const q = (s: string) => root.value!.querySelectorAll(s)
  const olds = plankOrder.map(id => root.value!.querySelector(`[data-old="${id}"]`))
  const news = plankOrder.map(id => root.value!.querySelector(`[data-new="${id}"]`))
  // 1 meaning: every plank is replaced, and the shape of the hull holds
  tl.to(q('.row-meaning'), { opacity: 1, x: 0, duration: 0.6, ease: 'power3.out' }, 's0')
  tl.to(olds, { y: 60, opacity: 0, duration: 0.55, ease: 'power2.in', stagger: 0.012 }, 's0+=0.1')
  tl.to(news, { y: 0, opacity: 1, duration: 0.6, ease: 'power3.out', stagger: 0.012 }, 's0+=0.35')
  tl.to(q('.hull-outline, .hull-glow'), { opacity: 1, duration: 0.4 }, 's0+=0.6')
  tl.to(q('.hull-outline, .hull-glow'), { strokeDashoffset: 0, duration: 1.4, ease: 'power1.inOut' }, 's0+=0.6')
  tl.addLabel('s1')
  // 2 identity: the original flag comes down, the rewriter's flag goes up; the shape is unchanged
  tl.to(q('.row-identity'), { opacity: 1, x: 0, duration: 0.6, ease: 'power3.out' }, 's1')
  tl.to(q('.hull-glow'), { opacity: 0, duration: 0.5 }, 's1')
  tl.to(q('.flag-old'), { y: SC * 150, opacity: 0, duration: 1.1, ease: 'power2.in' }, 's1')
  tl.to(q('.flag-new'), { y: 0, opacity: 1, duration: 1.2, ease: 'power2.out' }, 's1+=0.5')
  tl.addLabel('s2')
  // 3 fidelity: a compass whose bearing is the original's; the needle drifts while flag and hull stay
  tl.to(q('.row-fidelity'), { opacity: 1, x: 0, duration: 0.6, ease: 'power3.out' }, 's2')
  tl.to(q('.compass'), { opacity: 1, duration: 0.5 }, 's2')
  tl.to(q('.needle'), { rotation: DRIFT, svgOrigin: `${CX} ${CY}`, duration: 1.3, ease: 'power2.inOut' }, 's2+=0.8')
  tl.to(q('.drift'), { strokeDashoffset: 0, duration: 1.3, ease: 'power2.inOut' }, 's2+=0.8')
  tl.addLabel('s3')
  // 4 all three at once: they can come apart
  tl.to(q('.f-head'), { opacity: 0.45, duration: 0.6 }, 's3')
  tl.to(q('.hull-glow, .flag-glow, .compass-halo'), { opacity: 1, duration: 0.8 }, 's3')
  tl.to(q('.message'), { opacity: 1, y: 0, duration: 1.0, stagger: 0.25, ease: 'power3.out' }, 's3+=0.3')
  tl.addLabel('s4')
}, {
  init: () => {
    const q = (s: string) => root.value!.querySelectorAll(s)
    gsap.set(q('.plank-new'), { y: -60, opacity: 0 })
    gsap.set(q('.row'), { opacity: 0, x: -24 })
    gsap.set(q('.flag-new'), { y: SC * 150, opacity: 0 })
    gsap.set(q('.compass, .flag-glow, .compass-halo'), { opacity: 0 })
    gsap.set(q('.needle'), { rotation: 0, svgOrigin: `${CX} ${CY}` })
    q('.hull-outline, .hull-glow, .drift').forEach((el: any) => { const L = el.getTotalLength(); gsap.set(el, { strokeDasharray: `${L} ${L + 8}`, strokeDashoffset: L + 4 }) })
    gsap.set(q('.hull-outline, .hull-glow'), { opacity: 0 })
    gsap.set(q('.message'), { opacity: 0, y: 16 })
  },
})
</script>

<template>
  <svg ref="root" class="ship" viewBox="0 0 1280 720" width="100%" height="100%">
    <!-- water and rig: exactly as on the first slide -->
    <path v-for="(w, i) in waves" :key="i" :d="w.d" fill="none" :stroke="C.sky" :stroke-opacity="w.o" stroke-width="1.6" />
    <line :x1="mastX" :y1="mastTop - 34 * SC" :x2="mastX" :y2="deckAtMast" stroke="#8a6a4c" stroke-width="5" stroke-linecap="round" />
    <line :x1="xAt(0.92)" :y1="topY(0.92) - 4" :x2="xAt(1.07)" :y2="topY(1) - 6 * SC" stroke="#8a6a4c" stroke-width="3" stroke-linecap="round" />
    <path :d="sail" :fill="C.ivory" fill-opacity="0.92" :stroke="C.ivory" stroke-width="1" />
    <path :d="jib" :fill="C.ivory" fill-opacity="0.75" />
    <line :x1="mastX - 124 * SC" :y1="mastTop + 28 * SC" :x2="mastX + 124 * SC" :y2="mastTop + 28 * SC" stroke="#8a6a4c" stroke-width="3" stroke-linecap="round" />

    <!-- 3 the compass on the sail: bearing = the original's heading -->
    <g class="compass">
      <circle :cx="CX" :cy="CY" :r="R" fill="rgba(12,20,36,0.05)" :stroke="C.bg" stroke-width="1.6" stroke-opacity="0.75" />
      <circle :cx="CX" :cy="CY" :r="R - 13" fill="none" :stroke="C.bg" stroke-width="1" stroke-opacity="0.3" />
      <line v-for="(t, i) in ticks" :key="i" :x1="t.x1" :y1="t.y1" :x2="t.x2" :y2="t.y2" :stroke="C.bg" :stroke-width="t.major ? 1.8 : 1" :stroke-opacity="t.major ? 0.8 : 0.45" />
      <path :d="`M${CX - 7},${CY - R - 13} L${CX + 7},${CY - R - 13} L${CX},${CY - R - 1}Z`" :fill="C.gold" :stroke="C.bg" stroke-width="1" />
      <path class="drift" :d="driftArc" fill="none" :stroke="OFF" stroke-width="2.6" stroke-linecap="round" />
      <g class="needle">
        <path :d="needleN" :fill="C.bg" />
        <path :d="needleS" :fill="C.bg" fill-opacity="0.35" />
      </g>
      <circle :cx="CX" :cy="CY" r="3.2" :fill="C.gold" :stroke="C.bg" stroke-width="1" />
    </g>
    <circle class="compass-halo" :cx="CX" :cy="CY" :r="R + 18" fill="none" :stroke="C.sky" stroke-width="3" stroke-opacity="0.85" />

    <!-- 2 flags: the original's, then the rewriter's -->
    <path class="flag-glow" :d="flag()" fill="none" :stroke="C.gold" stroke-width="12" stroke-opacity="0.18" stroke-linejoin="round" />
    <path class="flag-old" :d="flag()" :fill="C.ivory" />
    <g class="flag-new">
      <path :d="flag()" :fill="FLAG_NEW" />
      <path v-for="(d, k) in prints" :key="k" :d="d" fill="none" :stroke="C.bg" stroke-width="1.5" stroke-linecap="round" />
    </g>

    <!-- 1 the planks: original under, replacements over; then the hull's shape -->
    <g class="hull">
      <path v-for="p in planks" :key="`o${p.id}`" class="plank-old" :data-old="p.id" :d="p.d" :fill="p.old" :stroke="C.bg" stroke-width="1.6" stroke-linejoin="round" />
      <path v-for="p in planks" :key="`n${p.id}`" class="plank-new" :data-new="p.id" :d="p.d" :fill="p.neu" :stroke="C.bg" stroke-width="1.6" stroke-linejoin="round" />
    </g>
    <path :d="deck" fill="none" stroke="#5b4027" stroke-width="5" stroke-linecap="round" />
    <path class="hull-glow" :d="hullOutline" fill="none" :stroke="C.gold" stroke-width="12" stroke-opacity="0.18" stroke-linejoin="round" />
    <path class="hull-outline" :d="hullOutline" fill="none" :stroke="C.gold" stroke-width="3.5" stroke-linejoin="round" />

    <!-- question and the three dimensions -->
    <g class="f-head">
      <text x="64" y="118" class="t-ink3" font-size="14" letter-spacing="2.4">CONCLUSION · BOTH INVESTIGATIONS</text>
      <text x="64" y="176" class="t-ink t-serif" font-size="44" font-weight="500">Is it still the same document?</text>
      <text x="64" y="214" font-size="17" fill="#6f7d94">Three things a rewrite can keep, or lose</text>
    </g>
    <g v-for="(r, i) in ROWS" :key="r.k" :transform="`translate(64,${268 + i * 90})`"><g :class="['row', `row-${r.k}`]">
      <text font-size="13" letter-spacing="2.2" :fill="r.color">{{ r.tag }}<tspan dx="12" letter-spacing="0" font-size="14" fill="#aab5c7">{{ r.what }}</tspan></text>
      <text x="476" y="40" text-anchor="end" font-size="11" letter-spacing="1.8" fill="#6f7d94">{{ r.part }}</text>
      <text y="42" class="t-ink t-serif" font-size="34">{{ r.line }}</text>
    </g></g>

    <!-- 4 the takeaway, which stays -->
    <text class="message t-ink t-serif" x="640" y="640" text-anchor="middle" font-size="34" font-style="italic">Meaning, identity and fidelity can come apart.</text>
    <text class="message" x="640" y="672" text-anchor="middle" font-size="18" fill="#aab5c7">Preserving one does not guarantee the others.</text>
  </svg>
</template>

<style scoped>
.ship { display: block; }
</style>
