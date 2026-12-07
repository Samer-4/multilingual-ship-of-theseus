<script setup lang="ts">
// Slide 13: what a "dimension" is. An ILLUSTRATIVE document gets three readable features, one at a time; each feature
// adds an axis, and the document becomes a point on a line, in a plane, then in 3-D space. More (synthetic) documents
// make a cloud. Finally the real scale: every rewrite in RQ3 has 187 features (one real standardised row from
// data/pca_rq3.json), a 187-dimensional cloud that cannot be drawn: hence PCA (slide 14).
import { computed, reactive, ref } from 'vue'
import { gsap } from 'gsap'
import { useStepTimeline } from '../../composables/useStepTimeline'
import { C } from '../../theme/tokens'
import { pca } from '../../data'
import { CAM_HANDOFF, FEATURES, N_DOCS, PLOT3D, RAW, RAW_ORIGIN, rawScene } from '../../data/illustrative_cloud'
import { add, apply, mul, rotYawPitch, unit } from '../../utils/geom3d'
import type { V3 } from '../../utils/geom3d'
import { rng } from '../../utils/chart'

const root = ref<SVGSVGElement>()
const AXC = ['#8fb8de', '#efe6d2', '#b8a7d9'] // feature axes: sky, ivory, lavender (gold is kept for PCA on slide 14)
const { cx: CX, cy: CY, scale: SC } = PLOT3D
const S = reactive<Record<string, number>>({ yaw: 0, pitch: 0, ax0: 0, ax1: 0, ax2: 0, a0: 0, a1: 0, a2: 0, others: 0, hedge: 0, guides: 0 })
const ax = (i: number) => S[`ax${i}`]

const R = computed(() => rotYawPitch(S.yaw, S.pitch))
const P = (p: V3) => { const c = apply(R.value, p); return { x: CX + SC * c[0], y: CY - SC * c[1], z: c[2] } }
const E: V3[] = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
const O = RAW_ORIGIN
const scene = RAW.map(rawScene)
const docA = computed<V3>(() => O.map((o, i) => o + S[`a${i}`] * (scene[0][i] - o)) as V3)

const axes = computed(() => E.map((e, i) => {
  const a = P(O)
  const b = P(add(O, mul(e, ax(i))))
  const end = P(add(O, mul(e, 1.08)))
  const ticks = [0, 1, 2, 3, 4].map(k => k * (i === 1 ? 5 : 10)).filter(v => v <= FEATURES[i].max && (i === 0 || v > 0)).map((v) => {
    const pt = add(O, mul(e, v / FEATURES[i].max))
    const off = i === 1 ? ([-0.045, 0, 0] as V3) : ([0, -0.06, 0] as V3)
    return { v, p: P(pt), l: P(add(pt, off)) }
  })
  return { i, a, b, end, ticks, op: Math.min(1, ax(i) * 3), top: Math.max(0, ax(i) * 2 - 1) }
}))

const pts = computed(() => scene.slice(1).map((p, k) => {
  const i = k + 1
  const o = Math.max(0, Math.min(1, (S.others * (N_DOCS + 12) - i) / 12))
  return { i, ...P(p), o }
}).filter(p => p.o > 0).sort((a, b) => a.z - b.z))
const A = computed(() => P(docA.value))
const guides = computed(() => {
  const p = docA.value
  const foot: V3 = [p[0], O[1], p[2]]
  return [[p, foot], [foot, [p[0], O[1], O[2]] as V3], [foot, [O[0], O[1], p[2]] as V3], [p, [O[0], p[1], p[2]] as V3]]
    .map(([u, v]) => ({ a: P(u as V3), b: P(v as V3) }))
})

// 187 directions for the "too many axes" moment (seeded; purely a picture of high dimensionality)
const r = rng(187)
const HEDGE: V3[] = Array.from({ length: pca.n_features }, () => unit([r() * 2 - 1, r() * 2 - 1, r() * 2 - 1] as V3))
const hedge = computed(() => HEDGE.map((d, k) => {
  const t = Math.max(0, Math.min(1, (S.hedge * (HEDGE.length + 40) - k) / 40))
  return { a: P([0, 0, 0]), b: P(mul(d, 0.62 * t)), t }
}).filter(h => h.t > 0))

// one real standardised feature row (ChatGPT, T3) from the matched cohort
const real = pca.matrix_sample.rows.find((x: any) => x.rewriter === 'chatgpt')!.z as number[]
const diverge = (v: number) => {
  const t = Math.max(-1, Math.min(1, v / 2.2))
  const g = [58, 71, 98]
  const to = t > 0 ? [242, 193, 78] : [143, 184, 222]
  return `rgb(${g.map((x, i) => Math.round(x + (to[i] - x) * Math.abs(t))).join(',')})`
}
const CELL = 346 / real.length

useStepTimeline(root, (tl) => {
  const q = (s: string) => root.value!.querySelectorAll(s)
  const cap = (k: number, at: string) => {
    tl.to(q('.cap'), { opacity: 0, duration: 0.25 }, at)
    tl.to(q(`.cap-${k}`), { opacity: 1, duration: 0.4 }, `${at}+=0.2`)
  }
  for (let i = 0; i < 3; i++) {
    const s = `s${i}`
    tl.to(q(`.frow-${i}`), { opacity: 1, x: 0, duration: 0.5 }, s)
    tl.to(S, { [`ax${i}`]: 1, duration: 0.8, ease: 'power2.inOut' }, `${s}+=0.15`)
    if (i === 2)
      tl.to(S, { yaw: -0.62, pitch: 0.34, duration: 1.4, ease: 'power2.inOut' }, `${s}+=0.1`)
    tl.to(S, { [`a${i}`]: 1, duration: 0.9, ease: 'power2.inOut' }, `${s}+=0.6`)
    if (i === 0)
      tl.to(q('.ptA'), { opacity: 1, duration: 0.3 }, `${s}+=0.55`)
    if (i === 1)
      tl.to(S, { guides: 1, duration: 0.4 }, `${s}+=0.9`)
    cap(i + 1, s)
    tl.addLabel(`s${i + 1}`)
  }
  tl.to(S, { guides: 0, duration: 0.3 }, 's3')
  tl.to(S, { others: 1, duration: 1.4, ease: 'none' }, 's3+=0.1')
  tl.to(S, { ...CAM_HANDOFF, duration: 2.2, ease: 'power1.inOut' }, 's3+=0.2')
  cap(4, 's3')
  tl.addLabel('s4')
  tl.to(q('.frow'), { opacity: 0.3, duration: 0.4 }, 's4')
  tl.to(q('.big'), { opacity: 1, y: 0, duration: 0.6 }, 's4+=0.1')
  tl.to(q('.strip'), { opacity: 1, duration: 0.3 }, 's4+=0.3')
  tl.to(q('.cell'), { scaleY: 1, duration: 0.5, stagger: { each: 0.004 } }, 's4+=0.3')
  tl.to(S, { hedge: 1, duration: 1.6, ease: 'power1.in' }, 's4+=0.3')
  tl.to(q('.plot3d'), { opacity: 0.45, duration: 0.8 }, 's4+=0.6')
  cap(5, 's4')
  tl.addLabel('s5')
}, {
  init: () => {
    const q = (s: string) => root.value!.querySelectorAll(s)
    gsap.set(q('.frow'), { opacity: 0, x: -10 })
    gsap.set(q('.ptA, .cap, .big, .strip'), { opacity: 0 })
    gsap.set(q('.cap-0'), { opacity: 1 })
    gsap.set(q('.big'), { y: 8 })
    gsap.set(q('.cell'), { scaleY: 0, transformOrigin: '50% 100%' })
  },
})
</script>

<template>
  <svg ref="root" viewBox="0 0 1280 544" width="100%" height="100%">
    <!-- the document -->
    <g transform="translate(64,4)">
      <rect width="300" height="122" rx="8" fill="#111c30" :stroke="C.rule" />
      <text x="16" y="24" font-size="12" letter-spacing="1.4" fill="#6f7d94">DOCUMENT A</text>
      <rect v-for="k in 5" :key="k" x="16" :y="34 + k * 15" :width="[262, 240, 255, 190, 120][k - 1]" height="6" rx="3" :fill="C.rule" />
    </g>
    <path d="M214,136 V156" :stroke="C.ink3" stroke-width="1.5" />
    <path d="M209,151 L214,158 L219,151" fill="none" :stroke="C.ink3" stroke-width="1.5" />
    <!-- its feature vector -->
    <g transform="translate(64,168)">
      <path d="M10,0 H0 V128 H10" fill="none" :stroke="C.ink2" stroke-width="1.6" />
      <path d="M118,0 H128 V128 H118" fill="none" :stroke="C.ink2" stroke-width="1.6" />
      <g v-for="(f, i) in FEATURES" :key="f.name" :class="`frow frow-${i}`" :transform="`translate(0,${30 + i * 40})`">
        <text x="64" y="0" text-anchor="middle" font-size="26" class="num t-serif" :fill="AXC[i]">{{ RAW[0][i].toFixed(1) }}</text>
        <text x="146" y="-7" font-size="15" fill="#eef1f6">{{ f.name }}</text>
        <text x="146" y="10" font-size="12" fill="#6f7d94">{{ f.unit }}</text>
      </g>
    </g>
    <!-- the real scale -->
    <g transform="translate(64,330)"><g class="big">
      <text font-size="15" fill="#eef1f6">Our rewrites have <tspan class="num" fill="#f2c14e" font-size="22">{{ pca.n_features }}</tspan> features each</text>
      <text y="22" font-size="13" fill="#6f7d94">{{ pca.cohort.texts_fitted.toLocaleString('en-US') }} rewrites in the RQ3 cohort · {{ pca.n_features }} axes</text>
    </g></g>
    <g class="strip" transform="translate(64,372)">
      <rect v-for="(v, k) in real" :key="k" class="cell" :x="k * CELL" y="0" :width="Math.max(CELL - 0.3, 1)" height="34" :fill="diverge(v)" />
      <text y="52" font-size="12" fill="#6f7d94">one real rewrite (ChatGPT, T3): 187 standardised features</text>
      <text y="68" font-size="12" fill="#6f7d94"><tspan fill="#8fb8de">■</tspan> below average · <tspan fill="#f2c14e">■</tspan> above average</text>
    </g>

    <!-- 3-D feature space -->
    <g class="plot3d">
      <g v-for="ax in axes" :key="ax.i" :opacity="ax.op">
        <line :x1="ax.a.x" :y1="ax.a.y" :x2="ax.b.x" :y2="ax.b.y" :stroke="AXC[ax.i]" stroke-width="2" stroke-linecap="round" />
        <g :opacity="ax.top">
          <g v-for="t in ax.ticks" :key="t.v">
            <circle :cx="t.p.x" :cy="t.p.y" r="2" :fill="AXC[ax.i]" />
            <text :x="t.l.x" :y="t.l.y + 4" text-anchor="middle" font-size="11" class="num" fill="#6f7d94">{{ t.v }}</text>
          </g>
          <text :x="ax.end.x" :y="ax.end.y + (ax.i === 1 ? -8 : 4)" :text-anchor="ax.i === 0 ? 'start' : ax.i === 1 ? 'middle' : 'end'" font-size="14" class="halo" :fill="AXC[ax.i]">{{ FEATURES[ax.i].short }}</text>
        </g>
      </g>
      <g :opacity="S.guides">
        <line v-for="(g, k) in guides" :key="k" :x1="g.a.x" :y1="g.a.y" :x2="g.b.x" :y2="g.b.y" :stroke="C.gold" stroke-width="1" stroke-dasharray="3 4" stroke-opacity="0.7" />
      </g>
      <circle v-for="p in pts" :key="p.i" :cx="p.x" :cy="p.y" :r="4.6 + 1.6 * p.z" :fill="C.ink2" :fill-opacity="(0.55 + 0.4 * (p.z + 0.8) / 1.6) * p.o" :stroke="C.bg" stroke-width="1" />
      <g class="ptA">
        <circle :cx="A.x" :cy="A.y" r="7.5" :fill="C.gold" :stroke="C.bg" stroke-width="2" />
        <text :x="A.x + 12" :y="A.y - 10" font-size="13" class="halo" fill="#f2c14e">A</text>
      </g>
    </g>
    <g :opacity="0.38">
      <line v-for="(h, k) in hedge" :key="k" :x1="h.a.x" :y1="h.a.y" :x2="h.b.x" :y2="h.b.y" :stroke="C.ink2" stroke-width="0.8" />
    </g>

    <!-- one caption per step -->
    <g font-size="16" fill="#aab5c7">
      <text class="cap cap-0" x="450" y="530">A document is a list of numbers: its features.</text>
      <text class="cap cap-1" x="450" y="530">One feature: the document is a position on a line.</text>
      <text class="cap cap-2" x="450" y="530">Two features: a point in a plane.</text>
      <text class="cap cap-3" x="450" y="530">Three features: a point in 3-D space. Each feature is one dimension.</text>
      <text class="cap cap-4" x="450" y="530">Sixty documents: a cloud of points. Similar documents sit close together.</text>
      <text class="cap cap-5" x="450" y="530">187 features: a 187-dimensional cloud. We cannot draw it, so we need a projection.</text>
    </g>
    <text x="1216" y="16" text-anchor="end" font-size="12" fill="#6f7d94">illustrative: synthetic documents, 3 features</text>
  </svg>
</template>
