<script setup lang="ts">
// Slide 3: the corpus as a growing structure. datasets -> original sources -> paraphrase chains -> totals.
// Every count comes from data/results.json (corpus block, verified by build_data.py checks).
import { ref } from 'vue'
import { gsap } from 'gsap'
import { countTo, useStepTimeline } from '../../composables/useStepTimeline'
import { C, DATASET_LABEL, markerPath, PARA_ORDER, PARAPHRASERS, SOURCES } from '../../theme/tokens'
import { corpus } from '../../data'

const root = ref<SVGSVGElement>()
const ds = corpus.datasets.map((d: string, i: number) => ({ name: d, n: corpus.per_dataset[d].originals, a: corpus.per_dataset[d].articles, y: 54 + i * 48 }))
const maxN = Math.max(...ds.map((d: any) => d.n))
const BAR = 190
const srcY = (i: number) => 54 + i * 48
const chainY = (i: number) => 92 + i * 74
const T0 = { x: 770, y: chainY(1.5) }
const roundX = (r: number) => 900 + (r - 1) * 110
const stats = [
  { v: corpus.n_originals, label: 'originals', sub: 'completed by every paraphraser to T3' },
  { v: corpus.n_articles, label: 'articles', sub: 'the statistical unit for every CI' },
  { v: corpus.n_rewrites_main, label: 'rewrites', sub: '4 paraphrasers × 3 rounds' },
  { v: corpus.n_pairs, label: 'scored text pairs', sub: 'RQ1, incl. 3 intensity variants' },
]
const curve = (x1: number, y1: number, x2: number, y2: number) => `M${x1},${y1} C${(x1 + x2) / 2},${y1} ${(x1 + x2) / 2},${y2} ${x2},${y2}`

useStepTimeline(root, (tl) => {
  const q = (s: string) => root.value!.querySelectorAll(s)
  tl.to(q('.ds-bar'), { scaleX: 1, duration: 0.9, stagger: 0.06, ease: 'power3.out' }, 's0')
  tl.to(q('.ds-label, .head-a'), { opacity: 1, duration: 0.5, stagger: 0.04 }, 's0')
  q('.ds-n').forEach((el, i) => countTo(tl, el, ds[i].n, { at: `s0+=${0.06 * i}`, duration: 0.9 }))
  tl.addLabel('s1')
  tl.to(q('.fan'), { strokeDashoffset: 0, duration: 1.0, stagger: 0.004, ease: 'power1.inOut' }, 's1')
  tl.to(q('.src, .head-b'), { opacity: 1, x: 0, duration: 0.5, stagger: 0.05 }, 's1+=0.4')
  tl.addLabel('s2')
  tl.to(q('.t0node, .head-c'), { opacity: 1, scale: 1, duration: 0.5 }, 's2')
  tl.to(q('.link0'), { strokeDashoffset: 0, duration: 0.6, stagger: 0.08 }, 's2+=0.2')
  for (let r = 1; r <= 3; r++) {
    tl.to(q(`.node-${r}`), { opacity: 1, scale: 1, duration: 0.35, stagger: 0.06, ease: 'back.out(2)' }, `s2+=${0.5 + 0.45 * r}`)
    if (r < 3)
      tl.to(q(`.link-${r}`), { strokeDashoffset: 0, duration: 0.35, stagger: 0.06 }, `s2+=${0.75 + 0.45 * r}`)
  }
  tl.to(q('.plabel, .rlabel, .variants'), { opacity: 1, duration: 0.5 }, 's2+=1.2')
  tl.addLabel('s3')
  tl.to(q('.stat'), { opacity: 1, y: 0, duration: 0.6, stagger: 0.12, ease: 'power3.out' }, 's3')
  q('.stat-v').forEach((el, i) => countTo(tl, el, stats[i].v, { at: `s3+=${0.12 * i}`, duration: 1.4 }))
  tl.addLabel('s4')
}, {
  init: () => {
    const q = (s: string) => root.value!.querySelectorAll(s)
    gsap.set(q('.ds-bar'), { scaleX: 0, transformOrigin: '0% 50%' })
    gsap.set(q('.ds-label, .head-a, .head-b, .head-c, .plabel, .rlabel, .variants'), { opacity: 0 })
    gsap.set(q('.src'), { opacity: 0, x: -12 })
    q('.fan, .link0, .link-1, .link-2').forEach((p: any) => {
      const L = p.getTotalLength()
      gsap.set(p, { strokeDasharray: `${L} ${L + 8}`, strokeDashoffset: L + 4 })
    })
    gsap.set(q('.t0node, .node-1, .node-2, .node-3'), { opacity: 0, scale: 0.3, transformOrigin: '50% 50%' })
    gsap.set(q('.stat'), { opacity: 0, y: 14 })
    q('.ds-n, .stat-v').forEach((el) => { el.textContent = '0' })
  },
})
</script>

<template>
  <svg ref="root" viewBox="0 0 1280 544" width="100%" height="100%">
    <!-- A: datasets -->
    <text class="head-a" x="64" y="20" font-size="13" letter-spacing="2" fill="#6f7d94">7 DATASETS · ORIGINALS</text>
    <g v-for="d in ds" :key="d.name">
      <text class="ds-label" x="64" :y="d.y + 5" font-size="16" fill="#aab5c7">{{ DATASET_LABEL[d.name] ?? d.name }}</text>
      <rect class="ds-bar" x="150" :y="d.y - 9" :width="(d.n / maxN) * BAR" height="18" rx="2" :fill="C.ivory" fill-opacity="0.85">
        <title>{{ d.name }}: {{ d.n }} originals, {{ d.a }} articles</title>
      </rect>
      <text class="ds-label ds-n num" :x="150 + (d.n / maxN) * BAR + 8" :y="d.y + 5" font-size="14" fill="#aab5c7">0</text>
    </g>
    <!-- fan: every dataset contains texts by all 7 sources -->
    <g>
      <template v-for="d in ds" :key="`f${d.name}`">
        <path v-for="(s, j) in SOURCES" :key="s" class="fan" :d="curve(400, d.y, 470, srcY(j))" fill="none" :stroke="C.ivory" stroke-opacity="0.13" stroke-width="1" />
      </template>
    </g>
    <!-- B: sources -->
    <text class="head-b" x="482" y="20" font-size="13" letter-spacing="2" fill="#6f7d94">7 ORIGINAL SOURCES</text>
    <g v-for="(s, j) in SOURCES" :key="s" :transform="`translate(482,${srcY(j)})`"><g class="src">
      <circle r="5" :fill="s === 'Human' ? C.gold : C.ivory" />
      <text x="14" y="5" font-size="17" :class="s === 'Human' ? 't-gold' : 't-ink'">{{ s }}</text>
    </g></g>
    <text class="head-b" x="482" y="400" font-size="13" fill="#6f7d94">Human + 6 LLMs write one article each</text>
    <!-- C: paraphrase chains -->
    <text class="head-c" x="740" y="20" font-size="13" letter-spacing="2" fill="#6f7d94">4 PARAPHRASERS · 3 SUCCESSIVE ROUNDS</text>
    <path v-for="(p, i) in PARA_ORDER" :key="`l0${p}`" class="link0" :d="curve(T0.x + 14, T0.y, roundX(1) - 12, chainY(i))" fill="none" :stroke="PARAPHRASERS[p].color" stroke-width="1.6" stroke-opacity="0.7" />
    <g v-for="(p, i) in PARA_ORDER" :key="p">
      <line v-for="r in 2" :key="r" :class="`link-${r}`" :x1="roundX(r) + 12" :y1="chainY(i)" :x2="roundX(r + 1) - 12" :y2="chainY(i)" :stroke="PARAPHRASERS[p].color" stroke-width="1.6" stroke-opacity="0.7" />
      <g v-for="r in 3" :key="`n${r}`" :transform="`translate(${roundX(r)},${chainY(i)})`"><g :class="`node-${r}`">
        <path :d="markerPath(PARAPHRASERS[p].marker, 9)" :fill="PARAPHRASERS[p].color" />
      </g></g>
      <text class="plabel" :x="roundX(3) + 26" :y="chainY(i) + 6" font-size="17" fill="#eef1f6">{{ PARAPHRASERS[p].label }}</text>
    </g>
    <g :transform="`translate(${T0.x},${T0.y})`"><g class="t0node">
      <circle r="13" :fill="C.ivory" />
      <text y="38" text-anchor="middle" font-size="15" class="t-mono">T0</text>
    </g></g>
    <text v-for="r in 3" :key="`rl${r}`" class="rlabel t-mono" :x="roundX(r)" :y="chainY(3) + 40" text-anchor="middle" font-size="15">T{{ r }}</text>
    <text class="variants" x="740" y="400" font-size="13" fill="#6f7d94">RQ1 also scores intensity variants: Pegasus-slight, Dipper-low, Dipper-high</text>
    <!-- totals -->
    <line x1="64" y1="430" x2="1216" y2="430" stroke="#1b2740" />
    <g v-for="(s, i) in stats" :key="s.label" :transform="`translate(${64 + i * 292},478)`"><g class="stat">
      <text class="stat-v t-ink t-serif num" font-size="40">0</text>
      <text x="0" y="28" font-size="16" fill="#aab5c7">{{ s.label }}</text>
      <text x="0" y="48" font-size="13" fill="#6f7d94">{{ s.sub }}</text>
    </g></g>
  </svg>
</template>
