<script setup lang="ts">
// Slide 5: what is lost first, at T3, on the retained scale (all 7 datasets, 16,682 originals).
//   Left: the 5 style families for every paraphraser (results.rq1.style_families_T3 <- style_blocks_T3.csv).
//   Right: facts kept: entity recall, number recall, sentence coverage (decay_curves.csv), and the raw share of T3
//   rewrites with at least one heuristic content warning (information_curves.csv).
import { ref } from 'vue'
import { gsap } from 'gsap'
import { useStepTimeline } from '../../composables/useStepTimeline'
import { C, markerPath, PARA_ORDER, PARAPHRASERS } from '../../theme/tokens'
import { results, rq1Curve } from '../../data'
import { linear } from '../../utils/chart'

const root = ref<SVGSVGElement>()
const fam = results.rq1.style_families_T3
const families = ['surface', 'function words', 'syntax', 'character', 'punctuation']
const styleRows = families.map(f => ({ label: f, pts: PARA_ORDER.map(p => ({ p, v: fam[p][f] as number })) }))
  .map(r => ({ ...r, pts: dodge(r.pts, v => 250 + v * 330) }))
const facts = [
  { key: 'entity_recall', label: 'names (entities)' },
  { key: 'number_recall', label: 'numbers' },
  { key: 'sent_coverage', label: 'sentences covered' },
]
const factRows = facts.map(f => ({ label: f.label, pts: PARA_ORDER.map(p => ({ p, v: rq1Curve(f.key, p)[3].mean })) }))
  .map(r => ({ ...r, pts: dodge(r.pts, v => 880 + v * 330) }))
const warn = results.rq1.content_warning_T3
const warnRange = `${Math.round(Math.min(...PARA_ORDER.map(p => warn[p])) * 100)}–${Math.round(Math.max(...PARA_ORDER.map(p => warn[p])) * 100)}%`
const SX = linear([0, 1], [250, 580])
const FX = linear([0, 1], [880, 1210])
const RY = (i: number) => 76 + i * 50
// markers whose x positions nearly coincide are spread vertically (values and x positions unchanged)
function dodge<T extends { v: number }>(pts: T[], X: (v: number) => number): (T & { dy: number })[] {
  const order = [...pts].sort((a, b) => a.v - b.v)
  const dy = new Map<T, number>()
  let group: T[] = []
  const flush = () => { group.forEach((p, i) => dy.set(p, group.length > 1 ? (i - (group.length - 1) / 2) * 13 : 0)); group = [] }
  for (const p of order) {
    if (group.length && X(p.v) - X(group[group.length - 1].v) >= 12) flush()
    group.push(p)
  }
  flush()
  return pts.map(p => ({ ...p, dy: dy.get(p)! }))
}
const LEGEND_X = [0, 106, 186, 274]
const v = (p: string, k: string) => Math.round(rq1Curve(k, p as any)[3].mean * 100)

useStepTimeline(root, (tl) => {
  const q = (s: string) => root.value!.querySelectorAll(s)
  tl.to(q('.sp'), { opacity: 1, scale: 1, duration: 0.35, stagger: 0.03, ease: 'back.out(2)' }, 's0')
  tl.to(q('.punct-hl'), { opacity: 1, duration: 0.4 }, 's0+=0.8')
  tl.to(q('.cap1'), { opacity: 1, y: 0, duration: 0.5 }, 's0+=0.9')
  tl.addLabel('s1')
  tl.to(q('.fhead'), { opacity: 1, duration: 0.4 }, 's1')
  tl.to(q('.fp'), { opacity: 1, scale: 1, duration: 0.35, stagger: 0.03, ease: 'back.out(2)' }, 's1+=0.2')
  tl.to(q('.cap2'), { opacity: 1, y: 0, duration: 0.5 }, 's1+=0.8')
  tl.addLabel('s2')
}, {
  init: () => {
    const q = (s: string) => root.value!.querySelectorAll(s)
    gsap.set(q('.sp, .fp'), { opacity: 0, scale: 0.3, transformOrigin: '50% 50%' })
    gsap.set(q('.fhead, .punct-hl'), { opacity: 0 })
    gsap.set(q('.cap1, .cap2'), { opacity: 0, y: 10 })
  },
})
</script>

<template>
  <svg ref="root" viewBox="0 0 1280 544" width="100%" height="100%">
    <!-- legend -->
    <g transform="translate(64,6)">
      <g v-for="(p, i) in PARA_ORDER" :key="p" :transform="`translate(${LEGEND_X[i]},0)`">
        <path transform="translate(6,0)" :d="markerPath(PARAPHRASERS[p].marker, 5.5)" :fill="PARAPHRASERS[p].color" />
        <text x="18" y="5" font-size="14" fill="#aab5c7">{{ PARAPHRASERS[p].label }}</text>
      </g>
    </g>

    <!-- style families -->
    <text x="64" y="50" font-size="14" letter-spacing="1.4" fill="#6f7d94">STYLE KEPT AT T3</text>
    <rect class="punct-hl" x="56" :y="RY(4) - 20" width="560" height="40" rx="6" fill="none" :stroke="C.gold" stroke-width="1.5" />
    <g v-for="(r, i) in styleRows" :key="r.label">
      <text x="64" :y="RY(i) + 5" font-size="16" class="t-ink">{{ r.label }}</text>
      <line :x1="SX(0)" :x2="SX(1)" :y1="RY(i)" :y2="RY(i)" :stroke="C.grid" stroke-width="4" stroke-linecap="round" />
      <g v-for="pt in r.pts" :key="pt.p" :transform="`translate(${SX(pt.v)},${RY(i) + pt.dy})`">
        <path class="sp" :d="markerPath(PARAPHRASERS[pt.p].marker, 6)" :fill="PARAPHRASERS[pt.p].color" :stroke="C.bg" stroke-width="1.2">
          <title>{{ PARAPHRASERS[pt.p].label }} · {{ r.label }}: {{ pt.v.toFixed(3) }}</title>
        </path>
      </g>
    </g>
    <text :x="SX(0)" :y="RY(4) + 34" text-anchor="middle" font-size="12" class="num" fill="#6f7d94">0</text>
    <text :x="SX(0.5)" :y="RY(4) + 34" text-anchor="middle" font-size="12" class="num" fill="#6f7d94">0.5</text>
    <text :x="SX(1)" :y="RY(4) + 34" text-anchor="middle" font-size="12" class="num" fill="#6f7d94">1 = as T0</text>
    <g transform="translate(64,378)"><g class="cap1">
      <text font-size="20" class="t-ink t-serif">Punctuation goes first, for every paraphraser</text>
      <text y="24" font-size="14" fill="#aab5c7">0.18 (Dipper) to 0.39 (PaLM) of the original punctuation habits survive</text>
    </g></g>

    <!-- facts -->
    <line x1="650" x2="650" y1="40" y2="440" :stroke="C.grid" />
    <text class="fhead" x="690" y="50" font-size="14" letter-spacing="1.4" fill="#6f7d94">FACTS KEPT AT T3</text>
    <g v-for="(r, i) in factRows" :key="r.label" class="fhead">
      <text x="690" :y="RY(i) + 5" font-size="16" class="t-ink">{{ r.label }}</text>
      <line :x1="FX(0)" :x2="FX(1)" :y1="RY(i)" :y2="RY(i)" :stroke="C.grid" stroke-width="4" stroke-linecap="round" />
    </g>
    <template v-for="(r, i) in factRows" :key="`f${r.label}`">
      <g v-for="pt in r.pts" :key="pt.p" :transform="`translate(${FX(pt.v)},${RY(i) + pt.dy})`">
        <path class="fp" :d="markerPath(PARAPHRASERS[pt.p].marker, 6)" :fill="PARAPHRASERS[pt.p].color" :stroke="C.bg" stroke-width="1.2">
          <title>{{ PARAPHRASERS[pt.p].label }} · {{ r.label }}: {{ pt.v.toFixed(3) }}</title>
        </path>
      </g>
    </template>
    <g class="fhead">
      <text :x="FX(0)" :y="RY(2) + 34" text-anchor="middle" font-size="12" class="num" fill="#6f7d94">0</text>
      <text :x="FX(0.5)" :y="RY(2) + 34" text-anchor="middle" font-size="12" class="num" fill="#6f7d94">0.5</text>
      <text :x="FX(1)" :y="RY(2) + 34" text-anchor="middle" font-size="12" class="num" fill="#6f7d94">1 = as T0</text>
    </g>
    <g transform="translate(690,262)"><g class="cap2">
      <text font-size="20" class="t-ink t-serif">ChatGPT keeps the most facts; Dipper the fewest</text>
      <text y="26" font-size="14" fill="#aab5c7">Names kept: ChatGPT {{ v('chatgpt', 'entity_recall') }}%, Dipper {{ v('dipper', 'entity_recall') }}% · numbers: {{ v('chatgpt', 'number_recall') }}% vs {{ v('dipper', 'number_recall') }}%</text>
      <text y="48" font-size="14" fill="#aab5c7">Pegasus covers the most sentences but drops the names inside them</text>
      <text y="80" font-size="13" fill="#6f7d94">{{ warnRange }} of T3 rewrites trigger at least one content warning</text>
      <text y="98" font-size="13" fill="#6f7d94">(a lost name, a changed number or an uncovered sentence: heuristic flags)</text>
    </g></g>
    <text x="64" y="470" font-size="12" fill="#6f7d94">Retained scale: 1 = same as T0, 0 = like an unrelated original · all 7 datasets, 16,682 originals</text>
  </svg>
</template>
