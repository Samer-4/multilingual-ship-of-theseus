<script setup lang="ts">
// Supplementary: every RQ1 metric at T3 on one retained axis (all 7 datasets). Rows and order are props.
import { ref } from 'vue'
import { gsap } from 'gsap'
import { useStepTimeline } from '../../composables/useStepTimeline'
import { C, markerPath, PARA_ORDER, PARAPHRASERS } from '../../theme/tokens'
import { rq1Curve } from '../../data'
import { linear } from '../../utils/chart'

const props = withDefaults(defineProps<{ rows?: { key: string; label: string; group: string }[] }>(), {
  rows: () => [
    { key: 'bleu', label: 'BLEU', group: 'lexical' },
    { key: 'rougeL', label: 'ROUGE-L', group: 'lexical' },
    { key: 'chrf', label: 'chrF', group: 'lexical' },
    { key: 'word_retention', label: 'content-word retention', group: 'lexical' },
    { key: 'bertscore_f1_rescaled', label: 'BERTScore F1 (rescaled)', group: 'semantic' },
    { key: 'mpnet_cosine', label: 'MPNet cosine', group: 'semantic' },
    { key: 'e5_cosine', label: 'E5 cosine', group: 'semantic' },
    { key: 'style', label: 'combined style', group: 'style' },
    { key: 'entity_recall', label: 'entity recall', group: 'information' },
    { key: 'number_recall', label: 'number recall', group: 'information' },
    { key: 'sent_coverage', label: 'sentence coverage', group: 'information' },
  ],
})
const root = ref<SVGSVGElement>()
const SX = linear([0, 1], [400, 1060])
const RY = (i: number) => 30 + i * 40
const data = props.rows.map(r => ({ ...r, pts: PARA_ORDER.map(p => ({ p, d: rq1Curve(r.key, p).find(x => x.round === 3)! })) }))

useStepTimeline(root, (tl) => {
  const q = (s: string) => root.value!.querySelectorAll(s)
  tl.to(q('.dot'), { opacity: 1, scale: 1, duration: 0.4, stagger: 0.012, ease: 'back.out(2)' }, 's0')
  tl.addLabel('s1')
}, {
  init: () => gsap.set(root.value!.querySelectorAll('.dot'), { opacity: 0, scale: 0.2, transformOrigin: '50% 50%' }),
})
</script>

<template>
  <svg ref="root" viewBox="0 0 1280 544" width="100%" height="100%">
    <line v-for="v in [0, 0.25, 0.5, 0.75, 1]" :key="v" :x1="SX(v)" :x2="SX(v)" :y1="RY(0) - 16" :y2="RY(data.length - 1) + 16" :stroke="C.grid" />
    <text v-for="v in [0, 0.5, 1]" :key="`t${v}`" :x="SX(v)" :y="RY(data.length - 1) + 34" text-anchor="middle" font-size="12" class="num">{{ v }}</text>
    <g v-for="(r, i) in data" :key="r.key">
      <text x="300" :y="RY(i) + 5" text-anchor="end" font-size="15" class="t-ink">{{ r.label }}</text>
      <text x="64" :y="RY(i) + 5" font-size="12" fill="#6f7d94">{{ i === 0 || data[i - 1].group !== r.group ? r.group : '' }}</text>
      <line :x1="SX(Math.min(...r.pts.map(p => p.d.mean)))" :x2="SX(Math.max(...r.pts.map(p => p.d.mean)))" :y1="RY(i)" :y2="RY(i)" :stroke="C.ink3" stroke-width="2" />
      <g v-for="pt in r.pts" :key="pt.p" :transform="`translate(${SX(pt.d.mean)},${RY(i)})`">
        <path class="dot" :d="markerPath(PARAPHRASERS[pt.p].marker, 6)" :fill="PARAPHRASERS[pt.p].color" :stroke="C.bg" stroke-width="1.4">
          <title>{{ PARAPHRASERS[pt.p].label }} · {{ r.label }} T3: {{ pt.d.mean.toFixed(3) }} [{{ pt.d.lo.toFixed(3) }}, {{ pt.d.hi.toFixed(3) }}] n={{ pt.d.n }}</title>
        </path>
      </g>
      <text x="1080" :y="RY(i) + 5" font-size="12" fill="#6f7d94" class="num">{{ Math.min(...r.pts.map(p => p.d.mean)).toFixed(2) }}–{{ Math.max(...r.pts.map(p => p.d.mean)).toFixed(2) }}</text>
    </g>
  </svg>
</template>
