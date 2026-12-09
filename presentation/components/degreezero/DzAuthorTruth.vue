<script setup lang="ts">
// Identity vs truth. x = author signal kept (7-author LR on 500 MFW, share of the original's above-chance
// accuracy), y = sentences contradicted. Step 1: the eight cells + ChatGPT. Step 2: the two counter-examples.
// Step 3: the within-text correlations, which hold the pivot (or text) fixed.
// paraphraseRef (added for the combined team deck): the combined deck keeps the two pathways separate and passes
// :paraphrase-ref="false" to hide the corpus-paraphrase reference; the default (true) leaves the standalone deck as built.
import { ref } from 'vue'
import { gsap } from 'gsap'
import { useStepTimeline } from '../../composables/useStepTimeline'
import { C, markerPath } from '../../theme/tokens'
import { linear } from '../../utils/chart'
import { cell, dz, pct, PIVOT_STYLE, REF_COLOR, SHORT, TRANSLATORS } from './dz'

const props = withDefaults(defineProps<{ paraphraseRef?: boolean }>(), { paraphraseRef: true })
const root = ref<SVGSVGElement>()
const X = linear([0.3, 0.85], [120, 760])
const Y = linear([0, 0.32], [500, 60])
const A = dz.author_truth
const W = dz.within_text
const pts = (['es', 'zh'] as const).flatMap(p => TRANSLATORS.map(t => ({ key: cell(t, p), t, p })))
const LABEL_DY: Record<string, [number, number]> = {
  'Qwen3-4B·es': [-12, 22], 'Gemma3-4B·es': [10, -12], 'Phi4-mini·es': [-12, -12], 'NLLB-600M·es': [12, 5],
  'Qwen3-4B·zh': [12, 5], 'Gemma3-4B·zh': [12, 5], 'Phi4-mini·zh': [12, 5], 'NLLB-600M·zh': [12, 5],
}
const anchor = (k: string) => (LABEL_DY[k][0] < 0 ? 'end' : 'start')
const xt = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
const yt = [0, 0.1, 0.2, 0.3]

useStepTimeline(root, (tl) => {
  const q = (s: string) => root.value!.querySelectorAll(s)
  tl.to(q('.pt'), { opacity: 1, scale: 1, duration: 0.5, stagger: 0.05, ease: 'back.out(2)' })
  tl.addLabel('s1')
  tl.to(q('.pt:not(.hot)'), { opacity: 0.3, duration: 0.4 })
  tl.to(q('.call'), { opacity: 1, duration: 0.4 }, '<')
  tl.addLabel('s2')
  tl.to(q('.pt'), { opacity: 1, duration: 0.3 })
  tl.to(q('.call'), { opacity: 0, duration: 0.3 }, '<')
  tl.to(q('.within'), { opacity: 1, y: 0, duration: 0.5 }, '<')
  tl.addLabel('s3')
}, {
  init: () => {
    gsap.set(root.value!.querySelectorAll('.pt'), { opacity: 0, scale: 0.6, transformOrigin: '50% 50%' })
    gsap.set(root.value!.querySelectorAll('.call'), { opacity: 0 })
    gsap.set(root.value!.querySelectorAll('.within'), { opacity: 0, y: 8 })
  },
})
</script>

<template>
  <svg ref="root" viewBox="0 0 1280 544" width="100%" height="100%">
    <g class="axis">
      <line v-for="t in xt" :key="`x${t}`" class="gridline" :x1="X(t)" :x2="X(t)" :y1="Y(0)" :y2="Y(0.32)" />
      <line v-for="t in yt" :key="`y${t}`" class="gridline" :x1="X(0.3)" :x2="X(0.85)" :y1="Y(t)" :y2="Y(t)" />
      <text v-for="t in xt" :key="`xl${t}`" :x="X(t)" :y="Y(0) + 20" text-anchor="middle" font-size="12.5" class="num t-ink3">{{ pct(t) }}</text>
      <text v-for="t in yt" :key="`yl${t}`" :x="X(0.3) - 10" :y="Y(t) + 4" text-anchor="end" font-size="12.5" class="num t-ink3">{{ pct(t) }}</text>
    </g>
    <text :x="X(0.85)" :y="Y(0) + 42" text-anchor="end" font-size="14" class="t-ink">author signal kept →</text>
    <text :x="X(0.3)" y="40" font-size="14" class="t-ink">↑ sentences contradicted</text>

    <g v-for="pt in pts" :key="pt.key" class="pt" :class="{ hot: pt.key === 'NLLB-600M·es' || pt.key === 'Qwen3-4B·zh' }">
      <path :d="markerPath(PIVOT_STYLE[pt.p].marker, 8)" :transform="`translate(${X(A[pt.key].kept)},${Y(A[pt.key].contradicted)})`" :fill="PIVOT_STYLE[pt.p].color" />
      <text :x="X(A[pt.key].kept) + LABEL_DY[pt.key][0]" :y="Y(A[pt.key].contradicted) + LABEL_DY[pt.key][1]" :text-anchor="anchor(pt.key)"
        font-size="13" class="t-ink halo">{{ SHORT[pt.t] }}</text>
    </g>
    <g v-if="paraphraseRef" class="pt">
      <circle :cx="X(A['ChatGPT×1'].kept)" :cy="Y(A['ChatGPT×1'].contradicted)" r="7" :fill="REF_COLOR" />
      <text :x="X(A['ChatGPT×1'].kept) + 12" :y="Y(A['ChatGPT×1'].contradicted) - 8" font-size="13" :fill="REF_COLOR" class="halo">ChatGPT ×1</text>
    </g>
    <g :transform="`translate(${X(0.62)},40)`">
      <path :d="markerPath('circle', 6)" transform="translate(0,0)" :fill="PIVOT_STYLE.es.color" /><text x="12" y="5" font-size="13">via Spanish</text>
      <path :d="markerPath('square', 6)" transform="translate(110,0)" :fill="PIVOT_STYLE.zh.color" /><text x="122" y="5" font-size="13">via Chinese</text>
    </g>

    <g class="call">
      <text x="820" y="110" font-size="16" class="t-ink">NLLB · es keeps the most author</text>
      <text x="820" y="132" font-size="15" class="num">{{ pct(A['NLLB-600M·es'].kept) }} kept, yet {{ pct(A['NLLB-600M·es'].contradicted, 1) }} contradicted</text>
      <text x="820" y="154" font-size="15" class="num">vs Qwen · es {{ pct(A['Qwen3-4B·es'].contradicted, 1) }}</text>
      <text x="820" y="222" font-size="16" class="t-ink">Qwen · zh erases the author most</text>
      <text x="820" y="244" font-size="15" class="num">{{ pct(A['Qwen3-4B·zh'].kept) }} kept, and the least contradicted</text>
      <text x="820" y="266" font-size="15" class="num">Chinese cell ({{ pct(A['Qwen3-4B·zh'].contradicted, 1) }})</text>
    </g>
    <g class="within">
      <text x="820" y="100" font-size="16" class="t-ink">Within each text, across its round trips:</text>
      <text x="820" y="128" font-size="14">correlation with contradicted sentences</text>
      <text x="820" y="176" font-size="15" class="t-ink">author signal kept</text>
      <text x="1200" y="176" text-anchor="end" font-size="26" class="num t-serif" :fill="C.gold">r = {{ W.all.toFixed(2) }}</text>
      <text x="820" y="200" font-size="13" class="t-ink3 num">within Spanish {{ W.es.toFixed(2) }} · within Chinese {{ W.zh.toFixed(2) }}</text>
      <text x="820" y="250" font-size="15" class="t-ink">content deviation (e5)</text>
      <text x="1200" y="250" text-anchor="end" font-size="26" class="num t-serif t-ink">r = {{ W.content_all.toFixed(2) }}</text>
      <text x="820" y="320" font-size="15" class="t-ink">Keeping the author does not keep the truth.</text>
      <text x="820" y="342" font-size="15">Losing the author is not where a text fails.</text>
    </g>
  </svg>
</template>
