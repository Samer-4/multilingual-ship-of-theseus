<script setup lang="ts">
// The design: one round trip T0 → S1 → T1 (step 1), run in every cell of 4 translators × 2 pivots,
// with the corpus paraphrasers as the reference scale (step 2).
// paraphraseRef (added for the combined team deck): the combined deck keeps the two pathways separate and passes
// :paraphrase-ref="false" to hide the corpus-paraphrase reference; the default (true) leaves the standalone deck as built.
import { ref } from 'vue'
import { gsap } from 'gsap'
import { useStepTimeline } from '../../composables/useStepTimeline'
import { C, markerPath } from '../../theme/tokens'
import { dz, PIVOT_STYLE, REF_COLOR, SHORT, TRANSLATORS } from './dz'

const props = withDefaults(defineProps<{ paraphraseRef?: boolean }>(), { paraphraseRef: true })
const root = ref<SVGSVGElement>()
const COLX = { es: 760, zh: 1010 }
const rowY = (i: number) => 196 + i * 62

useStepTimeline(root, (tl) => {
  const q = (s: string) => root.value!.querySelectorAll(s)
  tl.to(q('.trip'), { opacity: 1, y: 0, duration: 0.6, stagger: 0.15 })
  tl.addLabel('s1')
  tl.to(q('.trip-dim'), { opacity: 0.35, duration: 0.4 })
  tl.to(q('.grid-el'), { opacity: 1, duration: 0.5, stagger: 0.04 }, '<')
  tl.addLabel('s2')
}, {
  init: () => {
    gsap.set(root.value!.querySelectorAll('.trip'), { opacity: 0, y: 8 })
    gsap.set(root.value!.querySelectorAll('.grid-el'), { opacity: 0 })
  },
})
</script>

<template>
  <svg ref="root" viewBox="0 0 1280 544" width="100%" height="100%">
    <!-- the round trip -->
    <g class="trip-dim">
      <g class="trip">
        <rect x="64" y="70" width="150" height="70" rx="8" :fill="C.bg2" :stroke="C.ivory" />
        <text x="139" y="102" text-anchor="middle" font-size="22" class="t-serif" :fill="C.ivory">T0</text>
        <text x="139" y="126" text-anchor="middle" font-size="13">English original</text>
      </g>
      <g class="trip">
        <line x1="222" x2="300" y1="105" y2="105" :stroke="C.rule" stroke-width="2" marker-end="url(#dz-arr)" />
        <text x="261" y="94" text-anchor="middle" font-size="12" class="t-ink3">forward</text>
        <rect x="308" y="70" width="150" height="70" rx="8" :fill="C.bg2" :stroke="C.sky" />
        <text x="383" y="102" text-anchor="middle" font-size="22" class="t-serif t-ink">S1</text>
        <text x="383" y="126" text-anchor="middle" font-size="13">Spanish or Chinese</text>
      </g>
      <g class="trip">
        <line x1="466" x2="544" y1="105" y2="105" :stroke="C.rule" stroke-width="2" marker-end="url(#dz-arr)" />
        <text x="505" y="94" text-anchor="middle" font-size="12" class="t-ink3">back</text>
        <rect x="552" y="70" width="150" height="70" rx="8" :fill="C.bg2" :stroke="C.gold" />
        <text x="627" y="102" text-anchor="middle" font-size="22" class="t-serif" :fill="C.gold">T1</text>
        <text x="627" y="126" text-anchor="middle" font-size="13">English again</text>
      </g>
    </g>
    <defs>
      <marker id="dz-arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">
        <path d="M0,0L10,5L0,10Z" :fill="C.rule" />
      </marker>
    </defs>
    <g class="trip">
      <text x="64" y="186" font-size="15" class="t-ink">{{ dz.n_items.toLocaleString() }} XSum news texts</text>
      <text x="64" y="208" font-size="13.5">7 authors: Human + 6 LLMs (ChatGPT, PaLM2, LLaMA,</text>
      <text x="64" y="226" font-size="13.5">GLM, BLOOM, GPT-NeoX) · Tripto et al. corpus</text>
      <text x="64" y="262" font-size="13.5">One free round trip per cell, greedy decoding</text>
      <text x="64" y="280" font-size="13.5">Classifiers trained on originals only;</text>
      <text x="64" y="298" font-size="13.5">they never see a round trip</text>
    </g>

    <!-- the grid -->
    <g class="grid-el">
      <text :x="COLX.es" y="150" text-anchor="middle" font-size="16" :fill="PIVOT_STYLE.es.color">Spanish pivot</text>
      <text :x="COLX.es" y="170" text-anchor="middle" font-size="12.5" class="t-ink3">close to English</text>
      <text :x="COLX.zh" y="150" text-anchor="middle" font-size="16" :fill="PIVOT_STYLE.zh.color">Chinese pivot</text>
      <text :x="COLX.zh" y="170" text-anchor="middle" font-size="12.5" class="t-ink3">distant script and syntax</text>
    </g>
    <g v-for="(t, i) in TRANSLATORS" :key="t" class="grid-el">
      <text x="640" :y="rowY(i) + 18" text-anchor="end" font-size="16" class="t-ink">{{ SHORT[t] }}</text>
      <text x="640" :y="rowY(i) + 36" text-anchor="end" font-size="12" class="t-ink3">{{ t === 'NLLB-600M' ? 'dedicated MT · per sentence' : '4B-class LLM · whole text' }}</text>
      <g v-for="p in (['es', 'zh'] as const)" :key="p">
        <rect :x="COLX[p] - 100" :y="rowY(i)" width="200" height="48" rx="6" :fill="C.bg2" :stroke="C.grid" />
        <path :d="markerPath(PIVOT_STYLE[p].marker, 6)" :transform="`translate(${COLX[p] - 76},${rowY(i) + 24})`" :fill="PIVOT_STYLE[p].color" />
        <text :x="COLX[p] - 60" :y="rowY(i) + 29" font-size="14" class="t-ink num">{{ dz.n_items.toLocaleString() }} round trips</text>
      </g>
    </g>
    <g class="grid-el">
      <template v-if="paraphraseRef">
        <line x1="660" x2="1110" y1="452" y2="452" :stroke="C.rule" />
        <circle cx="672" cy="482" r="6" :fill="REF_COLOR" />
        <text x="688" y="487" font-size="14" class="t-ink">Reference rewriters on the same texts:</text>
        <text x="688" y="507" font-size="13.5">ChatGPT, PaLM2, Dipper, Pegasus paraphrases, ×1 to ×3</text>
      </template>
      <text x="1230" y="300" text-anchor="end" font-size="13" class="t-ink3" transform="rotate(90 1230 300)">8 cells · 24,376 round trips</text>
    </g>
  </svg>
</template>
