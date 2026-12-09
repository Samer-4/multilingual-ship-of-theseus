<script setup lang="ts">
// What happens to an original name (600-text sample, sentences whose original contains a name).
// Step 1: fate shares by pivot. Step 2: how often each fate is contradicted.
// Step 3: the proper name's double bind (Derrida, "Des Tours de Babel"): the two pivots fail it in opposite
// directions. Step 4: "there is no purely proper name" (Of Grammatology): the worst substitutions keep the class
// and change the bearer. Examples from Shushruth/results/examples/curated_examples.md.
import { ref } from 'vue'
import { gsap } from 'gsap'
import { useStepTimeline } from '../../composables/useStepTimeline'
import { C } from '../../theme/tokens'
import { linear } from '../../utils/chart'
import { dz, pct, PIVOT_STYLE } from './dz'

const root = ref<SVGSVGElement>()
const FATES = [
  { k: 'kept', label: 'kept', eg: '' },
  { k: 'substituted', label: 'substituted', eg: 'Belfast → “Benford”' },
  { k: 'generalised', label: 'generalised', eg: 'IAEA → “the agency”' },
  { k: 'dropped', label: 'dropped', eg: '' },
  { k: 'added', label: 'added', eg: '' },
] as const
const S = linear([0, 0.8], [250, 560])
const K = linear([0, 0.6], [640, 860])
const Y = (i: number) => 74 + i * 66
const N = dz.names
// original → pivot text (S1, from Shushruth/data/grid_generations.jsonl, cond F) → round trip (T1, cond B)
const SOUND = [
  { o: 'Lisa Walker', s: '丽莎·沃克', r: 'Lisa Wook', c: 'Gemma · zh' },
  { o: 'Portsmouth', s: '朴茨茅斯', r: 'Plymouth', c: 'Gemma · zh' },
  { o: 'Faye Brookes', s: '法伊·布罗克斯', r: 'Faye Brock', c: 'Phi-4-mini · zh' },
]
const COMMON = [
  { o: 'The Seagull', s: 'La gaviota', r: 'The Gauntlet', c: 'NLLB · es' },
  { o: 'Ponte Milvio', s: 'Ponte Milvio', r: 'the Milvian Bridge', c: 'NLLB · es' },
]
const CLASS = [
  { o: 'Corbyn', s: '柯林汉姆', note: ' (invented)', r: 'Starmer', cls: 'a Labour leader', c: 'Gemma · zh', p: 'zh', leg: 'going out' },
  { o: 'Thabane', s: '托马斯·塔班', note: '', r: 'Tshisekedi', cls: 'an African head of government', c: 'Phi-4-mini · zh', p: 'zh', leg: 'coming back' },
  { o: 'Spurs', s: 'el Real Madrid', note: '', r: 'Real Madrid', cls: 'a football club', c: 'Phi-4-mini · es', p: 'es', leg: 'going out' },
  { o: 'Cape Horn', s: 'Cabo Frio', note: '', r: 'Cabo Frio', cls: 'a cape', c: 'Gemma · es', p: 'es', leg: 'going out' },
] as const

useStepTimeline(root, (tl) => {
  const q = (s: string) => root.value!.querySelectorAll(s)
  tl.to(q('.share'), { scaleX: 1, duration: 0.7, stagger: 0.04, ease: 'power2.out' })
  tl.to(q('.share-l'), { opacity: 1, duration: 0.3 }, '<0.3')
  tl.addLabel('s1')
  tl.to(q('.contra'), { scaleX: 1, duration: 0.7, stagger: 0.04, ease: 'power2.out' })
  tl.to(q('.contra-l'), { opacity: 1, duration: 0.3 }, '<0.3')
  tl.addLabel('s2')
  tl.to(q('.ex'), { opacity: 1, x: 0, duration: 0.5, stagger: 0.12 })
  tl.addLabel('s3')
  tl.to(q('.ex'), { opacity: 0, duration: 0.3 })
  tl.to(q('.prop'), { opacity: 1, x: 0, duration: 0.5, stagger: 0.1 }, '>-0.05')
  tl.addLabel('s4')
}, {
  init: () => {
    gsap.set(root.value!.querySelectorAll('.share, .contra'), { scaleX: 0, transformOrigin: '0% 50%' })
    gsap.set(root.value!.querySelectorAll('.share-l, .contra-l'), { opacity: 0 })
    gsap.set(root.value!.querySelectorAll('.ex, .prop'), { opacity: 0, x: 12 })
  },
})
</script>

<template>
  <svg ref="root" viewBox="0 0 1280 544" width="100%" height="100%">
    <text x="250" y="30" font-size="14" class="t-ink">share of named sentences</text>
    <text x="640" y="30" font-size="14" class="t-ink contra-l">of those, contradicted</text>
    <g transform="translate(250,44)">
      <rect width="12" height="12" rx="2" :fill="PIVOT_STYLE.es.color" /><text x="18" y="11" font-size="13">Spanish</text>
      <rect x="96" width="12" height="12" rx="2" :fill="PIVOT_STYLE.zh.color" /><text x="114" y="11" font-size="13">Chinese</text>
    </g>
    <g v-for="(f, i) in FATES" :key="f.k">
      <text x="230" :y="Y(i) + 18" text-anchor="end" font-size="16" class="t-ink">{{ f.label }}</text>
      <text v-if="f.eg" x="230" :y="Y(i) + 38" text-anchor="end" font-size="12" class="t-ink3">{{ f.eg }}</text>
      <template v-for="(p, j) in (['es', 'zh'] as const)" :key="p">
        <rect class="share" :x="S(0)" :y="Y(i) + j * 20" :width="Math.max(2, S(N[p][f.k].share) - S(0))" height="16" rx="2" :fill="PIVOT_STYLE[p].color" />
        <text class="share-l num" :x="S(N[p][f.k].share) + 6" :y="Y(i) + j * 20 + 13" font-size="13" fill="#eef1f6">{{ pct(N[p][f.k].share) }}</text>
        <rect class="contra" :x="K(0)" :y="Y(i) + j * 20" :width="Math.max(2, K(N[p][f.k].contradicted) - K(0))" height="16" rx="2"
          :fill="PIVOT_STYLE[p].color" :fill-opacity="f.k === 'substituted' ? 1 : 0.45" />
        <text class="contra-l num" :x="K(N[p][f.k].contradicted) + 6" :y="Y(i) + j * 20 + 13" font-size="13"
          :fill="f.k === 'substituted' && p === 'zh' ? C.gold : '#aab5c7'">{{ pct(N[p][f.k].contradicted) }}</text>
      </template>
    </g>
    <!-- step 3: for a name, translation is necessary and impossible (after Derrida) -->
    <g transform="translate(930,70)">
      <g class="ex">
        <text font-size="16" class="t-serif t-ink">Translation is necessary</text>
        <text y="20" font-size="16" class="t-serif t-ink">and impossible</text>
        <text y="38" font-size="12" class="t-ink3">after Derrida, “Des Tours de Babel” (paraphrase)</text>
      </g>
      <g class="ex" transform="translate(0,66)">
        <text font-size="13.5" :fill="PIVOT_STYLE.zh.color">via Chinese · the name crosses as sound</text>
        <g v-for="(e, j) in SOUND" :key="e.o" :transform="`translate(0,${24 + j * 40})`">
          <text font-size="14"><tspan :fill="C.ivory">{{ e.o }}</tspan><tspan class="t-ink3"> → </tspan><tspan :fill="PIVOT_STYLE.zh.color">{{ e.s }}</tspan></text>
          <text y="18" font-size="14"><tspan :fill="C.gold">→ {{ e.r }}</tspan><tspan class="t-ink3" font-size="11.5" dx="8">{{ e.c }}</tspan></text>
        </g>
        <text y="146" font-size="12" class="t-ink3">every pivot held the right name;</text>
        <text y="162" font-size="12" class="t-ink3">the way back re-guessed the spelling</text>
      </g>
      <g class="ex" transform="translate(0,262)">
        <text font-size="13.5" :fill="PIVOT_STYLE.es.color">via Spanish · translated as common words</text>
        <g v-for="(e, j) in COMMON" :key="e.o" :transform="`translate(0,${24 + j * 40})`">
          <text font-size="14"><tspan :fill="C.ivory">{{ e.o }}</tspan><tspan class="t-ink3"> → </tspan><tspan :fill="PIVOT_STYLE.es.color">{{ e.s }}</tspan></text>
          <text y="18" font-size="14"><tspan :fill="C.gold">→ {{ e.r }}</tspan><tspan class="t-ink3" font-size="11.5" dx="8">{{ e.c }}</tspan></text>
        </g>
        <text y="106" font-size="12" class="t-ink3">the pivot kept the title or place;</text>
        <text y="122" font-size="12" class="t-ink3">the way back read it as ordinary words</text>
      </g>
    </g>
    <!-- step 4: no purely proper name: the class is kept, the bearer changes -->
    <g transform="translate(930,70)">
      <g class="prop">
        <text font-size="16" class="t-serif t-ink">No name is purely proper</text>
        <text y="20" font-size="12" class="t-ink3">after Derrida, Of Grammatology (paraphrase): a name</text>
        <text y="36" font-size="12" class="t-ink3">works only inside a system of classes and differences</text>
      </g>
      <g class="prop" transform="translate(0,66)">
        <text font-size="12.5" class="t-ink3">CLASS KEPT, BEARER CHANGED</text>
        <g v-for="(e, j) in CLASS" :key="e.o" :transform="`translate(0,${24 + j * 54})`">
          <text font-size="14"><tspan :fill="C.ivory">{{ e.o }}</tspan><tspan class="t-ink3"> → </tspan><tspan :fill="PIVOT_STYLE[e.p].color">{{ e.s }}</tspan><tspan class="t-ink3" font-size="12">{{ e.note }}</tspan></text>
          <text y="18" font-size="14"><tspan :fill="C.gold">→ {{ e.r }}</tspan><tspan class="t-ink3" font-size="11.5" dx="8">broke {{ e.leg }}</tspan></text>
          <text y="34" font-size="11.5" class="t-ink3">{{ e.cls }} · {{ e.c }}</text>
        </g>
      </g>
      <g class="prop" transform="translate(0,318)">
        <text font-size="14" :fill="C.gold">The model knows the slot better than its holder.</text>
        <text y="22" font-size="14" class="t-ink num">Via Chinese, substituted names are contradicted</text>
        <text y="42" font-size="14" class="t-ink num">{{ pct(N.zh.substituted.contradicted) }} of the time; generalised ones {{ pct(N.zh.generalised.contradicted) }}.</text>
      </g>
    </g>
  </svg>
</template>
