<script setup lang="ts">
// Slide 8: how a text becomes features for the RQ2 classifiers (pilot.attribution.make_model): char_wb 2-5-grams
// (headline) and word 1-2-grams, both TF-IDF; 187 stylometric rates; a 4-feature length-only control. Each
// representation trains its OWN logistic regression. The stylometric count is the real column list (pca_rq3.json).
import { ref } from 'vue'
import { gsap } from 'gsap'
import { useStepTimeline } from '../../composables/useStepTimeline'
import { pca } from '../../data'

const root = ref<HTMLDivElement>()
// char_wb n-grams of one word (sklearn pads each word with one space on both sides)
const WORD = 'ship'
const padded = ` ${WORD} `
const charRows = [2, 3, 4, 5].map(n => ({ n, grams: Array.from({ length: padded.length - n + 1 }, (_, i) => padded.slice(i, i + n)) }))
const show = (g: string) => g.replace(/ /g, '␣')
const nFeat = pca.matrix_sample.families.length
const reps = [
  { name: 'Character n-grams', dim: 'up to 200,000', note: 'headline model', w: 300, head: true },
  { name: 'Word n-grams', dim: '1–2 words', note: 'TF-IDF', w: 220 },
  { name: 'Style rates', dim: `${nFeat} features`, note: 'punctuation, function words, POS…', w: 130 },
  { name: 'Length only', dim: '4 features', note: 'control', w: 30 },
]

useStepTimeline(root, (tl) => {
  const q = (s: string) => root.value!.querySelectorAll(s)
  charRows.forEach((r, i) => tl.to(q(`.cr-${r.n} .chip`), { opacity: 1, y: 0, duration: 0.3, stagger: 0.07 }, `s0+=${i * 0.3}`))
  tl.to(q('.cap'), { opacity: 1, y: 0, duration: 0.5 }, 's0+=1.2')
  tl.addLabel('s1')
  tl.to(q('.rep'), { opacity: 1, y: 0, duration: 0.5, stagger: 0.12 }, 's1')
  tl.to(q('.slab'), { scaleX: 1, duration: 0.6, stagger: 0.12, ease: 'power3.out' }, 's1+=0.2')
  tl.to(q('.rarrow'), { opacity: 1, duration: 0.5 }, 's1+=0.8')
  tl.addLabel('s2')
}, {
  init: () => {
    const q = (s: string) => root.value!.querySelectorAll(s)
    gsap.set(q('.chip, .cap, .rep'), { opacity: 0, y: 8 })
    gsap.set(q('.rarrow'), { opacity: 0 })
    gsap.set(q('.slab'), { scaleX: 0, transformOrigin: '0% 50%' })
  },
})
</script>

<template>
  <div ref="root" class="fm">
    <div class="blk" style="left:64px;top:0">
      <div class="hd">Character n-grams of “{{ WORD }}”</div>
      <div v-for="r in charRows" :key="r.n" class="row" :class="`cr-${r.n}`"><span class="n mono">{{ r.n }}</span><span v-for="g in r.grams" :key="g" class="chip mono">{{ show(g) }}</span></div>
    </div>
    <div class="cap" style="left:560px;top:40px">
      <div class="big">Small pieces of words capture spelling, morphology and punctuation habits.</div>
      <div class="sub">Each piece is weighted by how distinctive it is for a text (TF-IDF).</div>
    </div>
    <div class="reps" style="left:64px;top:260px">
      <div v-for="r in reps" :key="r.name" class="rep" :class="{ head: r.head }">
        <div class="slab" :style="{ width: `${r.w}px` }" />
        <div class="rn">{{ r.name }}</div>
        <div class="rnote">{{ r.dim }} · {{ r.note }}</div>
      </div>
    </div>
    <div class="rarrow" style="left:64px;top:400px">Four representations, each with its own logistic regression. Text length alone is the control.</div>
  </div>
</template>

<style scoped>
.fm { position: absolute; inset: 0; font-size: 16px; color: var(--ink2); }
.blk, .cap, .reps, .rarrow { position: absolute; }
.hd { font-size: 15px; color: var(--ink); margin-bottom: 10px; }
.row { display: flex; gap: 6px; align-items: center; height: 38px; }
.n { width: 22px; color: var(--ink3); font-size: 13px; }
.chip { border: 1px solid var(--rule); border-radius: 4px; padding: 4px 9px; font-size: 17px; color: var(--ink); white-space: pre; }
.cap { width: 640px; }
.big { font-size: 24px; line-height: 1.3; color: var(--ink); font-family: var(--serif); }
.sub { font-size: 16px; color: var(--ink2); margin-top: 10px; }
.reps { display: flex; gap: 40px; align-items: flex-end; }
.rep { font-size: 16px; }
.slab { height: 40px; background: repeating-linear-gradient(90deg, rgba(143,184,222,0.5) 0 3px, transparent 3px 6px); border: 1px solid var(--sky); border-radius: 2px; margin-bottom: 8px; }
.rep.head .slab { background: repeating-linear-gradient(90deg, rgba(242,193,78,0.55) 0 3px, transparent 3px 6px); border-color: var(--gold); }
.rn { color: var(--ink); }
.rep.head .rn { color: var(--gold); }
.rnote { font-size: 13px; color: var(--ink3); }
.rarrow { font-size: 18px; color: var(--ink); }
</style>
