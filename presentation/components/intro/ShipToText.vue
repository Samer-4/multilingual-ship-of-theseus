<script setup lang="ts">
// Slide 2: the hull's planks straighten into lines of text; then a real document is rewritten T0 -> T3.
// Words that survive from the line above physically move down into their new position; new words drop in.
// Colour follows the research's content-word retention rule exactly (classes computed and checked against
// pilot.metrics.lexical_scores in scripts/build_examples.py): ivory = a T0 content word still present (an original
// plank), paraphraser colour = a content word T0 did not have (a new plank), grey = stop word, ignored by the metric.
// Right column: content-word type retention against T0 (raw, unscaled), counted from the same classes.
import { computed, ref } from 'vue'
import { gsap } from 'gsap'
import { countTo, useStepTimeline } from '../../composables/useStepTimeline'
import { C, DATASET_LABEL, PARAPHRASERS } from '../../theme/tokens'
import { examples } from '../../data'

const root = ref<HTMLDivElement>()
const chain = examples.chain
const PC = PARAPHRASERS[chain.paraphraser as keyof typeof PARAPHRASERS]
const norm = (w: string) => w.toLowerCase().replace(/[^a-z0-9']/g, '')
const COLOR: Record<string, string> = { kept: C.ivory, new: PC.color, fn: C.ink3 }

const rows = computed(() => chain.stages.map((s: any, k: number) => ({
  stage: s.stage,
  words: s.tokens.map((t: any, i: number) => ({ w: t.w, i, cls: t.cls })),
  kept: s.kept.length,
  total: chain.ref_content.length,
  k,
})))

const ROW_TOP = (k: number) => 22 + k * 118
const plankGeom = (k: number) => ({ left: 330 + k * 34, top: 120 + k * 50, width: 620 - k * 68, height: 42 })

useStepTimeline(root, (tl) => {
  const el = root.value!
  const q = (s: string) => el.querySelectorAll(s)
  const pos = (w: HTMLElement) => {
    const row = w.closest('.row') as HTMLElement
    return { x: row.offsetLeft + w.offsetLeft, y: row.offsetTop + w.offsetTop }
  }
  // step 1: hull -> ruled lines, T0 appears
  tl.to(q('.sail'), { opacity: 0, y: -30, duration: 0.6 }, 's0')
  rows.value.forEach((_: any, k: number) => {
    tl.to(el.querySelector(`.plank-${k}`), {
      left: 150, top: ROW_TOP(k) + 92, width: 920, height: 2, borderRadius: 1, backgroundColor: C.rule,
      duration: 1.0, ease: 'power3.inOut',
    }, `s0+=${0.08 * k}`)
  })
  tl.to(q('.row-0 .label, .row-0 .keep'), { opacity: 1, duration: 0.4 }, '-=0.3')
  tl.to(q('.row-0 .wd'), { opacity: 1, y: 0, duration: 0.5, stagger: 0.03, ease: 'power2.out' }, '<')
  countTo(tl, el.querySelector('.row-0 .kn'), rows.value[0].kept, { at: '<', duration: 0.8 })
  tl.addLabel('s1')
  // steps 2-4: each rewrite
  for (let k = 1; k < rows.value.length; k++) {
    const prev = [...el.querySelectorAll<HTMLElement>(`.row-${k - 1} .wd`)]
    const used = new Set<number>()
    const cur = [...el.querySelectorAll<HTMLElement>(`.row-${k} .wd`)]
    tl.to(q(`.row-${k} .label, .row-${k} .keep`), { opacity: 1, duration: 0.4 }, `s${k}`)
    cur.forEach((w, i) => {
      const j = prev.findIndex((p, pi) => !used.has(pi) && norm(p.textContent!) === norm(w.textContent!))
      if (j >= 0) {
        used.add(j)
        const a = pos(prev[j])
        const b = pos(w)
        gsap.set(w, { x: a.x - b.x, y: a.y - b.y, scale: 1 })
        tl.to(w, { opacity: 1, duration: 0.01 }, `s${k}`)
        tl.to(w, { x: 0, y: 0, duration: 1.1, ease: 'power2.inOut' }, `s${k}+=${0.02 * i}`)
      }
      else {
        tl.to(w, { opacity: 1, y: 0, scale: 1, duration: 0.55, ease: 'back.out(2)' }, `s${k}+=${0.5 + 0.03 * i}`)
      }
    })
    countTo(tl, el.querySelector(`.row-${k} .kn`), rows.value[k].kept, { at: `s${k}+=0.4`, duration: 0.9 })
    tl.addLabel(`s${k + 1}`)
  }
}, {
  init: () => {
    const el = root.value!
    gsap.set(el.querySelectorAll('.wd'), { opacity: 0 })
    gsap.set(el.querySelectorAll('.wd.new'), { y: -18, scale: 0.85 })
    gsap.set(el.querySelectorAll('.row-0 .wd'), { y: 10 })
    gsap.set(el.querySelectorAll('.label, .keep'), { opacity: 0 })
    el.querySelectorAll('.kn').forEach((n) => { n.textContent = '0' })
  },
})
</script>

<template>
  <div ref="root" class="s2">
    <!-- the ship that becomes a page -->
    <div class="sail" />
    <div v-for="(r, k) in rows" :key="`p${k}`" :class="`plank plank-${k}`"
         :style="{ ...Object.fromEntries(Object.entries(plankGeom(k)).map(([a, b]) => [a, `${b}px`])), background: k % 2 ? C.newWood2 : C.oldWood }" />
    <!-- the four versions -->
    <div v-for="r in rows" :key="r.stage" :class="`row row-${r.k}`" :style="{ top: `${ROW_TOP(r.k)}px` }">
      <span class="label mono">{{ r.stage }}</span>
      <span class="txt serif">
        <span v-for="w in r.words" :key="w.i" class="wd" :class="[w.cls, { new: w.cls === 'new' }]" :style="{ color: COLOR[w.cls] }">{{ w.w }}</span>
      </span>
    </div>
    <div v-for="r in rows" :key="`k${r.stage}`" :class="`row-${r.k}`">
      <div class="keep" :style="{ top: `${ROW_TOP(r.k) + 4}px` }">
        <span class="kn num serif">0</span><span class="kd">/{{ r.total }}</span>
        <div class="kl">content words of T0</div>
      </div>
    </div>
    <div class="caption">
      <span class="lg"><i :style="{ background: C.ivory }" />T0 content word, still there</span>
      <span class="lg"><i :style="{ background: PC.color }" />new content word</span>
      <span class="lg"><i :style="{ background: C.ink3 }" />stop word (not counted)</span>
      <span class="src">A real example: one {{ DATASET_LABEL[chain.dataset] ?? chain.dataset }} article ({{ chain.source }} original),
        rewritten three times by {{ PC.label }}. First sentence of each version.</span>
    </div>
  </div>
</template>

<style scoped>
.s2 { position: absolute; inset: 0; }
.plank { position: absolute; border-radius: 4px 4px 22px 22px; }
.sail {
  position: absolute; left: 560px; top: -6px; width: 180px; height: 116px; background: var(--ivory); opacity: 0.9;
  clip-path: polygon(50% 0, 100% 100%, 0 100%);
}
.row { position: absolute; left: 64px; width: 1010px; }
.label { position: absolute; left: 0; top: 6px; font-size: 18px; color: var(--ink3); }
.txt { position: absolute; left: 86px; width: 920px; font-size: 27px; line-height: 1.32; }
.wd { display: inline-block; margin-right: 0.27em; will-change: transform; }
.keep { position: absolute; left: 1100px; width: 150px; color: var(--ink2); }
.kn { font-size: 34px; color: var(--ink); }
.kd { font-size: 18px; color: var(--ink3); margin-left: 2px; }
.kl { font-size: 12px; color: var(--ink3); letter-spacing: 0.04em; }
.caption { position: absolute; left: 150px; bottom: 6px; width: 1080px; font-size: 14px; color: var(--ink3); display: flex; gap: 22px; align-items: center; }
.lg { display: inline-flex; align-items: center; gap: 7px; color: var(--ink2); white-space: nowrap; }
.lg i { display: inline-block; width: 11px; height: 11px; border-radius: 2px; }
.src { margin-left: auto; text-align: right; }
.wd.fn { font-weight: 400; }
</style>
