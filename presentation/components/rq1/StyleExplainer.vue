<script setup lang="ts">
// Slide 19: style. A real spaCy parse of one toy sentence shows what is measured (POS tags, punctuation, function
// words, character n-grams); then the ACTUAL ChatGPT T3 result: the 5 family scores on the retained scale and the
// combined style score, their mean (results.json <- Sam/results/sot_analysis/style_components_T3.csv).
import { ref } from 'vue'
import { gsap } from 'gsap'
import { useStepTimeline } from '../../composables/useStepTimeline'
import { C, PARAPHRASERS } from '../../theme/tokens'
import { examples, results, rq1Curve } from '../../data'

const root = ref<SVGSVGElement>()
const parse = examples.parse
const toks: { i: number; text: string; pos: string; punct: boolean }[] = parse.tokens
const fw = new Set<string>(parse.function_words)

const CW = 13
const widths = toks.map(t => Math.max(34, t.text.length * CW + 24))
const total = widths.reduce((a, b) => a + b, 0) + (toks.length - 1) * 10
const xs: number[] = []
let acc = (1280 - total) / 2
widths.forEach((w) => { xs.push(acc + w / 2); acc += w + 10 })
const TOK_Y = 44
const charTarget = toks.find(t => t.text === 'sails') ?? toks[0]
const padded = ` ${charTarget.text} `
const tri = Array.from({ length: padded.length - 2 }, (_, i) => padded.slice(i, i + 3))

// actual combined style score (ChatGPT, T3): mean within each family, then mean of the 5 families
const P = 'chatgpt' as const
const comp = results.rq1.style_components_T3[P]
const groups: Record<string, string[]> = results.rq1.style_groups
const famKeys = ['surface', 'punctuation', 'function words', 'syntax', 'character']
const fams = famKeys.map((f) => {
  const cs = groups[f].map(c => comp[c] as number)
  return { f, mean: cs.reduce((s, x) => s + x, 0) / cs.length }
})
const style = fams.reduce((s, f) => s + f.mean, 0) / 5
const reported = rq1Curve('style', P).find(x => x.round === 3)!.mean
const weakest = fams.reduce((a, b) => (b.mean < a.mean ? b : a))
const FX = 330
const FW = 520
const FY = (k: number) => 236 + k * 40

useStepTimeline(root, (tl) => {
  const q = (s: string) => root.value!.querySelectorAll(s)
  // 1 what is measured
  tl.to(q('.pos'), { opacity: 1, duration: 0.4, stagger: 0.03 }, 's0')
  tl.to(q('.tok.punct rect'), { stroke: C.sky, duration: 0.3 }, 's0+=0.4')
  tl.to(q('.tok.fw rect'), { stroke: C.gold, duration: 0.3, stagger: 0.05 }, 's0+=0.6')
  tl.to(q('.tok.ch rect'), { stroke: C.ivory, duration: 0.3 }, 's0+=0.8')
  tl.to(q('.tri'), { opacity: 1, duration: 0.3, stagger: 0.08 }, 's0+=0.9')
  tl.to(q('.key'), { opacity: 1, duration: 0.4 }, 's0+=0.6')
  tl.addLabel('s1')
  // 2 actual ChatGPT T3 result, family by family
  tl.to(q('.fhead, .fname, .ftrack'), { opacity: 1, duration: 0.4 }, 's1')
  tl.to(q('.fbar'), { scaleX: 1, duration: 0.6, stagger: 0.1 }, 's1+=0.2')
  tl.to(q('.fval'), { opacity: 1, duration: 0.3, stagger: 0.1 }, 's1+=0.5')
  tl.addLabel('s2')
  // 3 one style score
  tl.to(q('.weak'), { opacity: 1, duration: 0.4 }, 's2')
  tl.to(q('.mean'), { opacity: 1, duration: 0.4 }, 's2+=0.2')
  tl.to(q('.eq'), { opacity: 1, y: 0, duration: 0.6 }, 's2+=0.4')
  tl.addLabel('s3')
}, {
  init: () => {
    const q = (s: string) => root.value!.querySelectorAll(s)
    gsap.set(q('.pos, .key, .tri, .fhead, .fname, .ftrack, .fval, .weak, .mean'), { opacity: 0 })
    gsap.set(q('.fbar'), { scaleX: 0, transformOrigin: '0% 50%' })
    gsap.set(q('.eq'), { opacity: 0, y: 10 })
  },
})
</script>

<template>
  <svg ref="root" viewBox="0 0 1280 544" width="100%" height="100%">
    <!-- toy sentence: what is measured -->
    <g v-for="(t, i) in toks" :key="t.i" class="tok" :class="{ punct: t.punct, fw: fw.has(t.text.toLowerCase()), ch: t.i === charTarget.i }">
      <rect :x="xs[i] - widths[i] / 2" :y="TOK_Y - 26" :width="widths[i]" height="40" rx="5" fill="none" :stroke="C.rule" stroke-width="1.6" />
      <text :x="xs[i]" :y="TOK_Y + 2" text-anchor="middle" font-size="24" class="t-ink t-serif">{{ t.text }}</text>
      <text class="pos t-mono" :x="xs[i]" :y="TOK_Y + 40" text-anchor="middle" font-size="12.5" fill="#efe6d2">{{ t.pos }}</text>
    </g>
    <g class="key" font-size="14" fill="#aab5c7">
      <text x="64" y="128" fill="#efe6d2">parts of speech</text>
      <rect x="200" y="117" width="12" height="12" rx="2" fill="none" :stroke="C.sky" stroke-width="2" /><text x="220" y="128">punctuation</text>
      <rect x="326" y="117" width="12" height="12" rx="2" fill="none" :stroke="C.gold" stroke-width="2" /><text x="346" y="128">function words</text>
      <rect x="474" y="117" width="12" height="12" rx="2" fill="none" :stroke="C.ivory" stroke-width="2" /><text x="494" y="128">character n-grams</text>
      <text x="64" y="152" fill="#6f7d94">+ sentence and word length · measured on every whole text, then T0 is compared with each rewrite</text>
    </g>
    <g v-for="(g, k) in tri" :key="g" :transform="`translate(${660 + k * 62},110)`"><g class="tri">
      <rect width="54" height="26" rx="4" fill="none" :stroke="C.ivory" stroke-opacity="0.7" />
      <text x="27" y="18" text-anchor="middle" font-size="15" class="t-mono t-ink">{{ g.replace(/ /g, '␣') }}</text>
    </g></g>

    <!-- actual result: ChatGPT T3, five families on the retained scale -->
    <text class="fhead" x="64" y="206" font-size="14" letter-spacing="1.4" fill="#6f7d94">CHATGPT · T3</text>
    <text class="fhead" :x="FX" y="206" font-size="12" fill="#6f7d94">0 = like an unrelated text</text>
    <text class="fhead" :x="FX + FW" y="206" text-anchor="end" font-size="12" fill="#6f7d94">1 = same as T0</text>
    <g v-for="(f, k) in fams" :key="f.f">
      <text class="fname t-ink" x="64" :y="FY(k) + 15" font-size="17" :fill="f === weakest ? '#f2c14e' : undefined">{{ f.f }}</text>
      <rect class="ftrack" :x="FX" :y="FY(k) + 2" :width="FW" height="16" rx="2" :fill="C.grid" />
      <rect class="fbar" :x="FX" :y="FY(k) + 2" :width="f.mean * FW" height="16" rx="2" :fill="PARAPHRASERS[P].color" />
      <text class="fval num t-ink" :x="FX + f.mean * FW + 10" :y="FY(k) + 16" font-size="15">{{ f.mean.toFixed(2) }}</text>
    </g>
    <text class="weak" :x="FX + FW + 40" :y="FY(famKeys.indexOf(weakest.f)) + 16" font-size="14" fill="#f2c14e">most fragile</text>
    <text class="mean" :x="FX + style * FW + 6" :y="FY(0) - 10" font-size="12" fill="#eef1f6">mean</text>
    <line class="mean" :x1="FX + style * FW" :x2="FX + style * FW" :y1="FY(0) - 6" :y2="FY(4) + 24" :stroke="C.ink" stroke-dasharray="4 4" />
    <g transform="translate(64,476)"><g class="eq">
      <text font-size="14" letter-spacing="1.4" fill="#6f7d94">STYLE</text>
      <text x="70" font-size="40" class="t-serif num" :fill="PARAPHRASERS[P].color">{{ style.toFixed(2) }}</text>
      <text x="170" font-size="16" class="t-ink">the mean of the five families: ChatGPT keeps under half of the original style.</text>
      <text x="170" y="22" font-size="12.5" fill="#6f7d94">16,682 originals (reported {{ reported.toFixed(3) }}) · fitted on held-out reference texts only</text>
    </g></g>
  </svg>
</template>
