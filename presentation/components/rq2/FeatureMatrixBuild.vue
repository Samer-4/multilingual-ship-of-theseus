<script setup lang="ts">
// Slide 9: how a text becomes features for the RQ2 classifiers (pilot.attribution.make_model):
//   char_wb 2-5-grams (headline) and word 1-2-grams, both TF-IDF with sublinear tf; 187 stylometric features;
//   a 4-feature length-only control. Each representation trains its OWN logistic regression.
// The TF-IDF matrix is a toy corpus computed with sklearn's formula (illustrative). The 187-feature composition is
// counted from the real stylometric column list (pca_rq3.json).
import { ref } from 'vue'
import { gsap } from 'gsap'
import { useStepTimeline } from '../../composables/useStepTimeline'
import { C } from '../../theme/tokens'
import { pca } from '../../data'
import Tex from '../core/Tex.vue'

const root = ref<HTMLDivElement>()
// char_wb n-grams of one word (sklearn pads each word with one space on both sides)
const WORD = 'ship'
const padded = ` ${WORD} `
const charRows = [2, 3, 4, 5].map(n => ({ n, grams: Array.from({ length: padded.length - n + 1 }, (_, i) => padded.slice(i, i + n)) }))
const show = (g: string) => g.replace(/ /g, '␣')
// word 1-2-grams
const SENT = 'the old ship sails'.split(' ')
const wordRows = [1, 2].map(n => ({ n, grams: SENT.slice(0, SENT.length - n + 1).map((_, i) => SENT.slice(i, i + n).join(' ')) }))
// toy TF-IDF (word unigrams; sklearn token pattern drops 1-letter words; min_df = 1 here so columns survive)
const docs = ['the old ship sails', 'the ship sails on and on', 'the new ship']
const toks = docs.map(d => d.split(' ').filter(w => w.length > 1))
const vocab = [...new Set(toks.flat())].sort()
const N = docs.length
const df = vocab.map(v => toks.filter(t => t.includes(v)).length)
const idf = df.map(d => Math.log((1 + N) / (1 + d)) + 1)
const counts = toks.map(t => vocab.map(v => t.filter(w => w === v).length))
const tfidf = toks.map((t) => {
  const row = vocab.map((v, j) => { const tf = t.filter(w => w === v).length; return tf ? (1 + Math.log(tf)) * idf[j] : 0 })
  const norm = Math.hypot(...row)
  return row.map(x => x / norm)
})
// real stylometric feature composition
const fam: string[] = pca.matrix_sample.families
const famOrder = ['surface', 'punctuation', 'function words', 'POS tags', 'dependencies']
const comp = famOrder.map(f => ({ f, n: fam.filter(x => x === f).length }))
const nFeat = fam.length
const reps = [
  { name: 'char 2–5-grams', dim: '≤ 200,000', note: 'TF-IDF · headline model', w: 250 },
  { name: 'word 1–2-grams', dim: 'vocabulary', note: 'TF-IDF', w: 190 },
  { name: 'stylometric', dim: String(nFeat), note: 'rates, standardised', w: 110 },
  { name: 'length only', dim: '4', note: 'control', w: 26 },
]

useStepTimeline(root, (tl) => {
  const q = (s: string) => root.value!.querySelectorAll(s)
  tl.to(q('.cw'), { opacity: 1, duration: 0.3 }, 's0')
  charRows.forEach((r, i) => tl.to(q(`.cr-${r.n} .chip`), { opacity: 1, y: 0, duration: 0.3, stagger: 0.07 }, `s0+=${0.2 + i * 0.35}`))
  tl.addLabel('s1')
  tl.to(q('.ww'), { opacity: 1, duration: 0.3 }, 's1')
  wordRows.forEach((r, i) => tl.to(q(`.wr-${r.n} .chip`), { opacity: 1, y: 0, duration: 0.3, stagger: 0.08 }, `s1+=${0.2 + i * 0.4}`))
  tl.addLabel('s2')
  // TF-IDF, intuition first: raw counts -> how many documents use each word -> weights -> only then the formula
  tl.to(q('.tfh'), { opacity: 1, duration: 0.4 }, 's2')
  tl.to(q('.mhead'), { opacity: 1, duration: 0.4 }, 's2')
  tl.to(q('.mcell'), { opacity: 1, duration: 0.25, stagger: 0.02 }, 's2+=0.2')
  tl.to(q('.idfrow'), { opacity: 1, duration: 0.4 }, 's2+=0.9')
  tl.to(q('.mcell .c1'), { opacity: 0, duration: 0.3 }, 's2+=1.6')
  tl.to(q('.mcell .c2'), { opacity: 1, duration: 0.4 }, 's2+=1.7')
  tl.to(q('.mcell'), { backgroundColor: (_: number, el: HTMLElement) => el.dataset.bg, color: (_: number, el: HTMLElement) => el.dataset.fg, duration: 0.5 }, 's2+=1.7')
  tl.to(q('.tf'), { opacity: 1, y: 0, duration: 0.5 }, 's2+=2.2')
  tl.addLabel('s3')
  tl.to(q('.tf, .mat'), { opacity: 0.45, duration: 0.4 }, 's3')
  tl.to(q('.sty'), { opacity: 1, duration: 0.4 }, 's3')
  tl.to(q('.seg'), { scaleX: 1, duration: 0.5, stagger: 0.12, ease: 'power2.out' }, 's3+=0.2')
  tl.addLabel('s4')
  tl.to(q('.rep'), { opacity: 1, y: 0, duration: 0.5, stagger: 0.12 }, 's4')
  tl.to(q('.rep .slab'), { scaleX: 1, duration: 0.6, stagger: 0.12, ease: 'power3.out' }, 's4+=0.2')
  tl.addLabel('s5')
}, {
  init: () => {
    const q = (s: string) => root.value!.querySelectorAll(s)
    gsap.set(q('.cw, .ww, .mhead, .mcell, .sty, .idfrow, .tfh, .mcell .c2'), { opacity: 0 })
    gsap.set(q('.chip'), { opacity: 0, y: 8 })
    gsap.set(q('.tf, .rep'), { opacity: 0, y: 10 })
    gsap.set(q('.seg, .slab'), { scaleX: 0, transformOrigin: '0% 50%' })
  },
})
</script>

<template>
  <div ref="root" class="fm">
    <!-- char n-grams -->
    <div class="blk cw" style="left:64px;top:0">
      <div class="hd">character n-grams of “{{ WORD }}” <span class="ink3">(char_wb, 2–5)</span></div>
      <div v-for="r in charRows" :key="r.n" class="row" :class="`cr-${r.n}`"><span class="n mono">{{ r.n }}</span><span v-for="g in r.grams" :key="g" class="chip mono">{{ show(g) }}</span></div>
    </div>
    <!-- word n-grams -->
    <div class="blk ww" style="left:560px;top:0">
      <div class="hd">word n-grams <span class="ink3">(1–2)</span></div>
      <div v-for="r in wordRows" :key="r.n" class="row" :class="`wr-${r.n}`"><span class="n mono">{{ r.n }}</span><span v-for="g in r.grams" :key="g" class="chip mono">{{ g }}</span></div>
    </div>
    <!-- TF-IDF -->
    <div class="tfh hd" style="position:absolute;left:64px;top:180px">TF-IDF: count each word, then weigh it by how rare it is</div>
    <div class="tf" style="left:64px;top:208px">
      <div class="plainT">A word weighs most when it is <b>frequent in this text</b> and <b class="sky">rare in the others</b>.</div>
      <Tex :expr="`w_{d,t}=\\big(1+\\ln \\mathrm{tf}_{d,t}\\big)\\cdot{\\color{#8fb8de}\\Big(\\ln\\tfrac{1+N}{1+\\mathrm{df}_t}+1\\Big)}`" />
      <div class="tfn">tf = count in this text (log-damped) · <span class="sky">idf from df = number of texts using the word</span> · each row then scaled to length 1. Real models also drop n-grams seen in fewer than 2 texts.</div>
    </div>
    <div class="mat" style="left:640px;top:160px">
      <div class="mrow mhead"><span class="mdoc" />
        <span v-for="v in vocab" :key="v" class="mh mono">{{ v }}</span></div>
      <div v-for="(row, i) in tfidf" :key="i" class="mrow">
        <span class="mdoc mhead mono">“{{ docs[i] }}”</span>
        <span v-for="(x, j) in row" :key="j" class="mcell num" :data-bg="x ? `rgba(242,193,78,${0.12 + 0.75 * x})` : 'rgba(0,0,0,0)'" :data-fg="x > 0.45 ? '#0c1424' : x ? '#eef1f6' : '#3a4762'"
              :style="{ color: counts[i][j] ? '#eef1f6' : '#3a4762' }"><span class="c1">{{ counts[i][j] }}</span><span class="c2">{{ x ? x.toFixed(2) : '0' }}</span></span>
      </div>
      <div class="mrow idfrow"><span class="mdoc sky">used by … of {{ N }} texts</span>
        <span v-for="(d, j) in df" :key="j" class="mh sky num">{{ d }}</span></div>
    </div>
    <!-- stylometric composition (real column list) -->
    <div class="sty" style="left:64px;top:356px">
      <div class="hd">{{ nFeat }} stylometric features per text <span class="ink3">(rates per token, from spaCy)</span></div>
      <div class="bar">
        <span v-for="c in comp" :key="c.f" class="seg" :style="{ width: `${(c.n / nFeat) * 1100}px` }"><span class="segl" :class="{ out: (c.n / nFeat) * 1100 < 80 }">{{ c.f }} {{ c.n }}</span></span>
      </div>
    </div>
    <!-- four separate representations -->
    <div class="reps" style="left:64px;top:446px">
      <div v-for="r in reps" :key="r.name" class="rep">
        <div class="slab" :style="{ width: `${r.w}px` }" />
        <div class="rn">X<sub>{{ r.name }}</sub> <span class="ink3">n × {{ r.dim }}</span></div>
        <div class="rnote">{{ r.note }}</div>
      </div>
      <div class="rep rarrow">→ one logistic regression per representation</div>
    </div>
  </div>
</template>

<style scoped>
.fm { position: absolute; inset: 0; font-size: 16px; color: var(--ink2); }
.blk, .tf, .mat, .sty, .reps { position: absolute; }
.hd { font-size: 15px; color: var(--ink); margin-bottom: 8px; }
.row { display: flex; gap: 6px; align-items: center; height: 34px; }
.n { width: 22px; color: var(--ink3); font-size: 13px; }
.chip { border: 1px solid var(--rule); border-radius: 4px; padding: 3px 8px; font-size: 15px; color: var(--ink); white-space: pre; }
.tf { width: 550px; font-size: 20px; }
.plainT { font-size: 16px; color: var(--ink); margin-bottom: 4px; }
.plainT b { font-weight: 600; color: var(--ink); }
.sky, .plainT b.sky { color: var(--sky); }
.tfn { font-size: 13px; color: var(--ink3); margin-top: 4px; }
.mrow { display: flex; align-items: center; height: 34px; }
.mdoc { width: 210px; font-size: 13px; color: var(--ink2); }
.mh { width: 50px; font-size: 12px; text-align: center; color: var(--ink2); }
.mcell { position: relative; width: 46px; height: 28px; margin: 0 2px; border-radius: 3px; font-size: 12.5px; border: 1px solid var(--grid); background: rgba(0,0,0,0); }
.mcell span { position: absolute; inset: 0; display: flex; align-items: center; justify-content: center; }
.bar { display: flex; gap: 2px; height: 30px; }
.seg { position: relative; height: 30px; background: var(--sky); opacity: 0.85; border-radius: 2px; }
.seg:nth-child(2) { opacity: 0.7; }
.seg:nth-child(3) { opacity: 0.55; }
.seg:nth-child(4) { opacity: 0.7; }
.seg:nth-child(5) { opacity: 0.55; }
.segl { position: absolute; left: 6px; top: 6px; font-size: 13px; color: var(--bg); white-space: nowrap; font-weight: 600; }
.segl.out { top: 36px; left: 0; color: var(--ink2); font-weight: 400; }
.reps { display: flex; gap: 34px; align-items: flex-end; }
.rep { font-size: 15px; }
.slab { height: 34px; background: repeating-linear-gradient(90deg, rgba(143,184,222,0.5) 0 3px, transparent 3px 6px); border: 1px solid var(--sky); border-radius: 2px; margin-bottom: 6px; }
.rn { color: var(--ink); }
.rnote { font-size: 13px; color: var(--ink3); }
.rarrow { color: var(--gold); padding-bottom: 22px; }
</style>
