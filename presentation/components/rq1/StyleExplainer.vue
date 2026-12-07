<script setup lang="ts">
// Slide 6: stylistic retention, in three explicitly separate stages.
//   A. FEATURES (illustrative inputs): a real spaCy parse of one toy sentence -> POS tags, dependency arcs, punctuation,
//      function words and character n-grams -> that sentence's feature values.
//   B. COMPARISON (actual): RQ1 measures the features on every whole text and compares T0 with Tk by 11 measures
//      (z-scored cosines, raw cosines, Jensen-Shannon, L1, Burrows' Delta), each put on the retained scale (slide 7).
//   C. AGGREGATION (actual): mean within each of the 5 families, then mean of the 5 family means = style.
// B and C show the real ChatGPT T3 means from results.json (Sam/results/sot_analysis/style_components_T3.csv).
import { ref } from 'vue'
import { gsap } from 'gsap'
import { useStepTimeline } from '../../composables/useStepTimeline'
import { C, PARAPHRASERS } from '../../theme/tokens'
import { examples, results, rq1Curve } from '../../data'
import Tex from '../core/Tex.vue'

const root = ref<HTMLDivElement>()
const parse = examples.parse
const toks: { i: number; text: string; pos: string; dep: string; head: number; punct: boolean }[] = parse.tokens
const fw = new Set<string>(parse.function_words)

// layout
const CW = 13
const widths = toks.map(t => Math.max(34, t.text.length * CW + 24))
const total = widths.reduce((a, b) => a + b, 0) + (toks.length - 1) * 10
const xs: number[] = []
let acc = (1280 - total) / 2
widths.forEach((w) => { xs.push(acc + w / 2); acc += w + 10 })
const TOK_Y = 128
const arcs = toks.filter(t => t.head !== t.i).map((t) => {
  const a = xs[t.head]
  const b = xs[t.i]
  const h = 12 + Math.abs(t.head - t.i) * 17
  const top = TOK_Y - 30 - h
  // apex of the cubic is 3/4 of the way to the control points
  return { d: `M${a},${TOK_Y - 28} C${a},${top} ${b},${top} ${b},${TOK_Y - 30}`, lx: (a + b) / 2, ly: TOK_Y - 28 - 0.75 * h - 4, dep: t.dep, b }
})
const charTarget = toks.find(t => t.text === 'sails') ?? toks[0]
const padded = ` ${charTarget.text} `
const tri = Array.from({ length: padded.length - 2 }, (_, i) => padded.slice(i, i + 3))

// this sentence's actual feature values (Samer-style: rates per token / per word)
const words = toks.filter(t => /^[A-Za-z]+$/.test(t.text))
const nTok = toks.length
const nW = words.length
const count = (f: (t: any) => boolean) => toks.filter(f).length
const posCounts = Object.entries(toks.reduce((m: any, t) => ({ ...m, [t.pos]: (m[t.pos] ?? 0) + 1 }), {})).sort((a: any, b: any) => b[1] - a[1])
const depCounts = Object.entries(toks.reduce((m: any, t) => ({ ...m, [t.dep]: (m[t.dep] ?? 0) + 1 }), {})).sort((a: any, b: any) => b[1] - a[1])
const fwCounts = Object.entries(words.filter(w => fw.has(w.text.toLowerCase())).reduce((m: any, w) => ({ ...m, [w.text.toLowerCase()]: (m[w.text.toLowerCase()] ?? 0) + 1 }), {}))
const vec = [
  { fam: 'surface', rows: [['sentence length', String(nW)], ['mean word length', (words.reduce((s, w) => s + w.text.length, 0) / nW).toFixed(2)], ['capitalisation', (count(t => /^[A-Z]/.test(t.text)) / nW).toFixed(2)]] },
  { fam: 'punctuation', rows: [[', per token', (count(t => t.text === ',') / nTok).toFixed(3)], ['. per token', (count(t => t.text === '.') / nTok).toFixed(3)], ['; : ! ? – per token', '0']] },
  { fam: 'function words', rows: fwCounts.map(([w, c]: any) => [`“${w}” per word`, (c / nW).toFixed(2)]) },
  { fam: 'syntax', rows: [...posCounts.slice(0, 2), ...depCounts.slice(0, 1)].map(([k, c]: any) => [k, (c / nTok).toFixed(2)]) },
  { fam: 'character', rows: [[`3-grams in “${charTarget.text}”`, String(tri.length)], ['+ 2–4-gram TF-IDF', 'sparse']] },
]

// actual combined style calculation (ChatGPT, T3)
const P = 'chatgpt' as const
const comp = results.rq1.style_components_T3[P]
const groups: Record<string, string[]> = results.rq1.style_groups
const famKeys = ['surface', 'punctuation', 'function words', 'syntax', 'character']
const fams = famKeys.map((f) => {
  const cs = groups[f].map(c => ({ c, v: comp[c] as number }))
  return { f, cs, mean: cs.reduce((s, x) => s + x.v, 0) / cs.length }
})
const style = fams.reduce((s, f) => s + f.mean, 0) / 5
const reported = rq1Curve('style', P).find(x => x.round === 3)!.mean
const short: Record<string, string> = {
  'Surface (z-cosine)': 'z-cosine', 'Punctuation (z-cosine)': 'z-cosine', 'Punctuation L1': 'L1 distance',
  'Function words (z-cosine)': 'z-cosine', 'Function-word cosine': 'raw cosine', "Burrows' Delta": "Burrows' Δ",
  'POS (z-cosine)': 'POS z-cos', 'POS JSD': 'POS JSD', 'Dependency JSD': 'dep JSD',
  'Char 2-4-gram TF-IDF': '2–4-gram TF-IDF', 'Char 3-gram cosine': '3-gram cosine',
}
const GX = (k: number) => 64 + k * 234
const TRACK = 150

useStepTimeline(root, (tl) => {
  const q = (s: string) => root.value!.querySelectorAll(s)
  tl.to(q('.pos'), { opacity: 1, y: 0, duration: 0.45, stagger: 0.04, ease: 'power2.out' }, 's0')
  tl.addLabel('s1')
  tl.to(q('.arc'), { strokeDashoffset: 0, duration: 0.6, stagger: 0.06 }, 's1')
  tl.to(q('.dep'), { opacity: 1, duration: 0.3, stagger: 0.06 }, 's1+=0.35')
  tl.addLabel('s2')
  tl.to(q('.tok.punct rect'), { stroke: C.sky, duration: 0.3 }, 's2')
  tl.to(q('.tok.fw rect'), { stroke: C.gold, duration: 0.3, stagger: 0.05 }, 's2+=0.2')
  tl.to(q('.tok.ch rect'), { stroke: C.ivory, duration: 0.3 }, 's2+=0.45')
  tl.to(q('.tri'), { opacity: 1, x: 0, duration: 0.35, stagger: 0.08 }, 's2+=0.5')
  tl.to(q('.hl-key'), { opacity: 1, duration: 0.4 }, 's2+=0.2')
  tl.addLabel('s3')
  // A: this sentence as numbers (the inputs)
  tl.to(q('.arc, .dep'), { opacity: 0.35, duration: 0.4 }, 's3')
  tl.to(q('.rib'), { opacity: 1, duration: 0.4 }, 's3')
  tl.to(q('.rib-0'), { opacity: 1, color: C.ink, duration: 0.3 }, 's3')
  tl.to(q('.vec'), { opacity: 1, y: 0, duration: 0.55, stagger: 0.1, ease: 'power3.out' }, 's3')
  tl.addLabel('s4')
  // B: compare T0 with T3 -> 11 measures, each on the retained scale (real ChatGPT T3 means)
  tl.to(q('.rib-0'), { color: C.ink3, duration: 0.3 }, 's4')
  tl.to(q('.rib-1, .rib-2'), { color: C.ink, duration: 0.3, stagger: 0.4 }, 's4')
  tl.to(q('.vec'), { opacity: 0, y: -10, duration: 0.4, stagger: 0.05 }, 's4')
  tl.to(q('.calc'), { opacity: 1, duration: 0.4, stagger: 0.08 }, 's4+=0.3')
  tl.to(q('.cdot'), { opacity: 1, scale: 1, duration: 0.35, stagger: 0.04, ease: 'back.out(2)' }, 's4+=0.5')
  tl.to(q('.scale01'), { opacity: 1, duration: 0.4 }, 's4+=0.5')
  tl.addLabel('s5')
  // C: average within each family, then across the five families
  tl.to(q('.rib-1, .rib-2'), { color: C.ink3, duration: 0.3 }, 's5')
  tl.to(q('.rib-3, .rib-4'), { color: C.ink, duration: 0.3, stagger: 0.5 }, 's5')
  tl.to(q('.fam'), { opacity: 1, duration: 0.3 }, 's5')
  tl.to(q('.fbar'), { scaleX: 1, duration: 0.6, stagger: 0.08 }, 's5+=0.1')
  tl.to(q('.eq'), { opacity: 1, y: 0, duration: 0.6 }, 's5+=0.8')
  tl.addLabel('s6')
}, {
  init: () => {
    const q = (s: string) => root.value!.querySelectorAll(s)
    gsap.set(q('.pos'), { opacity: 0, y: -12 })
    q('.arc').forEach((p: any) => { const L = p.getTotalLength(); gsap.set(p, { strokeDasharray: `${L} ${L + 8}`, strokeDashoffset: L + 4 }) })
    gsap.set(q('.dep, .hl-key'), { opacity: 0 })
    gsap.set(q('.tri'), { opacity: 0, x: -8 })
    gsap.set(q('.vec'), { opacity: 0, y: 12 })
    gsap.set(q('.calc, .fam, .rib, .scale01'), { opacity: 0 })
    gsap.set(q('.ribs span'), { color: C.ink3 })
    gsap.set(q('.cdot'), { opacity: 0, scale: 0.2, transformOrigin: '50% 50%' })
    gsap.set(q('.fbar'), { scaleX: 0, transformOrigin: '0% 50%' })
    gsap.set(q('.eq'), { opacity: 0, y: 10 })
  },
})
</script>

<template>
  <div ref="root" class="st">
    <svg viewBox="0 0 1280 544" width="1280" height="544" class="svg">
      <!-- dependency arcs (head -> dependent) -->
      <g v-for="(a, k) in arcs" :key="`a${k}`">
        <path class="arc" :d="a.d" fill="none" :stroke="C.sky" stroke-width="1.5" />
        <path class="dep" :d="`M${a.b - 4},${TOK_Y - 36} L${a.b},${TOK_Y - 29} L${a.b + 4},${TOK_Y - 36}`" fill="none" :stroke="C.sky" stroke-width="1.5" />
        <text class="dep t-mono" :x="a.lx" :y="a.ly" text-anchor="middle" font-size="12" fill="#8fb8de">{{ a.dep }}</text>
      </g>
      <!-- tokens -->
      <g v-for="(t, i) in toks" :key="t.i" class="tok" :class="{ punct: t.punct, fw: fw.has(t.text.toLowerCase()), ch: t.i === charTarget.i }">
        <rect :x="xs[i] - widths[i] / 2" :y="TOK_Y - 26" :width="widths[i]" height="40" rx="5" fill="none" :stroke="C.rule" stroke-width="1.6" />
        <text :x="xs[i]" :y="TOK_Y + 2" text-anchor="middle" font-size="24" class="t-ink t-serif">{{ t.text }}</text>
        <text class="pos t-mono" :x="xs[i]" :y="TOK_Y + 40" text-anchor="middle" font-size="12.5" fill="#efe6d2">{{ t.pos }}</text>
      </g>
      <!-- highlight key + char n-grams -->
      <g class="hl-key" font-size="14">
        <rect x="64" y="186" width="12" height="12" rx="2" fill="none" :stroke="C.sky" stroke-width="2" /><text x="84" y="197">punctuation</text>
        <rect x="190" y="186" width="12" height="12" rx="2" fill="none" :stroke="C.gold" stroke-width="2" /><text x="210" y="197">function words (top-100 list)</text>
        <rect x="430" y="186" width="12" height="12" rx="2" fill="none" :stroke="C.ivory" stroke-width="2" /><text x="450" y="197">character n-grams of “{{ charTarget.text }}”:</text>
      </g>
      <g v-for="(g, k) in tri" :key="g" :transform="`translate(${700 + k * 64},178)`"><g class="tri">
        <rect width="56" height="26" rx="4" fill="none" :stroke="C.ivory" stroke-opacity="0.7" />
        <text x="28" y="18" text-anchor="middle" font-size="15" class="t-mono t-ink">{{ g.replace(/ /g, '␣') }}</text>
      </g></g>
      <!-- s5-s6: actual comparison and aggregation -->
      <g class="scale01" :transform="`translate(${GX(0)},${250 + 26 + 30 * 2 + 4})`">
        <text x="0" y="14" font-size="10.5" fill="#6f7d94">0 = unrelated</text>
        <text :x="TRACK" y="14" text-anchor="end" font-size="10.5" fill="#6f7d94">1 = same as T0</text>
      </g>
      <g v-for="(f, k) in fams" :key="f.f" class="calc" :transform="`translate(${GX(k)},250)`">
        <text font-size="13" letter-spacing="1.6" fill="#6f7d94">{{ f.f.toUpperCase() }}</text>
        <g v-for="(c, j) in f.cs" :key="c.c" :transform="`translate(0,${26 + j * 30})`">
          <text y="4" font-size="13" fill="#aab5c7">{{ short[c.c] }}</text>
          <line x1="0" :x2="TRACK" y1="14" y2="14" :stroke="C.grid" stroke-width="4" stroke-linecap="round" />
          <circle class="cdot" :cx="c.v * TRACK" cy="14" r="5" :fill="PARAPHRASERS[P].color" />
          <text :x="TRACK + 10" y="18" font-size="13" class="num t-ink">{{ c.v.toFixed(2) }}</text>
        </g>
        <g transform="translate(0,124)" class="fam">
          <text y="0" font-size="13" fill="#eef1f6">family mean</text>
          <rect x="0" y="8" :width="TRACK" height="12" rx="2" :fill="C.grid" />
          <rect class="fbar" x="0" y="8" :width="f.mean * TRACK" height="12" rx="2" :fill="PARAPHRASERS[P].color" />
          <text :x="TRACK + 10" y="19" font-size="15" class="num t-ink" font-weight="600">{{ f.mean.toFixed(3) }}</text>
        </g>
      </g>
    </svg>
    <!-- the three stages, named -->
    <div class="ribs rib">
      <span class="rib-0">A · features of one text</span><i>→</i>
      <span class="rib-1">B · compare T0 with T3: 11 measures</span><i>→</i>
      <span class="rib-2">each on the retained scale</span><i>→</i>
      <span class="rib-3">C · 5 family means</span><i>→</i>
      <span class="rib-4">1 style score</span>
    </div>
    <!-- s4: this sentence as numbers -->
    <div class="vecs">
      <div v-for="(v, k) in vec" :key="v.fam" class="vec" :style="{ left: `${GX(k)}px` }">
        <div class="vh">{{ v.fam }}</div>
        <div v-for="(r, j) in v.rows" :key="j" class="vr"><span class="vk">{{ r[0] }}</span><span class="vv num mono">{{ r[1] }}</span></div>
      </div>
      <div class="vec vnote">Illustrative inputs, measured on this one sentence. RQ1 measures them on every whole text (T0 and each rewrite) and then compares T0 with T<sub>k</sub>.</div>
    </div>
    <div class="eq">
      <div class="eqtop"><span class="sl">style</span> <span class="sv num serif">{{ style.toFixed(3) }}</span>
        <Tex :expr="`=\\tfrac15\\big(${fams.map(f => f.mean.toFixed(3)).join('+')}\\big)`" /></div>
      <div class="eqp">In plain words: ChatGPT's T3 rewrites keep about {{ Math.round(style * 100) }}% of the way from an unrelated text's style back to the original's. Punctuation is the most fragile family.</div>
      <div class="eqn">Real means over 16,682 originals (reported {{ reported.toFixed(3) }}). Family means first, so overlapping measures don't count twice. All fitting uses held-out reference texts.</div>
    </div>
  </div>
</template>

<style scoped>
.st { position: absolute; inset: 0; }
.svg { position: absolute; left: 0; top: 0; }
.vecs { position: absolute; left: 0; top: 248px; width: 1280px; }
.vec { position: absolute; width: 218px; font-size: 14px; color: var(--ink2); }
.vh { font-size: 13px; letter-spacing: 0.12em; text-transform: uppercase; color: var(--ink3); margin-bottom: 8px; }
.vr { display: flex; justify-content: space-between; gap: 8px; border-bottom: 1px solid var(--grid); padding: 4px 0; }
.vk { color: var(--ink2); }
.vv { color: var(--ink); font-size: 13px; white-space: nowrap; }
.vnote { left: 64px !important; top: 150px; width: 1100px !important; font-size: 16px; color: var(--ink3); }
.eq { position: absolute; left: 64px; top: 424px; width: 1150px; font-size: 19px; }
.eqtop { display: flex; align-items: baseline; gap: 12px; }
.sl { font-size: 14px; letter-spacing: 0.1em; text-transform: uppercase; color: var(--ink3); }
.sv { font-size: 36px; color: #14b392; }
.eqp { font-size: 15.5px; color: var(--ink); margin-top: 2px; }
.eqn { font-size: 12.5px; color: var(--ink3); margin-top: 3px; }
.ribs { position: absolute; left: 64px; top: 214px; width: 1160px; font-size: 13.5px; display: flex; gap: 8px; align-items: center; }
.ribs i { font-style: normal; color: var(--ink3); }
</style>
