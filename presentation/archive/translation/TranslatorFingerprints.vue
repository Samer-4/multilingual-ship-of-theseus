<script setup lang="ts">
// RQ3 slide 13: do translation models leave fingerprints? Two INDEPENDENT translation experiments, shown in separate
// panels with their own scales (never on one axis, never pooled, never compared with the paraphrasers):
//   top     our EN -> ES -> EN round trips, iterated T1-T3 (Samer/results/rq3/*.csv via data/translation.json ->
//           round_trip: MADLAD-400-3B, NLLB-200-1.3B, Qwen3-4B; 193 XSum documents, 31 articles; raw macro-F1, 3 classes)
//   bottom  Shushruth's grid (PR #2, data/translation.json -> shushruth, from Shushruth/results/theseus_summary.json ->
//           C_identification): one round trip, 4 translators x 2 pivot languages, 3,047 XSum texts; RAW ACCURACY.
//           Provisional: labelled pending his confirmation of which run is authoritative.
// Steps: 1 pipeline · 2 task + curves · 3 recall, typography, takeaway · 4 Shushruth's design · 5 his accuracies.
import { computed, ref } from 'vue'
import { gsap } from 'gsap'
import { useStepTimeline } from '../../composables/useStepTimeline'
import { C, TRANSLATORS } from '../../theme/tokens'
import { rq3Translation as tr, shushruth as sh } from '../../data'
import { linear, polyline, segLen } from '../../utils/chart'
import { REPR } from './repr'

const root = ref<SVGSVGElement>()
const STAGES = ['T1', 'T2', 'T3']
const X = (i: number) => 520 + i * 120
const Y = linear([0.25, 0.85], [282, 56])
const chance = tr.chance
const TK = ['madlad', 'nllb', 'qwen'] as const
const lines = computed(() => REPR.map((r) => {
  const d = STAGES.map(s => tr.main[r.k][s])
  const pts = d.map((v: any, i: number) => [X(i), Y(v.f1)] as [number, number])
  return { ...r, d, pts, L: segLen(pts[0], pts[1]) + segLen(pts[1], pts[2]) }
}))
const labelY = computed(() => {
  const ls = lines.value.map(l => ({ k: l.k, y: l.pts[2][1] + 4 })).sort((a, b) => a.y - b.y)
  for (let i = 1; i < ls.length; i++)
    if (ls[i].y - ls[i - 1].y < 16) ls[i].y = ls[i - 1].y + 16
  return Object.fromEntries(ls.map(l => [l.k, l.y]))
})
const charT3 = tr.main.tfidf_char.T3
const rec = TK.map(t => ({ t, v: tr.per_class.tfidf_char.T3[t].recall })).sort((a, b) => b.v - a.v)
const typoFull = tr.main.tfidf_char['T1-T3'].f1
const typoNorm = tr.typography.tfidf_char_typography_normalised['T1-T3'].f1
const RW = 200

// Shushruth's panel (bottom). Accuracy bars on their own 0-100% scale, with each task's own chance level.
const id = sh.identification
const AX = 800
const AW = 340
const A = (v: number) => AX + v * AW
const pct = (v: number) => `${(100 * v).toFixed(1)}%`
const trBars = [
  { k: 'all', label: 'all 8 cells', e: id.translator.all },
  { k: 'es', label: 'within Spanish', e: id.translator.es },
  { k: 'zh', label: 'within Chinese', e: id.translator.zh },
]
const pvBar = { label: 'all 8 cells', e: id.pivot.all }
const ROWS = sh.translators.map((t: string) => sh.translator_labels[t])
const COLS = [{ k: 'es', label: 'via Spanish', path: 'EN → ES → EN' }, { k: 'zh', label: 'via Chinese', path: 'EN → ZH → EN' }]
const PANEL = '#c9a0e8'

useStepTimeline(root, (tl) => {
  const q = (s: string) => root.value!.querySelectorAll(s)
  // 1 an original goes through three translators, three times
  tl.to(q('.pipe'), { opacity: 1, x: 0, duration: 0.5, stagger: 0.12 }, 's0')
  tl.to(q('.parrow'), { strokeDashoffset: 0, duration: 0.5, stagger: 0.08 }, 's0+=0.3')
  tl.addLabel('s1')
  // 2 the task and the curves
  tl.to(q('.task'), { opacity: 1, duration: 0.4 }, 's1')
  tl.to(q('.mline'), { strokeDashoffset: 0, duration: 1.0, stagger: 0.1, ease: 'power1.inOut' }, 's1+=0.2')
  tl.to(q('.mpt, .whisk, .mlab'), { opacity: 1, duration: 0.4, stagger: 0.01 }, 's1+=0.7')
  tl.addLabel('s2')
  // 3 the strongest finding: character n-grams, per translator, typography; the takeaway of our experiment
  tl.to(q('.g-tfidf_word, .g-stylometric, .g-length_only'), { opacity: 0.4, duration: 0.4 }, 's2')
  tl.to(q('.f-head, .f-lab'), { opacity: 1, duration: 0.4 }, 's2')
  tl.to(q('.f-bar'), { scaleX: 1, duration: 0.6, stagger: 0.1, ease: 'power3.out' }, 's2+=0.2')
  tl.to(q('.f-val'), { opacity: 1, duration: 0.3, stagger: 0.1 }, 's2+=0.5')
  tl.to(q('.typo, .take'), { opacity: 1, y: 0, duration: 0.5, stagger: 0.15 }, 's2+=0.8')
  tl.addLabel('s3')
  // 4 a separate experiment: Shushruth's 4 translators x 2 intermediate languages, one round trip
  tl.to(q('.sp'), { opacity: 1, duration: 0.5 }, 's3')
  tl.to(q('.sp-t0'), { opacity: 1, x: 0, duration: 0.4 }, 's3+=0.3')
  tl.to(q('.sp-arrow'), { strokeDashoffset: 0, duration: 0.4 }, 's3+=0.6')
  tl.to(q('.sp-head, .sp-row'), { opacity: 1, duration: 0.35, stagger: 0.05 }, 's3+=0.7')
  tl.to(q('.sp-cell'), { opacity: 1, x: 0, duration: 0.35, stagger: 0.06 }, 's3+=0.9')
  tl.to(q('.sp-n'), { opacity: 1, duration: 0.4 }, 's3+=1.4')
  tl.addLabel('s4')
  // 5 his results: raw accuracy, each task against its own chance level
  tl.to(q('.ac-frame'), { opacity: 1, duration: 0.4 }, 's4')
  tl.to(q('.ac-bar'), { scaleX: 1, duration: 0.7, stagger: 0.12, ease: 'power3.out' }, 's4+=0.2')
  tl.to(q('.ac-val'), { opacity: 1, duration: 0.3, stagger: 0.12 }, 's4+=0.6')
  tl.to(q('.take2'), { opacity: 1, y: 0, duration: 0.5 }, 's4+=1.0')
  tl.addLabel('s5')
}, {
  init: () => {
    const q = (s: string) => root.value!.querySelectorAll(s)
    gsap.set(q('.pipe'), { opacity: 0, x: -14 })
    gsap.set(q('.task, .mpt, .whisk, .mlab, .f-head, .f-lab, .f-val, .sp, .sp-head, .sp-row, .sp-n, .ac-frame, .ac-val'), { opacity: 0 })
    gsap.set(q('.typo, .take, .take2'), { opacity: 0, y: 8 })
    gsap.set(q('.sp-t0, .sp-cell'), { opacity: 0, x: -10 })
    gsap.set(q('.f-bar, .ac-bar'), { scaleX: 0, transformOrigin: '0% 50%' })
    q('.mline').forEach((p: any) => { const L = Number(p.dataset.l); gsap.set(p, { strokeDasharray: `${L} ${L + 8}`, strokeDashoffset: L + 4 }) })
    q('.parrow, .sp-arrow').forEach((p: any) => { const L = p.getTotalLength(); gsap.set(p, { strokeDasharray: `${L} ${L + 8}`, strokeDashoffset: L + 4 }) })
  },
})
</script>

<template>
  <svg ref="root" viewBox="0 0 1280 544" width="100%" height="100%">
    <!-- ===== our experiment: EN -> ES -> EN round trips, iterated ===== -->
    <!-- 1 pipeline -->
    <g class="pipe">
      <rect x="64" y="30" width="96" height="100" rx="5" fill="rgba(239,230,210,0.06)" :stroke="C.ivory" />
      <text x="112" y="58" text-anchor="middle" font-size="13" fill="#efe6d2">English</text>
      <text x="112" y="75" text-anchor="middle" font-size="13" fill="#efe6d2">original</text>
      <rect v-for="k in 4" :key="k" x="80" :y="80 + k * 9" :width="[64, 56, 66, 40][k - 1]" height="4" rx="2" :fill="C.ivory" fill-opacity="0.35" />
    </g>
    <path class="parrow" d="M162,80 L196,80" fill="none" :stroke="C.ink2" stroke-width="1.6" />
    <g :transform="`translate(200,${34 + i * 34})`" v-for="(t, i) in TK" :key="t"><g class="pipe">
      <rect width="172" height="28" rx="5" :fill="C.bg2" :stroke="TRANSLATORS[t].color" stroke-dasharray="4 3" />
      <text x="86" y="19" text-anchor="middle" font-size="13" :fill="TRANSLATORS[t].color">{{ TRANSLATORS[t].label }}</text>
    </g></g>
    <g class="pipe">
      <text x="286" y="158" text-anchor="middle" font-size="13" fill="#aab5c7">EN → ES → EN, repeated:</text>
      <text x="286" y="175" text-anchor="middle" font-size="13" fill="#aab5c7" class="t-mono">T1 → T2 → T3</text>
      <text x="64" y="202" font-size="12.5" fill="#6f7d94">Our experiment: {{ tr.documents }} XSum documents,</text>
      <text x="64" y="218" font-size="12.5" fill="#6f7d94">{{ tr.articles }} articles, complete for all three translators</text>
    </g>

    <!-- 2 task and curves -->
    <g class="task">
      <text x="440" y="18" font-size="14" fill="#eef1f6">Which translator produced this English text?</text>
      <text x="440" y="35" font-size="12" fill="#6f7d94">raw macro-F1 · 3 classes · 5 article folds × {{ tr.repeats }} shufflings</text>
      <line v-for="v in [0.3, 0.5, 0.7]" :key="v" class="gridline" :x1="X(0) - 24" :x2="X(2) + 24" :y1="Y(v)" :y2="Y(v)" />
      <text v-for="v in [0.3, 0.5, 0.7]" :key="`t${v}`" :x="X(0) - 32" :y="Y(v) + 4" text-anchor="end" font-size="12" class="num">{{ v.toFixed(1) }}</text>
      <text v-for="(s, i) in STAGES" :key="s" :x="X(i)" y="302" text-anchor="middle" font-size="13" class="t-mono">{{ s }}</text>
      <line :x1="X(0) - 24" :x2="X(2) + 24" :y1="Y(chance)" :y2="Y(chance)" :stroke="C.ink3" stroke-dasharray="5 5" />
      <text :x="X(0) - 24" :y="Y(chance) + 15" font-size="12" fill="#6f7d94">uniform guessing {{ chance.toFixed(2) }} (3 classes)</text>
    </g>
    <g v-for="l in lines" :key="l.k" :class="`g-${l.k}`">
      <line v-for="(v, i) in l.d" :key="`w${i}`" class="whisk" :x1="X(i)" :x2="X(i)" :y1="Y(v.lo)" :y2="Y(v.hi)" :stroke="l.color" stroke-width="1.3" stroke-opacity="0.7" />
      <path class="mline" :data-l="l.L" :d="polyline(l.pts)" fill="none" :stroke="l.color" :stroke-width="l.k === 'tfidf_char' ? 3 : 2.2" :stroke-dasharray="l.dash || undefined" />
      <circle v-for="(v, i) in l.d" :key="`p${i}`" class="mpt" :cx="X(i)" :cy="Y(v.f1)" r="4.5" :fill="l.color"><title>{{ l.label }} {{ STAGES[i] }}: {{ v.f1.toFixed(3) }} [{{ v.lo.toFixed(3) }}, {{ v.hi.toFixed(3) }}]</title></circle>
      <text class="mlab" :x="X(2) + 16" :y="labelY[l.k]" font-size="13" :fill="l.color">{{ l.short }} {{ l.d[2].f1.toFixed(2) }}</text>
    </g>

    <!-- 3 strongest finding -->
    <g transform="translate(940,26)">
      <text class="f-head" font-size="14" fill="#eef1f6">Recall per translator, T3</text>
      <text class="f-head" y="17" font-size="12" fill="#6f7d94">char n-grams · raw recall · chance 0.33</text>
      <g v-for="(r, i) in rec" :key="r.t" :transform="`translate(0,${32 + i * 34})`">
        <text class="f-lab" y="11" font-size="12.5" fill="#aab5c7">{{ TRANSLATORS[r.t].label }}</text>
        <rect class="f-lab" y="16" :width="RW" height="11" rx="2" :fill="C.grid" />
        <rect class="f-bar" y="16" :width="r.v * RW" height="11" rx="2" :fill="TRANSLATORS[r.t].color" />
        <text class="f-val num" :x="r.v * RW + 8" y="26" font-size="13" fill="#eef1f6">{{ r.v.toFixed(2) }}</text>
      </g>
      <g transform="translate(0,152)"><g class="typo">
        <text font-size="13" fill="#aab5c7">Normalising curly quotes and dashes:</text>
        <text y="17" font-size="13" fill="#aab5c7">char n-grams {{ typoFull.toFixed(3) }} → {{ typoNorm.toFixed(3) }} (T1–T3)</text>
        <text y="34" font-size="12" fill="#6f7d94">part of the fingerprint is typography</text>
      </g></g>
    </g>
    <g transform="translate(64,250)"><g class="take">
      <text font-size="15" fill="#eef1f6">Round-trip translators leave a fingerprint:</text>
      <text y="19" font-size="15" fill="#eef1f6">char n-grams {{ charT3.f1.toFixed(2) }} at T3 vs {{ chance.toFixed(2) }} chance.</text>
      <text y="38" font-size="12" fill="#6f7d94">One dataset, one language pair, 31 articles.</text>
    </g></g>

    <!-- ===== a separate experiment: Shushruth's grid (PR #2), provisional ===== -->
    <g class="sp">
      <rect x="64" y="320" width="1152" height="220" rx="8" :fill="'rgba(201,160,232,0.035)'" :stroke="PANEL" stroke-opacity="0.75" stroke-dasharray="6 5" />
      <text x="84" y="341" font-size="12.5" :fill="PANEL" letter-spacing="0.06em">SEPARATE EXPERIMENT · SHUSHRUTH (PR #2) · PROVISIONAL, PENDING HIS CONFIRMATION</text>
      <text x="1196" y="341" text-anchor="end" font-size="12" fill="#6f7d94">other translators and texts: not comparable with the panel above</text>
      <text x="84" y="358" font-size="12" fill="#6f7d94">{{ sh.n_texts.toLocaleString() }} XSum texts, one round trip each · character 2–4-gram TF-IDF + logistic regression · 5 folds grouped by article · typography normalised</text>
    </g>
    <!-- 4 design: an English text, 4 translators x 2 intermediate languages -->
    <g transform="translate(84,382)"><g class="sp-t0">
      <rect width="92" height="96" rx="5" fill="rgba(239,230,210,0.06)" :stroke="C.ivory" />
      <text x="46" y="26" text-anchor="middle" font-size="12.5" fill="#efe6d2">English</text>
      <text x="46" y="42" text-anchor="middle" font-size="12.5" fill="#efe6d2">text</text>
      <rect v-for="k in 4" :key="k" x="14" :y="48 + k * 9" :width="[64, 52, 60, 36][k - 1]" height="4" rx="2" :fill="C.ivory" fill-opacity="0.35" />
    </g></g>
    <path class="sp-arrow" d="M180,430 L206,430" fill="none" :stroke="C.ink2" stroke-width="1.6" />
    <text v-for="(c, j) in COLS" :key="c.k" class="sp-head" :x="386 + j * 116" y="380" text-anchor="middle" font-size="12.5" fill="#aab5c7">{{ c.label }}</text>
    <text v-for="(r, i) in ROWS" :key="r" class="sp-row" x="322" :y="400 + i * 26" text-anchor="end" font-size="12.5" fill="#d7dce6">{{ r }}</text>
    <template v-for="(r, i) in ROWS" :key="`c${r}`">
      <g v-for="(c, j) in COLS" :key="c.k" :transform="`translate(${334 + j * 116},${386 + i * 26})`"><g class="sp-cell">
        <rect width="104" height="20" rx="4" :fill="C.bg2" :stroke="PANEL" stroke-opacity="0.6" stroke-dasharray="3 3" />
        <text x="52" y="14" text-anchor="middle" font-size="11" fill="#aab5c7" class="t-mono">{{ c.path }}</text>
      </g></g>
    </template>
    <text class="sp-n" x="84" y="508" font-size="12" fill="#6f7d94">{{ sh.n_cells }} versions of every text: which translator, and which language, made each one?</text>

    <!-- 5 results: raw accuracy, own scale, each task's own chance -->
    <g class="ac-frame">
      <text x="640" y="380" font-size="13.5" fill="#eef1f6">Which translator? <tspan fill="#6f7d94" font-size="12">4 classes · raw accuracy</tspan></text>
      <text :x="A(id.translator.all.chance) + 4" y="462" font-size="11.5" fill="#6f7d94">guessing {{ (100 * id.translator.all.chance).toFixed(0) }}%</text>
      <text x="640" y="486" font-size="13.5" fill="#eef1f6">Which intermediate language? <tspan fill="#6f7d94" font-size="12">2 classes · raw accuracy</tspan></text>
      <text :x="A(pvBar.e.chance) + 4" y="524" font-size="11.5" fill="#6f7d94">guessing {{ (100 * pvBar.e.chance).toFixed(0) }}%</text>
    </g>
    <g v-for="(b, i) in trBars" :key="b.k">
      <text class="ac-frame" :x="AX - 10" :y="402 + i * 22" text-anchor="end" font-size="12.5" fill="#aab5c7">{{ b.label }}</text>
      <rect class="ac-frame" :x="AX" :y="392 + i * 22" :width="AW" height="13" rx="2" :fill="C.grid" />
      <rect class="ac-bar" :x="AX" :y="392 + i * 22" :width="b.e.accuracy * AW" height="13" rx="2" fill="#d7dce6"><title>{{ b.e.correct.toLocaleString() }} of {{ b.e.n.toLocaleString() }} round trips</title></rect>
      <text class="ac-val num" :x="A(b.e.accuracy) + 8" :y="403 + i * 22" font-size="13" fill="#eef1f6">{{ pct(b.e.accuracy) }}</text>
    </g>
    <text class="ac-frame" :x="AX - 10" y="507" text-anchor="end" font-size="12.5" fill="#aab5c7">{{ pvBar.label }}</text>
    <rect class="ac-frame" :x="AX" y="497" :width="AW" height="13" rx="2" :fill="C.grid" />
    <rect class="ac-bar" :x="AX" y="497" :width="pvBar.e.accuracy * AW" height="13" rx="2" fill="#d7dce6"><title>{{ pvBar.e.correct.toLocaleString() }} of {{ pvBar.e.n.toLocaleString() }} round trips</title></rect>
    <text class="ac-val num" :x="A(pvBar.e.accuracy) + 8" y="508" font-size="13" fill="#eef1f6">{{ pct(pvBar.e.accuracy) }}</text>
    <g class="ac-frame">
      <line :x1="A(id.translator.all.chance)" :x2="A(id.translator.all.chance)" y1="387" y2="452" :stroke="C.ink3" stroke-width="1.6" stroke-dasharray="4 3" />
      <line :x1="A(pvBar.e.chance)" :x2="A(pvBar.e.chance)" y1="492" y2="514" :stroke="C.ink3" stroke-width="1.6" stroke-dasharray="4 3" />
    </g>
    <g transform="translate(84,531)"><g class="take2">
      <text font-size="14" :fill="C.gold">Both the translation model and the intermediate language leave detectable fingerprints.</text>
    </g></g>
  </svg>
</template>
