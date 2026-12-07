<script setup lang="ts">
// Slide 5: BERTScore on a toy pair with the REAL roberta-large layer-17 cosine matrix (examples.json, written by
// scripts/build_examples.py with bert_score's own tokenizer and model). The matrix includes the start/end markers
// <s> and </s> exactly as bert_score does: they are never scored themselves (zero weight) but words may take their
// best match there. So P = mean of the 8 word rows' maxima, R = mean of the 9 word columns' maxima, and F1 equal
// bert_score.score() to 4 decimals (checked on the slide). The token "barcodes" are schematic.
import { ref } from 'vue'
import { gsap } from 'gsap'
import { useStepTimeline } from '../../composables/useStepTimeline'
import { C } from '../../theme/tokens'
import { examples } from '../../data'
import { goldRamp, rng } from '../../utils/chart'
import Tex from '../core/Tex.vue'

const root = ref<HTMLDivElement>()
const B = examples.bertscore
const R: string[] = B.ref_tokens
const H: string[] = B.cand_tokens
const FR: string[] = B.full_ref_tokens // <s> ... </s>
const FH: string[] = B.full_cand_tokens
const S: number[][] = B.full_sim // rows = candidate incl. specials, cols = reference incl. specials
const special = (k: number, n: number) => k === 0 || k === n - 1
const lab = (t: string) => (t === '<s>' ? '⟨s⟩' : t === '</s>' ? '⟨/s⟩' : t)

// sentences (fixed geometry so lines can be computed without measuring)
const charW = 11.6
function layout(toks: string[], x0: number, joinAfter: Set<number>) {
  let x = x0
  return toks.map((t, i) => {
    const w = Math.max(30, t.length * charW + 24)
    const o = { t, x, w, cx: x + w / 2 }
    x += w + (joinAfter.has(i) ? 2 : 9)
    return o
  })
}
const subword = new Set<number>(R.map((t, i) => (i + 1 < R.length && R[i + 1] === 'y' ? i : -1)).filter(i => i >= 0))
const refBox = layout(R, 190, subword)
const hypBox = layout(H, 190, new Set())
const REF_Y = 6
const HYP_Y = 96
const BOX_H = 36
const code = (s: number, i: number, t: string) => {
  const r = rng(s * 1000 + i * 37 + t.length * 101 + t.charCodeAt(0))
  return Array.from({ length: 10 }, () => 0.15 + 0.85 * r())
}

// matrix: word cells CW wide, the two marker strips SW wide
const CW = 33
const SW = 15
const MX = 196
const MY = 202
const colW = FR.map((_, j) => (special(j, FR.length) ? SW : CW))
const rowH = FH.map((_, i) => (special(i, FH.length) ? SW : CW))
const colX = colW.map((_, j) => MX + colW.slice(0, j).reduce((a, b) => a + b, 0))
const rowY = rowH.map((_, i) => MY + rowH.slice(0, i).reduce((a, b) => a + b, 0))
const MW = colW.reduce((a, b) => a + b, 0)
const MH = rowH.reduce((a, b) => a + b, 0)
const words = (n: number) => Array.from({ length: n - 2 }, (_, k) => k + 1)
const rowsW = words(FH.length) // candidate word rows
const colsW = words(FR.length) // reference word columns
const argmax = (xs: number[]) => xs.indexOf(Math.max(...xs))
const rowArg = rowsW.map(i => argmax(S[i]))
const rowMax = rowsW.map(i => Math.max(...S[i]))
const colArg = colsW.map(j => argmax(S.map(r => r[j])))
const colMax = colsW.map(j => Math.max(...S.map(r => r[j])))
const P = rowMax.reduce((a, b) => a + b, 0) / rowMax.length
const Rc = colMax.reduce((a, b) => a + b, 0) / colMax.length
const F = (2 * P * Rc) / (P + Rc)
const matches = Math.abs(F - B.check_bert_score.F1) < 5e-4 && Math.abs(P - B.check_bert_score.P) < 5e-4 && Math.abs(Rc - B.check_bert_score.R) < 5e-4
const markerWins = colsW.map((j, k) => ({ j, i: colArg[k], v: colMax[k] })).filter(w => special(w.i, FH.length))
const resc = B.rescaled.F1 // bert_score's own rescaled F1; equals (F1 - b) / (1 - b) with the F1 above
const shade = (v: number) => goldRamp((v - 0.6) / 0.4)
const RMX = MX + MW + 26
const CMY = MY + MH + 16
const cx = (j: number) => colX[j] + colW[j] / 2
const cy = (i: number) => rowY[i] + rowH[i] / 2
const hiPair = { i: H.indexOf('vessel') + 1, j: R.indexOf('ship') + 1 }

useStepTimeline(root, (tl) => {
  const q = (s: string) => root.value!.querySelectorAll(s)
  // 1 every token becomes a vector that depends on its context
  tl.to(q('.code rect'), { scaleY: 1, duration: 0.5, stagger: 0.004 }, 's0')
  tl.to(q('.ex1'), { opacity: 1, y: 0, duration: 0.5 }, 's0+=0.3')
  tl.addLabel('s1')
  // 2 compare every candidate token with every reference token
  tl.to(q('.axislab'), { opacity: 1, duration: 0.4 }, 's1')
  tl.to(q('.cell'), { opacity: 1, duration: 0.25, stagger: { each: 0.006, grid: [FH.length, FR.length], from: 'start' } }, 's1+=0.2')
  tl.to(q('.hipair'), { opacity: 1, duration: 0.3 }, 's1+=1.0')
  tl.to(q('.ex1'), { opacity: 0, duration: 0.3 }, 's1+=0.7')
  tl.to(q('.ex2'), { opacity: 1, y: 0, duration: 0.5 }, 's1+=1.0')
  tl.addLabel('s2')
  // 3 precision: each candidate word keeps its best match (row maximum)
  tl.to(q('.hipair'), { opacity: 0, duration: 0.3 }, 's2')
  tl.to(q('.ringP'), { opacity: 1, duration: 0.3, stagger: 0.06 }, 's2')
  tl.to(q('.rmax'), { opacity: 1, duration: 0.01, stagger: 0.06 }, 's2+=0.2')
  tl.to(q('.rmax'), { x: 0, duration: 0.7, stagger: 0.06, ease: 'power2.inOut' }, 's2+=0.2')
  tl.to(q('.aln'), { strokeDashoffset: 0, duration: 0.7, stagger: 0.07 }, 's2+=0.2')
  tl.to(q('.ex3, .Pval'), { opacity: 1, y: 0, duration: 0.5 }, 's2+=0.9')
  tl.to(q('.ex2'), { opacity: 0.4, duration: 0.4 }, 's2+=0.9')
  tl.addLabel('s3')
  // 4 recall: each reference word keeps its best match (column maximum)
  tl.to(q('.ringP, .aln'), { opacity: 0.2, duration: 0.3 }, 's3')
  tl.to(q('.ringR'), { opacity: 1, duration: 0.3, stagger: 0.05 }, 's3')
  tl.to(q('.cmax'), { opacity: 1, duration: 0.01, stagger: 0.05 }, 's3+=0.2')
  tl.to(q('.cmax'), { y: 0, duration: 0.7, stagger: 0.05, ease: 'power2.inOut' }, 's3+=0.2')
  tl.to(q('.ex4, .Rval'), { opacity: 1, y: 0, duration: 0.5 }, 's3+=0.9')
  tl.to(q('.ex3'), { opacity: 0.4, duration: 0.4 }, 's3+=0.9')
  tl.addLabel('s4')
  // 5 combine, rescale, interpret
  tl.to(q('.ex4'), { opacity: 0.4, duration: 0.4 }, 's4')
  tl.to(q('.ex5'), { opacity: 1, y: 0, duration: 0.6 }, 's4')
  tl.to(q('.ex6'), { opacity: 1, y: 0, duration: 0.6 }, 's4+=0.7')
  tl.addLabel('s5')
}, {
  init: () => {
    const q = (s: string) => root.value!.querySelectorAll(s)
    gsap.set(q('.code rect'), { scaleY: 0, transformOrigin: '50% 0%' })
    gsap.set(q('.ex1, .ex2, .ex3, .ex4, .ex5, .ex6, .Pval, .Rval'), { opacity: 0, y: 8 })
    gsap.set(q('.axislab, .cell, .ringP, .ringR, .hipair'), { opacity: 0 })
    q('.rmax').forEach((e, k) => gsap.set(e, { opacity: 0, x: cx(rowArg[k]) - RMX }))
    q('.cmax').forEach((e, k) => gsap.set(e, { opacity: 0, y: cy(colArg[k]) - CMY }))
    q('.aln').forEach((p: any) => { const L = p.getTotalLength(); gsap.set(p, { strokeDasharray: `${L} ${L + 8}`, strokeDashoffset: L + 4 }) })
  },
})
</script>

<template>
  <div ref="root" class="bs">
    <svg class="svg" viewBox="0 0 1280 544" width="1280" height="544">
      <!-- sentences -->
      <text x="64" :y="REF_Y + 24" font-size="12" letter-spacing="1.4" fill="#6f7d94">REFERENCE</text>
      <text x="64" :y="HYP_Y + 24" font-size="12" letter-spacing="1.4" fill="#6f7d94">CANDIDATE</text>
      <g v-for="(b, i) in refBox" :key="`r${i}`">
        <rect :x="b.x" :y="REF_Y" :width="b.w" :height="BOX_H" rx="5" fill="none" :stroke="C.rule" />
        <text :x="b.cx" :y="REF_Y + 25" text-anchor="middle" font-size="21" class="t-ink t-serif">{{ b.t }}</text>
        <g class="code" :transform="`translate(${b.x},${REF_Y + BOX_H + 5})`">
          <rect v-for="(v, k) in code(1, i, b.t)" :key="k" :x="(k * b.w) / 10" y="0" :width="b.w / 10 - 1" height="9" :fill="C.sky" :fill-opacity="v" />
        </g>
      </g>
      <g v-for="(b, i) in hypBox" :key="`h${i}`">
        <rect :x="b.x" :y="HYP_Y" :width="b.w" :height="BOX_H" rx="5" fill="none" :stroke="C.rule" />
        <text :x="b.cx" :y="HYP_Y + 25" text-anchor="middle" font-size="21" class="t-ink t-serif">{{ b.t }}</text>
        <g class="code" :transform="`translate(${b.x},${HYP_Y + BOX_H + 5})`">
          <rect v-for="(v, k) in code(2, i, b.t)" :key="k" :x="(k * b.w) / 10" y="0" :width="b.w / 10 - 1" height="9" :fill="C.sky" :fill-opacity="v" />
        </g>
      </g>
      <!-- best match of each candidate word (precision step) -->
      <template v-for="(j, k) in rowArg" :key="`a${k}`">
        <path v-if="!special(j, FR.length)" class="aln"
              :d="`M${hypBox[k].cx},${HYP_Y - 2} C${hypBox[k].cx},${HYP_Y - 24} ${refBox[j - 1].cx},${REF_Y + BOX_H + 36} ${refBox[j - 1].cx},${REF_Y + BOX_H + 16}`"
              fill="none" :stroke="C.ink" stroke-width="1.5" stroke-opacity="0.8" />
      </template>

      <!-- similarity matrix, with the start/end markers as thin strips -->
      <g class="axislab">
        <text v-for="(t, j) in FR" :key="`c${j}`" :transform="`translate(${cx(j) + 4},${MY - 7}) rotate(-50)`" :font-size="special(j, FR.length) ? 11 : 14" class="t-serif" :fill="special(j, FR.length) ? '#6f7d94' : '#aab5c7'">{{ lab(t) }}</text>
        <text v-for="(t, i) in FH" :key="`rl${i}`" :x="MX - 9" :y="cy(i) + 4" text-anchor="end" :font-size="special(i, FH.length) ? 11 : 14" class="t-serif" :fill="special(i, FH.length) ? '#6f7d94' : '#aab5c7'">{{ lab(t) }}</text>
      </g>
      <template v-for="(row, i) in S" :key="`row${i}`">
        <template v-for="(v, j) in row" :key="j">
          <g v-if="!(special(i, FH.length) && special(j, FR.length))" class="cell" :opacity="special(i, FH.length) || special(j, FR.length) ? 0.75 : 1">
            <rect :x="colX[j]" :y="rowY[i]" :width="colW[j] - 2" :height="rowH[i] - 2" rx="2" :fill="shade(v)">
              <title>cos({{ lab(FH[i]) }}, {{ lab(FR[j]) }}) = {{ v.toFixed(3) }}</title>
            </rect>
            <text v-if="!special(i, FH.length) && !special(j, FR.length)" :x="colX[j] + (CW - 2) / 2" :y="rowY[i] + CW / 2 + 3" text-anchor="middle" font-size="10.5" class="num" :fill="v > 0.86 ? '#0c1424' : '#aab5c7'">{{ v >= 0.995 ? '1.0' : v.toFixed(2).slice(1) }}</text>
          </g>
        </template>
      </template>
      <rect class="hipair" :x="colX[hiPair.j] - 1" :y="rowY[hiPair.i] - 1" :width="CW" :height="CW" rx="3" fill="none" :stroke="C.gold" stroke-width="2.5" />
      <rect v-for="(j, k) in rowArg" :key="`rp${k}`" class="ringP" :x="colX[j] - 1" :y="rowY[rowsW[k]] - 1" :width="colW[j]" :height="CW" rx="3" fill="none" :stroke="C.ink" stroke-width="2" />
      <rect v-for="(i, k) in colArg" :key="`rr${k}`" class="ringR" :x="colX[colsW[k]] + 1" :y="rowY[i] + 1" :width="CW - 4" :height="rowH[i] - 4" rx="3" fill="none" :stroke="C.sky" stroke-width="2" stroke-dasharray="3 2" />
      <text v-for="(v, k) in rowMax" :key="`rm${k}`" class="rmax num" :x="RMX" :y="cy(rowsW[k]) + 5" text-anchor="middle" font-size="13" fill="#eef1f6">{{ v.toFixed(2) }}</text>
      <text v-for="(v, k) in colMax" :key="`cm${k}`" class="cmax num" :x="cx(colsW[k])" :y="CMY" text-anchor="middle" font-size="11" fill="#8fb8de">{{ v >= 0.995 ? '1.0' : v.toFixed(2).slice(1) }}</text>
      <text class="Pval" :x="RMX" :y="MY - 10" text-anchor="middle" font-size="12" fill="#eef1f6">best</text>
      <text class="Rval" :x="MX - 9" :y="CMY" text-anchor="end" font-size="12" fill="#8fb8de">best</text>
    </svg>

    <!-- one idea per click, each in its own slot; earlier ones dim (the first is replaced by the second) -->
    <div class="panel">
      <div class="ex ex1" style="top: 0"><b>Each token becomes a vector</b> of 1,024 numbers (RoBERTa-large, layer 17) that depends on its context. Similar meanings point in similar directions. <span class="ink3">Barcodes are schematic.</span></div>
      <div class="ex ex2" style="top: 0"><b>Compare every pair</b> by the angle between their vectors: <span class="gold">vessel</span> vs <span class="gold">ship</span> = {{ S[hiPair.i][hiPair.j].toFixed(2) }}
        <div class="f"><Tex :expr="`\\cos(\\hat x_i, x_j)=\\tfrac{\\hat x_i^{\\top}x_j}{\\lVert\\hat x_i\\rVert\\lVert x_j\\rVert}`" /> <span class="ink3">real values for this pair</span></div></div>
      <div class="ex ex3" style="top: 84px"><b>Precision</b>: each candidate word keeps its <b>best</b> match (white rings), averaged:
        <Tex :expr="`P=\\operatorname{mean}_i\\max_j\\cos=${P.toFixed(3)}`" /></div>
      <div class="ex ex4" style="top: 148px"><b>Recall</b>: each reference word keeps its best match (blue rings):
        <Tex :expr="`R=\\operatorname{mean}_j\\max_i\\cos=${Rc.toFixed(3)}`" />
        <div class="note">⟨s⟩ and ⟨/s⟩ mark where a sentence starts and ends. bert_score never scores them, but a word may match them: “{{ markerWins.map(w => FR[w.j]).join(', ') }}” finds its best match in {{ markerWins.map(w => lab(FH[w.i])).join(', ') }} ({{ markerWins.map(w => w.v.toFixed(2)).join(', ') }}).</div></div>
      <div class="ex ex5" style="top: 246px"><Tex :expr="`F_1=\\tfrac{2PR}{P+R}=${F.toFixed(3)}`" /> <span class="chk">{{ matches ? 'identical to bert_score.score ✓' : '≠ bert_score.score' }}</span></div>
      <div class="ex ex6" style="top: 286px">
        <div>Rescaled as in the research, <Tex :expr="`\\tfrac{F_1-b}{1-b}`" />, b = {{ B.baseline.F.toFixed(3) }} (typical unrelated text): <b class="big gold num">{{ resc.toFixed(3) }}</b></div>
        <div class="plain">No word is shared, yet the pair sits {{ Math.round(resc * 100) }}% of the way from unrelated text (0) to an identical sentence (1).</div>
      </div>
    </div>
  </div>
</template>

<style scoped>
.bs { position: absolute; inset: 0; }
.svg { position: absolute; left: 0; top: 0; }
.panel { position: absolute; left: 640px; top: 168px; width: 590px; height: 376px; font-size: 15px; color: var(--ink2); line-height: 1.38; }
.ex { position: absolute; left: 0; width: 590px; }
.f { margin-top: 2px; }
.panel b { color: var(--ink); font-weight: 600; }
.gold { color: var(--gold); }
.ink3 { color: var(--ink3); font-size: 13px; }
.note { font-size: 13px; color: var(--ink3); margin-top: 2px; }
.note b { color: var(--ink2); }
.chk { font-size: 13px; color: #8fd3b8; margin-left: 8px; }
.ex5 { font-size: 19px; color: var(--ink); }
.ex6 { border-top: 1px solid var(--rule); padding-top: 8px; font-size: 15px; }
.big { font-size: 24px; }
.plain { font-size: 15px; color: var(--ink); margin-top: 4px; }
</style>
