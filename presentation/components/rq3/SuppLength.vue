<script setup lang="ts">
// RQ3 supplementary D: the round effect against the length-only control (extended analysis steps 2-3,
// full_ext_length_comparison.csv; paired article bootstrap, all 7 datasets pooled, per-dataset consistency).
// Raw macro-F1 throughout (chance-corrected = raw / 0.75 for differences); the gap-closed share is scale-free.
import { rq3Full } from '../../data'
import { fmtSigned, REPR } from './repr'

const L = rq3Full.length
const K = rq3Full.length_consistency
const M = REPR.map(r => ({ ...r, x: L[r.k], c: K[r.k] }))
const ci = (x: any, k: string, d = 3) => `${fmtSigned(x[k], d)} [${fmtSigned(x[`${k}_ci_low`], d)}, ${fmtSigned(x[`${k}_ci_high`], d)}]`
const pc = (v: number) => `${(100 * v).toFixed(0)}%`
const text = M.filter(m => m.k !== 'length_only')
const unmatched = Math.max(...M.map(m => m.x.matched_unmatched_mass))
</script>

<template>
  <div class="sl">
    <div class="cap">All gains in raw macro-F1 (chance-corrected = raw / 0.75); the gap-closed share is the same on both scales; 95% paired article-bootstrap CIs.</div>
    <table><tbody>
      <tr>
        <th>representation</th><th>raw macro-F1<br>T1 → T3</th><th>absolute gain<br>T3 − T1</th><th>gain minus<br>length-only gain</th>
        <th>share of the remaining<br>F1 gap closed</th><th>length-matched gain<br>(sensitivity analysis)</th><th>share of gain<br>surviving</th>
      </tr>
      <tr v-for="m in M" :key="m.k">
        <td :style="{ color: m.color }">{{ m.short }}</td>
        <td class="num">{{ m.x.f1_T1.toFixed(3) }} → {{ m.x.f1_T3.toFixed(3) }}</td>
        <td class="num">{{ ci(m.x, 'gain') }}</td>
        <td class="num">{{ m.k === 'length_only' ? 'reference' : ci(m.x, 'did') }}</td>
        <td class="num">{{ pc(m.x.rer) }} [{{ pc(m.x.rer_ci_low) }}, {{ pc(m.x.rer_ci_high) }}]</td>
        <td class="num">{{ m.k === 'length_only' ? '0 by construction' : ci(m.x, 'matched_gain') }}</td>
        <td class="num">{{ m.k === 'length_only' ? '–' : pc(m.x.matched_share_of_gain) }}</td>
      </tr>
    </tbody></table>
    <div class="cons">
      <b>Per dataset (of 7):</b>&nbsp;
      <span v-for="m in text" :key="m.k"><span :style="{ color: m.color }">{{ m.short }}</span>: gain minus length-only CI below 0 in {{ m.c.did_below0 }}, spans 0 in {{ m.c.did_spans0 }}, above 0 in {{ m.c.did_above0 }}; gap-closed share larger than length's in {{ m.c.rer_diff_above0 }}; matched gain above 0 in {{ m.c.matched_above0 }}. </span>
    </div>
    <div class="cols">
      <div>
        <div class="h">The three analyses (same resampled articles)</div>
        <div class="p"><b>Absolute gain minus length-only gain:</b> ignores the ceiling; a model near 0.84 has less room to grow than one near 0.48.</div>
        <div class="p"><b>Share of the remaining F1 gap closed</b> = (F1<sub>T3</sub> − F1<sub>T1</sub>) / (1 − F1<sub>T1</sub>): accounts for the ceiling; the same on the raw and chance-corrected scale.</div>
        <div class="p"><b>Length-matched gain:</b> within each true paraphraser, T3 texts are reweighted so the length-only classifier's predictions are distributed as at T1 (weight = T1 share / T3 share of its predicted label); the model's T3 macro-F1 is recomputed with these weights. Weights are re-estimated in every bootstrap replicate; T1 mass left unmatched: {{ (100 * unmatched).toFixed(1) }}%.</div>
      </div>
      <div>
        <div class="h">What it supports</div>
        <div class="p">The fingerprint strengthens, and the strengthening is not fully accounted for by the length classifier's own improvement: {{ pc(Math.min(...text.map(m => m.x.matched_share_of_gain))) }}–{{ pc(Math.max(...text.map(m => m.x.matched_share_of_gain))) }} of the gain survives the reweighting.</div>
        <div class="h">What it does not support</div>
        <div class="p">That the fingerprint is independent of length (it matches on one 4-feature classifier's decision, not on length itself; n-gram models can carry length information non-linearly), that the linguistic models gain more in absolute terms (they do not), or any causal claim (rounds are cumulative).</div>
        <div class="p ink3">"Length" = log word count, log sentence count, mean sentence length and mean word length.</div>
      </div>
    </div>
  </div>
</template>

<style scoped>
.sl { position: absolute; inset: 0 64px; }
.cap { font-size: 12.5px; color: var(--ink3); margin-bottom: 4px; }
table { width: 100%; border-collapse: collapse; font-size: 13px; }
th { font-weight: 500; color: var(--ink3); font-size: 11.5px; text-align: left; padding: 0 8px 6px; line-height: 1.25; vertical-align: bottom; }
td { padding: 6px 8px; border-top: 1px solid var(--grid); color: var(--ink2); white-space: nowrap; }
.cons { font-size: 12px; color: var(--ink2); line-height: 1.5; margin: 10px 0 0; }
.cons b { color: var(--ink); font-weight: 600; }
.cols { display: grid; grid-template-columns: 1fr 1fr; gap: 34px; margin-top: 12px; }
.h { font-size: 14px; color: var(--ink); margin: 0 0 4px; }
.p + .h { margin-top: 10px; }
.p { font-size: 12.5px; line-height: 1.45; color: var(--ink2); margin-bottom: 5px; }
.p b { color: var(--ink); font-weight: 600; }
</style>
