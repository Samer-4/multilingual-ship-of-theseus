<script setup lang="ts">
// RQ3 supplementary C: cross-round generalisation on the full corpus (Sam's full_scores_cross_round.csv): train on
// ONE round's rewrites of the training articles, test on every round of the held-out articles. Plus Sam's
// leave-one-source-out and typography-control tables (full_scores_leave_one_source_out.csv,
// full_typography_controls.csv; both chance-corrected in his tables).
import { rq3Full } from '../../data'
import { goldRamp } from '../../utils/chart'
import { fmtMinus, REPR } from './repr'

const S = ['T1', 'T2', 'T3']
const cr = rq3Full.cross_round
const M = REPR.filter(r => cr[r.k])
const lo = Math.min(...M.flatMap(m => S.flatMap(a => S.map(b => cr[m.k][a][b].f1))))
const hi = Math.max(...M.flatMap(m => S.flatMap(a => S.map(b => cr[m.k][a][b].f1))))
const col = (v: number) => goldRamp((v - lo) / (hi - lo))
const loso = M.map(m => ({ ...m, v: Object.entries(rq3Full.loso[m.k]).map(([s, x]: any) => ({ s, ...x })) }))
const typo = rq3Full.typography
</script>

<template>
  <div class="cr">
    <div v-for="m in M" :key="m.k" class="hm">
      <div class="mt" :style="{ color: m.color }">{{ m.label }}</div>
      <table><tbody>
        <tr><th></th><th v-for="b in S" :key="b">test {{ b }}</th></tr>
        <tr v-for="a in S" :key="a"><th class="rh">train {{ a }}</th>
          <td v-for="b in S" :key="b" :style="{ background: col(cr[m.k][a][b].f1), color: cr[m.k][a][b].f1 > (lo + hi) / 2 ? '#0c1424' : '#eef1f6' }"
              :class="{ diag: a === b }" :title="`[${cr[m.k][a][b].lo.toFixed(3)}, ${cr[m.k][a][b].hi.toFixed(3)}]`">{{ cr[m.k][a][b].f1.toFixed(3) }}</td>
        </tr>
      </tbody></table>
      <div class="d">Trained on T1 only: T1 {{ cr[m.k].T1.T1.f1.toFixed(3) }} → T3 {{ cr[m.k].T1.T3.f1.toFixed(3) }}</div>
    </div>
    <div class="side">
      <div class="h">Raw macro-F1, all 7 datasets pooled</div>
      <div class="p">A model trained on the first rewrite scores <b>higher</b> on the third: the same fingerprint, stronger, not a different one. Diagonal: train and test on the same round (outlined).</div>
      <div class="h">Leave one original source out (chance-corrected)</div>
      <div v-for="m in loso" :key="m.k" class="p"><span :style="{ color: m.color }">{{ m.short }}</span>: {{ Math.min(...m.v.map((x: any) => x.corrected)).toFixed(2) }}–{{ Math.max(...m.v.map((x: any) => x.corrected)).toFixed(2) }} across the 7 held-out sources</div>
      <div class="h">Typography controls (chance-corrected, T1–T3)</div>
      <div v-for="t in typo" :key="t.control" class="p">{{ t.control }}: {{ t.full.toFixed(3) }} → {{ t.control_score.toFixed(3) }} ({{ fmtMinus(t.control_score - t.full, 3) }})</div>
    </div>
  </div>
</template>

<style scoped>
.cr { position: absolute; inset: 0 64px; display: grid; grid-template-columns: 1fr 1fr 1.15fr; gap: 30px; }
.mt { font-size: 15px; margin-bottom: 6px; }
table { border-collapse: separate; border-spacing: 3px; }
th { font-weight: 500; color: var(--ink3); font-size: 12px; padding: 0 6px; }
th.rh { text-align: right; }
td { width: 76px; height: 54px; text-align: center; font-size: 15px; border-radius: 3px; font-variant-numeric: tabular-nums; }
td.diag { outline: 1.5px solid var(--ink); }
.d { font-size: 12.5px; color: var(--ink2); margin-top: 8px; }
.side .h { font-size: 14px; color: var(--ink); margin: 0 0 4px; }
.side .h ~ .h { margin-top: 16px; }
.p { font-size: 13px; line-height: 1.5; color: var(--ink2); }
.p b { color: var(--ink); font-weight: 600; }
</style>
