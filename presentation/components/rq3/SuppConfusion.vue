<script setup lang="ts">
// RQ3 supplementary B: T3 confusion matrices (row shares, all 7 datasets pooled; extended analysis
// full_ext_confusion.csv), recall change T1 -> T3 (diagonal) and per-class F1 by round (full_ext_per_class_by_round).
import { PARA_ORDER, PARAPHRASERS } from '../../theme/tokens'
import { rq3Full } from '../../data'
import { goldRamp } from '../../utils/chart'
import { REPR } from './repr'

const conf = rq3Full.confusion
const pc = rq3Full.per_class
const M = REPR.filter(r => conf[r.k])
const cellCol = (v: number) => goldRamp(v)
const ink = (v: number) => (v > 0.55 ? '#0c1424' : '#eef1f6')
const PCM = M.filter(m => m.k === 'tfidf_char' || m.k === 'stylometric')
const maxCI = Math.max(...M.flatMap(m => PARA_ORDER.flatMap(t => PARA_ORDER.map(p => (conf[m.k].T3[t][p].hi - conf[m.k].T3[t][p].lo) / 2))))
</script>

<template>
  <div class="sc">
    <div class="mats">
      <div v-for="m in M" :key="m.k" class="mat">
        <div class="mt" :style="{ color: m.color }">{{ m.label }}</div>
        <table><tbody>
          <tr><th class="corner">true ↓ predicted →</th><th v-for="p in PARA_ORDER" :key="p">{{ PARAPHRASERS[p].label }}</th></tr>
          <tr v-for="t in PARA_ORDER" :key="t">
            <th class="rh">{{ PARAPHRASERS[t].label }}</th>
            <td v-for="p in PARA_ORDER" :key="p" :style="{ background: cellCol(conf[m.k].T3[t][p].share), color: ink(conf[m.k].T3[t][p].share) }" :class="{ diag: t === p }"
                :title="`${conf[m.k].T3[t][p].share.toFixed(3)} [${conf[m.k].T3[t][p].lo.toFixed(3)}, ${conf[m.k].T3[t][p].hi.toFixed(3)}] · T1 ${conf[m.k].T1[t][p].share.toFixed(3)}`">
              {{ (100 * conf[m.k].T3[t][p].share).toFixed(1) }}
            </td>
          </tr>
        </tbody></table>
        <div class="d">recall T1 → T3: <span v-for="(p, j) in PARA_ORDER" :key="p" class="num">{{ j ? ' · ' : '' }}{{ PARAPHRASERS[p].label }} {{ conf[m.k].T1[p][p].share.toFixed(2) }} → {{ conf[m.k].T3[p][p].share.toFixed(2) }}</span></div>
      </div>
    </div>
    <div class="pcw">
      <div class="h">Per-class F1 by round (raw; word n-grams and length in results.json)</div>
      <table class="pc"><tbody>
        <tr><th></th><th v-for="m in PCM" :key="m.k" colspan="3" :style="{ color: m.color }">{{ m.short }}</th></tr>
        <tr><th></th><template v-for="m in PCM" :key="`s${m.k}`"><th v-for="s in ['T1', 'T2', 'T3']" :key="s" class="sub">{{ s }}</th></template></tr>
        <tr v-for="p in PARA_ORDER" :key="p">
          <th class="rh" :style="{ color: PARAPHRASERS[p].color }">{{ PARAPHRASERS[p].label }}</th>
          <template v-for="m in PCM" :key="`v${m.k}`"><td v-for="s in ['T1', 'T2', 'T3']" :key="s" class="num">{{ pc[m.k][s][p].f1.toFixed(3) }}</td></template>
        </tr>
      </tbody></table>
      <div class="note">
        <b>Cells:</b> share of the true paraphraser's T3 texts given each label, in % (rows sum to 100); the diagonal is recall.
        <b>Per-class F1</b> combines a paraphraser's precision and recall; <b>macro-F1</b> is the mean of the four.
        All values raw, all 7 datasets pooled; 95% article-bootstrap CIs on hover (at most ±{{ (100 * maxCI).toFixed(1) }} points).
      </div>
    </div>
  </div>
</template>

<style scoped>
.sc { position: absolute; inset: 0 64px; display: grid; grid-template-columns: 1fr 360px; gap: 28px; }
.mats { display: grid; grid-template-columns: 1fr 1fr; gap: 14px 22px; }
.mt { font-size: 14px; margin-bottom: 3px; }
table { border-collapse: separate; border-spacing: 2px; font-size: 12px; }
th { font-weight: 500; color: var(--ink3); font-size: 11px; padding: 0 4px; }
th.corner { font-size: 9.5px; text-align: left; }
th.rh { text-align: right; color: var(--ink2); }
td { width: 58px; height: 26px; text-align: center; border-radius: 2px; font-variant-numeric: tabular-nums; }
td.diag { font-weight: 700; outline: 1.5px solid var(--ink); }
.d { font-size: 10.5px; color: var(--ink3); margin-top: 2px; }
.pcw .h { font-size: 14px; color: var(--ink); margin-bottom: 6px; }
table.pc td { width: 36px; height: 22px; color: var(--ink2); font-size: 11.5px; background: var(--bg2); }
th.sub { font-size: 10px; }
.note { font-size: 12.5px; line-height: 1.5; color: var(--ink2); margin-top: 14px; }
.note b { color: var(--ink); font-weight: 600; }
</style>
