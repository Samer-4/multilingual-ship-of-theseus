<script setup lang="ts">
// RQ3 supplementary E: the paired fingerprint evidence (extended analysis v2: full_ext_fingerprints.csv,
// full_ext_feature_patterns.csv). Counts at several |d| thresholds, the criterion, why it is stricter than the v1
// check, and selected paired effect sizes against each competitor and against the originals (T0).
import { PARA_ORDER, PARAPHRASERS } from '../../theme/tokens'
import type { ParaKey } from '../../theme/tokens'
import { rq3Full } from '../../data'
import { fmtMinus } from './repr'

const cnt = rq3Full.fingerprint_counts
const pat = rq3Full.patterns
const sel = PARA_ORDER.map(p => ({ p, rows: rq3Full.fingerprints[p].slice(0, 2) }))
const oth = (p: ParaKey) => PARA_ORDER.filter(q => q !== p)
const d2 = (v: number) => (v >= 0 ? '+' : '') + fmtMinus(v, 2)
const maxHalf = Math.max(...sel.flatMap(s => s.rows.flatMap((r: any) => Object.values(r.d).map((x: any) => (x.hi - x.lo) / 2))))
</script>

<template>
  <div class="fe">
    <div class="left">
      <table class="cnt"><tbody>
        <tr><th></th><th>distinctive<br>at T3</th><th>at T1</th><th>min |d|<br>≥ 0.3</th><th>≥ 0.5</th><th>≥ 0.8</th><th>moves away<br>from its T0</th></tr>
        <tr v-for="p in PARA_ORDER" :key="p">
          <td :style="{ color: PARAPHRASERS[p].color }">{{ PARAPHRASERS[p].label }}</td>
          <td class="num big">{{ cnt[p].T3 }}</td><td class="num">{{ cnt[p].T1 }}</td><td class="num">{{ cnt[p]['min_d_0.3'] }}</td>
          <td class="num">{{ cnt[p]['min_d_0.5'] }}</td><td class="num">{{ cnt[p]['min_d_0.8'] }}</td><td class="num">{{ cnt[p].moves_away }}</td>
        </tr>
      </tbody></table>
      <div class="p ink3">Counts of 187 features. They depend on the threshold; the ranking (Pegasus, Dipper, ChatGPT, PaLM) does not.</div>
      <div class="h">Criterion (v2)</div>
      <div class="p">For paraphraser p and feature f at T3: on the <b>same original documents</b>, d = mean(x<sub>p</sub> − x<sub>q</sub>) / SD of f over all rewrites of that dataset and round, against <b>each</b> other paraphraser q separately. Distinctive when, for all three q: |d| ≥ 0.2 in one direction, the 95% article-bootstrap CI excludes 0, and the sign holds in ≥ 6 of 7 datasets. The comparison with the paraphraser's own originals (T0) is reported separately.</div>
      <div class="p">No multiple-comparison correction: with ~16,700 documents almost every CI excludes 0, so the effect-size and consistency rules carry the decision; the counts are descriptive.</div>
      <div class="h">Why stricter than the first check (v1)</div>
      <div class="p">v1 compared p with the <b>mean</b> of the other three, so one extreme paraphraser (Dipper's curly quotes) made the rest look distinctive. Under v2, {{ pat.n_v1_verified_not_distinctive }} of the {{ pat.n_v1_verified }} classifier coefficients v1 called "verified" are only partly distinctive.</div>
    </div>
    <div class="right">
      <div class="h">Selected paired effect sizes at T3 (d)</div>
      <div v-for="s in sel" :key="s.p" class="blk">
        <div class="bh" :style="{ color: PARAPHRASERS[s.p].color }">{{ PARAPHRASERS[s.p].label }}{{ cnt[s.p].T3 ? '' : ' · best candidates, not distinctive' }}</div>
        <div v-for="r in s.rows" :key="r.feature" class="row">
          <span class="fn">{{ r.direction }} {{ r.name }}</span>
          <span class="num">vs <template v-for="q in oth(s.p)" :key="q">{{ PARAPHRASERS[q].label }} {{ d2(r.d[q].v) }} · </template>vs T0 {{ d2(r.d.original.v) }}</span>
        </div>
      </div>
      <div class="p ink3">95% CIs of these d's: at most ±{{ maxHalf.toFixed(3) }}. Full table: data/sources/rq3_full/full_ext_fingerprints.csv.</div>
    </div>
  </div>
</template>

<style scoped>
.fe { position: absolute; inset: 0 64px; display: grid; grid-template-columns: 1fr 1fr; gap: 36px; }
table.cnt { border-collapse: collapse; font-size: 13px; margin-bottom: 4px; }
th { font-weight: 500; color: var(--ink3); font-size: 11px; text-align: center; padding: 0 9px 4px; line-height: 1.2; vertical-align: bottom; }
td { padding: 3px 9px; color: var(--ink2); text-align: center; border-top: 1px solid var(--grid); }
td:first-child { text-align: left; }
td.big { color: var(--ink); font-weight: 650; font-size: 15px; }
.h { font-size: 14px; color: var(--ink); margin: 10px 0 3px; }
.p { font-size: 12.5px; line-height: 1.45; color: var(--ink2); }
.p b { color: var(--ink); font-weight: 600; }
.blk { margin: 6px 0 8px; }
.bh { font-size: 13.5px; margin-bottom: 2px; }
.row { font-size: 12px; color: var(--ink2); line-height: 1.45; display: flex; flex-direction: column; }
.fn { color: var(--ink); }
</style>
