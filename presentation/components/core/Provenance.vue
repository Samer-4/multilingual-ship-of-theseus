<script setup lang="ts">
// Supplementary: where every number in the deck comes from, and the checks build_data.py ran on it.
import { meta, pca } from '../../data'

const checks: { check: string; ok: boolean }[] = meta.checks
const groups = ['rq1', 'rq2', 'rq3', 'corpus'].map(g => ({ g, n: checks.filter(c => c.check.startsWith(g)).length }))
</script>

<template>
  <div class="prov">
    <div class="col">
      <div class="h">Result tables read ({{ meta.sources.length }})</div>
      <div v-for="s in meta.sources" :key="s.path" class="src mono">{{ s.path }} <span class="ink3">· {{ s.sha256.slice(0, 8) }}</span></div>
    </div>
    <div class="col">
      <div class="h">Consistency checks: {{ checks.filter(c => c.ok).length }}/{{ checks.length }} passed</div>
      <div class="chk" v-for="g in groups" :key="g.g">{{ g.g.toUpperCase() }} · {{ g.n }} checks</div>
      <div class="chk ink3">e.g. style = mean of 5 family means (per paraphraser); the RQ2 confusion counts reproduce macro-F1 0.70;
        583,870 pairs; per-dataset originals sum to 16,682; 200,184 = 16,682 × 12 RQ3 rewrites.</div>
      <div class="h" style="margin-top:18px">Computed for this deck</div>
      <div class="chk">PCA (slides 23, 25): {{ pca._generator }} · {{ pca.cohort.documents }} documents rebuilt with RQ3's cohort rule</div>
      <div class="chk">Worked examples (slides 2, 6, 15–16): scripts/build_examples.py (sacrebleu, bert_score, spaCy)</div>
      <div class="chk">RQ3 example text (slide 12): scripts/find_fingerprint_example.py · full-corpus RQ3 tables: data/sources/rq3_full (MANIFEST.json)</div>
      <div class="h" style="margin-top:18px">Missing inputs</div>
      <div class="chk" v-for="m in meta.missing" :key="m">{{ m }} <span class="ink3">(optional input not found)</span></div>
      <div class="chk ink3">Built {{ meta.generated }}</div>
    </div>
  </div>
</template>

<style scoped>
.prov { position: absolute; inset: 0 64px; display: grid; grid-template-columns: 1.15fr 1fr; gap: 48px; }
.h { font-size: 15px; color: var(--ink); margin-bottom: 8px; }
.src { font-size: 11.5px; color: var(--ink2); line-height: 1.55; white-space: nowrap; }
.chk { font-size: 13.5px; color: var(--ink2); line-height: 1.5; }
</style>
