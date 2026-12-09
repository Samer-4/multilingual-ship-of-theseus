<script setup lang="ts">
// RQ3 supplementary: statistical rigour and reproducibility (results.json -> rq3_full.cohort / reproduction /
// internal_checks / refit / manifest; _meta.sources_rq3). Paraphrasing only.
import { metaRq3Sources, rq3Full as f } from '../../data'

const exact = f.reproduction.filter((r: any) => r.status === 'match').length
const maxDiff = Math.max(...f.reproduction.map((r: any) => r.max_abs_diff))
const wp = Object.keys(f.refit.by_dataset_fold).every(k => k.startsWith('wp/'))
</script>

<template>
  <div class="rg">
    <div>
      <div class="h">Design</div>
      <ul>
        <li><b>Article-grouped cross-validation:</b> {{ f.cohort.folds }} folds by article (seed 6120); all 12 rewrites of an article stay on one side; separate classifiers per dataset; trained on T1–T3 pooled, scored per round.</li>
        <li><b>Paired article bootstrap</b> (1,000 replicates): every compared quantity (T3 vs T1, a model vs length-only, one paraphraser vs another) uses the same resampled articles.</li>
        <li><b>Full corpus:</b> the paraphraser results use {{ f.cohort.n_originals.toLocaleString() }} originals, {{ f.cohort.n_articles.toLocaleString() }} articles, {{ f.cohort.n_datasets }} datasets, the same originals as RQ1 and RQ2.</li>
      </ul>
      <div class="h">Reproduction</div>
      <ul>
        <li><b>{{ exact }} / {{ f.reproduction.length }}</b> of Sam's published full-corpus tables recomputed exactly from his cached predictions (largest difference {{ maxDiff.toExponential(1) }}); {{ f.internal_checks }} internal checks exact.</li>
        <li>Refit stylometric fold models agree with his held-out predictions on <b>{{ (100 * f.refit.agreement).toFixed(2) }}%</b> of {{ f.refit.n.toLocaleString() }} texts. The {{ f.refit.n_disagree }} disagreements are {{ wp ? 'all in wp, ' : '' }}near-ties (top-two probability margin median {{ f.refit.margin_dis_median.toFixed(3) }}, max {{ f.refit.margin_dis_max.toFixed(3) }}, vs {{ f.refit.margin_all_median.toFixed(2) }} for all texts). Consistent with numerical differences between platforms; the cause is not established.</li>
      </ul>
    </div>
    <div>
      <div class="h">Limitations</div>
      <ul>
        <li><b>One repeat</b> of the full-corpus cross-validation ({{ f.cohort.folds }} × {{ f.cohort.repeats }}): CIs cover article sampling, not fold-assignment variability.</li>
        <li>Coefficients, permutation drops and paired d's are <b>predictive or descriptive</b>, not causal; the rounds are cumulative.</li>
        <li>Results describe these four SoT paraphrasers and their settings on seven English datasets, not paraphrasers in general.</li>
      </ul>
      <div class="h">Provenance</div>
      <div class="p">{{ metaRq3Sources.length }} RQ3 inputs with SHA-256 in results.json → _meta.sources_rq3; the full-corpus tables are a validated snapshot (data/sources/rq3_full/MANIFEST.json, copied {{ f.manifest.copied.slice(0, 10) }}).</div>
    </div>
  </div>
</template>

<style scoped>
.rg { position: absolute; inset: 0 64px; display: grid; grid-template-columns: 1fr 1fr; gap: 40px; }
.h { font-size: 14.5px; color: var(--ink); margin: 0 0 4px; }
ul + .h { margin-top: 10px; }
ul { margin: 0; padding-left: 18px; }
li, .p { font-size: 12.8px; line-height: 1.45; color: var(--ink2); margin-bottom: 4px; }
li b { color: var(--ink); font-weight: 600; }
</style>
