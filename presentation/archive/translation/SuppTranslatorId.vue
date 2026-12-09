<script setup lang="ts">
// RQ3 supplementary: how Shushruth's translator- and pivot-identification (slide 13, bottom panel) was scored, and its
// status. Everything from data/translation.json -> shushruth (scripts/build_translation_data.py), which reads the
// byte-identical PR #2 snapshot in data/sources/rq3_translation_shushruth/ (scripts/sync_shushruth_sources.py).
import { shushruth as sh, translation } from '../../data'

const id = sh.identification
const pr = sh.source.pull_request
const snap = translation._meta.sources.find((s: any) => s.path.endsWith('rq3_translation_shushruth/theseus_summary.json'))
const within = Object.values(id.pivot.within).map((e: any) => e.accuracy)
const pct = (v: number) => `${(100 * v).toFixed(1)}%`
const frac = (e: any) => `${e.correct.toLocaleString()} / ${e.n.toLocaleString()} = ${pct(e.accuracy)}`
const labels = sh.translators.map((t: string) => sh.translator_labels[t]).join(', ')
</script>

<template>
  <div class="ti">
    <div>
      <div class="h">Design and protocol (from his notebook code)</div>
      <ul>
        <li><b>Texts:</b> {{ sh.n_texts.toLocaleString() }} XSum test texts of the Ship of Theseus corpus (7 source authors), kept only if clean in all {{ sh.n_cells }} cells; one round trip each, English → pivot → English.</li>
        <li><b>Translators:</b> {{ labels }}; <b>pivots:</b> Spanish, Chinese.</li>
        <li><b>Classifier:</b> {{ sh.protocol.features }}; {{ sh.protocol.classifier }}. Also 500 most frequent words (z-scored), C = 0.1.</li>
        <li><b>Folds:</b> 5 grouped folds (GroupKFold), one run, no confidence intervals. The group is the corpus <b>article key</b>: item ids are <span class="m">dataset|source|key</span> and every source's version of an article shares the key, so all versions and round trips of an article stay in one fold (checked in his code and in the corpus).</li>
        <li><b>Typography:</b> curly quotes, dashes and ellipses normalised before analysis.</li>
        <li><b>Accuracy</b> (shown on slide 13): translator {{ frac(id.translator.all) }} (chance 25%); within Spanish {{ frac(id.translator.es) }}; within Chinese {{ frac(id.translator.zh) }}; pivot {{ frac(id.pivot.all) }} (chance 50%), {{ pct(Math.min(...within)) }}–{{ pct(Math.max(...within)) }} within each translator. Word frequencies: translator {{ pct(id.mfw.translator_all.accuracy) }}, pivot {{ pct(id.mfw.pivot_all.accuracy) }}.</li>
        <li><b>His "κ":</b> (accuracy − 1/k) / (1 − 1/k), a correction against a fixed uniform chance, not computed from the predicted label frequencies (translator {{ id.translator.all.uniform_chance_corrected.toFixed(2) }}, pivot {{ id.pivot.all.uniform_chance_corrected.toFixed(2) }}). Every text is in all 8 cells, so the classes are exactly balanced (each accuracy × n is a whole number), and only under that balance does it equal Cohen's κ.</li>
      </ul>
    </div>
    <div>
      <div class="h">Status</div>
      <ul>
        <li><b>Provisional.</b> From pull request #{{ pr.number }} (commit {{ pr.commit.slice(0, 7) }}, not merged): {{ sh.source.file }} → {{ sh.source.key }}, copied byte for byte (SHA-256 {{ snap.sha256.slice(0, 12) }}…) to data/sources/rq3_translation_shushruth/.</li>
        <li>The report on main describes an <b>earlier run</b> of this study (3 translators, 3,134 texts) with different values. Not reconciled here: pending Shushruth's confirmation of which run is authoritative.</li>
        <li>His summary file merges two runs; the identification results are from the latest run (only the BERT attribution and consensus-selection results were carried over).</li>
      </ul>
      <div class="h">Kept separate</div>
      <ul>
        <li>Our round-trip experiment (top of slide 13) differs in translators (only Qwen3-4B is shared; NLLB differs in size), texts (193), rounds (3 vs 1), metric (macro-F1 vs accuracy) and typography (raw vs normalised). The two are not pooled and share no axis.</li>
        <li>Neither translation experiment is compared with the paraphrasers: the two pathways are analysed separately.</li>
      </ul>
    </div>
  </div>
</template>

<style scoped>
.ti { position: absolute; inset: 0 64px; display: grid; grid-template-columns: 1.15fr 1fr; gap: 40px; }
.h { font-size: 14.5px; color: var(--ink); margin: 0 0 4px; }
ul + .h { margin-top: 10px; }
ul { margin: 0; padding-left: 18px; }
li { font-size: 12.6px; line-height: 1.45; color: var(--ink2); margin-bottom: 4px; }
li b { color: var(--ink); font-weight: 600; }
.m { font-family: var(--mono); font-size: 11.5px; }
</style>
