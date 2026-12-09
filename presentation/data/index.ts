// Typed access to the generated data files. Components import from here, never from the JSON directly, so a schema
// change is handled in one place. Regenerate the JSON with the scripts in ../scripts (see README).
import examplesJson from './examples.json'
import pcaJson from './pca_rq3.json'
import resultsJson from './results.json'
import rq2ExampleJson from './rq2_example.json'
import type { ParaKey } from '../theme/tokens'

export const results = resultsJson as any
export const examples = examplesJson as any
export const pca = pcaJson as any
export const rq2Example = rq2ExampleJson as any

export interface CurvePoint { round: number; mean: number; lo: number; hi: number; n?: number; definitional?: boolean }
export interface StagePoint { stage: string; f1: number; lo: number; hi: number; retained?: number | null; gain?: number | null }

/** RQ1 retained-scale curve T0..T3 (T0 = 1 by definition) for one metric and paraphraser. */
export function rq1Curve(metric: string, p: ParaKey): CurvePoint[] {
  return results.rq1.curves[metric][p]
}

/** RQ2 full-corpus macro-F1 by stage (pooled over 7 datasets). The original's T0 point is prepended. */
export function rq2Curve(p: ParaKey | 'original', model = 'tfidf_char', ablation = 'opening_removed'): StagePoint[] {
  const m = results.rq2.full[ablation][model]
  const t0 = m.original[0]
  return p === 'original' ? [t0] : [t0, ...m[p]]
}

export const corpus = results.corpus
export const meta = results._meta

// RQ3, paraphraser fingerprint on the full corpus (Sam's run + the extended analysis). Built by scripts/build_data.py
// from data/sources/rq3_full/ (validated snapshot).
import fingerprintExampleJson from './fingerprint_example.json'

export const rq3Full = results.rq3_full as any
// The translation pathway's data (data/translation.json, scripts/build_translation_data.py) is not used by the active
// deck: Part II (translation) is contributed separately. See archive/translation/README.md to re-export it.
/** One real original (T0) and its four T3 rewrites: scripts/find_fingerprint_example.py. Illustration only. */
export const fingerprintExample = fingerprintExampleJson as any
export const metaRq3Sources = results._meta.sources_rq3 as { path: string; sha256: string; rows: number | null }[]

/** Raw macro-F1 T1..T3 (and CI) of one representation, all 7 datasets pooled. */
export function rq3FullCurve(model: string): { stage: string; f1: number; lo: number; hi: number }[] {
  return ['T1', 'T2', 'T3'].map(s => ({ stage: s, ...rq3Full.main[model][s] }))
}
