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

export interface Rq3Point { stage: string; f1: number; lo: number; hi: number; corrected: number; clo: number; chi: number; n_texts: number }
export function rq3Main(model: string, family: 'paraphrase' | 'translation' = 'paraphrase'): Rq3Point[] {
  return results.rq3.main[family][model]
}

export const corpus = results.corpus
export const meta = results._meta
