// Shared data access and encodings for the Journey to the West deck (journey-to-the-west.md). Numbers come only from
// data/degree_zero.json, built by scripts/build_degree_zero.py from Shushruth/results/.
import dzJson from '../../data/degree_zero.json'

export const dz = dzJson as any

export const TRANSLATORS = ['Qwen3-4B', 'Gemma3-4B', 'Phi4-mini', 'NLLB-600M'] as const
export type Pivot = 'es' | 'zh'
export const PIVOTS: Pivot[] = ['es', 'zh']
export const cell = (t: string, p: Pivot) => `${t}·${p}`

// Pivot is the encoded dimension: Spanish = circle, Chinese = square, each with its own hue and a text label.
// Hues avoid the paraphraser palette of the main deck; ChatGPT x1 keeps its main-deck green as the reference.
export const PIVOT_STYLE: Record<Pivot, { label: string; color: string; marker: 'circle' | 'square' }> = {
  es: { label: 'via Spanish', color: '#8fb8de', marker: 'circle' },
  zh: { label: 'via Chinese', color: '#e58fa4', marker: 'square' },
}
export const REF_COLOR = '#14b392'
export const SHORT: Record<string, string> = {
  'Qwen3-4B': 'Qwen3-4B',
  'Gemma3-4B': 'Gemma 3 4B',
  'Phi4-mini': 'Phi-4-mini',
  'NLLB-600M': 'NLLB-600M',
}

export const pct = (v: number, d = 0) => `${(v * 100).toFixed(d)}%`
