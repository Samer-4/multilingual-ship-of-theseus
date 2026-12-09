// Design tokens shared by every component. Change a colour here and it changes on every slide.
// Paraphraser hues were validated with the dataviz palette checker on the navy surface (#0c1424):
// lightness band, chroma floor, contrast and the normal-vision floor pass for all pairs; colour-blind separation
// is in the 6-8 warn band, so every chart also uses a marker shape and/or a direct text label.

export const C = {
  bg: '#0c1424',
  bg2: '#111c30',
  ink: '#eef1f6',
  ink2: '#aab5c7',
  ink3: '#6f7d94',
  grid: '#1b2740',
  rule: '#2a3854',
  gold: '#f2c14e', // math accent: matches, maxima, the thing to look at
  ivory: '#efe6d2', // the original text (T0)
  sky: '#8fb8de', // neutral vectors / illustrative data
  dim: '#3a4762', // replaced / mismatched
  oldWood: '#7a5638',
  oldWood2: '#694a30',
  newWood: '#d8bb8a',
  newWood2: '#c9a974',
} as const

export type ParaKey = 'chatgpt' | 'palm' | 'dipper' | 'pegasus'
export type Marker = 'circle' | 'square' | 'triangle' | 'diamond'

export const PARAPHRASERS: Record<ParaKey, { label: string; color: string; marker: Marker }> = {
  chatgpt: { label: 'ChatGPT', color: '#14b392', marker: 'circle' },
  palm: { label: 'PaLM', color: '#3d8fef', marker: 'square' },
  dipper: { label: 'Dipper', color: '#e8742c', marker: 'triangle' },
  pegasus: { label: 'Pegasus', color: '#d65ac0', marker: 'diamond' },
}
export const PARA_ORDER: ParaKey[] = ['chatgpt', 'palm', 'dipper', 'pegasus']

// Round-trip translators (supplementary slides only): muted, always dashed so they never read as paraphrasers.
export const TRANSLATORS = {
  madlad: { label: 'MADLAD-400-3B', color: '#b8a07a' },
  nllb: { label: 'NLLB-200-1.3B', color: '#9fb0c8' },
  qwen: { label: 'Qwen3-4B', color: '#b49ad6' },
} as const

export const SOURCES = ['Human', 'BigScience', 'Eleuther-AI', 'LLAMA', 'OpenAI', 'PaLM', 'Tsinghua'] as const

// audience-facing names of the corpus' seven datasets (the data keys stay as they are)
export const DATASET_LABEL: Record<string, string> = { cmv: 'CMV', eli5: 'ELI5', sci_gen: 'SciGen', tldr: 'TL;DR', wp: 'WP', xsum: 'XSum', yelp: 'Yelp' }

export const SECTIONS = ['Intro', 'RQ1', 'RQ2', 'RQ3', 'Multilingual'] as const // 'Conclusion' was used only by the archived collective conclusion

// SVG path for a marker centred on (0,0) with "radius" r: used in legends, scatter points and line ends.
export function markerPath(m: Marker, r = 5): string {
  switch (m) {
    case 'square':
      return `M${-r * 0.88},${-r * 0.88}h${r * 1.76}v${r * 1.76}h${-r * 1.76}Z`
    case 'triangle':
      return `M0,${-r * 1.1}L${r * 1.05},${r * 0.75}L${-r * 1.05},${r * 0.75}Z`
    case 'diamond':
      return `M0,${-r * 1.2}L${r * 1.05},0L0,${r * 1.2}L${-r * 1.05},0Z`
    default:
      return `M${r},0A${r},${r} 0 1,1 ${-r},0A${r},${r} 0 1,1 ${r},0Z`
  }
}
