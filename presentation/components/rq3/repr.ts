// RQ3 only: the four representations (separate classifier experiments). Hues sit away from the paraphraser palette
// (green / blue / orange / pink) so a line never reads as a paraphraser; length-only is always dashed and muted.
export const REPR = [
  { k: 'tfidf_char', label: 'Character n-grams', short: 'char n-grams', color: '#8fb8de', dash: '' },
  { k: 'tfidf_word', label: 'Word n-grams', short: 'word n-grams', color: '#c9b6e8', dash: '' },
  { k: 'stylometric', label: 'Stylometric features', short: 'stylometric', color: '#f2c14e', dash: '' },
  { k: 'length_only', label: 'Length only (control)', short: 'length only', color: '#6f7d94', dash: '6 5' },
] as const

export const fmtSigned = (v: number, d = 3) => `${v >= 0 ? '+' : '−'}${Math.abs(v).toFixed(d)}`
export const fmtMinus = (v: number, d = 2) => (v < 0 ? `−${Math.abs(v).toFixed(d)}` : v.toFixed(d))
