<script setup lang="ts">
// RQ3 slide D: individual paraphraser fingerprints. A REAL original and its four T3 rewrites (verbatim excerpts,
// data/fingerprint_example.json from scripts/find_fingerprint_example.py) illustrate the AGGREGATE fingerprints of
// the paired check (results.json -> rq3_full.fingerprint_counts / fingerprint_features / fingerprints / recall).
// Highlight spans are computed by the script; aggregate values are T3 raw feature means over all 7 datasets.
import { computed, ref } from 'vue'
import { gsap } from 'gsap'
import { useStepTimeline } from '../../composables/useStepTimeline'
import { DATASET_LABEL, markerPath, PARA_ORDER, PARAPHRASERS } from '../../theme/tokens'
import type { ParaKey } from '../../theme/tokens'
import { fingerprintExample as ex, rq3Full } from '../../data'

const root = ref<HTMLDivElement>()
const V = ex.versions
const cnt = rq3Full.fingerprint_counts
const ff = rq3Full.fingerprint_features
const per100 = (v: number) => (100 * v).toFixed(2)
const range = (xs: number[], f: (v: number) => string) => `${f(Math.min(...xs))}–${f(Math.max(...xs))}`
const others = (p: string, feat: string) => Object.entries(ff[p][feat].means).filter(([k]) => k !== 'original').map(([, v]) => v as number)

type Seg = { t: string; cls?: string }
function segments(v: any): Seg[] {
  const out: Seg[] = []
  let i = 0
  for (const s of v.spans) {
    if (s.start > i) out.push({ t: v.excerpt.slice(i, s.start) })
    const cls = s.why.startsWith('long') ? 'hl-long' : s.why.startsWith('curly') ? 'hl-curly'
      : s.why.startsWith('function') ? 'hl-fw' : s.why.startsWith('sentence') ? 'hl-end' : 'hl-comma'
    out.push({ t: v.excerpt.slice(s.start, s.end), cls })
    i = s.end
  }
  if (i < v.excerpt.length) out.push({ t: v.excerpt.slice(i) })
  return out
}
const top3 = (p: ParaKey) => rq3Full.fingerprints[p].slice(0, 3).map((f: any) => `${f.direction} ${f.name}`)
const cards = computed(() => PARA_ORDER.map((p) => {
  const lines: { b?: string; t: string }[] = []
  if (p === 'chatgpt') {
    const w = ff.chatgpt.word_len_mean
    lines.push({ b: `${cnt.chatgpt.T3} distinctive features`, t: '' })
    lines.push({ t: `words ${w.mean.toFixed(2)} characters on average vs ${w.mean_original.toFixed(2)} in the originals` })
    lines.push({ t: `also ${top3('chatgpt').slice(1).join(', ')}` })
  }
  else if (p === 'dipper') {
    const a = ff.dipper.punct_16
    const b = ff.dipper.fw_but
    lines.push({ b: `${cnt.dipper.T3} distinctive features`, t: `, ${cnt.dipper.non_typography} of them not typographic` })
    lines.push({ t: `’ ${per100(a.mean)} per 100 tokens vs ${range(others('dipper', 'punct_16'), per100)} for the others` })
    lines.push({ t: `“but” ${per100(b.mean)} per 100 words vs ${range(others('dipper', 'fw_but'), per100)}` })
  }
  else if (p === 'pegasus') {
    const s = ff.pegasus.sent_len_mean
    const c = ff.pegasus.punct_01
    lines.push({ b: `${cnt.pegasus.T3} distinctive features`, t: '' })
    lines.push({ t: `${s.mean.toFixed(1)} words per sentence vs ${range(others('pegasus', 'sent_len_mean'), v => v.toFixed(1))}` })
    lines.push({ t: `commas ${per100(c.mean)} per 100 tokens vs ${range(others('pegasus', 'punct_01'), per100)}` })
  }
  else {
    lines.push({ b: `${cnt.palm.T3} features pass the strict test`, t: '' })
    lines.push({ t: `still identified: char n-gram recall ${rq3Full.recall.tfidf_char.palm.T3.toFixed(2)} at T3` })
    lines.push({ t: 'through combinations we have not isolated' })
  }
  return { p, v: V[p], segs: segments(V[p]), lines }
}))
const orig = { v: V.original, segs: segments(V.original) }

useStepTimeline(root, (tl) => {
  const q = (s: string) => root.value!.querySelectorAll(s)
  // 1 the four T3 rewrites branch out of the original
  tl.to(q('.branch'), { strokeDashoffset: 0, duration: 0.6, stagger: 0.06 }, 's0')
  tl.to(q('.card'), { opacity: 1, x: 0, y: 0, scale: 1, duration: 0.7, stagger: 0.1, ease: 'power3.out' }, 's0+=0.2')
  tl.addLabel('s1')
  // 2 ChatGPT: longer words
  tl.to(q('.c-chatgpt .hl-long'), { backgroundColor: 'rgba(20,179,146,0.38)', duration: 0.4, stagger: 0.08 }, 's1')
  tl.to(q('.c-chatgpt .stat'), { opacity: 1, y: 0, duration: 0.45 }, 's1+=0.3')
  tl.addLabel('s2')
  // 3 Dipper: curly quotes and function words
  tl.to(q('.c-dipper .hl-curly'), { backgroundColor: 'rgba(232,116,44,0.55)', duration: 0.3, stagger: 0.04 }, 's2')
  tl.to(q('.c-dipper .hl-fw'), { backgroundColor: 'rgba(232,116,44,0.32)', duration: 0.4 }, 's2+=0.3')
  tl.to(q('.c-dipper .stat'), { opacity: 1, y: 0, duration: 0.45 }, 's2+=0.4')
  tl.addLabel('s3')
  // 4 Pegasus: sentence ends, no commas (the original's comma for contrast)
  tl.to(q('.c-pegasus .hl-end'), { backgroundColor: 'rgba(214,90,192,0.6)', duration: 0.3, stagger: 0.08 }, 's3')
  tl.to(q('.orig .hl-comma'), { backgroundColor: 'rgba(239,230,210,0.35)', duration: 0.4 }, 's3+=0.2')
  tl.to(q('.c-pegasus .stat'), { opacity: 1, y: 0, duration: 0.45 }, 's3+=0.4')
  tl.addLabel('s4')
  // 5 PaLM: no single tell
  tl.to(q('.c-palm .stat'), { opacity: 1, y: 0, duration: 0.45 }, 's4')
  tl.addLabel('s5')
  // 6 the criterion and the status of the example, then the takeaway
  tl.to(q('.crit'), { opacity: 1, y: 0, duration: 0.5 }, 's5')
  tl.to(q('.take'), { opacity: 1, y: 0, duration: 0.6 }, 's5+=0.5')
  tl.addLabel('s6')
}, {
  init: () => {
    const q = (s: string) => root.value!.querySelectorAll(s)
    gsap.set(q('.card'), { opacity: 0, x: -60, scale: 0.96, transformOrigin: '0% 50%' })
    gsap.set(q('.stat, .crit, .take'), { opacity: 0, y: 8 })
    gsap.set(q('.hl-long, .hl-curly, .hl-fw, .hl-end, .hl-comma'), { backgroundColor: 'rgba(0,0,0,0)' })
    q('.branch').forEach((p: any) => { const L = p.getTotalLength(); gsap.set(p, { strokeDasharray: `${L} ${L + 8}`, strokeDashoffset: L + 4 }) })
  },
})
</script>

<template>
  <div ref="root" class="fp">
    <svg class="lines" viewBox="0 0 1280 544" width="1280" height="544">
      <path v-for="(c, i) in cards" :key="c.p" class="branch"
            :d="`M358,${140} C380,140 372,${[118, 118, 356, 356][i]} 396,${[118, 118, 356, 356][i]}${i % 2 ? ` L812,${[118, 118, 356, 356][i]}` : ''}`"
            fill="none" :stroke="PARAPHRASERS[c.p].color" stroke-opacity="0.45" stroke-width="1.6" />
    </svg>

    <div class="orig">
      <div class="o-head"><span class="ivory">ORIGINAL (T0)</span></div>
      <div class="o-meta">{{ DATASET_LABEL[ex.dataset] ?? ex.dataset }} review · written by {{ ex.source }}</div>
      <div class="o-real">Real corpus text · verbatim opening sentences</div>
      <div class="txt"><span v-for="(s, i) in orig.segs" :key="i" :class="s.cls">{{ s.t }}</span><span v-if="orig.v.continues" class="ink3"> …</span></div>
    </div>

    <div v-for="(c, i) in cards" :key="c.p" class="card" :class="`c-${c.p}`" :style="{ left: `${i % 2 ? 816 : 400}px`, top: `${i < 2 ? 6 : 244}px`, borderColor: PARAPHRASERS[c.p].color }">
      <div class="c-head">
        <svg width="16" height="16" viewBox="-8 -8 16 16"><path :d="markerPath(PARAPHRASERS[c.p].marker, 5.5)" :fill="PARAPHRASERS[c.p].color" /></svg>
        <span class="c-name">{{ PARAPHRASERS[c.p].label }}</span><span class="c-round">T3 · third rewrite</span>
      </div>
      <div class="txt"><span v-for="(s, j) in c.segs" :key="j" :class="s.cls">{{ s.t }}</span><span v-if="c.v.continues" class="ink3"> …</span></div>
      <div class="stat">
        <span class="agg">aggregate · all T3 rewrites, 7 datasets</span>
        <div v-for="(l, k) in c.lines" :key="k" :class="{ first: k === 0 }"><b v-if="l.b">{{ l.b }}</b>{{ l.t }}</div>
      </div>
    </div>

    <div class="take">Repeated paraphrasing does not only erase the author's style: it adds the rewriter's own.</div>

    <div class="crit">
      <div><b>Distinctive</b> = a paired difference from <b>each</b> of the other three paraphrasers on the same documents. Whether it moved away from the original (T0) is tested separately.</div>
      <div class="ink3">The texts are one real document (verbatim excerpts) illustrating the aggregate tendencies, not proof that every rewrite behaves this way. Aggregates: T3, all 7 datasets.</div>
    </div>
  </div>
</template>

<style scoped>
.fp { position: absolute; inset: 0; }
.lines { position: absolute; left: 0; top: 0; pointer-events: none; }
.orig { position: absolute; left: 64px; top: 6px; width: 294px; padding: 12px 14px; border: 1px solid var(--ivory); border-radius: 6px; background: rgba(239, 230, 210, 0.04); }
.o-head { font-size: 13px; letter-spacing: 0.12em; }
.o-meta { font-size: 12px; color: var(--ink3); margin: 2px 0 0; }
.o-real { font-size: 11.5px; color: var(--gold); margin: 1px 0 8px; }
.agg { position: absolute; right: 0; top: -8px; padding-left: 6px; font-size: 10.5px; letter-spacing: 0.03em; color: var(--ink3); background: var(--bg2); }
.card { position: absolute; width: 400px; height: 226px; padding: 10px 14px; border: 1px solid; border-left-width: 4px; border-radius: 6px; background: var(--bg2); }
.c-head { display: flex; align-items: center; gap: 8px; margin-bottom: 6px; }
.c-name { font-size: 16px; color: var(--ink); font-weight: 600; }
.c-round { font-size: 12px; color: var(--ink3); margin-left: auto; }
.txt { font-size: 14px; line-height: 1.45; color: var(--ink2); font-family: var(--serif); }
.orig .txt { font-size: 14.5px; color: var(--ivory); }
.txt span { border-radius: 2px; }
.hl-end { padding: 0 2px; }
.stat { position: absolute; left: 14px; right: 14px; bottom: 9px; font-size: 13px; line-height: 1.42; color: var(--ink2); border-top: 1px solid var(--rule); padding-top: 6px; }
.stat .first { color: var(--ink); }
.stat b { font-weight: 650; color: var(--ink); }
.take { position: absolute; left: 400px; top: 486px; width: 816px; font-family: var(--serif); font-size: 19px; line-height: 1.3; color: var(--gold); }
.crit { position: absolute; left: 64px; top: 312px; width: 310px; font-size: 13px; line-height: 1.45; color: var(--ink2); }
.crit div + div { margin-top: 8px; font-size: 12px; }
.crit b { color: var(--ink); font-weight: 600; }
</style>
