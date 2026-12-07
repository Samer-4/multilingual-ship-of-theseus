<script setup lang="ts">
// Slide 15: the REAL PCA of the RQ3 cohort (data/pca_rq3.json, scripts/compute_pca.py): 187 stylometric features of
// 2,136 rewrites (178 documents x 4 paraphrasers x T1-T3). Positions are the stored PCA scores; nothing is moved by hand.
//   view "raw":   PCA of the standardised features (fitted once on the 2,136 rewrites, no labels).
//   view "shift": the same raw axes after subtracting each document's mean over its 12 rewrites. Because PCA is a
//                 linear projection, this is exactly each point minus its document's mean position in the raw plane.
//   view "dc":    PCA refitted on those document-centred features (compute_pca.py's doc_centred view).
// Equal units on both axes. raw and shift are drawn in full. The refitted view has a long tail of a few extreme rewrites,
// so it is shown as a DISCLOSED zoom: the central 99.5% on each axis; points beyond are clipped by the frame (never
// pinned to its edge) and their number is printed on the slide.
import { computed, ref } from 'vue'
import { gsap } from 'gsap'
import { useStepTimeline } from '../../composables/useStepTimeline'
import { C, markerPath, PARA_ORDER, PARAPHRASERS } from '../../theme/tokens'
import type { ParaKey } from '../../theme/tokens'
import { pca } from '../../data'
import Tex from '../core/Tex.vue'

const root = ref<HTMLDivElement>()
type View = 'raw' | 'shift' | 'dc'
const key = (r: string) => (r === 'pegasus(full)' ? 'pegasus' : r) as ParaKey
const ids: number[] = pca.points.map((p: any, i: number) => (p.rewriter === 'original' ? -1 : i)).filter((i: number) => i >= 0)
const pts = ids.map(i => ({ i, doc: pca.points[i].doc as number, p: key(pca.points[i].rewriter), stage: pca.points[i].stage as string }))
const nDocs: number = pca.cohort.documents
const raw: number[][] = pca.views.raw.xy
const dcv: number[][] = pca.views.doc_centred.xy
const docMean = Array.from({ length: nDocs }, (_, d) => {
  const mine = pts.filter(q => q.doc === d)
  return [0, 1].map(k => mine.reduce((s, q) => s + raw[q.i][k], 0) / mine.length)
})
const XY: Record<View, number[][]> = {
  raw: pts.map(q => raw[q.i]),
  shift: pts.map(q => [raw[q.i][0] - docMean[q.doc][0], raw[q.i][1] - docMean[q.doc][1]]),
  dc: pts.map(q => dcv[q.i]),
}
const EVR = { raw: pca.views.raw.explained_variance_ratio, dc: pca.views.doc_centred.explained_variance_ratio }

// frame and scales: equal units on both axes; raw and shift share one scale so the shrinking is real
const F = { x0: 70, x1: 610, y0: 26, y1: 506 }
function fit(views: View[], trim = 0) {
  const all = views.flatMap(v => XY[v])
  const qs = (k: number) => {
    const a = all.map(p => p[k]).sort((u, v) => u - v)
    return [a[Math.floor(trim * (a.length - 1))], a[Math.ceil((1 - trim) * (a.length - 1))]]
  }
  const [xmin, xmax] = qs(0)
  const [ymin, ymax] = qs(1)
  const pad = trim ? 0.08 : 0.05
  const k = Math.min((F.x1 - F.x0) / ((xmax - xmin) * (1 + 2 * pad)), (F.y1 - F.y0) / ((ymax - ymin) * (1 + 2 * pad)))
  const cx = (F.x0 + F.x1) / 2 - k * (xmin + xmax) / 2
  const cy = (F.y0 + F.y1) / 2 + k * (ymin + ymax) / 2
  return { k, x: (v: number) => cx + k * v, y: (v: number) => cy - k * v }
}
const SC: Record<View, ReturnType<typeof fit>> = { raw: fit(['raw', 'shift']), shift: fit(['raw', 'shift']), dc: fit(['dc'], 0.005) }
const px = (v: View, j: number) => [SC[v].x(XY[v][j][0]), SC[v].y(XY[v][j][1])]
const origin = (v: View) => [SC[v].x(0), SC[v].y(0)]
const outside = XY.dc.filter((_, j) => { const [x, y] = px('dc', j); return x < F.x0 || x > F.x1 || y < F.y0 || y > F.y1 }).length

// three documents whose rewrites sit far from the centre, in different directions (deterministic)
const HL = (() => {
  const order = docMean.map((m, d) => ({ d, r: Math.hypot(m[0], m[1]), a: Math.atan2(m[1], m[0]) })).sort((a, b) => b.r - a.r)
  const pick: typeof order = []
  for (const o of order) {
    if (pick.every(p => Math.abs(Math.atan2(Math.sin(o.a - p.a), Math.cos(o.a - p.a))) > 1.6))
      pick.push(o)
    if (pick.length === 3)
      break
  }
  return pick.map(p => p.d)
})()
const isHL = (d: number) => HL.includes(d)
const bg = pts.map((q, j) => ({ ...q, j })).filter(q => !isHL(q.doc))
const hl = pts.map((q, j) => ({ ...q, j })).filter(q => isHL(q.doc))
const centroid = (v: View, p: ParaKey) => {
  const js = pts.map((q, j) => (q.p === p ? j : -1)).filter(j => j >= 0)
  const m = [0, 1].map(k => js.reduce((s, j) => s + XY[v][j][k], 0) / js.length)
  return [SC[v].x(m[0]), SC[v].y(m[1])]
}
const LAB: Record<ParaKey, [number, number, string]> = { chatgpt: [14, 5, 'start'], palm: [-12, -10, 'end'], dipper: [13, 19, 'start'], pegasus: [-14, 6, 'end'] }
const pctv = (v: number) => (v * 100).toFixed(1)
const docMeanPx = computed(() => HL.map(d => [SC.raw.x(docMean[d][0]), SC.raw.y(docMean[d][1])]))

useStepTimeline(root, (tl) => {
  const q = (s: string) => root.value!.querySelectorAll(s)
  const all = (sel: string, list: { j: number }[], v: View) => ({ x: (k: number) => px(v, list[k].j)[0], y: (k: number) => px(v, list[k].j)[1], targets: [...q(sel)] })
  const move = (v: View, at: string, dur = 1.4) => {
    const a = all('.bgp', bg, v)
    const b = all('.hlp', hl, v)
    tl.to(a.targets, { x: a.x, y: a.y, duration: dur, ease: 'power2.inOut' }, at)
    tl.to(b.targets, { x: b.x, y: b.y, duration: dur, ease: 'power2.inOut' }, at)
    PARA_ORDER.forEach((p) => { const c = centroid(v, p); tl.to(q(`.cen-${p}`), { x: c[0], y: c[1], duration: dur, ease: 'power2.inOut' }, at) })
    const o = origin(v)
    tl.to(q('.zx'), { attr: { y1: o[1], y2: o[1] }, duration: dur, ease: 'power2.inOut' }, at)
    tl.to(q('.zy'), { attr: { x1: o[0], x2: o[0] }, duration: dur, ease: 'power2.inOut' }, at)
  }
  const cap = (k: number, at: string) => {
    tl.to(q('.cap'), { opacity: 0, duration: 0.25 }, at)
    tl.to(q(`.cap-${k}`), { opacity: 1, duration: 0.4 }, `${at}+=0.25`)
  }
  // 1 colour by paraphraser (labels applied after the fit) and show each paraphraser's centre
  tl.to(q('.cloud'), { filter: 'saturate(1)', opacity: 1, duration: 0.7 }, 's0')
  tl.to(q('.legend, .cen'), { opacity: 1, duration: 0.5, stagger: 0.05 }, 's0+=0.3')
  cap(1, 's0')
  tl.addLabel('s1')
  // 2 one document's 12 rewrites sit together
  tl.to(q('.bgl'), { opacity: 0.12, duration: 0.5 }, 's1')
  tl.to(q('.cen'), { opacity: 0.25, duration: 0.5 }, 's1')
  tl.to(q('.hlp'), { scale: 1.6, duration: 0.5 }, 's1')
  tl.to(q('.spoke'), { opacity: 0.8, duration: 0.5 }, 's1+=0.3')
  tl.to(q('.dmean'), { opacity: 1, scale: 1, duration: 0.4, ease: 'back.out(2)' }, 's1+=0.4')
  cap(2, 's1')
  tl.addLabel('s2')
  // 3 subtract each document's mean (same axes): exact translation in this plane
  move('shift', 's2')
  hl.forEach((h, k) => {
    const m = docMeanPx.value[HL.indexOf(h.doc)]
    const o = origin('shift')
    const e = px('shift', h.j)
    tl.fromTo(q(`.spoke-${k}`), { attr: { x1: m[0], y1: m[1], x2: px('raw', h.j)[0], y2: px('raw', h.j)[1] } }, { attr: { x1: o[0], y1: o[1], x2: e[0], y2: e[1] }, duration: 1.4, ease: 'power2.inOut', immediateRender: false }, 's2')
  })
  HL.forEach((_, k) => { const o = origin('shift'); tl.to(q(`.dmean-${k}`), { x: o[0], y: o[1], duration: 1.4, ease: 'power2.inOut' }, 's2') })
  tl.to(q('.bgl'), { opacity: 0.6, duration: 0.6 }, 's2+=1.0')
  tl.to(q('.cen'), { opacity: 1, duration: 0.6 }, 's2+=1.0')
  tl.to(q('.spoke, .dmean'), { opacity: 0, duration: 0.4 }, 's2+=1.2')
  tl.to(q('.hlp'), { scale: 1, duration: 0.4 }, 's2+=1.2')
  cap(3, 's2')
  tl.addLabel('s3')
  // 4 refit PCA on the document-centred features
  move('dc', 's3', 1.6)
  tl.to(q('.ax-raw'), { opacity: 0, duration: 0.3 }, 's3')
  tl.to(q('.ax-dc'), { opacity: 1, duration: 0.4 }, 's3+=1.2')
  tl.to(q('.caveat'), { opacity: 1, y: 0, duration: 0.5 }, 's3+=1.2')
  cap(4, 's3')
  tl.addLabel('s4')
}, {
  init: () => {
    const q = (s: string) => root.value!.querySelectorAll(s)
    q('.bgp').forEach((el, k) => { const [x, y] = px('raw', bg[k].j); gsap.set(el, { x, y }) })
    q('.hlp').forEach((el, k) => { const [x, y] = px('raw', hl[k].j); gsap.set(el, { x, y, transformOrigin: '50% 50%' }) })
    PARA_ORDER.forEach((p) => { const c = centroid('raw', p); gsap.set(q(`.cen-${p}`), { x: c[0], y: c[1] }) })
    HL.forEach((_, k) => { const m = docMeanPx.value[k]; gsap.set(q(`.dmean-${k}`), { x: m[0], y: m[1], scale: 0.3, transformOrigin: '50% 50%' }) })
    hl.forEach((h, k) => { const m = docMeanPx.value[HL.indexOf(h.doc)]; const e = px('raw', h.j); gsap.set(q(`.spoke-${k}`), { attr: { x1: m[0], y1: m[1], x2: e[0], y2: e[1] } }) })
    gsap.set(q('.cloud'), { filter: 'saturate(0)', opacity: 0.8 })
    gsap.set(q('.legend, .cen, .ax-dc, .cap, .spoke, .dmean'), { opacity: 0 })
    gsap.set(q('.cap-0'), { opacity: 1 })
    gsap.set(q('.caveat'), { opacity: 0, y: 8 })
  },
})
</script>

<template>
  <div ref="root" class="pf">
    <svg viewBox="0 0 1280 544" width="1280" height="544" class="svg">
      <rect :x="F.x0" :y="F.y0" :width="F.x1 - F.x0" :height="F.y1 - F.y0" fill="none" :stroke="C.rule" />
      <line class="zx" :x1="F.x0" :x2="F.x1" :y1="origin('raw')[1]" :y2="origin('raw')[1]" :stroke="C.grid" stroke-width="1.5" />
      <line class="zy" :x1="origin('raw')[0]" :x2="origin('raw')[0]" :y1="F.y0" :y2="F.y1" :stroke="C.grid" stroke-width="1.5" />
      <g class="ax-raw">
        <text :x="F.x1" :y="F.y1 + 20" text-anchor="end" font-size="13" fill="#aab5c7">PC1 · {{ pctv(EVR.raw[0]) }}% of the variance</text>
        <text :transform="`translate(${F.x0 - 12},${F.y0}) rotate(-90)`" text-anchor="end" font-size="13" fill="#aab5c7">PC2 · {{ pctv(EVR.raw[1]) }}%</text>
      </g>
      <g class="ax-dc">
        <text :x="F.x1" :y="F.y1 + 20" text-anchor="end" font-size="13" fill="#8fb8de">refitted PC1 · {{ pctv(EVR.dc[0]) }}%</text>
        <text :transform="`translate(${F.x0 - 12},${F.y0}) rotate(-90)`" text-anchor="end" font-size="13" fill="#8fb8de">refitted PC2 · {{ pctv(EVR.dc[1]) }}%</text>
      </g>
      <text class="ax-raw" :x="F.x0" :y="F.y1 + 20" font-size="12" fill="#6f7d94">full range shown: no point clipped</text>
      <text class="ax-dc" :x="F.x0" :y="F.y1 + 20" font-size="12" fill="#8fb8de">zoom: central 99.5% · {{ outside }} of {{ XY.dc.length.toLocaleString('en-US') }} rewrites lie outside</text>
      <clipPath id="pf-frame"><rect :x="F.x0" :y="F.y0" :width="F.x1 - F.x0" :height="F.y1 - F.y0" /></clipPath>
      <g class="cloud" clip-path="url(#pf-frame)">
        <g class="bgl">
          <path v-for="(b, k) in bg" :key="k" class="bgp" :d="markerPath(PARAPHRASERS[b.p].marker, 2.6)" :fill="PARAPHRASERS[b.p].color" fill-opacity="0.7" />
        </g>
        <line v-for="(h, k) in hl" :key="`s${k}`" :class="`spoke spoke-${k}`" :stroke="C.ink2" stroke-width="1" />
        <path v-for="(h, k) in hl" :key="`h${k}`" class="hlp" :d="markerPath(PARAPHRASERS[h.p].marker, 3)" :fill="PARAPHRASERS[h.p].color" :stroke="C.bg" stroke-width="0.8" />
        <g v-for="(d, k) in HL" :key="`m${k}`" :class="`dmean dmean-${k}`">
          <path d="M-8,0 H8 M0,-8 V8" :stroke="C.ink" stroke-width="2.5" />
        </g>
        <g v-for="p in PARA_ORDER" :key="p" :class="`cen cen-${p}`">
          <path :d="markerPath(PARAPHRASERS[p].marker, 9)" :fill="PARAPHRASERS[p].color" :stroke="C.bg" stroke-width="3" />
          <text :x="LAB[p][0]" :y="LAB[p][1]" :text-anchor="LAB[p][2]" font-size="14" font-weight="600" class="clab" fill="#eef1f6">{{ PARAPHRASERS[p].label }}</text>
        </g>
      </g>
    </svg>

    <div class="facts">
      <div><b class="num">{{ pca.n_features }}</b> stylometric features per rewrite → <b>2</b> components</div>
      <div><b class="num">{{ ids.length.toLocaleString('en-US') }}</b> rewrites = {{ nDocs }} documents × 4 paraphrasers × 3 rounds</div>
      <div class="dim">matched XSum cohort, {{ pca.cohort.articles }} articles · PCA fitted once, without labels</div>
    </div>
    <div class="legend">
      <span v-for="p in PARA_ORDER" :key="p" class="li">
        <svg width="14" height="14" viewBox="-7 -7 14 14"><path :d="markerPath(PARAPHRASERS[p].marker, 5)" :fill="PARAPHRASERS[p].color" /></svg>{{ PARAPHRASERS[p].label }}
      </span>
      <span class="li dim">large marker = centre of that paraphraser's rewrites</span>
    </div>
    <div class="caps">
      <div class="cap cap-0">Each dot is one real rewrite, placed by its first two principal components. Together they hold only {{ pctv(EVR.raw[0] + EVR.raw[1]) }}% of the variance.</div>
      <div class="cap cap-1"><b>Coloured by paraphraser</b> (colours added after the fit): the centres differ a little, but the four clouds overlap heavily.</div>
      <div class="cap cap-2"><b>Why?</b> A document's rewrites stay close together (✚ = the mean of its 12 rewrites). What a text is about moves its style features more than who rewrote it.</div>
      <div class="cap cap-3"><b>Remove each document's own mean</b> (no paraphraser labels used):
        <Tex :expr="`\\tilde x_{d,j} = x_{d,j} - \\bar x_d`" />. Same axes: the cloud contracts.</div>
      <div class="cap cap-4"><b>Refit PCA on the centred features</b>: with document content removed, the paraphrasers' centres move apart and their rewrites lean into different regions.</div>
    </div>
    <div class="caveat">
      <b>Exploratory view, computed for this talk.</b> It is not part of the RQ3 experiment and does not prove identifiability on its own:
      these two components keep {{ pctv(EVR.dc[0] + EVR.dc[1]) }}% of the centred variance. The quantitative test is the classifier on all {{ pca.n_features }} features (next slide).
    </div>
  </div>
</template>

<style scoped>
.pf { position: absolute; inset: 0; }
.svg { position: absolute; left: 0; top: 0; }
.facts { position: absolute; left: 664px; top: 22px; width: 560px; font-size: 16px; line-height: 1.6; color: var(--ink2); }
.facts b { color: var(--ink); font-weight: 600; }
.dim { color: var(--ink3); font-size: 13.5px; }
.legend { position: absolute; left: 664px; top: 124px; width: 560px; display: flex; flex-wrap: wrap; gap: 6px 18px; font-size: 15px; color: var(--ink); }
.li { display: inline-flex; align-items: center; gap: 6px; }
.legend .dim { width: 100%; }
.caps { position: absolute; left: 664px; top: 206px; width: 550px; }
.cap { position: absolute; left: 0; top: 0; width: 550px; font-size: 18px; line-height: 1.5; color: var(--ink2); }
.cap b { color: var(--ink); font-weight: 600; }
.caveat { position: absolute; left: 664px; top: 380px; width: 530px; padding: 12px 14px; border: 1px dotted var(--sky); border-radius: 4px; font-size: 14px; line-height: 1.5; color: var(--ink2); }
.caveat b { color: var(--sky); font-weight: 600; }
</style>
