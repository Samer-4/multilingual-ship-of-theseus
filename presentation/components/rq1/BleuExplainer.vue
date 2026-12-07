<script setup lang="ts">
// Slide 4: BLEU, built up from tokens. All numbers are computed here from the two sentences (clipped n-gram
// precision, geometric mean, brevity penalty) and cross-checked against sacrebleu's output in examples.json.
import { computed, ref } from 'vue'
import { gsap } from 'gsap'
import { countTo, useStepTimeline } from '../../composables/useStepTimeline'
import { C } from '../../theme/tokens'
import { examples } from '../../data'
import Tex from '../core/Tex.vue'

const root = ref<HTMLDivElement>()
const refT: string[] = examples.bleu.reference.split(' ')
const hypT: string[] = examples.bleu.candidate.split(' ')
const grams = (t: string[], n: number) => t.slice(0, t.length - n + 1).map((_, i) => t.slice(i, i + n).join(' '))

const rows = [1, 2, 3, 4].map((n) => {
  const counts = new Map<string, number>()
  grams(refT, n).forEach(g => counts.set(g, (counts.get(g) ?? 0) + 1))
  const used = new Map<string, number>()
  const chips = grams(hypT, n).map((g) => {
    const u = used.get(g) ?? 0
    const ok = u < (counts.get(g) ?? 0)
    if (ok)
      used.set(g, u + 1)
    return { g, ok }
  })
  const m = chips.filter(c => c.ok).length
  return { n, chips, m, total: chips.length, p: m / chips.length }
})
const geo = Math.exp(rows.reduce((s, r) => s + Math.log(r.p), 0) / 4)
const c = hypT.length
const r = refT.length
const bp = c < r ? Math.exp(1 - r / c) : 1
const bleu = bp * geo
const sb = examples.bleu.sacrebleu.none
const agrees = Math.abs(sb.score - bleu) < 1e-4
// unigram matches, clipped, assigned to distinct reference tokens (for highlighting the top rows)
const refHit = computed(() => {
  const hit = new Set<number>()
  rows[0].chips.forEach((ch) => {
    if (!ch.ok)
      return
    const j = refT.findIndex((t, i) => t === ch.g && !hit.has(i))
    if (j >= 0)
      hit.add(j)
  })
  return hit
})
const BARW = 170

useStepTimeline(root, (tl) => {
  const q = (s: string) => root.value!.querySelectorAll(s)
  // 1 tokenize
  tl.to(q('.tok'), { borderColor: C.rule, paddingLeft: 10, paddingRight: 10, marginRight: 8, duration: 0.7, stagger: 0.03 }, 's0')
  tl.to(q('.len'), { opacity: 1, duration: 0.4 }, '-=0.2')
  tl.addLabel('s1')
  // 2 unigrams + clipping
  tl.to(q('.row-1'), { opacity: 1, y: 0, duration: 0.5 }, 's1')
  tl.to(q('.row-1 .chip.ok'), { backgroundColor: 'rgba(242,193,78,0.16)', borderColor: C.gold, color: C.ink, duration: 0.4, stagger: 0.06 }, 's1+=0.3')
  tl.to(q('.row-1 .chip.no'), { opacity: 0.35, duration: 0.4 }, '<')
  tl.to(q('.hyp .tok.ok1'), { borderColor: C.gold, duration: 0.4, stagger: 0.05 }, '<')
  tl.to(q('.ref .tok.hit'), { borderColor: C.gold, duration: 0.4, stagger: 0.05 }, '<')
  tl.to(q('.row-1 .bar'), { scaleX: 1, duration: 0.6 }, '<0.2')
  countTo(tl, root.value!.querySelector('.row-1 .pm'), rows[0].m, { at: '<', duration: 0.6 })
  tl.to(q('.clip'), { opacity: 1, duration: 0.5 }, '<0.3')
  tl.addLabel('s2')
  // 3 higher-order n-grams
  ;[2, 3, 4].forEach((n, i) => {
    const at = `s2+=${i * 0.55}`
    tl.to(q(`.row-${n}`), { opacity: 1, y: 0, duration: 0.45 }, at)
    tl.to(q(`.row-${n} .chip.ok`), { backgroundColor: 'rgba(242,193,78,0.16)', borderColor: C.gold, color: C.ink, duration: 0.35, stagger: 0.05 }, `${at}+=0.25`)
    tl.to(q(`.row-${n} .chip.no`), { opacity: 0.35, duration: 0.35 }, `${at}+=0.25`)
    tl.to(q(`.row-${n} .bar`), { scaleX: 1, duration: 0.5 }, `${at}+=0.3`)
    countTo(tl, root.value!.querySelector(`.row-${n} .pm`), rows[n - 1].m, { at: `${at}+=0.3`, duration: 0.5 })
  })
  tl.addLabel('s3')
  // 4 geometric mean: first the four precisions light up, then they merge into one bar, then the formula
  tl.to(q('.clip'), { opacity: 0, duration: 0.3 }, 's3')
  tl.to(q('.pval'), { color: C.gold, duration: 0.3, stagger: 0.08 }, 's3')
  tl.to(q('.geo'), { opacity: 1, y: 0, duration: 0.5 }, 's3+=0.4')
  tl.to(q('.geo .gbar'), { scaleX: 1, duration: 0.8, ease: 'power2.out' }, 's3+=0.5')
  tl.to(q('.geo .gtex'), { opacity: 1, duration: 0.5 }, 's3+=1.1')
  tl.addLabel('s4')
  // 5 brevity penalty (lengths first, then the formula) and the score, read in plain words
  tl.to(q('.pval'), { color: C.ink2, duration: 0.3 }, 's4')
  tl.to(q('.geo'), { opacity: 0.45, duration: 0.4 }, 's4')
  tl.to(q('.len'), { color: C.gold, duration: 0.3 }, 's4')
  tl.to(q('.bp'), { opacity: 1, y: 0, duration: 0.5 }, 's4+=0.1')
  tl.to(q('.bp .lb'), { scaleX: 1, duration: 0.5, stagger: 0.15 }, 's4+=0.2')
  tl.to(q('.bp .btex'), { opacity: 1, duration: 0.5 }, 's4+=0.7')
  tl.to(q('.bp'), { opacity: 0.45, duration: 0.4 }, 's4+=1.5')
  tl.to(q('.final'), { opacity: 1, scale: 1, duration: 0.7, ease: 'back.out(1.6)' }, 's4+=1.3')
  tl.to(q('.plain'), { opacity: 1, y: 0, duration: 0.5 }, 's4+=1.8')
  tl.addLabel('s5')
}, {
  init: () => {
    const q = (s: string) => root.value!.querySelectorAll(s)
    gsap.set(q('.tok'), { borderColor: 'rgba(0,0,0,0)', paddingLeft: 2, paddingRight: 2, marginRight: 4 })
    gsap.set(q('.len, .clip'), { opacity: 0 })
    gsap.set(q('.nrow'), { opacity: 0, y: 10 })
    gsap.set(q('.bar, .gbar'), { scaleX: 0, transformOrigin: '0% 50%' })
    gsap.set(q('.geo, .bp, .plain'), { opacity: 0, y: 10 })
    gsap.set(q('.gtex, .btex'), { opacity: 0 })
    gsap.set(q('.lb'), { scaleX: 0, transformOrigin: '0% 50%' })
    gsap.set(q('.final'), { opacity: 0, scale: 0.8, transformOrigin: '0% 50%' })
    q('.pm').forEach((e) => { e.textContent = '0' })
  },
})
</script>

<template>
  <div ref="root" class="bleu">
    <div class="sent ref"><span class="lab">reference · T0</span>
      <span v-for="(t, i) in refT" :key="i" class="tok serif" :class="{ hit: refHit.has(i) }">{{ t }}</span>
      <span class="len mono">r = {{ r }}</span>
    </div>
    <div class="sent hyp"><span class="lab">candidate · T1</span>
      <span v-for="(t, i) in hypT" :key="i" class="tok serif" :class="{ ok1: rows[0].chips[i].ok }">{{ t }}</span>
      <span class="len mono">c = {{ c }}</span>
    </div>

    <div class="grams">
      <div v-for="row in rows" :key="row.n" class="nrow" :class="`row-${row.n}`">
        <span class="nlab mono">{{ row.n }}-gram</span>
        <span class="chips"><span v-for="(ch, i) in row.chips" :key="i" class="chip mono" :class="ch.ok ? 'ok' : 'no'">{{ ch.g }}</span></span>
        <span class="frac num"><span class="pm">0</span>/{{ row.total }}</span>
        <span class="track"><span class="bar" :style="{ width: `${row.p * BARW}px` }" /></span>
        <span class="pval num">{{ row.p.toFixed(3) }}</span>
      </div>
    </div>

    <div class="clip">
      <div class="clip-h">Clipping: a word counts at most as often as it appears in the reference</div>
      <div class="mono clip-e">“the the the the the the the” vs “the cat is on the mat” → p₁ = 2/7, not 7/7</div>
      <div class="clip-s">Papineni et al. (2002)</div>
    </div>

    <div class="geo">
      <span class="gl">combine the four</span>
      <span class="track wide"><span class="gbar" :style="{ width: `${geo * 260}px` }" /></span>
      <span class="gtex"><Tex :expr="`\\exp\\Big(\\tfrac14\\textstyle\\sum_{n=1}^{4}\\log {\\color{#f2c14e}p_n}\\Big) = ${geo.toFixed(3)}`" /> <span class="bp-note">geometric mean: one zero makes it zero</span></span>
    </div>
    <div class="bp">
      <span class="gl">check length</span>
      <span class="lens"><span class="lb lc" :style="{ width: `${c * 20}px` }">candidate {{ c }}</span><span class="lb lr" :style="{ width: `${r * 20}px` }">reference {{ r }}</span></span>
      <span class="btex"><Tex :expr="`\\text{BP}=e^{\\,1-r/c}=${bp.toFixed(3)}`" /> <span class="bp-note">shorter than the reference: penalised</span></span>
    </div>
    <div class="final">
      <span class="fl">BLEU</span> <span class="fv num serif">{{ bleu.toFixed(3) }}</span>
      <span class="fc">= {{ bp.toFixed(3) }} × {{ geo.toFixed(3) }} · sacrebleu {{ sb.score.toFixed(3) }} {{ agrees ? '✓' : '✗' }}</span>
    </div>
    <div class="plain">In plain words: many exact words and short phrases are shared, few longer ones (1 = identical wording, 0 = no 4-word phrase in common).</div>
  </div>
</template>

<style scoped>
.bleu { position: absolute; inset: 0 64px; }
.sent { display: flex; align-items: baseline; height: 50px; font-size: 28px; }
.lab { width: 170px; flex: none; font-size: 13px; letter-spacing: 0.08em; text-transform: uppercase; color: var(--ink3); }
.tok { display: inline-block; border: 1.5px solid transparent; border-radius: 5px; color: var(--ink); line-height: 1.25; }
.len { margin-left: 18px; font-size: 16px; color: var(--ink3); }
.grams { margin-top: 18px; }
.nrow { display: flex; align-items: center; height: 46px; }
.nlab { width: 110px; flex: none; font-size: 15px; color: var(--ink3); }
.chips { width: 720px; flex: none; display: flex; gap: 6px; flex-wrap: nowrap; }
.chip { font-size: 13px; padding: 4px 6px; border: 1px solid var(--rule); border-radius: 4px; color: var(--ink2); white-space: nowrap; }
.frac { width: 60px; text-align: right; font-size: 18px; color: var(--ink); margin-right: 14px; }
.track { position: relative; display: inline-block; width: 170px; height: 10px; background: var(--grid); border-radius: 2px; }
.track.wide { width: 260px; }
.bar, .gbar { position: absolute; left: 0; top: 0; height: 10px; background: var(--gold); border-radius: 2px; }
.pval { width: 64px; text-align: right; font-size: 16px; color: var(--ink2); }
.clip { position: absolute; left: 0; top: 330px; font-size: 16px; color: var(--ink2); }
.clip-h { color: var(--ink); margin-bottom: 4px; }
.clip-e { font-size: 14px; }
.clip-s { font-size: 12px; color: var(--ink3); margin-top: 4px; }
.geo { position: absolute; left: 0; top: 318px; display: flex; align-items: center; gap: 18px; font-size: 20px; }
.bp { position: absolute; left: 0; top: 368px; display: flex; align-items: center; gap: 18px; font-size: 20px; }
.gl { width: 170px; flex: none; font-size: 13px; letter-spacing: 0.08em; text-transform: uppercase; color: var(--ink3); }
.gtex, .btex { display: inline-flex; align-items: center; gap: 14px; }
.lens { display: inline-flex; flex-direction: column; gap: 3px; width: 260px; }
.lb { display: block; height: 15px; font-size: 11px; line-height: 15px; padding-left: 5px; border-radius: 2px; color: var(--bg); white-space: nowrap; }
.lc { background: var(--gold); }
.lr { background: var(--ink2); }
.plain { position: absolute; left: 0; top: 496px; width: 1150px; font-size: 15.5px; color: var(--ink); }
.bp-note { font-size: 15px; color: var(--ink3); }
.final { position: absolute; left: 0; top: 422px; display: flex; align-items: baseline; gap: 14px; }
.fl { font-size: 18px; letter-spacing: 0.1em; color: var(--ink3); }
.fv { font-size: 48px; color: var(--gold); }
.fc { font-size: 15px; color: var(--ink3); }
</style>
