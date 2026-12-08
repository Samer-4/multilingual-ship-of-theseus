<script setup lang="ts">
// Slide 18: PROPOSED forward-translation extension. English documents keep their original authorship label (Human /
// AI) when machine-translated into several target languages; every translation also acquires a translator
// fingerprint. Languages come from data/manual/multilingual_extension.json (placeholders are marked).
import { ref } from 'vue'
import { gsap } from 'gsap'
import { useStepTimeline } from '../../composables/useStepTimeline'
import { C } from '../../theme/tokens'
import { results } from '../../data'

const root = ref<SVGSVGElement>()
const ML = results.multilingual
const langs: { code: string; name: string; placeholder: boolean }[] = ML.languages
const docs = [
  { label: 'Human', y: 40 },
  { label: 'AI', y: 140 },
  { label: 'Human', y: 240 },
  { label: 'AI', y: 340 },
]
const LX = (j: number) => 520 + j * 140
const CW = 104
const CH = 64
const smallY = (i: number) => 60 + i * 84
const tagColor = (l: string) => (l === 'Human' ? C.gold : C.sky)

useStepTimeline(root, (tl) => {
  const q = (s: string) => root.value!.querySelectorAll(s)
  tl.to(q('.en'), { opacity: 1, x: 0, duration: 0.6, stagger: 0.1, ease: 'power3.out' }, 's0')
  tl.addLabel('s1')
  tl.to(q('.lh'), { opacity: 1, duration: 0.4, stagger: 0.06 }, 's1')
  langs.forEach((_, j) => {
    docs.forEach((d, i) => {
      const el = root.value!.querySelector(`.tr-${i}-${j}`)
      tl.to(el, { x: 0, y: 0, opacity: 1, scale: 1, duration: 0.9, ease: 'power3.inOut' }, `s1+=${0.15 + j * 0.12 + i * 0.03}`)
    })
  })
  tl.addLabel('s2')
  tl.to(q('.tag'), { stroke: C.ink, strokeWidth: 1.6, duration: 0.4 }, 's2')
  tl.to(q('.k-auth'), { opacity: 1, y: 0, duration: 0.5 }, 's2')
  tl.to(q('.stamp'), { opacity: 1, scale: 1, duration: 0.4, stagger: 0.02, ease: 'back.out(2)' }, 's2+=0.6')
  tl.to(q('.k-mt'), { opacity: 1, y: 0, duration: 0.5 }, 's2+=0.7')
  tl.addLabel('s3')
  tl.to(q('.sep'), { opacity: 1, y: 0, duration: 0.6 }, 's3')
  tl.addLabel('s4')
}, {
  init: () => {
    const q = (s: string) => root.value!.querySelectorAll(s)
    gsap.set(q('.en'), { opacity: 0, x: -20 })
    gsap.set(q('.lh'), { opacity: 0 })
    docs.forEach((d, i) => langs.forEach((_, j) => {
      const el = root.value!.querySelector(`.tr-${i}-${j}`)
      gsap.set(el, { x: 80 + 150 - LX(j), y: d.y - smallY(i), opacity: 0, scale: 0.9, transformOrigin: '0% 0%' })
    }))
    gsap.set(q('.stamp'), { opacity: 0, scale: 0.3, transformOrigin: '50% 50%' })
    gsap.set(q('.k-auth, .k-mt, .sep'), { opacity: 0, y: 8 })
  },
})
</script>

<template>
  <svg ref="root" viewBox="0 0 1280 544" width="100%" height="100%">
    <!-- English originals -->
    <text x="80" y="22" font-size="13" letter-spacing="1.6" fill="#6f7d94">ENGLISH ORIGINALS</text>
    <g v-for="(d, i) in docs" :key="i" :transform="`translate(80,${d.y})`"><g class="en">
      <rect width="230" height="80" rx="6" :fill="C.bg2" :stroke="C.rule" />
      <rect v-for="l in 3" :key="l" x="16" :y="16 + l * 14" :width="170 - l * 24" height="6" rx="3" :fill="C.ink3" fill-opacity="0.55" />
      <g transform="translate(150,10)">
        <rect class="tag" width="66" height="22" rx="11" fill="none" :stroke="tagColor(d.label)" stroke-width="1.4" />
        <text x="33" y="15.5" text-anchor="middle" font-size="12.5" :fill="tagColor(d.label)">{{ d.label }}</text>
      </g>
    </g></g>
    <!-- target languages -->
    <g v-for="(lg, j) in langs" :key="lg.code" class="lh">
      <text :x="LX(j) + CW / 2" y="22" text-anchor="middle" font-size="15" class="t-ink">{{ lg.name }}{{ lg.placeholder ? '*' : '' }}</text>
      <text :x="LX(j) + CW / 2" y="40" text-anchor="middle" font-size="11.5" class="t-mono" fill="#6f7d94">{{ lg.code }}</text>
    </g>
    <template v-for="(d, i) in docs" :key="`row${i}`">
      <g v-for="(lg, j) in langs" :key="lg.code" :transform="`translate(${LX(j)},${smallY(i)})`">
        <g :class="`tr-${i}-${j}`">
          <rect :width="CW" :height="CH" rx="5" :fill="C.bg2" :stroke="C.rule" />
          <rect v-for="l in 3" :key="l" :x="lg.code === 'ar' ? CW - 12 - (70 - l * 12) : 10" :y="12 + l * 12" :width="70 - l * 12" height="5" rx="2.5" :fill="C.ink3" fill-opacity="0.5" />
          <g :transform="`translate(${CW - 50},6)`">
            <rect class="tag" width="44" height="17" rx="8.5" fill="none" :stroke="tagColor(d.label)" stroke-width="1.2" />
            <text x="22" y="12.5" text-anchor="middle" font-size="10.5" :fill="tagColor(d.label)">{{ d.label }}</text>
          </g>
          <g class="stamp" :transform="`translate(14,${CH - 12})`">
            <path d="M0,-7L7,0L0,7L-7,0Z" :fill="C.ivory" fill-opacity="0.85" />
          </g>
        </g>
      </g>
    </template>
    <!-- keys -->
    <g transform="translate(80,452)"><g class="k-auth">
      <rect width="44" height="17" rx="8.5" fill="none" :stroke="C.gold" stroke-width="1.4" />
      <text x="56" y="13" font-size="14" fill="#eef1f6">authorship label: who wrote the English original. Carried over: this is what we want to detect.</text>
    </g></g>
    <g transform="translate(80,482)"><g class="k-mt">
      <path d="M22,1.5L29,8.5L22,15.5L15,8.5Z" :fill="C.ivory" fill-opacity="0.85" />
      <text x="56" y="13" font-size="14" fill="#eef1f6">translator fingerprint: added by the MT system (RQ3: translators are identifiable). A confound to control.</text>
    </g></g>
    <g transform="translate(80,516)"><g class="sep">
      <text font-size="13" fill="#aab5c7">Forward translation, scored in the target language. Kept separate from the completed EN → ES → EN round trips.
        <tspan fill="#6f7d94">{{ langs.some(l => l.placeholder) ? '* placeholder language, to be confirmed.' : '' }}</tspan></text>
    </g></g>
  </svg>
</template>
