<script setup lang="ts">
// The ring and the tower (write-up §2.1). Step 1: the ring, one meaning in every tongue. Step 2: the tower,
// filters stacked up to the pivot and the translator. Step 3: the path ring → tower (in at the base, up through
// every floor, out at the top) → the artefact T1, and what the artefact carries from each.
// The path is drawn under the floors, so inside the tower it shows only in the gaps between floors.
import { ref } from 'vue'
import { gsap } from 'gsap'
import { useStepTimeline } from '../../composables/useStepTimeline'
import { C } from '../../theme/tokens'

const root = ref<SVGSVGElement>()
const FLOORS = ['whose text', 'whose labour', 'whose compute', 'whose design', 'the pivot language', 'the translator']
const FY = (i: number) => 430 - i * 56
const TX = 520
const TW = 230
const MID = TX + TW / 2
// ring (lower right) → tower base → up the centre → out over the top → the artefact node at (840, 82)
const PATH = `M315,296 C400,420 455,454 ${TX},454 L${MID},454 L${MID},150 C${MID},98 720,82 832,82`

useStepTimeline(root, (tl) => {
  const q = (s: string) => root.value!.querySelectorAll(s)
  tl.to(q('.ring-c'), { strokeDashoffset: 0, duration: 1.0, ease: 'power1.inOut' })
  tl.to(q('.ring-t'), { opacity: 1, duration: 0.4, stagger: 0.08 }, '<0.5')
  tl.addLabel('s1')
  tl.to(q('.floor'), { opacity: 1, y: 0, duration: 0.35, stagger: 0.12, ease: 'power2.out' })
  tl.to(q('.tower-t'), { opacity: 1, duration: 0.4, stagger: 0.08 }, '<0.4')
  tl.addLabel('s2')
  tl.to(q('.trail'), { strokeDashoffset: 0, duration: 1.6, ease: 'power1.inOut' })
  tl.to(q('.trail-t'), { opacity: 1, duration: 0.3, stagger: 0.5 }, '<0.2')
  tl.to(q('.artefact'), { opacity: 1, scale: 1, duration: 0.4, ease: 'back.out(2)' }, '>-0.2')
  tl.to(q('.carry'), { opacity: 1, x: 0, duration: 0.5, stagger: 0.15 })
  tl.addLabel('s3')
}, {
  init: () => {
    const c = root.value!.querySelector('.ring-c') as SVGCircleElement
    const L = 2 * Math.PI * 104
    gsap.set(c, { strokeDasharray: `${L} ${L + 8}`, strokeDashoffset: L + 4 })
    gsap.set(root.value!.querySelectorAll('.ring-t, .tower-t'), { opacity: 0 })
    gsap.set(root.value!.querySelectorAll('.floor'), { opacity: 0, y: -14 })
    gsap.set(root.value!.querySelectorAll('.carry'), { opacity: 0, x: 14 })
    const trail = root.value!.querySelector('.trail') as SVGPathElement
    const T = trail.getTotalLength()
    gsap.set(trail, { strokeDasharray: `${T} ${T + 8}`, strokeDashoffset: T + 4 })
    gsap.set(root.value!.querySelectorAll('.trail-t'), { opacity: 0 })
    gsap.set(root.value!.querySelectorAll('.artefact'), { opacity: 0, scale: 0.8, transformOrigin: '0% 50%' })
  },
})
</script>

<template>
  <svg ref="root" viewBox="0 0 1280 544" width="100%" height="100%">
    <!-- Derrida on the ring's promise: verbatim, "Des Tours de Babel", trans. J. F. Graham, p. 200 -->
    <text class="ring-t t-serif t-ink" x="64" y="18" font-size="15.5" font-style="italic">“Translation promises a kingdom to the reconciliation of languages. This promise […]</text>
    <text class="ring-t t-serif t-ink" x="64" y="40" font-size="15.5" font-style="italic">appeals to a language of the truth (“Sprache der Wahrheit”).”</text>
    <text class="ring-t t-ink3" x="64" y="62" font-size="12">Derrida, “Des Tours de Babel”, trans. J. F. Graham, in Difference in Translation (1985), p. 200</text>

    <!-- the ring -->
    <circle class="ring-c" cx="230" cy="236" r="104" fill="none" :stroke="C.gold" stroke-width="6" stroke-linecap="round"
      transform="rotate(-90 230 236)" />
    <text class="ring-t t-serif" x="230" y="232" text-anchor="middle" font-size="26" :fill="C.gold">the ring</text>
    <text class="ring-t t-ink" x="230" y="258" text-anchor="middle" font-size="13.5">one meaning</text>
    <text class="ring-t t-ink" x="230" y="276" text-anchor="middle" font-size="13.5">in every tongue</text>
    <text class="ring-t" x="230" y="378" text-anchor="middle" font-size="13">Plato · Solomon's seal</text>
    <text class="ring-t t-ink3" x="230" y="400" text-anchor="middle" font-size="13">AI form: models converge on</text>
    <text class="ring-t t-ink3" x="230" y="418" text-anchor="middle" font-size="13">one shared picture of the world</text>

    <!-- the path, under the floors -->
    <path class="trail" :d="PATH" fill="none" :stroke="C.gold" stroke-width="3" stroke-linecap="round" stroke-linejoin="round" />
    <text class="trail-t t-ink3" x="372" y="452" font-size="12.5">the text enters</text>
    <text class="trail-t t-ink3" x="660" y="72" font-size="12.5">and leaves as T1</text>

    <!-- the tower: base at the bottom, the two grammars at the top -->
    <g v-for="(f, i) in FLOORS" :key="f">
      <g class="floor">
        <rect :x="TX + i * 9" :y="FY(i)" :width="TW - i * 18" height="48" rx="3"
          :fill="i >= 4 ? '#3a3020' : C.bg2" :stroke="i >= 4 ? C.gold : C.rule" />
        <text :x="TX + TW / 2" :y="FY(i) + 30" text-anchor="middle" font-size="15" :fill="i >= 4 ? C.gold : '#aab5c7'">{{ f }}</text>
      </g>
    </g>
    <text class="tower-t t-serif t-ink" x="505" y="182" text-anchor="end" font-size="26">the tower</text>
    <!-- Derrida on the tower: verbatim, "Des Tours de Babel", trans. J. F. Graham, pp. 165-166 -->
    <text class="tower-t t-serif t-ink" :x="MID" y="494" text-anchor="middle" font-size="13" font-style="italic">“The ‘tower of Babel’ […] exhibits an incompletion, the impossibility of finishing, of totalizing,</text>
    <text class="tower-t t-serif t-ink" :x="MID" y="510" text-anchor="middle" font-size="13" font-style="italic">of saturating, of completing […]. What the multiplicity of idioms actually limits is not only</text>
    <text class="tower-t t-serif t-ink" :x="MID" y="526" text-anchor="middle" font-size="13" font-style="italic">a ‘true’ translation […], it is also a structural order, a coherence of construct.”</text>
    <text class="tower-t t-ink3" :x="MID" y="541" text-anchor="middle" font-size="11.5">Babel · Marx · Derrida, “Des Tours de Babel”, pp. 165–166</text>

    <!-- what comes out -->
    <g transform="translate(840,60)">
      <g class="artefact">
        <rect width="250" height="44" rx="8" :fill="C.bg2" :stroke="C.ivory" />
        <text x="16" y="28" font-size="17" class="t-serif" :fill="C.ivory">T1 · the artefact</text>
        <text x="146" y="28" font-size="13" class="t-ink3">carries both:</text>
      </g>
      <g class="carry" transform="translate(0,74)">
        <rect width="6" height="96" rx="2" :fill="C.gold" />
        <text x="20" y="20" font-size="18" :fill="C.gold">signal · from the ring</text>
        <text x="20" y="46" font-size="14.5" class="t-ink">what is asserted: names, numbers,</text>
        <text x="20" y="66" font-size="14.5" class="t-ink">who did what to whom · must be kept</text>
        <text x="20" y="88" font-size="12.5" class="t-ink3">measured: contradiction vs T0, cross-grammar agreement</text>
      </g>
      <g class="carry" transform="translate(0,204)">
        <rect width="6" height="96" rx="2" :fill="C.ink3" />
        <text x="20" y="20" font-size="18" class="t-ink">signature · from the tower</text>
        <text x="20" y="46" font-size="14.5" class="t-ink">style, the translator's colouring,</text>
        <text x="20" y="66" font-size="14.5" class="t-ink">the pivot's phrasing · may be let go</text>
        <text x="20" y="88" font-size="12.5" class="t-ink3">measured: attribution, bias, translator vs pivot</text>
      </g>
      <g class="carry" transform="translate(0,346)">
        <text font-size="13.5">The tower does not announce itself: a fluent</text>
        <text y="20" font-size="13.5">sentence can be false, and only a second means</text>
        <text y="40" font-size="13.5">of knowledge, the original, shows it.</text>
      </g>
    </g>
  </svg>
</template>
