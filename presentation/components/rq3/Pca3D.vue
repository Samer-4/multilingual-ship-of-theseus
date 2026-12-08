<script setup lang="ts">
// Slide 12: PCA as geometry, on the ILLUSTRATIVE 3-D cloud of slide 11 (data/illustrative_cloud.ts).
// Everything is computed exactly from those 60 points: standardisation (sample mean / SD), the correlation matrix,
// its eigenvectors (Jacobi, utils/geom3d.ts), the variance along every candidate direction (u' S u), the orthogonal
// projections onto the PC1-PC2 plane, and the final camera, whose rows are PC1, PC2 and their cross product, so the
// last picture IS the 2-D PCA scatter of these points. No labels are used anywhere: PCA only sees the feature values.
import { computed, reactive, ref } from 'vue'
import { gsap } from 'gsap'
import { useStepTimeline } from '../../composables/useStepTimeline'
import { C } from '../../theme/tokens'
import { CAM_HANDOFF, FEATURES, PLOT3D, RAW, RAW_ORIGIN, rawScene } from '../../data/illustrative_cloud'
import { add, apply, cross, dot, eigSym, lerp3, matFromQuat, meanCov, mul, pathVec, quadForm, quatFromMat, rotYawPitch, slerp, unit } from '../../utils/geom3d'
import type { M3, V3 } from '../../utils/geom3d'
import Tex from '../core/Tex.vue'

const root = ref<HTMLDivElement>()
const AXC = ['#8fb8de', '#efe6d2', '#b8a7d9']
const PC2C = '#f6dc9c'
const { cx: CX, cy: CY, scale: SC } = PLOT3D
const K = 0.17 // scene units per standard deviation after standardising

// --- the actual computation ------------------------------------------------------------------------------------
const { mean, cov } = meanCov(RAW)
const sd = [0, 1, 2].map(i => Math.sqrt(cov[i][i]))
const Z: V3[] = RAW.map(x => x.map((v, i) => (v - mean[i]) / sd[i]) as V3)
const Sz = meanCov(Z).cov as M3 // = correlation matrix of the three features
const eig = eigSym(Sz)
const total = eig.values.reduce((a, b) => a + b, 0)
const share = eig.values.map(v => v / total)
let [e1, e2] = eig.vectors
if (e1[0] < 0) e1 = mul(e1, -1) // signs are arbitrary: PC1 points towards longer sentences
if (e2[1] < 0) e2 = mul(e2, -1) // PC2 towards more punctuation
const e3 = cross(e1, e2)
const scores = Z.map(z => [dot(z, e1), dot(z, e2)])

// --- scene geometry ----------------------------------------------------------------------------------------------
const rawPos = RAW.map(rawScene)
const stdPos = Z.map(z => mul(z, K))
const meanRaw = rawScene(mean as V3)
const E: V3[] = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
const AX = 0.6 // half-length of the centred axes
const path1: V3[] = [e3, unit(add(e2, e3)), unit(add(e1, e2)), unit(add(e1, mul(e2, -0.5))), e1] // sweeps past the maximum, settles on it
const path2: V3[] = [e3, unit(add(e2, mul(e3, 0.9))), unit(add(e2, mul(e3, -0.45))), e2] // stays perpendicular to PC1
const qStart = quatFromMat(rotYawPitch(CAM_HANDOFF.yaw, CAM_HANDOFF.pitch))
const qFace = quatFromMat([e1, e2, e3] as M3) // camera rows = PC1, PC2, normal: the plane faces the audience
const PA = Math.max(...scores.map(s => Math.abs(s[0]))) * K * 1.12
const PB = Math.max(...scores.map(s => Math.abs(s[1]))) * K * 1.2

const S = reactive<Record<string, number>>({
  yaw: CAM_HANDOFF.yaw, pitch: CAM_HANDOFF.pitch, face: 0, std: 0, mean: 0,
  d1: 0, c1: 0, pc1: 0, d2: 0, c2: 0, pc2: 0, plane: 0, proj: 0, flat: 0,
})
const R = computed<M3>(() => (S.face > 0 ? matFromQuat(slerp(qStart, qFace, S.face)) : rotYawPitch(S.yaw, S.pitch)))
const P = (p: V3) => { const c = apply(R.value, p); return { x: CX + SC * c[0], y: CY - SC * c[1], z: c[2] } }

const axes = computed(() => E.map((e, i) => {
  const a = lerp3(RAW_ORIGIN, mul(e, -AX), S.std)
  const b = lerp3(add(RAW_ORIGIN, e), mul(e, AX), S.std)
  const ticks = [0, 1, 2, 3, 4].map(k => k * (i === 1 ? 5 : 10)).filter(v => v <= FEATURES[i].max && (i === 0 || v > 0)).map((v) => {
    const pt = add(RAW_ORIGIN, mul(e, v / FEATURES[i].max))
    const off: V3 = i === 1 ? [-0.045, 0, 0] : [0, -0.06, 0]
    return { v, p: P(pt), l: P(add(pt, off)) }
  })
  return { i, a: P(a), b: P(b), end: P(add(b, mul(e, 0.08))), ticks }
}))
const pos = computed(() => rawPos.map((r, i) => lerp3(r, stdPos[i], S.std)))
const foot = computed(() => pos.value.map(p => add(mul(e1, dot(p, e1)), mul(e2, dot(p, e2)))))
const pts = computed(() => pos.value.map((p, i) => {
  const s = P(p)
  const f = P(lerp3(p, foot.value[i], S.proj))
  return { i, ...s, f }
}).sort((a, b) => a.z - b.z))
const meanPt = computed(() => P(lerp3(meanRaw, [0, 0, 0], S.std)))

function candidate(u: V3, len = 0.62) {
  return { a: P(mul(u, -len)), b: P(mul(u, len)), lab: P(mul(u, len + 0.07)), shadows: pos.value.map(p => P(mul(u, dot(p, u)))) }
}
const u1 = computed(() => pathVec(path1, S.d1))
const u2 = computed(() => pathVec(path2, S.d2))
const cand1 = computed(() => candidate(u1.value))
const cand2 = computed(() => candidate(u2.value, 0.5))
const varShare = (u: V3) => quadForm(Sz, u) / total
const best = (path: V3[], t: number) => Math.max(...Array.from({ length: 41 }, (_, k) => varShare(pathVec(path, (t * k) / 40))))
const live = computed(() => (S.c2 > 0 ? { v: varShare(u2.value), b: best(path2, S.d2), max: share[1] } : { v: varShare(u1.value), b: best(path1, S.d1), max: share[0] }))
const plane = computed(() => [[1, 1], [1, -1], [-1, -1], [-1, 1]].map(([a, b]) => P(add(mul(e1, a * PA * S.plane), mul(e2, b * PB * S.plane)))))
const planePath = computed(() => `M${plane.value.map(p => `${p.x},${p.y}`).join('L')}Z`)
const ticks2d = [-3, -2, -1, 1, 2, 3]
const BARW = 300

useStepTimeline(root, (tl) => {
  const q = (s: string) => root.value!.querySelectorAll(s)
  const step = (k: number, at: string) => {
    tl.to(q('.stp'), { opacity: 0.38, duration: 0.3 }, at)
    tl.to(q(`.stp-${k}`), { opacity: 1, duration: 0.3 }, at)
  }
  // 1 centre + standardise
  step(1, 's0')
  tl.to(S, { mean: 1, duration: 0.4 }, 's0')
  tl.to(S, { std: 1, duration: 1.4, ease: 'power2.inOut' }, 's0+=0.5')
  tl.addLabel('s1')
  // 2 rotate a candidate direction; the spread of the shadows (variance) peaks at PC1
  step(2, 's1')
  tl.to(S, { mean: 0, duration: 0.3 }, 's1')
  tl.to(S, { c1: 1, duration: 0.4 }, 's1')
  tl.to(q('.readout'), { opacity: 1, duration: 0.4 }, 's1')
  tl.to(S, { d1: 1, duration: 3.0, ease: 'power1.inOut' }, 's1+=0.3')
  tl.to(S, { pc1: 1, duration: 0.4 }, '>-0.1')
  tl.addLabel('s2')
  // 3 the best direction perpendicular to PC1
  step(3, 's2')
  tl.to(S, { c2: 1, duration: 0.4 }, 's2')
  tl.to(S, { d2: 1, duration: 2.2, ease: 'power1.inOut' }, 's2+=0.3')
  tl.to(S, { pc2: 1, duration: 0.4 }, '>-0.1')
  tl.to(q('.readout'), { opacity: 0, duration: 0.3 }, '>')
  tl.to(q('.kept'), { opacity: 1, duration: 0.4 }, '<')
  tl.addLabel('s3')
  // 4 the plane they span; drop every point onto it
  step(4, 's3')
  tl.to(S, { plane: 1, duration: 0.7, ease: 'power2.out' }, 's3')
  tl.to(S, { proj: 1, duration: 1.3, ease: 'power2.inOut' }, 's3+=0.6')
  tl.addLabel('s4')
  // 5 turn the camera until the plane faces us: the 2-D PCA map
  step(5, 's4')
  tl.to(S, { face: 1, duration: 1.8, ease: 'power2.inOut' }, 's4')
  tl.to(S, { flat: 1, duration: 0.7 }, 's4+=1.4')
  tl.addLabel('s5')
  // 6 only now: the compact equation and what PCA does not do
  tl.to(q('.stp'), { opacity: 0.6, duration: 0.3 }, 's5')
  tl.to(q('.eqbox'), { opacity: 1, y: 0, duration: 0.6 }, 's5')
  tl.addLabel('s6')
}, {
  init: () => {
    const q = (s: string) => root.value!.querySelectorAll(s)
    gsap.set(q('.stp'), { opacity: 0.38 })
    gsap.set(q('.readout, .kept'), { opacity: 0 })
    gsap.set(q('.eqbox'), { opacity: 0, y: 10 })
  },
})
</script>

<template>
  <div ref="root" class="p3">
    <svg viewBox="0 0 1280 544" width="1280" height="544" class="svg">
      <!-- 2-D scatter frame (the destination) -->
      <g :opacity="S.flat">
        <rect :x="CX - 300" :y="CY - 200" width="600" height="400" fill="none" :stroke="C.rule" />
        <line :x1="CX - 300" :x2="CX + 300" :y1="CY" :y2="CY" :stroke="C.gold" stroke-width="1.5" />
        <line :x1="CX" :x2="CX" :y1="CY - 200" :y2="CY + 200" :stroke="PC2C" stroke-width="1.5" />
        <g v-for="t in ticks2d" :key="t">
          <text :x="CX + t * K * SC" :y="CY + 218" text-anchor="middle" font-size="11" class="num" fill="#6f7d94">{{ t }}</text>
          <text v-if="Math.abs(t) < 3" :x="CX - 310" :y="CY - t * K * SC + 4" text-anchor="end" font-size="11" class="num" fill="#6f7d94">{{ t }}</text>
        </g>
        <text :x="CX + 292" :y="CY + 20" text-anchor="end" font-size="14" class="halo" :fill="C.gold">PC1 · {{ (share[0] * 100).toFixed(0) }}% of the variance</text>
        <text :x="CX + 10" :y="CY - 186" font-size="14" class="halo" :fill="PC2C">PC2 · {{ (share[1] * 100).toFixed(0) }}%</text>
      </g>
      <!-- feature axes -->
      <g :opacity="1 - S.flat">
        <g v-for="ax in axes" :key="ax.i">
          <line :x1="ax.a.x" :y1="ax.a.y" :x2="ax.b.x" :y2="ax.b.y" :stroke="AXC[ax.i]" stroke-width="2" stroke-linecap="round" stroke-opacity="0.85" />
          <g :opacity="1 - S.std">
            <g v-for="t in ax.ticks" :key="t.v">
              <circle :cx="t.p.x" :cy="t.p.y" r="2" :fill="AXC[ax.i]" />
              <text :x="t.l.x" :y="t.l.y + 4" text-anchor="middle" font-size="11" class="num" fill="#6f7d94">{{ t.v }}</text>
            </g>
          </g>
          <text :x="ax.end.x" :y="ax.end.y + (ax.i === 1 ? -8 : 4)" :text-anchor="ax.i === 0 ? 'start' : ax.i === 1 ? 'middle' : 'end'" font-size="14" class="halo" :fill="AXC[ax.i]">{{ FEATURES[ax.i].short }}{{ S.std > 0.5 ? ' (z)' : '' }}</text>
        </g>
      </g>
      <!-- the plane spanned by PC1 and PC2 -->
      <path v-if="S.plane > 0" :d="planePath" :fill="C.gold" :fill-opacity="0.07 * (1 - S.flat)" :stroke="C.gold" :stroke-opacity="0.45 * (1 - S.flat)" stroke-width="1.2" />
      <!-- projection lines -->
      <g v-if="S.proj > 0" :opacity="1 - S.flat">
        <line v-for="p in pts" :key="`l${p.i}`" :x1="p.x" :y1="p.y" :x2="p.f.x" :y2="p.f.y" :stroke="C.ink3" stroke-width="0.9" stroke-dasharray="2 3" />
      </g>
      <!-- candidate directions and their shadows -->
      <g v-if="S.c1 > 0" :opacity="S.c1">
        <g :opacity="(1 - S.c2 * 0.85) * (1 - S.flat)">
          <circle v-for="(sh, k) in cand1.shadows" :key="`s1${k}`" :cx="sh.x" :cy="sh.y" r="2.6" :fill="C.gold" fill-opacity="0.75" />
        </g>
        <line :x1="cand1.a.x" :y1="cand1.a.y" :x2="cand1.b.x" :y2="cand1.b.y" :stroke="C.gold" :stroke-width="1.6 + 1.4 * S.pc1" :stroke-dasharray="S.pc1 > 0.5 ? 'none' : '7 5'" :opacity="1 - S.flat" />
        <text :x="cand1.lab.x" :y="cand1.lab.y + 4" text-anchor="middle" font-size="15" font-weight="600" class="halo" :fill="C.gold" :opacity="S.pc1 * (1 - S.flat)">PC1</text>
      </g>
      <g v-if="S.c2 > 0" :opacity="S.c2 * (1 - S.flat)">
        <g :opacity="1 - S.plane">
          <circle v-for="(sh, k) in cand2.shadows" :key="`s2${k}`" :cx="sh.x" :cy="sh.y" r="2.6" :fill="PC2C" fill-opacity="0.8" />
        </g>
        <line :x1="cand2.a.x" :y1="cand2.a.y" :x2="cand2.b.x" :y2="cand2.b.y" :stroke="PC2C" :stroke-width="1.6 + 1 * S.pc2" :stroke-dasharray="S.pc2 > 0.5 ? 'none' : '7 5'" />
        <text :x="cand2.lab.x" :y="cand2.lab.y + 4" text-anchor="middle" font-size="15" font-weight="600" class="halo" :fill="PC2C" :opacity="S.pc2">PC2</text>
      </g>
      <!-- the points (and where they land on the plane) -->
      <g v-for="p in pts" :key="p.i">
        <circle :cx="p.x" :cy="p.y" :r="4.6 + 1.5 * p.z" :fill="C.ink2" :fill-opacity="(0.5 + 0.35 * (p.z + 0.8) / 1.6) * (1 - 0.6 * S.proj) * (1 - S.flat)" :stroke="C.bg" stroke-width="1" />
        <circle v-if="S.proj > 0" :cx="p.f.x" :cy="p.f.y" :r="3.2 + 1.6 * S.flat" :fill="C.ivory" :fill-opacity="0.35 + 0.55 * S.proj" :stroke="C.bg" stroke-width="0.8" />
      </g>
      <g v-if="S.mean > 0" :opacity="S.mean" :transform="`translate(${meanPt.x},${meanPt.y})`">
        <path d="M-9,0 H9 M0,-9 V9" :stroke="C.gold" stroke-width="2.5" />
        <text x="12" y="-8" font-size="13" class="halo" :fill="C.gold">mean</text>
      </g>
      <text x="1216" y="538" text-anchor="end" font-size="12" fill="#6f7d94">illustrative: the 60 synthetic documents of the previous slide · PCA computed exactly</text>
    </svg>

    <!-- the recipe, one line per click -->
    <ol class="steps">
      <li class="stp stp-1"><b>Centre</b> the cloud on its mean (and put every feature in standard-deviation units)</li>
      <li class="stp stp-2"><b>Turn a line</b> until the points' shadows on it spread out the most: <span class="g">PC1</span></li>
      <li class="stp stp-3">Best line <b>perpendicular</b> to PC1: <span class="g2">PC2</span></li>
      <li class="stp stp-4"><b>Project</b> every point onto the plane of PC1 and PC2</li>
      <li class="stp stp-5"><b>Face the plane</b>: a 2-D map of a 3-D cloud</li>
    </ol>
    <div class="readout">
      <div class="rl">spread of the shadows (variance along the line)</div>
      <div class="rbar"><span class="rfill" :style="{ width: `${live.v * BARW}px` }" /><span class="rbest" :style="{ left: `${live.b * BARW}px` }" /></div>
      <div class="rv num">{{ (live.v * 100).toFixed(0) }}% <span>of the total variance · best so far {{ (live.b * 100).toFixed(0) }}%</span></div>
    </div>
    <div class="kept">
      <div><span class="g">PC1</span> {{ (share[0] * 100).toFixed(0) }}% + <span class="g2">PC2</span> {{ (share[1] * 100).toFixed(0) }}% = <b>{{ ((share[0] + share[1]) * 100).toFixed(0) }}%</b> of the variance kept</div>
      <div class="kd">the third direction ({{ (share[2] * 100).toFixed(0) }}%) is what we drop</div>
    </div>
    <div class="eqbox">
      <Tex :expr="`\\Sigma=\\tfrac{1}{n-1}\\tilde X^{\\top}\\tilde X\\qquad \\Sigma\\,w_k=\\lambda_k w_k\\qquad Z=\\tilde X\\,[\\,{\\color{#f2c14e}w_1}\\;{\\color{#f6dc9c}w_2}\\,]`" />
      <div class="eqn">X̃: centred, standardised features · w₁, w₂: the gold directions (top eigenvectors) · λₖ / Σλ: share of variance</div>
      <div class="msg">PCA finds the directions along which the data varies most, so a high-dimensional cloud can be seen in two.</div>
      <div class="eqn">It never sees labels. It is a lens for looking, not the classifier.</div>
    </div>
  </div>
</template>

<style scoped>
.p3 { position: absolute; inset: 0; }
.svg { position: absolute; left: 0; top: 0; }
.steps { position: absolute; left: 64px; top: 8px; width: 420px; margin: 0; padding-left: 22px; font-size: 16px; line-height: 1.38; color: var(--ink); }
.steps li { margin-bottom: 8px; }
.steps li::marker { color: var(--ink3); font-family: var(--mono); font-size: 13px; }
.steps b { font-weight: 600; }
.g { color: var(--gold); font-weight: 600; }
.g2 { color: #f6dc9c; font-weight: 600; }
.readout, .kept { position: absolute; left: 86px; top: 292px; width: 400px; }
.rl { font-size: 13px; color: var(--ink3); margin-bottom: 6px; }
.rbar { position: relative; width: 300px; height: 12px; background: var(--grid); border-radius: 2px; }
.rfill { position: absolute; left: 0; top: 0; height: 12px; background: var(--gold); border-radius: 2px; }
.rbest { position: absolute; top: -4px; width: 2px; height: 20px; background: var(--ink); }
.rv { margin-top: 6px; font-size: 22px; color: var(--ink); }
.rv span { font-size: 13px; color: var(--ink3); }
.kept { font-size: 17px; color: var(--ink2); }
.kept b { color: var(--ink); }
.kd { font-size: 13px; color: var(--ink3); margin-top: 4px; }
.eqbox { position: absolute; left: 64px; top: 366px; width: 470px; font-size: 18px; color: var(--ink); }
.eqn { font-size: 12.5px; color: var(--ink3); margin-top: 6px; line-height: 1.4; }
.msg { font-size: 15px; color: var(--ink); margin-top: 10px; line-height: 1.4; }
</style>
