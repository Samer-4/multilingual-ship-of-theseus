<script setup lang="ts">
// Slide 9: the four RQ2 classifiers on ONE REAL example (data/rq2_example.json <- scripts/build_rq2_example.py):
// an eli5 answer written by a Human, and its third ChatGPT rewrite. Each card shows what that classifier reads from
// the text (example n-grams that occur in it; real stylometric and length values computed with pilot.attribution) and
// its actual prediction in the full-corpus run (vote over 5 repeats, shared opening removed).
import { ref } from 'vue'
import { gsap } from 'gsap'
import { useStepTimeline } from '../../composables/useStepTimeline'
import { C } from '../../theme/tokens'
import { rq2Example as E } from '../../data'

const root = ref<HTMLDivElement>()
const V = ['T0', 'chatgpt_T3'] as const
const ds = E.dataset === 'eli5' ? 'ELI5 answer' : E.dataset
const show = (g: string) => g.replace(/ /g, '␣')
const cards = [
  { m: 'tfidf_char', name: 'Character n-grams', note: 'pieces of 2–5 letters · headline model', kind: 'chips', head: true,
    v: { T0: [' its ', ' alk', 'kali ', 'ugh '], chatgpt_T3: [' nev', 'eless', 'feas', 'ble '] } },
  { m: 'tfidf_word', name: 'Word n-grams', note: 'single words and pairs', kind: 'chips',
    v: { T0: ['farmers', 'already add', 'its not', 'though'], chatgpt_T3: ['nevertheless', 'feasible', 'alkaline substances', 'for example'] } },
  { m: 'stylometric', name: 'Style rates', note: `${E.n_style_features} rates from spaCy, e.g.`, kind: 'rows', key: 'style' },
  { m: 'length_only', name: 'Length only', note: '4 features · control', kind: 'rows', key: 'length' },
] as const
const rows = (key: string, v: string) => Object.entries(E[v][key]) as [string, number][]
const pred = (m: string, v: string) => E[v].predictions[m]
const fmt = (x: number) => (Number.isInteger(x) ? String(x) : x < 1 ? x.toFixed(3).replace(/^0/, '') : x.toFixed(1))

useStepTimeline(root, (tl) => {
  const q = (s: string) => root.value!.querySelectorAll(s)
  // 1 what each classifier reads
  tl.to(q('.card'), { opacity: 1, y: 0, duration: 0.5, stagger: 0.12 }, 's0')
  tl.to(q('.feat-T0'), { opacity: 1, duration: 0.4, stagger: 0.04 }, 's0+=0.4')
  tl.addLabel('s1')
  // 2 predictions on the original
  tl.to(q('.pred-T0'), { opacity: 1, scale: 1, duration: 0.4, stagger: 0.15, ease: 'back.out(1.8)' }, 's1')
  tl.to(q('.cap1'), { opacity: 1, y: 0, duration: 0.5 }, 's1+=0.6')
  tl.addLabel('s2')
  // 3 the same original after three ChatGPT rewrites
  tl.to(q('.txt-T0, .feat-T0, .pred-T0, .cap1, .lab-T0'), { opacity: 0, duration: 0.4 }, 's2')
  tl.to(q('.txt-chatgpt_T3, .lab-chatgpt_T3'), { opacity: 1, duration: 0.5 }, 's2+=0.3')
  tl.to(q('.feat-chatgpt_T3'), { opacity: 1, duration: 0.4, stagger: 0.04 }, 's2+=0.5')
  tl.to(q('.pred-chatgpt_T3'), { opacity: 1, scale: 1, duration: 0.4, stagger: 0.15, ease: 'back.out(1.8)' }, 's2+=0.9')
  tl.to(q('.cap2'), { opacity: 1, y: 0, duration: 0.5 }, 's2+=1.5')
  tl.addLabel('s3')
}, {
  init: () => {
    const q = (s: string) => root.value!.querySelectorAll(s)
    gsap.set(q('.card'), { opacity: 0, y: 10 })
    gsap.set(q('.feat-T0, .feat-chatgpt_T3, .txt-chatgpt_T3, .lab-chatgpt_T3'), { opacity: 0 })
    gsap.set(q('.pred-T0, .pred-chatgpt_T3'), { opacity: 0, scale: 0.7 })
    gsap.set(q('.cap1, .cap2'), { opacity: 0, y: 8 })
  },
})
</script>

<template>
  <div ref="root" class="fc">
    <!-- the example text -->
    <div class="ex">
      <div class="lab lab-T0">{{ ds }} · written by a <b>{{ E.true_source }}</b> · original (T0)</div>
      <div class="lab lab-chatgpt_T3">the same answer after <b class="cg">3 ChatGPT rewrites</b> (T3) · true source still {{ E.true_source }}</div>
      <div v-for="v in V" :key="v" class="txt" :class="`txt-${v}`">
        <span class="open">{{ E[v].opening }}</span> {{ E[v].rest }}
      </div>
      <div class="opnote">grey: the opening every version of this article shares, removed before classifying</div>
    </div>

    <!-- four classifiers -->
    <div class="cards">
      <div v-for="c in cards" :key="c.m" class="card" :class="{ head: c.head }">
        <div class="cn">{{ c.name }}</div>
        <div class="cnote">{{ c.note }}</div>
        <div class="feats">
          <div v-for="v in V" :key="v" class="feat" :class="`feat-${v}`">
            <template v-if="c.kind === 'chips'">
              <span v-for="g in c.v[v]" :key="g" class="chip mono">{{ show(g) }}</span>
            </template>
            <template v-else>
              <div v-for="[k, x] in rows(c.key, v)" :key="k" class="row"><span>{{ k }}</span><span class="num">{{ fmt(x) }}</span></div>
            </template>
          </div>
        </div>
        <div class="preds">
          <div v-for="v in V" :key="v" class="pred" :class="[`pred-${v}`, pred(c.m, v).label === E.true_source ? 'ok' : 'no']">
            → {{ pred(c.m, v).label }} <span class="mark">{{ pred(c.m, v).label === E.true_source ? '✓' : '✗' }}</span>
          </div>
        </div>
      </div>
    </div>
    <div class="cap cap1">Three of four name the human writer; length alone guesses PaLM.</div>
    <div class="cap cap2">After three ChatGPT rewrites, all four say <b class="cg">OpenAI</b>.</div>
    <div class="foot">Real predictions from the full-corpus run: each classifier trained on originals of other articles · {{ pred('tfidf_char', 'T0').votes }}/{{ pred('tfidf_char', 'T0').of }} repeats agree</div>
  </div>
</template>

<style scoped>
.fc { position: absolute; inset: 0; }
.ex { position: absolute; left: 64px; top: 0; width: 1150px; height: 150px; }
.lab { position: absolute; top: 0; font-size: 13px; letter-spacing: 0.06em; color: var(--ink3); text-transform: uppercase; }
.lab b { color: var(--ivory); font-weight: 600; }
.lab b.cg, .cap b.cg { color: #14b392; }
.txt { position: absolute; top: 24px; font-family: var(--serif); font-size: 17.5px; line-height: 1.4; color: var(--ink); }
.open { color: var(--ink3); }
.opnote { position: absolute; top: 132px; font-size: 12px; color: var(--ink3); }
.cards { position: absolute; left: 64px; top: 168px; width: 1152px; display: flex; gap: 16px; }
.card { flex: 1; height: 254px; border: 1px solid var(--rule); border-radius: 8px; padding: 14px 16px; position: relative; background: rgba(17, 28, 48, 0.6); }
.card.head { border-color: var(--gold); }
.cn { font-size: 18px; color: var(--ink); }
.card.head .cn { color: var(--gold); }
.cnote { font-size: 12.5px; color: var(--ink3); margin-top: 2px; }
.feats { position: relative; height: 128px; margin-top: 12px; }
.feat { position: absolute; inset: 0; display: flex; flex-wrap: wrap; align-content: flex-start; gap: 6px; }
.chip { border: 1px solid var(--rule); border-radius: 4px; padding: 3px 8px; font-size: 14px; color: var(--ink); white-space: pre; height: fit-content; }
.row { width: 100%; display: flex; justify-content: space-between; font-size: 14px; color: var(--ink2); border-bottom: 1px solid var(--grid); padding: 3px 0; height: fit-content; }
.row .num { color: var(--ink); }
.preds { position: absolute; left: 16px; right: 16px; bottom: 14px; height: 34px; }
.pred { position: absolute; inset: 0; display: flex; align-items: center; justify-content: center; border-radius: 6px; font-size: 17px; font-weight: 600; }
.pred.ok { background: rgba(20, 179, 146, 0.16); color: #8fe0c8; border: 1px solid rgba(20, 179, 146, 0.6); }
.pred.no { background: rgba(232, 116, 44, 0.14); color: #f2a277; border: 1px solid rgba(232, 116, 44, 0.6); }
.mark { margin-left: 8px; }
.cap { position: absolute; left: 64px; top: 444px; font-size: 20px; color: var(--ink); font-family: var(--serif); }
.foot { position: absolute; left: 64px; top: 482px; font-size: 12.5px; color: var(--ink3); }
</style>
