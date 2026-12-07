import { useSlideContext } from '@slidev/client'
import { gsap } from 'gsap'
import { onBeforeUnmount, onMounted, watch } from 'vue'
import type { Ref } from 'vue'

/**
 * Drive a GSAP timeline from Slidev's click counter.
 *
 * The builder receives a paused timeline that already has the label `s0` at time 0. It adds the tweens of step 1,
 * then `tl.addLabel('s1')`, the tweens of step 2, then `tl.addLabel('s2')`, and so on. Click n always shows the state
 * at label `s<n>`:
 *   - one click forward plays the step; one click back plays it in reverse (capped so going back feels quick);
 *   - jumps (entering from the next slide, overview, goto, presenter preview, print) seek without animating.
 * The slide's frontmatter `clicks:` must equal the number of steps.
 *
 * Rules that keep the animation deterministic and reversible:
 *   - put initial states in `init` (gsap.set), and use only `.to()` / `.set()` inside the timeline;
 *   - never read layout inside a tween callback; measure in `init` or before building.
 * Everything is created inside a gsap.context scoped to `scope`, and reverted on unmount.
 */
export function useStepTimeline(
  scope: Ref<Element | null | undefined>,
  build: (tl: gsap.core.Timeline) => void,
  opts: { init?: () => void; reverseCap?: number } = {},
) {
  const { $clicks, $renderContext, $page, $nav } = useSlideContext()
  let tl: gsap.core.Timeline | null = null
  let ctx: gsap.Context | null = null
  let tween: gsap.core.Tween | null = null
  let steps = 0
  let stop: (() => void) | null = null

  const live = () =>
    ($renderContext.value === 'slide' || $renderContext.value === 'presenter')
    && $page.value === $nav.value.currentSlideNo

  function go(n: number, animate: boolean) {
    if (!tl)
      return
    tween?.kill()
    tween = null
    const label = `s${Math.max(0, Math.min(n, steps))}`
    const to = tl.labels[label]
    if (!animate) {
      tl.pause()
      tl.seek(to, false)
      return
    }
    const from = tl.time()
    const dist = Math.abs(to - from)
    if (dist < 1e-4)
      return
    tween = tl.tweenTo(to, { duration: to < from ? Math.min(dist, opts.reverseCap ?? 0.9) : dist, ease: 'none' })
  }

  onMounted(async () => {
    if (typeof document !== 'undefined' && document.fonts?.ready)
      await document.fonts.ready
    if (!scope.value)
      return
    ctx = gsap.context(() => {
      opts.init?.()
      tl = gsap.timeline({ paused: true, defaults: { duration: 0.8, ease: 'power2.inOut' } })
      tl.addLabel('s0', 0)
      build(tl)
    }, scope.value)
    steps = Object.keys(tl!.labels).filter(k => /^s\d+$/.test(k)).length - 1
    go($clicks.value, false)
    stop = watch($clicks, (n, o) => go(n, live() && Math.abs(n - (o ?? 0)) === 1))
  })

  onBeforeUnmount(() => {
    stop?.()
    tween?.kill()
    ctx?.revert()
  })
}

/** Tween a number and write it, formatted, into an element's text. */
export function countTo(tl: gsap.core.Timeline, el: Element | null, to: number, opts: {
  from?: number
  decimals?: number
  at?: gsap.Position
  duration?: number
} = {}) {
  if (!el)
    return
  const o = { v: opts.from ?? 0 }
  const fmt = (v: number) => v.toLocaleString('en-US', {
    minimumFractionDigits: opts.decimals ?? 0,
    maximumFractionDigits: opts.decimals ?? 0,
  })
  tl.to(o, {
    v: to,
    duration: opts.duration ?? 1.2,
    ease: 'power1.out',
    onUpdate: () => { el.textContent = fmt(o.v) },
  }, opts.at)
}
