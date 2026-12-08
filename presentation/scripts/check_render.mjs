// Render check: opens every slide at every click state in a real Chrome, saves a screenshot per state and reports
// console errors and elements that overflow the 1280x720 canvas.
//
//   npm run dev                      # in another terminal (or point --url at a built/served deck)
//   node scripts/check_render.mjs [--url http://localhost:3030] [--out <dir>] [--slides 1-23] [--final-only] [--overlap]
//
// --overlap also reports pairs of visible text boxes (SVG <text>, HTML text blocks, KaTeX formulas) that intersect.
//
// Uses the installed Google Chrome through playwright-core (no browser download). Set CHROME=/path/to/chrome to override.
import { mkdirSync } from 'node:fs'
import { join } from 'node:path'
import { chromium } from 'playwright-core'

const arg = (k, d) => { const i = process.argv.indexOf(k); return i > 0 ? process.argv[i + 1] : d }
const url = arg('--url', 'http://localhost:3030')
const out = arg('--out', 'render-check')
const [from, to] = (arg('--slides', '1-99')).split('-').map(Number)
const finalOnly = process.argv.includes('--final-only')
const checkOverlap = process.argv.includes('--overlap')
mkdirSync(out, { recursive: true })

const browser = await chromium.launch({
  executablePath: process.env.CHROME || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  headless: true,
})
const page = await browser.newPage({ viewport: { width: 1280, height: 720 }, deviceScaleFactor: 1 })
const errors = []
page.on('console', (m) => { if (m.type() === 'error') errors.push(`[console] ${m.text()}`) })
page.on('pageerror', e => errors.push(`[pageerror] ${e.message}`))

await page.goto(`${url}/1`, { waitUntil: 'networkidle' })
const total = await page.evaluate(() => window.__slidev__?.nav?.total ?? document.querySelectorAll('.slidev-page').length)
const report = []
for (let n = from; n <= Math.min(to, total); n++) {
  await page.goto(`${url}/${n}?clicks=0`, { waitUntil: 'networkidle' })
  await page.waitForTimeout(600)
  const maxClicks = await page.evaluate(() => window.__slidev__?.nav?.clicksTotal ?? 0)
  const states = finalOnly ? [maxClicks] : Array.from({ length: maxClicks + 1 }, (_, i) => i)
  for (const c of states) {
    await page.goto(`${url}/${n}?clicks=${c}`, { waitUntil: 'networkidle' })
    await page.waitForTimeout(900)
    const overflow = await page.evaluate(() => {
      const root = document.querySelector('#slide-content') || document.querySelector('.slidev-page')
      if (!root) return []
      const R = root.getBoundingClientRect()
      const bad = []
      root.querySelectorAll('text, .tex, div, span').forEach((el) => {
        const s = getComputedStyle(el)
        if (s.visibility === 'hidden' || s.display === 'none' || Number(s.opacity) === 0) return
        const r = el.getBoundingClientRect()
        if (r.width === 0 || r.height === 0) return
        if (r.right > R.right + 2 || r.bottom > R.bottom + 2 || r.left < R.left - 2 || r.top < R.top - 2)
          bad.push(`${el.tagName.toLowerCase()}.${(el.getAttribute('class') || '').split(' ')[0]} "${(el.textContent || '').trim().slice(0, 40)}"`)
      })
      return bad.slice(0, 8)
    })
    const overlaps = !checkOverlap ? [] : await page.evaluate(() => {
      const root = document.querySelector('#slide-content') || document.querySelector('.slidev-page')
      if (!root) return []
      const alpha = (el) => { let a = 1; for (let e = el; e && e !== root; e = e.parentElement) a *= Number(getComputedStyle(e).opacity); return a }
      const boxes = []
      const add = (el, label) => {
        if (alpha(el) < 0.08) return
        const s = getComputedStyle(el)
        if (s.visibility === 'hidden' || s.display === 'none') return
        const r = el.getBoundingClientRect()
        if (r.width < 1 || r.height < 1) return
        boxes.push({ r, label, el })
      }
      root.querySelectorAll('svg text').forEach(el => add(el, `text "${el.textContent.trim().slice(0, 30)}"`))
      root.querySelectorAll('.katex').forEach(el => add(el, `tex "${el.textContent.trim().slice(0, 30)}"`))
      root.querySelectorAll('div, span, b, li').forEach((el) => {
        if (el.closest('.katex') || el.closest('svg')) return
        const own = [...el.childNodes].some(n => n.nodeType === 3 && n.textContent.trim())
        if (own) add(el, `${el.tagName.toLowerCase()} "${el.textContent.trim().slice(0, 30)}"`)
      })
      const out = []
      for (let i = 0; i < boxes.length; i++) {
        for (let j = i + 1; j < boxes.length; j++) {
          const a = boxes[i]; const b = boxes[j]
          if (a.el.contains(b.el) || b.el.contains(a.el)) continue
          const w = Math.min(a.r.right, b.r.right) - Math.max(a.r.left, b.r.left)
          const h = Math.min(a.r.bottom, b.r.bottom) - Math.max(a.r.top, b.r.top)
          if (w > 3 && h > 3) out.push(`${a.label} x ${b.label}`)
        }
      }
      return out.slice(0, 10)
    })
    const file = join(out, `slide-${String(n).padStart(2, '0')}-click-${c}.png`)
    await page.screenshot({ path: file })
    report.push({ slide: n, clicks: c, overflow, overlaps })
  }
}
await browser.close()
for (const r of report)
  if (r.overflow.length) console.log(`slide ${r.slide} click ${r.clicks}: overflow ->`, r.overflow.join(' | '))
for (const r of report)
  if (r.overlaps?.length) console.log(`slide ${r.slide} click ${r.clicks}: overlap ->`, r.overlaps.join(' | '))
console.log(errors.length ? errors.join('\n') : 'no console errors')
console.log(`${report.length} states rendered into ${out}/`)
