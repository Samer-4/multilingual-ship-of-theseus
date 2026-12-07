// Reversibility check: navigates with the keyboard (forward through every click, onto the next slide and back,
// then backward through every click) and saves a screenshot per state. Compare them with check_render.mjs output
// (direct loads of ?clicks=N) to confirm that animations end in the same state whichever way you arrive.
//
//   node scripts/check_reverse.mjs --slides 1,2,8 [--url http://localhost:3030] [--out render-reverse] [--wait 3200]
import { mkdirSync } from 'node:fs'
import { join } from 'node:path'
import { chromium } from 'playwright-core'

const arg = (k, d) => { const i = process.argv.indexOf(k); return i > 0 ? process.argv[i + 1] : d }
const url = arg('--url', 'http://localhost:3030')
const out = arg('--out', 'render-reverse')
const wait = Number(arg('--wait', '3200'))
const slides = arg('--slides', '1').split(',').map(Number)
mkdirSync(out, { recursive: true })

const browser = await chromium.launch({
  executablePath: process.env.CHROME || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  headless: true,
})
const page = await browser.newPage({ viewport: { width: 1280, height: 720 } })
const errors = []
page.on('pageerror', e => errors.push(e.message))
const shot = async name => page.screenshot({ path: join(out, name) })
const clicks = () => page.evaluate(() => window.__slidev__?.nav?.clicks ?? -1)

for (const n of slides) {
  await page.goto(`${url}/${n}?clicks=0`, { waitUntil: 'networkidle' })
  await page.waitForTimeout(1200)
  const total = await page.evaluate(() => window.__slidev__?.nav?.clicksTotal ?? 0)
  for (let c = 1; c <= total; c++) {
    await page.keyboard.press('ArrowRight')
    await page.waitForTimeout(wait)
    await shot(`slide-${String(n).padStart(2, '0')}-fwd-${c}.png`)
  }
  await page.keyboard.press('ArrowRight') // next slide
  await page.waitForTimeout(wait)
  await page.keyboard.press('ArrowLeft') // back: arrives at the final click state
  await page.waitForTimeout(wait)
  await shot(`slide-${String(n).padStart(2, '0')}-back-${total}.png`)
  for (let c = total - 1; c >= 0; c--) {
    await page.keyboard.press('ArrowLeft')
    await page.waitForTimeout(wait)
    await shot(`slide-${String(n).padStart(2, '0')}-back-${c}.png`)
  }
  console.log(`slide ${n}: ${total} clicks, ended at clicks=${await clicks()}`)
}
await browser.close()
console.log(errors.length ? errors.join('\n') : 'no page errors')
