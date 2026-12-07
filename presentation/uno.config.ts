import { defineConfig } from 'unocss'

// Slidev enables UnoCSS "attributify", which turns SVG presentation attributes into CSS utilities:
// <text font-size="14"> becomes font-size: 3.5rem and <rect width="18"> becomes width: 4.5rem. Our charts are plain
// SVG, so drop every attributify utility generated from an SVG geometry/paint attribute. Slidev's own UI does not
// use these attribute names, so nothing else is affected.
const SVG_ATTRS = /^\[(?:font-size|font-weight|font-style|font-family|letter-spacing|width|height|opacity|fill|fill-opacity|stroke|stroke-width|stroke-opacity|stroke-linecap|stroke-linejoin|stroke-dasharray|text-anchor|transform|x|y|r|rx|cx|cy|d|clip-path)[~=]/

export default defineConfig({
  postprocess: [
    (util) => {
      if (SVG_ATTRS.test(util.selector))
        util.entries = []
    },
  ],
})
