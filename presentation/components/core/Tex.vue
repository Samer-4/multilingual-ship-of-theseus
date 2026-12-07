<script setup lang="ts">
// KaTeX, rendered at build time in the component (no network). Use inside HTML, or inside SVG via <foreignObject>.
import katex from 'katex'
import { computed } from 'vue'

const props = defineProps<{ expr: string; display?: boolean }>()
const html = computed(() => katex.renderToString(props.expr, {
  displayMode: !!props.display,
  throwOnError: false,
  strict: 'ignore',
}))
</script>

<template>
  <span class="tex" v-html="html" />
</template>
