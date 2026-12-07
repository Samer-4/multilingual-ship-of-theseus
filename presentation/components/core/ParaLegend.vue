<script setup lang="ts">
// Paraphraser legend: colour + marker shape + ink text, so identity never relies on colour alone.
import { markerPath, PARA_ORDER, PARAPHRASERS } from '../../theme/tokens'
import type { ParaKey } from '../../theme/tokens'

withDefaults(defineProps<{ keys?: ParaKey[]; extra?: { label: string; color: string; dash?: boolean }[] }>(), {
  keys: () => PARA_ORDER,
  extra: () => [],
})
</script>

<template>
  <div class="legend">
    <span v-for="k in keys" :key="k" class="item">
      <svg width="16" height="16" viewBox="-8 -8 16 16"><path :d="markerPath(PARAPHRASERS[k].marker, 5)" :fill="PARAPHRASERS[k].color" /></svg>
      {{ PARAPHRASERS[k].label }}
    </span>
    <span v-for="e in extra" :key="e.label" class="item">
      <svg width="22" height="10" viewBox="0 0 22 10"><line x1="1" y1="5" x2="21" y2="5" :stroke="e.color" stroke-width="2" :stroke-dasharray="e.dash ? '4 3' : undefined" /></svg>
      {{ e.label }}
    </span>
  </div>
</template>

<style scoped>
.legend { display: flex; gap: 22px; font-size: 16px; color: var(--ink2); align-items: center; }
.item { display: inline-flex; align-items: center; gap: 7px; }
</style>
