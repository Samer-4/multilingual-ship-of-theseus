<script setup lang="ts">
// The one layout every content slide uses: kicker + heading, a full-bleed stage for the animation, and a quiet
// footer with the data source, the evidence badge and the section progress.
import { computed } from 'vue'
import { useSlideContext } from '@slidev/client'
import { SECTIONS } from '../theme/tokens'

const props = defineProps<{
  kicker?: string
  heading?: string
  section?: string
  source?: string
  provenance?: string // data and code behind the slide; kept in the slide file for reproducibility, not shown
  badge?: 'actual' | 'illustrative' | 'computed' | 'exploratory' | 'proposed' | 'mixed'
  bare?: boolean
}>()

const { $page } = useSlideContext()
const BADGES = {
  actual: { text: 'Actual results', cls: 'b-actual' },
  computed: { text: 'Computed from research data for this deck', cls: 'b-computed' },
  illustrative: { text: 'Illustrative example', cls: 'b-illus' },
  proposed: { text: 'Proposed design · no results yet', cls: 'b-proposed' },
  exploratory: { text: 'Exploratory view · computed for this deck', cls: 'b-explore' },
  mixed: { text: 'Illustrative example → actual results', cls: 'b-computed' },
} as const
const badgeInfo = computed(() => (props.badge ? BADGES[props.badge] : null))
</script>

<template>
  <div class="slidev-layout stage">
    <header v-if="!bare && (kicker || heading)" class="stage-head">
      <div v-if="kicker" class="kicker">{{ kicker }}</div>
      <h1 v-if="heading" class="heading">{{ heading }}</h1>
    </header>
    <div v-if="badgeInfo" class="badge" :class="badgeInfo.cls">{{ badgeInfo.text }}</div>
    <main class="stage-body" :class="{ bare }">
      <slot />
    </main>
    <footer class="stage-foot">
      <span class="src">{{ source }}</span>
      <span class="sections">
        <span v-for="s in SECTIONS" :key="s" :class="{ on: s === section }">{{ s }}</span>
        <span class="pg num">{{ $page }}</span>
      </span>
    </footer>
  </div>
</template>

<style scoped>
.stage {
  position: relative;
  width: 100%;
  height: 100%;
  overflow: hidden;
}
.stage-head {
  position: absolute;
  left: 64px;
  top: 40px;
  right: 250px;
  z-index: 2;
}
.kicker {
  display: table; /* shrink-wrap to the text so it never claims the badge's space */
  font-family: var(--sans);
  font-size: 13px;
  letter-spacing: 0.16em;
  text-transform: uppercase;
  color: var(--ink3);
  margin-bottom: 6px;
}
.heading {
  font-size: 38px;
  line-height: 1.12;
  white-space: nowrap;
  margin: 0;
  font-weight: 500;
}
.badge {
  position: absolute;
  top: 46px;
  right: 64px;
  font-size: 12px;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  padding: 5px 10px 4px;
  border-radius: 3px;
  border: 1px solid currentColor;
  z-index: 2;
}
.b-actual { color: #8fd3b8; }
.b-computed { color: var(--sky); }
.b-illus { color: var(--gold); }
.b-proposed { color: #c9a0e8; border-style: dashed; }
.b-explore { color: var(--sky); border-style: dotted; }
.stage-body {
  position: absolute;
  left: 0;
  right: 0;
  top: 132px;
  bottom: 44px;
}
.stage-body.bare { top: 0; bottom: 0; }
.stage-foot {
  position: absolute;
  left: 64px;
  right: 64px;
  bottom: 14px;
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  font-size: 12px;
  color: var(--ink3);
  z-index: 2;
}
.src { max-width: 760px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.sections span { margin-left: 14px; letter-spacing: 0.04em; opacity: 0.55; }
.sections span.on { opacity: 1; color: var(--ink2); }
.sections .pg { opacity: 0.8; margin-left: 22px; }
</style>
