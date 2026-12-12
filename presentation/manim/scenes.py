"""Manim animations for the paraphrase part of the final presentation (RQ1-RQ3).

Render from presentation/manim/ (needs data/anim_data.json from prepare_data.py):
    manim -qh scenes.py ParaphraseChain       # 1080p60; -ql for a fast 480p preview
    manim -qh scenes.py PlanksVsHull
    manim -qh scenes.py StyleFamilies
    manim -qh scenes.py SourceFades
    manim -qh scenes.py Fingerprint

Every number on screen is read from data/anim_data.json, which prepare_data.py builds from the committed results.
"""
import difflib
import json
import re
from pathlib import Path

import numpy as np
from manim import *

DATA = json.loads((Path(__file__).resolve().parent / "data" / "anim_data.json").read_text())

config.background_color = "#fcfcfb"
FONT = "Helvetica Neue"
INK, MUTED, GRID, FAINT = "#0b0b0b", "#52514e", "#e6e5e1", "#b9b8b3"
RED = "#c8102e"
PARA = ["chatgpt", "palm", "dipper", "pegasus(full)"]
NAME = {"chatgpt": "ChatGPT", "palm": "PaLM", "dipper": "Dipper", "pegasus(full)": "Pegasus"}
COLOR = {"chatgpt": "#2a78d6", "palm": "#eb6834", "dipper": "#1baf7a", "pegasus(full)": "#eda100"}


def T(s, size=24, color=INK, weight=NORMAL, slant=NORMAL, **kw):
    return Text(s, font=FONT, font_size=size, color=color, weight=weight, slant=slant, disable_ligatures=True, **kw)


def title(scene, text, sub=None):
    t = T(text, 34, weight=BOLD).to_corner(UL, buff=0.45)
    g = VGroup(t)
    if sub:
        g.add(T(sub, 20, MUTED).next_to(t, DOWN, aligned_edge=LEFT, buff=0.12))
    scene.play(FadeIn(g, shift=0.15 * DOWN), run_time=0.7)
    return g


def pct(x):
    return f"{100 * x:.0f}%"


# ---------------------------------------------------------------------------------------------------------------
# word layout and diffing for the chain scene
# ---------------------------------------------------------------------------------------------------------------

def key(w):
    return re.sub(r"[^\w:.]", "", w.lower()).strip(".")


def wrap(words, width, size):
    lines, cur = [], []
    for w in words:
        trial = " ".join(cur + [w])
        if cur and T(trial, size).width > width:
            lines.append(cur)
            cur = [w]
        else:
            cur.append(w)
    lines.append(cur)
    return lines


def line_height(size):
    return T("Hg", size).height * 1.55


def layout(words, width, size, colors):
    """Wrap words into lines no wider than `width`; return a VGroup of per-word VGroups (top-left anchored at ORIGIN).
    Each line is set as one Text so the words share a baseline; words are then sliced out of it by character index."""
    lines = wrap(words, width, size)
    out, y = VGroup(), 0
    lh = line_height(size)
    i = 0
    for ln in lines:
        s = " ".join(ln)
        t = T(s, size)
        t.move_to(ORIGIN, aligned_edge=LEFT).shift(DOWN * y)
        pos = 0
        for w in ln:
            g = VGroup(*t.submobjects[pos:pos + len(w)])
            g.set_color(colors[i])
            out.add(g)
            pos += len(w) + 1
            i += 1
        y += lh
    return out


def align(old, new):
    """Map new-token index -> old-token index for words that survive (in order via difflib, then re-ordered words
    matched greedily by key). Unmatched old tokens are deletions, unmatched new tokens insertions."""
    ok, nk = [key(w) for w in old], [key(w) for w in new]
    match = {}
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, ok, nk, autojunk=False).get_opcodes():
        if tag == "equal":
            for a, b in zip(range(i1, i2), range(j1, j2)):
                match[b] = a
    free_old = [i for i in range(len(old)) if i not in match.values()]
    for j in range(len(new)):
        if j in match or not nk[j]:
            continue
        for i in free_old:
            if ok[i] == nk[j]:
                match[j] = i
                free_old.remove(i)
                break
    return match


class Lane:
    def __init__(self, para, words, anchor, width, size):
        self.para, self.anchor, self.width, self.size = para, anchor, width, size
        self.words, self.origin = list(words), ["orig"] * len(words)
        self.n0 = len(words)
        self.group = self.build(self.words, self.origin)

    def colors(self, origin):
        return [INK if o == "orig" else COLOR[self.para] for o in origin]

    def build(self, words, origin):
        g = layout(words, self.width, self.size, self.colors(origin))
        g.shift(self.anchor - g.get_corner(UL))
        return g

    def kept(self):
        return sum(o == "orig" for o in self.origin) / self.n0


class ParaphraseChain(Scene):
    """RQ1 opener: one XSum sentence through four paraphrasers and three rounds. Surviving original words stay black,
    words a paraphraser introduced take its colour, deleted words flash red and drop out."""

    def construct(self):
        ex = DATA["example"]
        hdr = title(self, "One text, four paraphrasers, three rounds", "XSum example (human-written). Black = original words, colour = new words.")
        t0w = ex["T0"].split()
        big = layout(t0w, 11, 34, [INK] * len(t0w)).move_to(ORIGIN + 0.2 * DOWN)
        cap = T("T0 · original", 22, MUTED).next_to(big, UP, buff=0.4, aligned_edge=LEFT)
        self.play(FadeIn(cap), LaggedStart(*[FadeIn(w, shift=0.1 * UP) for w in big], lag_ratio=0.04), run_time=1.6)
        self.wait(1.2)

        W, SIZE, GAP = 8.7, 20, 0.42
        lh = line_height(SIZE)
        n_lines = {p: max(len(wrap(t.split(), W, SIZE)) for t in [ex["T0"], *ex[p]]) for p in PARA}
        tops, y = [], 2.15
        for p in PARA:                       # each lane is as tall as its longest round
            tops.append(y)
            y -= n_lines[p] * lh + GAP
        lanes, labels, counters = [], VGroup(), VGroup()
        for p, y in zip(PARA, tops):
            lanes.append(Lane(p, t0w, np.array([-4.75, y, 0]), W, SIZE))
            h = n_lines[p] * lh - 0.12
            bar = RoundedRectangle(corner_radius=0.04, width=0.09, height=h, fill_color=COLOR[p], fill_opacity=1,
                                   stroke_width=0).move_to([-6.75, y - h / 2 + 0.06, 0])
            lab = T(NAME[p], 24, COLOR[p], weight=BOLD).next_to(bar, RIGHT, buff=0.18).align_to([0, y, 0], UP)
            labels.add(VGroup(bar, lab))
            counters.add(self.counter(1.0, y))
        rnd = T("T0", 40, weight=BOLD).to_corner(UR, buff=0.5)
        rnd_cap = T("round", 18, MUTED).next_to(rnd, LEFT, buff=0.15).align_to(rnd, DOWN)
        kept_cap = T("original words left", 16, MUTED).move_to([5.6, 2.6, 0])
        self.play(FadeOut(cap), FadeIn(rnd), FadeIn(rnd_cap),
                  *[TransformFromCopy(big, ln.group) for ln in lanes], FadeOut(big),
                  FadeIn(labels, shift=0.2 * RIGHT), FadeIn(counters), FadeIn(kept_cap), run_time=1.6)
        self.wait(0.6)

        for r in range(3):
            dels, moves, ins, new_counters = [], [], [], VGroup()
            for k, ln in enumerate(lanes):
                new = ex[ln.para][r].split()
                m = align(ln.words, new)
                origin = [ln.origin[m[j]] if j in m else "new" for j in range(len(new))]
                g = ln.build(new, origin)
                kept_old = set(m.values())
                for i, w in enumerate(ln.group):
                    if i not in kept_old:
                        dels.append(w)
                for j, w in enumerate(g):
                    if j in m:
                        moves.append(Transform(ln.group[m[j]], w))
                    else:
                        ins.append(w)
                ln.words, ln.origin, ln._next = new, origin, g
                new_counters.add(self.counter(ln.kept(), tops[k]))
            new_rnd = T(f"T{r + 1}", 40, weight=BOLD).move_to(rnd, aligned_edge=RIGHT)
            self.play(*[w.animate.set_color(RED) for w in dels], Transform(rnd, new_rnd), run_time=0.45)
            self.play(*[FadeOut(w, shift=0.25 * DOWN) for w in dels], run_time=0.5)
            self.play(*moves, *[FadeIn(w, scale=1.15) for w in ins],
                      *[Transform(c, n) for c, n in zip(counters, new_counters)], run_time=1.3)
            for ln in lanes:            # swap in the clean layout so the next round diffs against it
                self.remove(*ln.group)
                ln.group = ln._next
                self.add(ln.group)
            self.wait(1.4)

        # call-outs on the final round
        notes = {"chatgpt": ("individual", "man → “individual”;\nlonger, more formal"),
                 "palm": (None, "closest to T0"),
                 "dipper": ("satisfactory", "21:00 → 9:30,\nstable → satisfactory"),
                 "pegasus(full)": ("street.", "Honeywell Drive →\n“the street”")}
        boxes, texts = VGroup(), VGroup()
        for k, ln in enumerate(lanes):
            word, note = notes[ln.para]
            targets = [word] + (["9:30"] if ln.para == "dipper" else []) if word else []
            for tw in targets:
                for i, w in enumerate(ln.words):
                    if w == tw or key(w) == key(tw):
                        boxes.add(SurroundingRectangle(ln.group[i], color=RED, buff=0.05, corner_radius=0.04,
                                                       stroke_width=2.5))
                        break
            texts.add(T(note, 16, MUTED, slant=ITALIC).next_to(counters[k], DOWN, buff=0.1))
        self.play(LaggedStart(*[Create(b) for b in boxes], lag_ratio=0.2), FadeIn(texts), run_time=1.4)
        self.wait(3)

    def counter(self, v, y):
        return T(pct(v), 30, INK if v > 0.5 else RED, weight=BOLD).move_to([5.6, y - 0.22, 0])


# ---------------------------------------------------------------------------------------------------------------
# shared chart helpers
# ---------------------------------------------------------------------------------------------------------------

def round_axes(width=5.6, height=4.0, y_label="", y_range=(0, 1, 0.25), x_labels=("T0", "T1", "T2", "T3")):
    ax = Axes(x_range=[0, 3, 1], y_range=list(y_range), x_length=width, y_length=height, tips=False,
              axis_config={"color": FAINT, "stroke_width": 2, "include_ticks": False})
    xl = VGroup(*[T(s, 20, MUTED).next_to(ax.c2p(i, y_range[0]), DOWN, buff=0.2) for i, s in enumerate(x_labels)])
    ys = np.arange(y_range[0], y_range[1] + 1e-9, y_range[2])
    yl = VGroup(*[T(f"{v:.2g}" if v not in (0, 1) else f"{v:.0f}", 18, MUTED).next_to(ax.c2p(0, v), LEFT, buff=0.15)
                  for v in ys])
    grid = VGroup(*[DashedLine(ax.c2p(0, v), ax.c2p(3, v), color=GRID, stroke_width=1.5, dash_length=0.06)
                    for v in ys[1:]])
    lab = T(y_label, 20, MUTED).rotate(PI / 2).next_to(yl, LEFT, buff=0.2)
    return VGroup(grid, ax, xl, yl, lab), ax


def grow_lines(scene, ax, series, run=1.0, dot_r=0.07):
    """Draw each series round by round, all series in parallel. Returns {name: VGroup(lines, dots)}."""
    out = {p: VGroup() for p in series}
    first = [Dot(ax.c2p(0, v[0]), radius=dot_r, color=COLOR[p]) for p, v in series.items()]
    for p, d in zip(series, first):
        out[p].add(d)
    scene.play(*[FadeIn(d, scale=0.5) for d in first], run_time=0.4)
    for r in range(1, 4):
        anims = []
        for p, v in series.items():
            ln = Line(ax.c2p(r - 1, v[r - 1]), ax.c2p(r, v[r]), color=COLOR[p], stroke_width=5)
            d = Dot(ax.c2p(r, v[r]), radius=dot_r, color=COLOR[p])
            out[p].add(ln, d)
            anims += [Create(ln), FadeIn(d, scale=0.5)]
        scene.play(*anims, run_time=run)
    return out


def end_labels(ax, series, fmt=lambda v: f"{v:.2f}", size=20, min_gap=0.32):
    ys = {p: ax.c2p(3, v[3])[1] for p, v in series.items()}
    order = sorted(ys, key=ys.get)
    placed = {}
    last = -1e9
    for p in order:
        y = max(ys[p], last + min_gap)
        placed[p], last = y, y
    return VGroup(*[T(f"{NAME[p]} {fmt(series[p][3])}", size, COLOR[p], weight=BOLD)
                    .move_to([ax.c2p(3, 0)[0] + 0.25, placed[p], 0], aligned_edge=LEFT) for p in series])


class PlanksVsHull(Scene):
    """RQ1: words are replaced fast while sentence meaning survives; most of the change happens in round 1."""

    def construct(self):
        c = DATA["rq1"]["curves"]
        title(self, "The planks are replaced, the hull survives",
              "All 7 datasets, 16,682 originals · 1 = identical to T0, 0 = as different as an unrelated text")
        left, axl = round_axes(3.8, 4.0, "retained similarity to T0")
        right, axr = round_axes(3.8, 4.0)
        right.remove(right[4])                                   # no second y-axis title
        VGroup(left, right).arrange(RIGHT, buff=2.3).to_edge(LEFT, buff=0.55).shift(0.5 * DOWN)
        hl = T("Planks: content words kept", 24, weight=BOLD).next_to(axl, UP, buff=0.35)
        hr = T("Hull: sentence meaning (MPNet)", 24, weight=BOLD).next_to(axr, UP, buff=0.35)
        self.play(FadeIn(left), FadeIn(right), FadeIn(hl), FadeIn(hr), run_time=0.8)
        wl, wr = c["word_retention"], c["mpnet_cosine"]
        L = grow_lines(self, axl, wl, run=0.9)
        R = grow_lines(self, axr, wr, run=0.9)
        el, er = end_labels(axl, wl, size=17), end_labels(axr, wr, size=17)
        self.play(FadeIn(el), FadeIn(er), run_time=0.6)
        self.wait(1.5)

        sh = DATA["rq1"]["t1_share"]["word_retention"]
        lo, hi = min(sh.values()), max(sh.values())
        band = VGroup(*[Rectangle(width=ax.c2p(1, 0)[0] - ax.c2p(0, 0)[0], height=ax.c2p(0, 1)[1] - ax.c2p(0, 0)[1],
                                  fill_color=RED, fill_opacity=0.08, stroke_width=0)
                        .move_to(ax.c2p(0.5, 0.5)) for ax in (axl, axr)])
        msg = T(f"Round 1 does most of the damage: {pct(lo)}–{pct(hi)} of the T0→T3 word loss", 24, RED,
                weight=BOLD).to_edge(DOWN, buff=0.35)
        self.play(FadeIn(band), FadeIn(msg, shift=0.1 * UP), run_time=0.9)
        self.wait(3)


class StyleFamilies(Scene):
    """RQ1: which style 'planks' go first. Heatmap starts at T0 (all 1) and decays to the T3 values, family by family
    in order of how much they lose."""

    def construct(self):
        sb = DATA["rq1"]["style_blocks_T3"]
        fams, vals = sb["families"], np.array(sb["values"])
        title(self, "Which style planks go first?", "Style similarity to T0 after three paraphrases, by feature family")
        order = np.argsort(vals.mean(axis=0))                      # most-lost family first
        fams, vals = [fams[i] for i in order], vals[:, order]
        cw, ch = 2.15, 0.95
        x0, y0 = -3.6, 1.05
        lo_c, hi_c = ManimColor("#eef3fb"), ManimColor("#0b3d91")

        def col(v):
            return interpolate_color(lo_c, hi_c, float(np.clip(v, 0, 1)))

        cells, nums = VGroup(), VGroup()
        for i in range(4):
            for j in range(len(fams)):
                r = Square(1, fill_color=col(1), fill_opacity=1, stroke_color=config.background_color,
                           stroke_width=4).stretch_to_fit_width(cw).stretch_to_fit_height(ch)
                r.move_to([x0 + j * cw, y0 - i * ch, 0])
                cells.add(r)
                nums.add(T("1.00", 22, WHITE, weight=BOLD).move_to(r))
        rows = VGroup(*[T(NAME[p], 24, COLOR[p], weight=BOLD).next_to(cells[i * len(fams)], LEFT, buff=0.3)
                        for i, p in enumerate(PARA)])
        cols = VGroup(*[T(f, 20, MUTED).next_to(cells[j], UP, buff=0.25) for j, f in enumerate(fams)])
        stage = T("T0: identical", 26, weight=BOLD).next_to(cells, DOWN, buff=0.55)
        self.play(FadeIn(cells), FadeIn(nums), FadeIn(rows), FadeIn(cols), FadeIn(stage), run_time=1)
        self.wait(0.8)
        self.play(Transform(stage, T("T3: after three paraphrases", 26, weight=BOLD).move_to(stage)), run_time=0.5)
        for j in range(len(fams)):
            anims = []
            for i in range(4):
                v = vals[i, j]
                k = i * len(fams) + j
                anims += [cells[k].animate.set_fill(col(v)),
                          Transform(nums[k], T(f"{v:.2f}", 22, WHITE if v > 0.45 else INK, weight=BOLD)
                                    .move_to(cells[k]))]
            self.play(*anims, cols[j].animate.set_color(INK), run_time=0.7)
        first = SurroundingRectangle(VGroup(*[cells[i * len(fams)] for i in range(4)], cols[0]), color=RED,
                                     buff=0.06, stroke_width=3)
        last = SurroundingRectangle(VGroup(*[cells[i * len(fams) + len(fams) - 1] for i in range(4)], cols[-1]),
                                    color=MUTED, buff=0.06, stroke_width=2.5)
        t1 = T(f"{fams[0]} goes first", 22, RED, weight=BOLD).next_to(first, DOWN, buff=0.15)
        t2 = T(f"{fams[-1]} lasts longest", 22, MUTED, weight=BOLD).next_to(last, DOWN, buff=0.15)
        self.play(FadeOut(stage), Create(first), FadeIn(t1), run_time=0.8)
        self.play(Create(last), FadeIn(t2), run_time=0.8)
        self.wait(3)


# ---------------------------------------------------------------------------------------------------------------
# RQ2
# ---------------------------------------------------------------------------------------------------------------

SOURCES = ["Human", "BigScience", "Eleuther-AI", "LLAMA", "OpenAI", "PaLM", "Tsinghua"]


class SourceFades(Scene):
    """RQ2: a classifier that recognises who wrote the original loses most of that signal after paraphrasing, and
    ChatGPT's rewrites get relabelled as OpenAI."""

    def construct(self):
        d = DATA["rq2"]
        hdr = title(self, "Can we still tell who wrote the original?",
                    "Seven sources · character n-gram classifier trained on originals · all 7 datasets")
        chips = VGroup(*[RoundedRectangle(corner_radius=0.12, width=1.75, height=0.55, stroke_color=FAINT,
                                          fill_color=WHITE, fill_opacity=1) for _ in SOURCES]).arrange(RIGHT, buff=0.15)
        for c, s in zip(chips, SOURCES):
            c.add(T(s, 18).move_to(c))
        chips.move_to(UP * 1.6)
        q = T("Original text  →  which of these 7 wrote it?", 26).next_to(chips, DOWN, buff=0.6)
        sc = T(f"On originals: macro-F1 {d['f1']['chatgpt'][0]:.2f}   (chance {d['chance']:.2f})", 30,
               weight=BOLD).next_to(q, DOWN, buff=0.55)
        self.play(LaggedStart(*[FadeIn(c, shift=0.1 * DOWN) for c in chips], lag_ratio=0.08), run_time=1)
        self.play(FadeIn(q), run_time=0.6)
        self.play(FadeIn(sc, scale=1.1), run_time=0.7)
        self.wait(1.5)
        self.play(FadeOut(VGroup(chips, q, sc)), run_time=0.5)

        grp, ax = round_axes(6.2, 4.3, "source macro-F1", y_range=(0, 0.75, 0.25))
        grp.shift(0.5 * DOWN + 1.7 * LEFT)
        ch = DashedLine(ax.c2p(0, d["chance"]), ax.c2p(3, d["chance"]), color=MUTED, stroke_width=2)
        chl = T("chance", 17, MUTED).next_to(ch, UP, buff=0.06).align_to(ch, RIGHT)
        self.play(FadeIn(grp), Create(ch), FadeIn(chl), run_time=0.8)
        grow_lines(self, ax, d["f1"], run=0.9)
        labs = self.labels_at(ax, d["f1"], d["retained"])
        hint = T("of the above-chance signal at T3", 17, MUTED).next_to(labs, DOWN, buff=0.25, aligned_edge=LEFT)
        self.play(FadeIn(labs), FadeIn(hint), run_time=0.7)
        self.wait(2.5)
        self.play(*[FadeOut(m) for m in self.mobjects if m is not hdr], run_time=0.6)
        self.takeover(d["takeover_openai"])

    def labels_at(self, ax, f1, retained):
        ys = {p: ax.c2p(3, f1[p][3])[1] for p in PARA}
        placed, last = {}, -1e9
        for p in sorted(ys, key=ys.get):
            placed[p] = max(ys[p], last + 0.36)
            last = placed[p]
        return VGroup(*[T(f"{NAME[p]} keeps {pct(retained[p][2])}", 21, COLOR[p], weight=BOLD)
                        .move_to([ax.c2p(3, 0)[0] + 0.3, placed[p], 0], aligned_edge=LEFT) for p in PARA])

    def takeover(self, tk):
        sub = T("100 texts whose true source is NOT OpenAI", 24, weight=BOLD).move_to([-3.4, 1.85, 0])
        dots = VGroup(*[Dot(radius=0.085, color=FAINT) for _ in range(100)]).arrange_in_grid(10, 10, buff=0.15)
        dots.next_to(sub, DOWN, buff=0.35)
        self.play(FadeIn(sub), LaggedStart(*[FadeIn(x, scale=0.5) for x in dots], lag_ratio=0.005), run_time=1.2)
        rng = np.random.default_rng(3)
        idx = rng.permutation(100)
        blue = COLOR["chatgpt"]

        def show(share, label):
            n = int(round(100 * share))
            anims = [dots[i].animate.set_color(blue if k < n else FAINT) for k, i in enumerate(idx)]
            cap = T(label, 22, MUTED).next_to(dots, DOWN, buff=0.35)
            num = T(f"{n} predicted as OpenAI", 26, blue, weight=BOLD).next_to(cap, DOWN, buff=0.12)
            return anims, VGroup(cap, num)

        a, cap = show(tk["original"], "originals (T0)")
        self.play(*a, FadeIn(cap), run_time=1)
        self.wait(1.2)
        a, cap2 = show(tk["chatgpt"], "after three ChatGPT paraphrases (T3)")
        self.play(*a, Transform(cap, cap2), run_time=1.4)
        self.wait(1)

        bars = VGroup()
        items = [("original", "Originals")] + [(p, NAME[p]) for p in ["pegasus(full)", "dipper", "palm", "chatgpt"]]
        for k, (p, name) in enumerate(items):
            v = tk[p]
            b = Rectangle(width=max(v * 7, 0.02), height=0.42, fill_color=COLOR.get(p, FAINT), fill_opacity=1,
                          stroke_width=0)
            lab = T(name, 21, COLOR.get(p, MUTED), weight=BOLD)
            val = T(pct(v), 21, INK, weight=BOLD)
            bars.add(VGroup(lab, b, val))
        for k, (lab, b, val) in enumerate(bars):
            y = 1.3 - k * 0.75
            lab.move_to([1.9, y, 0], aligned_edge=RIGHT)
            b.move_to([2.15, y, 0], aligned_edge=LEFT)
            val.next_to(b, RIGHT, buff=0.15)
        bh = T("Predicted as OpenAI at T3", 24, weight=BOLD).move_to([3.6, 1.85, 0])
        self.play(FadeIn(bh), LaggedStart(*[GrowFromEdge(b[1], LEFT) for b in bars], lag_ratio=0.15),
                  FadeIn(VGroup(*[VGroup(b[0], b[2]) for b in bars])), run_time=1.4)
        msg = T("ChatGPT doesn't just erase the source: it writes over it in its own family's style", 22, blue,
                weight=BOLD).to_edge(DOWN, buff=0.35)
        self.play(FadeIn(msg, shift=0.1 * UP), run_time=0.7)
        self.wait(3)


# ---------------------------------------------------------------------------------------------------------------
# RQ3
# ---------------------------------------------------------------------------------------------------------------

class Fingerprint(Scene):
    """RQ3: paraphrasers leave their own fingerprint, and it sharpens every round. Dots are held-out paraphrases in a
    2-D LDA projection of character n-grams; each dot is one document and moves as it is paraphrased again."""

    def construct(self):
        d = DATA["rq3"]
        title(self, "Can we tell which paraphraser wrote it?",
              "Held-out texts: no article seen in training · character n-grams, 2-D projection")
        S = 2.45
        center = np.array([-2.6, -0.45, 0])
        frame = Square(2 * S * 1.22, stroke_color=GRID, stroke_width=2).move_to(center)
        pts = d["projection"]["points"]

        def pos(p, s):
            return center + np.array([p[s][0] * S, p[s][1] * S, 0])

        dots = VGroup(*[Dot(pos(p, "T1"), radius=0.045, color=COLOR[p["rewriter"]], fill_opacity=0.75) for p in pts])
        legend = VGroup(*[VGroup(Dot(radius=0.08, color=COLOR[p]), T(NAME[p], 22, COLOR[p], weight=BOLD))
                          .arrange(RIGHT, buff=0.15) for p in PARA]).arrange(DOWN, aligned_edge=LEFT, buff=0.22)
        legend.move_to([2.2, 1.6, 0], aligned_edge=LEFT)
        rnd = T("T1", 44, weight=BOLD).move_to([2.2, -0.05, 0], aligned_edge=LEFT)
        sc = d["corrected"]["tfidf_char"]
        score = T(f"classifier: {sc[0]:.2f}", 28, weight=BOLD).next_to(rnd, DOWN, buff=0.3, aligned_edge=LEFT)
        note = T("chance-corrected macro-F1\n0 = chance, 1 = perfect", 17, MUTED).next_to(score, DOWN, buff=0.15,
                                                                                         aligned_edge=LEFT)
        self.play(Create(frame), FadeIn(legend), run_time=0.6)
        self.play(LaggedStart(*[FadeIn(x, scale=0.3) for x in dots], lag_ratio=0.002), FadeIn(rnd), FadeIn(score),
                  FadeIn(note), run_time=1.5)
        self.wait(1.2)
        for k, s in enumerate(["T2", "T3"], start=1):
            self.play(*[x.animate.move_to(pos(p, s)) for x, p in zip(dots, pts)],
                      Transform(rnd, T(s, 44, weight=BOLD).move_to(rnd, aligned_edge=LEFT)),
                      Transform(score, T(f"classifier: {sc[k]:.2f}", 28, weight=BOLD).move_to(score, aligned_edge=LEFT)),
                      run_time=2.2, rate_func=smooth)
            self.wait(1.2)
        self.wait(1)

        # what carries the fingerprint: pooled scores by feature set
        scat = VGroup(frame, dots)
        self.play(FadeOut(VGroup(legend, rnd, score, note)), scat.animate.scale(0.55).move_to([-4.6, -0.6, 0]),
                  run_time=1)
        pooled = d["pooled"]
        rows = [("tfidf_char", "Character n-grams"), ("tfidf_word", "Word n-grams"),
                ("stylometric", "Stylometric features"), ("length_only", "Length only")]
        head = T("Pooled T1–T3, all 7 datasets", 24, weight=BOLD).move_to([1.9, 2.0, 0])
        bars = VGroup()
        for k, (m, name) in enumerate(rows):
            y = 1.15 - k * 0.85
            v = pooled[m]
            lab = T(name, 22, INK if m != "length_only" else MUTED).move_to([0.9, y, 0], aligned_edge=RIGHT)
            b = Rectangle(width=v * 4.6, height=0.48, fill_color=INK if m != "length_only" else FAINT,
                          fill_opacity=1, stroke_width=0).move_to([1.15, y, 0], aligned_edge=LEFT)
            val = T(f"{v:.2f}", 22, INK, weight=BOLD).next_to(b, RIGHT, buff=0.15)
            bars.add(VGroup(lab, b, val))
        self.play(FadeIn(head), LaggedStart(*[GrowFromEdge(b[1], LEFT) for b in bars], lag_ratio=0.15),
                  FadeIn(VGroup(*[VGroup(b[0], b[2]) for b in bars])), run_time=1.4)
        pc = d["per_class_char"]
        msg = T(f"Not just length: per paraphraser F1 {min(pc.values()):.2f} (PaLM) to {max(pc.values()):.2f} "
                f"(ChatGPT)", 21, MUTED).to_edge(DOWN, buff=0.4).shift(1.5 * RIGHT)
        self.play(FadeIn(msg), run_time=0.6)
        self.wait(3)
