"""Figures 1 and 2 of the submission: column-width redraws of two committed results (no values recomputed).
- fig_decay.pdf from results/rq1_decay/decay_curves.csv (retained scale, T0 = 1 by definition)
- fig_perm.pdf from results/rq3_fingerprints/full_ext_permutation_importance.csv (dataset=all, stage=T1-T3)
Usage: python report/make_figures.py results/rq1_decay/decay_curves.csv \
           results/rq3_fingerprints/full_ext_permutation_importance.csv <out dir>"""
import sys, pathlib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
decay_csv, perm_csv, out = sys.argv[1], sys.argv[2], pathlib.Path(sys.argv[3])
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
                     "xtick.labelsize": 8, "ytick.labelsize": 6.5, "legend.fontsize": 6.8, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6})
INK, GRID = "#333333", "#e3e3e3"
PAR = [("chatgpt", "ChatGPT", "#1F9E74", "o"), ("palm", "PaLM", "#2F6FDB", "s"),
       ("dipper", "Dipper", "#E3741B", "^"), ("pegasus(full)", "Pegasus", "#C2459B", "D")]
d = pd.read_csv(decay_csv)
panels = [("word_retention", "Content-word retention"), ("bertscore_f1_rescaled", "BERTScore F1 (rescaled)"),
          ("mpnet_cosine", "MPNet embedding"), ("style", "Style (combined)")]
fig, axes = plt.subplots(2, 2, figsize=(3.33, 2.75), sharex=True, sharey=True)
for ax, (m, title) in zip(axes.flat, panels):
    for key, lab, col, mk in PAR:
        r = d[(d.variant == key) & (d.metric == m)].sort_values("round")
        assert len(r) == 3, (key, m)
        xs = [0] + r["round"].tolist(); ys = [1.0] + r["mean"].tolist()
        ax.plot(xs, ys, color=col, lw=1.2, marker=mk, ms=3.2, mec="white", mew=0.4, label=lab)
    ax.set_title(title, color=INK, pad=2)
    ax.set_ylim(0, 1.05); ax.set_yticks([0, 0.5, 1]); ax.set_xticks([0, 1, 2, 3]); ax.set_xticklabels(["$T_0$", "$T_1$", "$T_2$", "$T_3$"])
    ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True)
    ax.tick_params(colors=INK, length=2)
for ax in axes[:, 0]: ax.set_ylabel("retained", color=INK)
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.53, 1.01), handlelength=1.6, columnspacing=1.0)
fig.tight_layout(rect=(0, 0, 1, 0.93), h_pad=0.6, w_pad=0.6)
fig.savefig(out / "fig_decay.pdf"); plt.close(fig)

p = pd.read_csv(perm_csv)
p = p[(p.stage == "T1-T3") & (p.metric == "macro_f1")]
allp = p[p.dataset == "all"].set_index("family")
per = p[p.dataset != "all"].groupby("family")["drop_mean"].agg(["min", "max"])
NAMES = {"part-of-speech rates": "Part-of-speech rates", "dependency-label rates": "Dependency labels",
         "function words": "Function words", "punctuation (ASCII)": "Punctuation (ASCII)",
         "word length and lexical diversity": "Word length, diversity", "typography (curly quotes, long dashes)": "Typography",
         "sentence length": "Sentence length", "syntactic distance and depth": "Syntactic distance, depth",
         "capitalisation": "Capitalization"}
order = allp.sort_values("drop_mean", ascending=True)
fig, ax = plt.subplots(figsize=(3.33, 2.05))
ys = range(len(order))
ax.barh(list(ys), order["drop_mean"], color="#2F6FDB", height=0.62)
for y, (fam, row) in zip(ys, order.iterrows()):
    lo, hi = per.loc[fam, "min"], per.loc[fam, "max"]
    ax.plot([lo, hi], [y, y], color=INK, lw=0.8)
    ax.text(max(hi, row.drop_mean) + 0.006, y, f"{row.drop_mean:.3f} ({int(row.n_features)})", va="center", fontsize=6.3, color=INK)
labels = [NAMES.get(f, f.replace("_", " ")) for f in order.index]
ax.set_yticks(list(ys)); ax.set_yticklabels(labels)
ax.set_xlim(0, 0.40); ax.set_xlabel("drop in raw macro-F1 (baseline %.3f)" % allp["baseline"].iloc[0], color=INK)
ax.grid(axis="x", color=GRID, lw=0.5); ax.set_axisbelow(True); ax.tick_params(colors=INK, length=2)
fig.tight_layout()
fig.savefig(out / "fig_perm.pdf"); plt.close(fig)
print(order[["n_features", "baseline", "permuted_mean", "drop_mean"]].round(3).to_string())
print(per.round(3).to_string())
