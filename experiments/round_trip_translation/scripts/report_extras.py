"""Notebook equivalent: degree_zero_theseus.ipynb, cells G6 (part 1) and I (judge agreement, part 2).
Report numbers computed outside the notebooks, from files the notebooks write.

1. Added / contradicted / omitted per round trip (Discussion table), from grid_nli_norm.csv and grid_T1.csv:
     added        = T1 sentences not entailed by the original and not contradicted (unsupported - contradicted)
     contradicted = T1 sentences the aligned original contradicts
     omitted      = original sentences T1 does not entail
     length       = median T1 words / T0 words
   95% bootstrap intervals over the texts every cell shares (500 resamples), plus paired differences.
2. Agreement of the two NLI judges (Sections 7.4 and 11), from grid_legs_norm_nli_600.csv and
   grid_nli_norm_contradicted.csv: rates, Jaccard, and each judge's flags recovered by the other.

Run:  python3 experiments/round_trip_translation/scripts/report_extras.py
      -> reads data/round_trip_translation, prints tables, writes results/round_trip_translation/report_extras.json
Standard library only.
"""
import csv, collections, json, os, random, statistics

csv.field_size_limit(10**9)
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..", "..")
DATA = os.path.join(ROOT, "data", "round_trip_translation")
RES = os.path.join(ROOT, "results", "round_trip_translation")
SEED, B = 0, 500
CELLS = ["Qwen3-4B·es", "Gemma3-4B·es", "NLLB-600M·es", "Phi4-mini·es",
         "Gemma3-4B·zh", "Qwen3-4B·zh", "Phi4-mini·zh", "NLLB-600M·zh"]
out = {}

# ---------- 1. added / contradicted / omitted
d = collections.defaultdict(dict)
for r in csv.DictReader(open(os.path.join(DATA, "grid_nli_norm.csv"))):
    c, u = float(r["contradicted"]), float(r["unsupported"])
    d[r["cell"]][r["item_id"]] = (u - c, c, float(r["omitted"]))
ids = sorted(set.intersection(*[set(v) for v in d.values()]))
n = len(ids)
length = collections.defaultdict(list)
for r in csv.DictReader(open(os.path.join(DATA, "grid_T1.csv"))):
    length[r["cell"]].append(len(r["T1"].split()) / max(1, int(r["words"])))

rng = random.Random(SEED)
boots = [[ids[rng.randrange(n)] for _ in range(n)] for _ in range(B)]
mean = lambda c, k, s: sum(d[c][i][k] for i in s) / len(s)
def ci(vals):
    v = sorted(vals); return [v[int(0.025 * B)], v[int(0.975 * B) - 1]]

KEYS = ["added", "contradicted", "omitted"]
tab = {}
for c in ["ChatGPT×1"] + CELLS:
    if c not in d: continue
    row = {k: {"est": mean(c, j, ids), "ci": ci([mean(c, j, s) for s in boots])} for j, k in enumerate(KEYS)}
    row["length_median"] = statistics.median(length[c]) if c in length else None
    tab[c] = row
def paired(a, b, j):
    f = lambda s: sum(d[a][i][j] - d[b][i][j] for i in s) / len(s)
    return {"est": f(ids), "ci": ci([f(s) for s in boots])}
PAIRS = [("Gemma3-4B·es", "Qwen3-4B·es"), ("Phi4-mini·es", "Qwen3-4B·es"), ("NLLB-600M·es", "Qwen3-4B·es"),
         ("Qwen3-4B·zh", "Gemma3-4B·zh"), ("Phi4-mini·zh", "Gemma3-4B·zh"), ("NLLB-600M·zh", "Phi4-mini·zh")]
out["added_contradicted_omitted"] = {"n_texts": n, "cells": tab,
    "paired": {f"{a} - {b}": {"added": paired(a, b, 0), "contradicted": paired(a, b, 1)} for a, b in PAIRS}}

print(f"1 · added / contradicted / omitted, {n} texts shared by all cells (%, 95% CI)")
print(f"{'cell':16} {'added':>20} {'contradicted':>20} {'omitted':>20} {'length':>7}")
fmt = lambda x: f"{100*x['est']:5.1f} [{100*x['ci'][0]:4.1f}–{100*x['ci'][1]:4.1f}]"
for c, r in tab.items():
    L = f"{r['length_median']:.2f}" if r["length_median"] else "—"
    print(f"{c:16} {fmt(r['added']):>20} {fmt(r['contradicted']):>20} {fmt(r['omitted']):>20} {L:>7}")
print("paired differences (points):")
for k, v in out["added_contradicted_omitted"]["paired"].items():
    print(f"  {k:30} added {fmt(v['added'])}  contradicted {fmt(v['contradicted'])}")

# ---------- 2. judge agreement
eng = {(r["cell"], r["item_id"], r["translation"].strip()) for r in csv.DictReader(open(os.path.join(DATA, "grid_nli_norm_contradicted.csv")))}
rows = list(csv.DictReader(open(os.path.join(DATA, "grid_legs_norm_nli_600.csv"))))
end = {(r["cell"], r["item_id"], r["pos"]): r["y"] == "2" for r in rows if r["leg"] == "end"}
st = collections.defaultdict(lambda: [0, 0, 0, 0])
for r in rows:
    if r["leg"] != "back": continue
    m = end.get((r["cell"], r["item_id"], r["pos"]), False)
    e = (r["cell"], r["item_id"], r["hyp"].strip()) in eng
    s = st[r["cell"]]; s[0] += 1; s[1] += m; s[2] += e; s[3] += m and e
agree = {}
print("\n2 · two judges on 600 texts: rate flagged (%), Jaccard, share of one judge's flags the other also flags")
print(f"{'cell':16} {'multi':>6} {'english':>8} {'jaccard':>8} {'multi|eng':>10} {'eng|multi':>10}")
for c in CELLS:
    N, m, e, b = st[c]
    agree[c] = dict(n=N, multilingual=m / N, english=e / N, jaccard=b / (m + e - b),
                    multi_given_english=b / e, english_given_multi=b / m, max_jaccard=min(m, e) / max(m, e))
    a = agree[c]
    print(f"{c:16} {100*a['multilingual']:6.1f} {100*a['english']:8.1f} {a['jaccard']:8.2f} "
          f"{a['multi_given_english']:10.2f} {a['english_given_multi']:10.2f}")
out["judge_agreement"] = agree

json.dump(out, open(os.path.join(RES, "report_extras.json"), "w"), indent=1, ensure_ascii=False)
print("\nwrote report_extras.json")
