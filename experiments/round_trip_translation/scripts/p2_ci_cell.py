# Notebook equivalent: degree_zero_theseus.ipynb, cells P2 and P2b. Kept to recompute from p2_preds.pkl without the notebook.
# P2 CIs · re-score the attribution bootstrap with labels and predictions resampled together,
# plus paired bootstraps for the comparisons the report leans on.
# Works in the notebook session (uses preds, have, true) or on its own from p2_preds.pkl.
# Resample indices are drawn over len(true): the name `ids` is reused by later cells, so it is not used here.
import json, os, pickle
import numpy as np, pandas as pd
from sklearn.metrics import f1_score

_HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else "."
_ROOT = os.path.join(_HERE, "..", "..", "..")
DATA = globals().get("OUT_DIR", os.path.join(_ROOT, "data", "round_trip_translation"))   # in the notebook both are OUT_DIR
RES = globals().get("OUT_DIR", os.path.join(_ROOT, "results", "round_trip_translation"))
if "preds" not in globals():
    _d = pickle.load(open(f"{DATA}/p2_preds.pkl", "rb"))
    preds, have, true = _d["preds"], _d["have"], np.asarray(_d["true"])
LABELS = sorted(set(true))
N = len(true)

def mf1(p, mask, t):
    return f1_score(t[mask], p[mask].astype(str), labels=LABELS, average="macro", zero_division=0)

rngC = np.random.default_rng(globals().get("SEED", 0))
B = 500
BIX = [rngC.choice(N, N) for _ in range(B)]
VERS = list(preds["TF-IDF-LR"])

boot, rows = {}, {}
for clf, pv in preds.items():
    b0_all = {}
    for v in VERS:
        m = have[v] & have["T0"]
        if not m.any(): continue
        f, f0 = mf1(pv[v], m, true), mf1(pv["T0"], m, true)
        bf = np.array([mf1(pv[v][b], m[b], true[b]) for b in BIX])
        b0 = np.array([mf1(pv["T0"][b], m[b], true[b]) for b in BIX])
        bd = (b0 - bf) / b0
        boot[(clf, v)] = bf
        rows[(clf, v)] = dict(n=int(m.sum()), macro_f1=f, lo=np.percentile(bf, 2.5), hi=np.percentile(bf, 97.5),
                              f1_T0_same_texts=f0, drop_vs_T0=(f0 - f) / f0,
                              drop_lo=np.percentile(bd, 2.5), drop_hi=np.percentile(bd, 97.5))
f1_ci = pd.DataFrame(rows).T.astype(float)
print("Macro-F1 and relative drop with 95% bootstrap CIs (texts resampled, labels aligned)")
print(f1_ci[["macro_f1", "lo", "hi", "drop_vs_T0", "drop_lo", "drop_hi"]].round(3).to_string())

es = [v for v in VERS if v.startswith("T1") and v.endswith("·es")]
zh = [v for v in VERS if v.startswith("T1") and v.endswith("·zh")]
paired = {}
for clf in preds:
    d = np.min([boot[(clf, v)] for v in es], axis=0) - np.max([boot[(clf, v)] for v in zh], axis=0)
    paired[f"{clf} | every es round trip above every zh round trip (min es − max zh F1)"] = dict(
        value=float(min(rows[(clf, v)]["macro_f1"] for v in es) - max(rows[(clf, v)]["macro_f1"] for v in zh)),
        lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)), share_of_resamples_true=float((d > 0).mean()))
    d = np.mean([boot[(clf, v)] for v in es], axis=0) - np.mean([boot[(clf, v)] for v in zh], axis=0)
    paired[f"{clf} | mean es − mean zh F1"] = dict(
        value=float(np.mean([rows[(clf, v)]["macro_f1"] for v in es]) - np.mean([rows[(clf, v)]["macro_f1"] for v in zh])),
        lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)), share_of_resamples_true=float((d > 0).mean()))
r = rows[("TF-IDF-LR", "chatgpt×1")]
paired["TF-IDF-LR | ChatGPT×1 drop vs paper's 0.426"] = dict(
    value=float(r["drop_vs_T0"]), lo=float(r["drop_lo"]), hi=float(r["drop_hi"]),
    share_of_resamples_true=float(r["drop_lo"] <= 0.426 <= r["drop_hi"]))   # here: 1 = paper's value inside the CI
print(pd.DataFrame(paired).T.round(3).to_string())

p2 = {"P2_attribution_f1": {" | ".join(k): {x: float(y) for x, y in rr.items()} for k, rr in f1_ci.iterrows()},
      "P2_paired": paired}
json.dump(p2, open(f"{RES}/p2_ci.json", "w"), indent=1)
print("saved", f"{RES}/p2_ci.json")
