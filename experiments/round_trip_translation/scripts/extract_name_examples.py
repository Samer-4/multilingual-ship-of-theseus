"""Notebook equivalent: degree_zero_theseus.ipynb, cell I3.
Candidate name-swap and name-addition examples from grid_legs_norm_nli_600.csv (600-text sample).
Heuristic, not the notebook's G5 spaCy flag: capitalised words in a T1 sentence absent from the aligned
original window (new), and capitalised words of the best-matching original sentence absent from T1 (lost).
Writes results/round_trip_translation/examples/name_swap_candidates.csv (new and lost) and name_addition_candidates.csv (new, nothing lost)."""
import csv, re, os
csv.field_size_limit(10**9)
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..", "..")
DATA = os.path.join(ROOT, "data", "round_trip_translation")
RES = os.path.join(ROOT, "results", "round_trip_translation", "examples")
STOP = set("The A An In On At He She It They We I This That These Those His Her Their Its But And Or If When While After Before As Mr Mrs Ms Dr Sir However Also Many Some One Two Three There Here Last First According Since During For From With By Of To What Who Which Monday Tuesday Wednesday Thursday Friday Saturday Sunday January February March April May June July August September October November December BBC".split())
caps = lambda s: [w for w in re.findall(r"\b[A-Z][a-zA-Z'\-]+", s) if w not in STOP]
words = lambda s: {w.lower() for w in re.findall(r"[A-Za-z'\-]+", s)}
def best(o, t):
    ss = re.split(r"(?<=[.!?])\s+", o); tw = set(re.findall(r"[a-z]+", t.lower()))
    return max(ss, key=lambda s: len(tw & set(re.findall(r"[a-z]+", s.lower()))) / max(1, len(tw | set(re.findall(r"[a-z]+", s.lower())))))
end, back = {}, {}
for r in csv.DictReader(open(os.path.join(DATA, "grid_legs_norm_nli_600.csv"))):
    k = (r["item_id"], r["cell"], r["pos"])
    if r["leg"] == "end": end[k] = r
    elif r["leg"] == "back": back[k] = r
F = ["cell", "item_id", "pos", "p_contra", "new_names", "lost_names", "original_sentence", "pivot_window", "round_trip_sentence"]
sw = csv.DictWriter(open(os.path.join(RES, "name_swap_candidates.csv"), "w", newline=""), F); sw.writeheader()
ad = csv.DictWriter(open(os.path.join(RES, "name_addition_candidates.csv"), "w", newline=""), F); ad.writeheader()
ns = na = 0
for k, r in end.items():
    o, t = r["prem"], r["hyp"]; b = best(o, t)
    new = [w for w in caps(t)[1:] if w.lower() not in words(o)]
    lost = [w for w in caps(b) if w.lower() not in words(t)]
    if not new: continue
    row = dict(cell=k[1], item_id=k[0], pos=k[2], p_contra=r["p_contra"], new_names="; ".join(new), lost_names="; ".join(lost),
               original_sentence=b, pivot_window=back.get(k, {}).get("prem", ""), round_trip_sentence=t)
    if lost: sw.writerow(row); ns += 1
    else: ad.writerow(row); na += 1
print(ns, "swap candidates;", na, "addition candidates")
