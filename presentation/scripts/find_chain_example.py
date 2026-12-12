"""Search the Ship of Theseus corpus for the slide-2 example: a real T0 -> T1 -> T2 -> T3 chain (one paraphraser)
whose content-word retention steps down at every round while the meaning stays put.

Retention is the research definition (pilot.metrics.lexical_scores, docs/metric_standard.md): type recall of the
T0 sentence's content words, tokens `[A-Za-z]+(?:'[a-z]+)?`, lowercased, sklearn ENGLISH_STOP_WORDS removed from
the reference. It is computed here on the first sentence of each version, which is what the slide shows.

Filters: research paraphrasers only (chatgpt, palm, pegasus(full), dipper); T0 sentence of 8-22 words with 6-10
content words; every rewrite 6-26 words; retention strictly decreasing T1 > T2 > T3 with T1 < 1 and T3 >= 30%.
Meaning check: all-mpnet-base-v2 cosine of each rewrite's sentence with the T0 sentence (min over rounds).
Ranking: min cosine, minus the distance from a 75% / 62% / 50% retention profile, minus a penalty for n != 8.
The candidates are printed and written to data/chain_candidates.json; build_examples.py takes the chosen one.

Usage (from the repo root, ~2 min):
  PYTHONPATH=src python presentation/scripts/find_chain_example.py [--sot DIR] [--top 25]
"""
import argparse
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "presentation" / "data" / "chain_candidates.json"
PARAPHRASERS = ["chatgpt", "palm", "pegasus(full)", "dipper"]
TARGET = [0.75, 0.62, 0.50]


def first_sentence(text: str) -> str:
    m = re.match(r"(.+?[.!?])(\s|$)", text.strip().replace("\n", " "))
    return (m.group(1) if m else text.strip()).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sot", type=Path, default=REPO.parent / "Ship_of_theseus_paraphrased_copus")
    ap.add_argument("--top", type=int, default=25)
    a = ap.parse_args()

    from ship_of_theseus.corpus import load_corpus
    from ship_of_theseus.lexical import WORD
    from sentence_transformers import SentenceTransformer
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS as SW

    c = load_corpus(a.sot)
    c = c[c.variant.isin(["original", *PARAPHRASERS])]
    t0 = c[c["round"] == 0].drop_duplicates(["dataset", "source", "key"]).set_index(["dataset", "source", "key"]).text
    para = c[c["round"] > 0].drop_duplicates(["dataset", "source", "key", "variant", "round"])
    piv = para.pivot_table(index=["dataset", "source", "key", "variant"], columns="round", values="text",
                           aggfunc="first").dropna()
    words = lambda t: {w.lower() for w in WORD.findall(t)}
    cands = []
    for (ds, src, key, var), r in piv.iterrows():
        if (ds, src, key) not in t0.index:
            continue
        s0 = first_sentence(t0[(ds, src, key)])
        ref = words(s0) - SW
        if not (8 <= len(s0.split()) <= 22 and 6 <= len(ref) <= 10):
            continue
        ss = [first_sentence(r[k]) for k in (1, 2, 3)]
        if any(not (6 <= len(s.split()) <= 26) for s in ss):
            continue
        kept = [len(ref & words(s)) for s in ss]
        if len(ref) > kept[0] > kept[1] > kept[2] >= max(2, 0.3 * len(ref)):
            cands.append({"dataset": ds, "source": src, "key": key, "paraphraser": var, "n": len(ref),
                          "kept": kept, "stages": [s0, *ss]})
    model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2", device="cpu")
    emb = model.encode([s for x in cands for s in x["stages"]], batch_size=64, normalize_embeddings=True)
    for i, x in enumerate(cands):
        e = emb[4 * i:4 * i + 4]
        x["mpnet_vs_T0"] = [round(float(e[0] @ e[k]), 3) for k in (1, 2, 3)]
        x["score"] = round(min(x["mpnet_vs_T0"]) - 0.6 * sum(abs(k / x["n"] - t) for k, t in zip(x["kept"], TARGET))
                           - 0.03 * abs(x["n"] - 8), 4)
    cands.sort(key=lambda x: -x["score"])
    OUT.write_text(json.dumps({"_generator": "presentation/scripts/find_chain_example.py", "n_matching": len(cands),
                               "filters": __doc__.split("Filters: ")[1].split("\n\nUsage")[0],
                               "top": cands[:a.top]}, indent=1, ensure_ascii=False))
    print(f"{len(cands)} chains pass the filters; top {a.top} -> {OUT}")
    for x in cands[:a.top]:
        print(f"\n[{x['score']:.3f}] {x['dataset']} {x['source']} {x['key']} {x['paraphraser']} "
              f"{x['n']}->{x['kept']} mpnet {x['mpnet_vs_T0']}")
        for k, s in enumerate(x["stages"]):
            print(f"  T{k} {s}")


if __name__ == "__main__":
    main()
