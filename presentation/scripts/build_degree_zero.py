"""Build data/degree_zero.json for the separate Journey to the West deck (journey-to-the-west.md) from Shushruth's results.

Reads only the committed summaries in results/round_trip_translation/ (theseus_summary.json, report_extras.json); standard
library only. Every number on the Degree Zero slides comes from here, so the deck follows the research tables.

    python3 scripts/build_degree_zero.py        # or: npm run data:jttw
"""
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE.parents[1] / "results" / "round_trip_translation"
OUT = HERE.parent / "data" / "degree_zero.json"

TRANSLATORS = ["Qwen3-4B", "Gemma3-4B", "Phi4-mini", "NLLB-600M"]
PIVOTS = ["es", "zh"]
CELLS = [f"{t}·{p}" for p in PIVOTS for t in TRANSLATORS]


def r(x, n=4):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), n)


def main() -> None:
    s = json.load(open(RES / "theseus_summary.json"))
    extras = json.load(open(RES / "report_extras.json"))
    checks: list[str] = []

    def check(cond: bool, msg: str) -> None:
        if not cond:
            raise SystemExit(f"check failed: {msg}")
        checks.append(msg)

    check(s["n_items"] == 3047, "3,047 XSum items")
    check(sorted(s["cells"]) == sorted(CELLS), "8 cells = 4 translators x 2 pivots")

    # 1 Attribution to the original author: fine-tuned BERT macro-F1 (headline classifier of the write-up).
    p2 = s["P2_attribution_f1"]
    bert = {"T0": r(p2["BERT | T0"]["macro_f1"], 3)}
    for c in CELLS:
        v = p2[f"BERT | T1 {c}"]
        bert[c] = {"f1": r(v["macro_f1"], 3), "lo": r(v["lo"], 3), "hi": r(v["hi"], 3), "drop": r(v["drop_vs_T0"], 3)}
    for ref in ["chatgpt×1", "dipper×1", "pegasus×1", "palm×1"]:
        v = p2[f"BERT | {ref}"]
        bert[ref] = {"f1": r(v["macro_f1"], 3), "lo": r(v["lo"], 3), "hi": r(v["hi"], 3), "drop": r(v["drop_vs_T0"], 3)}
    gap = s["P2_paired"]["BERT | every es round trip above every zh round trip (min es − max zh F1)"]
    check(min(bert[f"{t}·es"]["f1"] for t in TRANSLATORS) > max(bert[f"{t}·zh"]["f1"] for t in TRANSLATORS),
          "every Spanish round trip keeps more BERT F1 than every Chinese one")

    # 2 Open set: the translator as a candidate author.
    open_set = {c: {"author": r(s["D3_open_set"][c]["T1 → true author"], 3),
                    "translator": r(s["D3_open_set"][c]["T1 → translator"], 3),
                    "chatgpt": r(s["D3_open_set"][c]["T1 → ChatGPT"], 3),
                    "other": r(s["D3_open_set"][c]["T1 → other author"], 3),
                    "sanity": r(s["D3_open_set"][c]["T0 → translator (sanity)"], 3)} for c in CELLS}
    for c, v in open_set.items():
        check(abs(v["author"] + v["translator"] + v["chatgpt"] + v["other"] - 1) < 0.01, f"open-set shares sum to 1 ({c})")
        check(v["sanity"] < 1 / 9 + 0.01, f"T0 sanity below chance ({c})")

    # 3 Two grammars: magnitude (within-text ANOVA over the change metrics) vs direction (PERMANOVA on style shift).
    shares = s["A_variance_shares"]
    metrics = list(shares)
    mean = lambda key: sum(shares[m][key] for m in metrics) / len(metrics)  # noqa: E731
    magnitude = {"translator": r(mean("model"), 3), "pivot": r(mean("language"), 3),
                 "interaction": r(mean("model × language"), 3), "n_metrics": len(metrics),
                 "content": {k: r(shares["content"][k], 3) for k in ("model", "language")}}
    perm = s["B2_permanova_style"]["all translators"]
    direction = {"translator": r(perm["model"]["systematic_share"], 3), "pivot": r(perm["language"]["systematic_share"], 3),
                 "interaction": r(perm["model × language"]["systematic_share"], 3)}
    ident = s["C_identification"]
    fingerprint = {"translator_kappa": r(ident["translator-ID (all cells) | char 2-4"]["kappa"], 2),
                   "pivot_kappa": r(ident["pivot-ID (all cells) | char 2-4"]["kappa"], 2)}

    # 4 Validity: contradicted / added / omitted per cell, ChatGPT x1 as the judge's floor.
    ext = extras["added_contradicted_omitted"]["cells"]
    validity = {}
    for c in ["ChatGPT×1", *CELLS]:
        e = ext[c]
        validity[c] = {k: {"est": r(e[k]["est"]), "lo": r(e[k]["ci"][0]), "hi": r(e[k]["ci"][1])}
                       for k in ("added", "contradicted", "omitted")}
        validity[c]["length"] = r(e["length_median"], 3)
    check(validity["ChatGPT×1"]["contradicted"]["est"] < 0.01, "judge floor (ChatGPT x1) under 1%")

    # 5 Names: what happens to an original name (600-text sample).
    k = s["K_name_fate"]
    names = {p: {fate: {"share": r(k[f"{p} | {fate} | share of sentences with an original name"]["value"], 3),
                        "contradicted": r(k[f"{p} | {fate} | contradicted"]["value"], 3)}
                 for fate in ("kept", "substituted", "generalised", "dropped", "added")} for p in PIVOTS}

    # 6 Identity vs truth: author signal kept (LR on 500 MFW, share of above-chance accuracy) vs contradiction.
    d2 = s["D2_closed_set"]
    author_truth = {c: {"kept": r(d2[f"T1 {c}"]["LR kept"], 3), "contradicted": validity[c]["contradicted"]["est"]}
                    for c in CELLS}
    author_truth["ChatGPT×1"] = {"kept": r(d2["chatgpt×1"]["LR kept"], 3),
                                 "contradicted": validity["ChatGPT×1"]["contradicted"]["est"]}
    within = {k2.split(" | ")[0]: None for k2 in s["Y_within_text"]}
    y = s["Y_within_text"]
    within = {"all": r(y["within text, all round trips | author_kept"]["r"], 3),
              "es": r(y["within text, es only (translator varies) | author_kept"]["r"], 3),
              "zh": r(y["within text, zh only (translator varies) | author_kept"]["r"], 3),
              "content_all": r(y["within text, all round trips | content_dev"]["r"], 3)}

    # 7 Steering without the original: consensus selection.
    z = s["Z_selection"]
    steering = {p: {"average": r(z[p]["mean of the 4 translators"]), "best_fixed": r(z[p]["best fixed translator"]),
                    "consensus": r(z[p]["chosen per text by consensus (NLI)"]),
                    "embedding": r(z[p]["chosen per text by agreement (e5)"]),
                    "oracle": r(z[p]["oracle (least contradicted per text)"]),
                    "auc": r(s["Z_auc"][f"{p} | consensus"]["AUC"], 2),
                    "auc_embedding": r(s["Z_auc"][f"{p} | agreement"]["AUC"], 2)} for p in PIVOTS}
    for p, v in steering.items():
        check(v["oracle"] < v["consensus"] < v["best_fixed"] < v["average"], f"oracle < consensus < best < mean ({p})")
        v["gap_closed_vs_best"] = r((v["best_fixed"] - v["consensus"]) / (v["best_fixed"] - v["oracle"]), 3)

    out = {"_meta": {"sources": ["results/round_trip_translation/theseus_summary.json",
                                 "results/round_trip_translation/report_extras.json"],
                     "checks": checks},
           "n_items": s["n_items"], "translators": TRANSLATORS, "pivots": PIVOTS,
           "bert": bert, "bert_pivot_gap": {"min_es_minus_max_zh": r(gap["value"], 3), "lo": r(gap["lo"], 3),
                                            "hi": r(gap["hi"], 3)},
           "open_set": open_set, "magnitude": magnitude, "direction": direction, "fingerprint": fingerprint,
           "validity": validity, "names": names, "author_truth": author_truth, "within_text": within,
           "steering": steering}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    print(f"wrote {OUT.relative_to(HERE.parents[1])} · {len(checks)} checks passed")


if __name__ == "__main__":
    main()
