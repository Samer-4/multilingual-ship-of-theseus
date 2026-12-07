"""Build presentation/data/results.json from the committed research result tables.

This is the presentation's data-import pipeline. Every number on a results slide comes from this JSON, so new
experimental results only need a re-run of this script (and a reload of the deck), not a slide redesign.

Standard library only (no pandas), so it runs with any Python >= 3.9:

    python3 presentation/scripts/build_data.py            # from the repo root
    npm run data                                          # from presentation/

Inputs (read-only): Sam/results/{sot_analysis,rq2_attribution,rq3_fingerprint}/*.csv, Samer/results/rq2/*.csv
and the hand-maintained presentation/data/manual/multilingual_extension.json. Optional inputs that do not exist yet
(for example full-corpus RQ3 scores) are reported under _meta.missing and leave the matching field null.

Consistency checks run on every build and are written to _meta.checks; a failed check stops the build.
"""
import csv
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SAM = REPO / "Sam" / "results"
SAMER = REPO / "Samer" / "results"
OUT = REPO / "presentation" / "data" / "results.json"
MANUAL = REPO / "presentation" / "data" / "manual"

PARAPHRASERS = {"chatgpt": "chatgpt", "palm": "palm", "dipper": "dipper", "pegasus(full)": "pegasus"}
VARIANTS = ["pegasus(slight)", "dipper(low)", "dipper(high)"]
TRANSLATORS = {"madlad-3b": "madlad", "nllb": "nllb", "qwen3-4b": "qwen"}
SOURCES = ["Human", "BigScience", "Eleuther-AI", "LLAMA", "OpenAI", "PaLM", "Tsinghua"]
DATASETS = ["cmv", "eli5", "sci_gen", "tldr", "wp", "xsum", "yelp"]
RQ1_METRICS = ["bleu", "rougeL", "chrf", "word_retention", "bertscore_f1_rescaled", "mpnet_cosine", "e5_cosine",
               "style", "style_fam_surface", "style_fam_punctuation", "style_fam_function_words",
               "style_fam_syntax", "style_fam_character", "entity_recall", "number_recall", "sent_coverage"]

sources, missing, checks = [], [], []


def read(path: Path, optional: bool = False):
    if not path.exists():
        if optional:
            missing.append(str(path.relative_to(REPO)))
            return None
        raise FileNotFoundError(path)
    rows = list(csv.DictReader(path.open(newline="", encoding="utf-8")))
    sources.append({"path": str(path.relative_to(REPO)), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()[:16],
                    "rows": len(rows)})
    return rows


def num(x, nd: int = 4):
    if x is None or x == "":
        return None
    v = float(x)
    return None if math.isnan(v) else round(v, nd)


def check(name: str, ok: bool, detail: str = ""):
    checks.append({"check": name, "ok": bool(ok), "detail": detail})
    if not ok:
        raise SystemExit(f"CHECK FAILED: {name} {detail}")


# -- RQ1 -------------------------------------------------------------------------------------------------------

def rq1():
    decay = read(SAM / "sot_analysis/decay_curves.csv")
    curves, n_orig = {}, set()
    for r in decay:
        v = PARAPHRASERS.get(r["variant"], r["variant"])
        if r["metric"] not in RQ1_METRICS:
            continue
        pts = curves.setdefault(r["metric"], {}).setdefault(v, [{"round": 0, "mean": 1.0, "lo": 1.0, "hi": 1.0,
                                                                 "definitional": True}])
        pts.append({"round": int(r["round"]), "mean": num(r["mean"]), "lo": num(r["ci_low"]), "hi": num(r["ci_high"]),
                    "n": int(r["n"])})
        if r["metric"] == "bleu":
            n_orig.add(int(r["n"]))
    for m in curves.values():
        for pts in m.values():
            pts.sort(key=lambda p: p["round"])
    check("rq1: single originals count across bleu rows", len(n_orig) == 1, str(n_orig))

    comps = read(SAM / "sot_analysis/style_components_T3.csv")
    fams = read(SAM / "sot_analysis/style_blocks_T3.csv")
    comp_t3 = {PARAPHRASERS.get(r["variant"], r["variant"]): {k: num(v, 3) for k, v in r.items() if k != "variant"}
               for r in comps}
    fam_t3 = {PARAPHRASERS.get(r["variant"], r["variant"]): {k: num(v, 3) for k, v in r.items() if k != "variant"}
              for r in fams}
    # The combined style score is the mean of 5 family means (docs/metric_standard.md). Check it on the tables.
    groups = {"surface": ["Surface (z-cosine)"], "punctuation": ["Punctuation (z-cosine)", "Punctuation L1"],
              "function words": ["Function words (z-cosine)", "Function-word cosine", "Burrows' Delta"],
              "syntax": ["POS (z-cosine)", "POS JSD", "Dependency JSD"],
              "character": ["Char 2-4-gram TF-IDF", "Char 3-gram cosine"]}
    for p, comp in comp_t3.items():
        fam_from_comp = {f: sum(comp[c] for c in cs) / len(cs) for f, cs in groups.items()}
        for f, v in fam_from_comp.items():
            check(f"rq1: {p} {f} family = mean of its components", abs(v - fam_t3[p][f]) < 0.006,
                  f"{v:.3f} vs {fam_t3[p][f]}")
        style = sum(fam_from_comp.values()) / 5
        t3 = next(x for x in curves["style"][p] if x["round"] == 3)["mean"]
        check(f"rq1: {p} style T3 = mean of 5 families", abs(style - t3) < 0.006, f"{style:.3f} vs {t3}")

    gap = read(SAM / "sot_analysis/style_vs_content.csv")
    decay_gap = {}
    for r in gap:
        decay_gap.setdefault(PARAPHRASERS.get(r["variant"], r["variant"]), []).append(
            {"round": int(r["round"]), "mean": num(r["mean"]), "lo": num(r["ci_low"]), "hi": num(r["ci_high"])})

    floors = {r["dataset"]: {k: num(v, 3) for k, v in r.items() if k != "dataset"}
              for r in read(SAM / "sot_analysis/floors_by_dataset.csv")}
    share = {PARAPHRASERS.get(r["variant"], r["variant"]): {"chrf": num(r["round-1 share of T3 loss (chrf)"], 3),
                                                            "bertscore": num(r["round-1 share of T3 loss (bertscore_f1_rescaled)"], 3)}
             for r in read(SAM / "sot_analysis/convergence_round1_share.csv")}
    tvp = read(SAM / "sot_analysis/translation_vs_paraphrase_T3_gap.csv")
    return {
        "curves": curves,
        "n_originals": n_orig.pop(),
        "style_components_T3": comp_t3,
        "style_families_T3": fam_t3,
        "style_groups": groups,
        "decay_gap": decay_gap,
        "floors": floors,
        "round1_share": share,
        "translation_vs_paraphrase_T3": [{"metric": r["metric"], "translation": num(r["translation"]),
                                          "paraphrase": num(r["paraphrase"]), "gap": num(r["gap"]),
                                          "lo": num(r["ci_low"]), "hi": num(r["ci_high"]), "n_docs": int(r["n_docs"])}
                                         for r in tvp],
    }


# -- RQ2 -------------------------------------------------------------------------------------------------------

def rq2():
    full = read(SAM / "rq2_attribution/full_scores.csv")
    out, meta, per_dataset = {}, set(), {}
    for r in full:
        rw = PARAPHRASERS.get(r["rewriter"], r["rewriter"])
        if r["dataset"] == "all":
            out.setdefault(r["ablation"], {}).setdefault(r["model"], {}).setdefault(rw, []).append(
                {"stage": r["stage"], "f1": num(r["macro_f1"]), "lo": num(r["macro_f1_ci_low"]),
                 "hi": num(r["macro_f1_ci_high"]), "retained": num(r["retained"]),
                 "gain": num(r["gain_over_length"])})
            meta.add((int(r["n_texts"]), int(r["n_articles"]), int(r["repeats"]), num(r["chance"], 6)))
        elif rw == "original" and r["model"] == "tfidf_char" and r["ablation"] == "opening_removed":
            per_dataset[r["dataset"]] = {"originals": int(r["n_texts"]), "articles": int(r["n_articles"])}
    for ab in out.values():
        for m in ab.values():
            for pts in m.values():
                pts.sort(key=lambda p: p["stage"])
    check("rq2: one cohort size in pooled full-corpus rows", len(meta) == 1, str(meta))
    n_texts, n_articles, repeats, chance = meta.pop()
    check("rq2: per-dataset originals sum to pooled", sum(d["originals"] for d in per_dataset.values()) == n_texts,
          str(sum(d["originals"] for d in per_dataset.values())))

    by_ds = {r["dataset"]: {PARAPHRASERS.get(k, k): num(v, 3) for k, v in r.items() if k != "dataset"}
             for r in read(SAM / "rq2_attribution/full_retained_by_dataset.csv")}
    take_full = {}
    for r in read(SAM / "rq2_attribution/full_rewriter_takeover.csv"):
        take_full.setdefault(r["class"], {}).setdefault(r["dataset"], {})[PARAPHRASERS.get(r["rewriter"], r["rewriter"])] = num(r["share"])
    take_matched = {}
    for r in read(SAM / "rq2_attribution/rewriter_takeover.csv"):
        rw = PARAPHRASERS.get(r["rewriter"], TRANSLATORS.get(r["rewriter"], r["rewriter"]))
        take_matched.setdefault(r["class"], {}).setdefault(rw, {})[r["stage"]] = num(r["share"])

    trunc = {}
    for r in read(SAM / "rq2_attribution/length_control_truncated.csv"):
        if r["ablation"] == "truncated_50" or r["ablation"] == "opening_removed":
            trunc.setdefault(r["ablation"], {}).setdefault(r["model"], {}).setdefault(
                PARAPHRASERS.get(r["rewriter"], r["rewriter"]), {})[r["stage"]] = num(r["macro_f1"])

    # Samer's confusion counts: char n-grams, full text, his 193-document matched cohort, T0, 5 repeats pooled.
    conf_rows = read(SAMER / "rq2/confusion_counts.csv")
    cm = {(r["true"], r["predicted"]): int(r["count"]) for r in conf_rows
          if r["translator"] == "original" and r["stage"] == "T0" and r["model"] == "tfidf_char"}
    counts = [[cm[(t, p)] for p in SOURCES] for t in SOURCES]
    f1s = []
    for i in range(7):
        tp, col, row = counts[i][i], sum(counts[k][i] for k in range(7)), sum(counts[i])
        pr, rc = (tp / col if col else 0), tp / row
        f1s.append(2 * pr * rc / (pr + rc) if pr + rc else 0)
    samer_scores = read(SAMER / "rq2/scores.csv")
    reported = next(float(r["macro_f1"]) for r in samer_scores if r["model"] == "tfidf_char" and
                    r["translator"] == "original" and r["cohort"] == "matched")
    check("rq2: Samer confusion counts reproduce his T0 macro-F1", abs(sum(f1s) / 7 - reported) < 0.01,
          f"{sum(f1s) / 7:.4f} pooled vs {reported:.4f} mean over repeats")

    matched = {}
    for r in read(SAM / "rq2_attribution/scores.csv"):
        rw = PARAPHRASERS.get(r["rewriter"], TRANSLATORS.get(r["rewriter"], r["rewriter"]))
        matched.setdefault(r["ablation"], {}).setdefault(r["model"], {}).setdefault(rw, []).append(
            {"stage": r["stage"], "f1": num(r["macro_f1"]), "lo": num(r["macro_f1_ci_low"]),
             "hi": num(r["macro_f1_ci_high"]), "retained": num(r["retained"])})
    fam_gap = [{"ablation": r["ablation"], "model": r["model"], "translation": num(r["translation"]),
                "paraphrase": num(r["paraphrase"]), "gap": num(r["gap"]), "lo": num(r["ci_low"]),
                "hi": num(r["ci_high"])} for r in read(SAM / "rq2_attribution/family_gap_T3.csv")]
    return {
        "chance": chance,
        "full": out,
        "full_meta": {"n_originals": n_texts, "n_articles": n_articles, "repeats": repeats,
                      "scope": "all 7 datasets, per-dataset classifiers, out-of-fold predictions pooled"},
        "per_dataset": per_dataset,
        "retained_by_dataset_T3": by_ds,
        "takeover_full_T3": take_full,
        "takeover_matched": take_matched,
        "truncated": trunc,
        "confusion_T0": {"labels": SOURCES, "counts": counts, "per_class_f1": [round(f, 4) for f in f1s],
                         "macro_f1_pooled": round(sum(f1s) / 7, 4), "macro_f1_reported": round(reported, 4),
                         "scope": "Samer's RQ2: XSum matched cohort (193 documents, 31 articles), char 2-5-gram "
                                  "TF-IDF + logistic regression, full text, originals (T0), 5 repeats pooled"},
        "matched": matched,
        "family_gap_T3": fam_gap,
    }


# -- RQ3 -------------------------------------------------------------------------------------------------------

def rq3():
    main, meta = {}, {}
    for r in read(SAM / "rq3_fingerprint/scores_main.csv"):
        main.setdefault(r["family"], {}).setdefault(r["model"], []).append(
            {"stage": r["stage"], "f1": num(r["macro_f1"]), "lo": num(r["macro_f1_ci_low"]),
             "hi": num(r["macro_f1_ci_high"]), "corrected": num(r["corrected"]),
             "clo": num(r["corrected_ci_low"]), "chi": num(r["corrected_ci_high"]), "n_texts": int(r["n_texts"])})
        meta[r["family"]] = {"chance": num(r["chance"], 6), "k": int(r["k"]), "n_articles": int(r["n_articles"]),
                             "repeats": int(r["repeats"])}
    texts = {fam: next(p["n_texts"] for p in m["tfidf_char"] if p["stage"] == "T1-T3") for fam, m in main.items()}
    check("rq3: paraphrase pool = 178 docs x 4 paraphrasers x 3 rounds", texts["paraphrase"] == 178 * 4 * 3,
          str(texts["paraphrase"]))

    cross = {}
    for r in read(SAM / "rq3_fingerprint/scores_cross_round.csv"):
        cross.setdefault(r["model"], {}).setdefault(r["train_stage"], {})[r["stage"]] = {
            "f1": num(r["macro_f1"]), "lo": num(r["macro_f1_ci_low"]), "hi": num(r["macro_f1_ci_high"])}
    per_class = {}
    for r in read(SAM / "rq3_fingerprint/per_class.csv"):
        per_class.setdefault(r["model"], {})[PARAPHRASERS.get(r["class"], r["class"])] = {
            "precision": num(r["precision"]), "recall": num(r["recall"]), "f1": num(r["f1"])}
    fam_diff = [{"model": r["model"], "paraphrase": num(r["paraphrase_corrected"]),
                 "translation": num(r["translation_corrected"]), "difference": num(r["difference"]),
                 "lo": num(r["ci_low"]), "hi": num(r["ci_high"])}
                for r in read(SAM / "rq3_fingerprint/family_difference.csv")]
    loso = {}
    for r in read(SAM / "rq3_fingerprint/scores_leave_one_source_out.csv"):
        loso.setdefault(r["model"], {})[r["held_out_source"]] = {"f1": num(r["macro_f1"]), "lo": num(r["macro_f1_ci_low"]),
                                                                 "hi": num(r["macro_f1_ci_high"])}
    desc = {}
    for r in read(SAM / "rq3_fingerprint/length_typography_descriptives.csv"):
        desc.setdefault(PARAPHRASERS.get(r["rewriter"], r["rewriter"]), {})[r["stage"]] = {
            k: num(v) for k, v in r.items() if k not in ("rewriter", "stage")}
    typo = read(SAM / "rq3_fingerprint/typography_controls.csv")
    full = read(SAM / "rq3_fingerprint/full_scores_main.csv", optional=True)  # not run yet (protocol_rq3.md s.8)
    return {"main": main, "meta": meta, "pool_texts": texts,
            "cohort": {"documents": 178, "articles": meta["paraphrase"]["n_articles"], "dataset": "xsum",
                       "scope": "matched XSum: documents all 4 paraphrasers and all 3 translators completed"},
            "cross_round": cross, "per_class": per_class, "family_difference": fam_diff, "loso": loso,
            "descriptives": desc, "typography": typo, "full_corpus": full}


if __name__ == "__main__":
    r1, r2, r3 = rq1(), rq2(), rq3()
    check("corpus: RQ1 and RQ2 cohorts are the same originals", r1["n_originals"] == r2["full_meta"]["n_originals"],
          f'{r1["n_originals"]} vs {r2["full_meta"]["n_originals"]}')
    n_variants = 4 + len(VARIANTS)
    manual = json.loads((MANUAL / "multilingual_extension.json").read_text())
    sources.append({"path": str((MANUAL / "multilingual_extension.json").relative_to(REPO)), "sha256":
                    hashlib.sha256((MANUAL / "multilingual_extension.json").read_bytes()).hexdigest()[:16], "rows": None})
    out = {
        "_meta": {"generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  "generator": "presentation/scripts/build_data.py", "sources": sources, "missing": missing,
                  "checks": checks},
        "corpus": {
            "datasets": DATASETS, "sources": SOURCES, "paraphrasers": list(PARAPHRASERS.values()),
            "intensity_variants": VARIANTS, "rounds": ["T0", "T1", "T2", "T3"],
            "n_originals": r1["n_originals"], "n_articles": r2["full_meta"]["n_articles"],
            # pairs: per original, 7 paraphraser variants x (3 cumulative T0->Tk + 2 step Tk-1->Tk) = 35
            "n_pairs": r1["n_originals"] * n_variants * 5,
            "n_rewrites_main": r1["n_originals"] * 4 * 3,
            "per_dataset": r2["per_dataset"],
        },
        "rq1": r1, "rq2": r2, "rq3": r3, "multilingual": manual,
    }
    check("corpus: pairs equal the RQ1 report's 583,870", out["corpus"]["n_pairs"] == 583_870, str(out["corpus"]["n_pairs"]))
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(f"wrote {OUT.relative_to(REPO)}: {len(sources)} sources, {len(checks)} checks passed, "
          f"missing: {missing or 'none'}")
