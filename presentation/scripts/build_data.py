"""Build presentation/data/results.json from the committed research result tables.

This is the presentation's data-import pipeline. Every number on a results slide comes from this JSON, so new
experimental results only need a re-run of this script (and a reload of the deck), not a slide redesign.

Standard library only (no pandas), so it runs with any Python >= 3.9:

    python3 presentation/scripts/build_data.py            # from the repo root
    npm run data                                          # from presentation/

Inputs (read-only): Sam/results/{sot_analysis,rq2_attribution}/*.csv, the validated snapshot of the full-corpus RQ3
tables in presentation/data/sources/rq3_full/ (Sam's run + the extended analysis; scripts/sync_rq3_sources.py) and the
hand-maintained presentation/data/manual/multilingual_extension.json. Optional inputs that do not exist yet are reported
under _meta.missing and leave the matching field null.

Paraphrase pathway only. The translation experiments are built separately by scripts/build_translation_data.py into
data/translation.json: the two pathways are never pooled or compared (CLAUDE.md, README.md).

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
    # word edit rate and identical-output share per step (two-row header: metric, step)
    rows = list(csv.reader((SAM / "sot_analysis/convergence_steps.csv").open(newline="", encoding="utf-8")))
    sources.append({"path": "Sam/results/sot_analysis/convergence_steps.csv",
                    "sha256": hashlib.sha256((SAM / "sot_analysis/convergence_steps.csv").read_bytes()).hexdigest()[:16],
                    "rows": len(rows) - 3})
    metric_row, step_row = rows[0], rows[1]
    steps = {}
    for r in rows[3:]:
        v = PARAPHRASERS.get(r[0], r[0])
        for j in range(1, len(r)):
            steps.setdefault(v, {}).setdefault(metric_row[j], {})[step_row[j]] = num(r[j], 3)
    warn = {PARAPHRASERS.get(r["variant"], r["variant"]): num(r["any_content_warning"], 3)
            for r in read(SAM / "sot_analysis/information_curves.csv") if r["round"] == "3"}
    return {
        "steps": steps,
        "content_warning_T3": warn,
        "curves": curves,
        "n_originals": n_orig.pop(),
        "style_components_T3": comp_t3,
        "style_families_T3": fam_t3,
        "style_groups": groups,
        "decay_gap": decay_gap,
        "floors": floors,
        "round1_share": share,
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

    # Full-corpus confusion counts: char n-grams, shared opening removed, originals (T0), 7 datasets and 5 repeats
    # pooled (Sam/scripts/rq2_confusion.py from the out-of-fold predictions of rq2_full.py).
    cm = {(r["true"], r["predicted"]): int(r["count"]) for r in read(SAM / "rq2_attribution/full_confusion.csv")
          if r["dataset"] == "all" and r["model"] == "tfidf_char" and r["ablation"] == "opening_removed"
          and r["rewriter"] == "original" and r["stage"] == "T0"}
    counts = [[cm.get((t, p), 0) for p in SOURCES] for t in SOURCES]
    f1s = []
    for i in range(7):
        tp, col, row = counts[i][i], sum(counts[k][i] for k in range(7)), sum(counts[i])
        pr, rc = (tp / col if col else 0), tp / row
        f1s.append(2 * pr * rc / (pr + rc) if pr + rc else 0)
    reported = out["opening_removed"]["tfidf_char"]["original"][0]["f1"]
    check("rq2: full-corpus confusion counts reproduce the T0 macro-F1", abs(sum(f1s) / 7 - reported) < 0.005,
          f"{sum(f1s) / 7:.4f} pooled vs {reported:.4f} mean over repeats")
    check("rq2: confusion counts = originals x repeats", sum(map(sum, counts)) == n_texts * repeats,
          f"{sum(map(sum, counts))} vs {n_texts} x {repeats}")

    matched = {}
    for r in read(SAM / "rq2_attribution/scores.csv"):
        rw = PARAPHRASERS.get(r["rewriter"], TRANSLATORS.get(r["rewriter"], r["rewriter"]))
        matched.setdefault(r["ablation"], {}).setdefault(r["model"], {}).setdefault(rw, []).append(
            {"stage": r["stage"], "f1": num(r["macro_f1"]), "lo": num(r["macro_f1_ci_low"]),
             "hi": num(r["macro_f1_ci_high"]), "retained": num(r["retained"])})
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
                         "scope": "full corpus: 7 datasets, 16,682 originals (T0), char 2-5-gram TF-IDF + logistic "
                                  "regression, shared opening removed, 5 repeats pooled"},
        "matched": matched,
    }


# -- RQ3: paraphraser fingerprint, full corpus + extended analysis ----------------------------------------------------
# Input: presentation/data/sources/rq3_full/ (snapshot of the validated tables, see MANIFEST.json and
# scripts/sync_rq3_sources.py). Their hashes go to _meta.sources_rq3. Values keep 6 decimals; components round for
# display. The earlier matched XSum block (paraphrasers vs round-trip translators, Sam/results/rq3_fingerprint) is no
# longer built: that comparison crosses the pathways, and its inputs were re-run paraphrase-only.

RQ3F = REPO / "presentation" / "data" / "sources" / "rq3_full"
STAGES3 = ["T1", "T2", "T3"]
RQ3_MODELS = ["tfidf_char", "tfidf_word", "stylometric", "stylometric_no_sentence", "length_only"]
sources_rq3 = []
# features the RQ3 slides display by name (fingerprint slide and its supplementary evidence); the full 187-feature
# table stays in data/sources/rq3_full/full_ext_fingerprints.csv
SLIDE_FEATURES = {"word_len_mean", "pos_AUX", "pos_PRON", "dep_nsubj", "dep_amod", "dep_acl", "dep_dobj", "pos_NOUN",
                  "punct_16", "punct_13", "punct_14", "fw_but", "fw_very", "pos_DET", "punct_11",
                  "sent_len_mean", "punct_00", "punct_01", "dep_ROOT", "dep_cc", "punct_07"}


def read_rq3(path: Path, optional: bool = False):
    if not path.exists():
        if optional:
            missing.append(str(path.relative_to(REPO)))
            return None
        raise FileNotFoundError(path)
    rows = list(csv.DictReader(path.open(newline="", encoding="utf-8")))
    sources_rq3.append({"path": str(path.relative_to(REPO)),
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest()[:16], "rows": len(rows)})
    return rows


def n6(x):
    return num(x, 6)


def ci3(r, k):
    return {"v": n6(r[k]), "lo": n6(r[f"{k}_ci_low"]), "hi": n6(r[f"{k}_ci_high"])}


def close(a, b, tol=1e-9):
    return abs(float(a) - float(b)) <= tol


def rq3_full(n_originals: int, n_articles: int):
    manifest = json.loads((RQ3F / "MANIFEST.json").read_text())
    for f in manifest["files"]:   # the snapshot is what the manifest says it is
        got = hashlib.sha256((RQ3F / f["file"]).read_bytes()).hexdigest()
        check(f"rq3 full: snapshot {f['file']} matches MANIFEST.json", got == f["sha256"], got[:12])
    rep = read_rq3(RQ3F / "full_ext_reproduction.csv")
    check("rq3 full: all 7 of Sam's published tables reproduced exactly (extended analysis step 1)",
          len(rep) == 7 and all(r["status"] == "match" for r in rep), str([(r["table"], r["status"]) for r in rep]))
    ext_checks = read_rq3(RQ3F / "full_ext_checks.csv")
    check("rq3 full: every internal check of the extended analysis exact",
          all(close(r["value"], r["expected"]) for r in ext_checks), str(len(ext_checks)))
    refit = read_rq3(RQ3F / "full_ext_refit_check.csv")[0]
    dis = json.loads((RQ3F / "full_ext_refit_disagreements.json").read_text())
    sources_rq3.append({"path": str((RQ3F / "full_ext_refit_disagreements.json").relative_to(REPO)), "rows": None,
                        "sha256": hashlib.sha256((RQ3F / "full_ext_refit_disagreements.json").read_bytes()).hexdigest()[:16]})

    # Sam's main table: pooled ("all") and per dataset, every round
    main, per_ds = {}, {}
    for r in read_rq3(RQ3F / "full_scores_main.csv"):
        d = {"f1": n6(r["macro_f1"]), "lo": n6(r["macro_f1_ci_low"]), "hi": n6(r["macro_f1_ci_high"]),
             "corrected": n6(r["corrected"]), "clo": n6(r["corrected_ci_low"]), "chi": n6(r["corrected_ci_high"]),
             "acc": n6(r["accuracy"]), "n_texts": int(r["n_texts"]), "n_articles": int(r["n_articles"]),
             "repeats": int(r["repeats"]), "chance": n6(r["chance"])}
        check(f"rq3 full: chance-corrected = (raw - 0.25)/0.75, {r['dataset']} {r['model']} {r['stage']}",
              close(r["corrected"], (float(r["macro_f1"]) - 0.25) / 0.75), r["corrected"])
        (main if r["dataset"] == "all" else per_ds.setdefault(r["dataset"], {})).setdefault(r["model"], {})[r["stage"]] = d
    pool = main["tfidf_char"]["T1-T3"]
    check("rq3 full: 200,184 rewrites = 16,682 originals x 4 paraphrasers x 3 rounds",
          pool["n_texts"] == n_originals * 12, f'{pool["n_texts"]} vs {n_originals * 12}')
    check("rq3 full: 2,996 articles, the same cohort as RQ1/RQ2", pool["n_articles"] == n_articles, str(pool["n_articles"]))
    check("rq3 full: one repeat, chance 0.25, 66,728 texts per round",
          pool["repeats"] == 1 and close(pool["chance"], 0.25) and main["tfidf_char"]["T3"]["n_texts"] == n_originals * 4,
          f'{pool["repeats"]} {pool["chance"]} {main["tfidf_char"]["T3"]["n_texts"]}')

    # round effects (paired article bootstrap), recall per paraphraser
    rounds, ds_pos, recall = {}, {}, {}
    for r in read_rq3(RQ3F / "full_ext_round_effects.csv"):
        if r["comparison"] != "T3-T1":
            continue
        m, met = r["model"], r["metric"]
        if r["dataset"] == "all":
            row = {"T1": n6(r["value_a"]), "T3": n6(r["value_b"]), **{k: n6(r[k]) for k in ("delta", "delta_ci_low", "delta_ci_high")}}
            if met in ("macro_f1", "macro_f1_corrected"):
                rounds.setdefault(m, {})[met] = row
            elif met.startswith("recall_"):
                recall.setdefault(m, {})[PARAPHRASERS[met[7:]]] = row
        elif met == "macro_f1":
            ds_pos.setdefault(m, {})[r["dataset"]] = {"delta": n6(r["delta"]), "lo": n6(r["delta_ci_low"]),
                                                     "hi": n6(r["delta_ci_high"])}
    for m in RQ3_MODELS:
        check(f"rq3 full: raw macro-F1 T1/T3 in Sam's table = the extended analysis, {m}",
              close(rounds[m]["macro_f1"]["T1"], main[m]["T1"]["f1"], 5e-7)
              and close(rounds[m]["macro_f1"]["T3"], main[m]["T3"]["f1"], 5e-7), "")
    n_pos = {m: sum(v["lo"] > 0 for v in ds_pos[m].values()) for m in ds_pos}

    # length comparison (pooled + per-dataset consistency)
    length, length_ds = {}, {}
    for r in read_rq3(RQ3F / "full_ext_length_comparison.csv"):
        keys = ["f1_T1", "f1_T3", "gain", "gain_ci_low", "gain_ci_high", "did", "did_ci_low", "did_ci_high", "rer",
                "rer_ci_low", "rer_ci_high", "rer_diff", "rer_diff_ci_low", "rer_diff_ci_high", "matched_gain",
                "matched_gain_ci_low", "matched_gain_ci_high", "matched_share_of_gain", "matched_unmatched_mass",
                "gain_corrected", "gain_corrected_ci_low", "gain_corrected_ci_high", "did_corrected",
                "did_corrected_ci_low", "did_corrected_ci_high", "matched_gain_corrected",
                "matched_gain_corrected_ci_low", "matched_gain_corrected_ci_high"]
        d = {k: n6(r[k]) for k in keys}
        if r["dataset"] == "all":
            length[r["model"]] = d
            f1a, f1b = float(r["f1_T1"]), float(r["f1_T3"])
            check(f"rq3 full: share of the remaining F1 gap closed = (F1_T3 - F1_T1)/(1 - F1_T1), {r['model']}",
                  close(r["rer"], (f1b - f1a) / (1 - f1a)), r["rer"])
            if r["model"] != "length_only":
                check(f"rq3 full: matched share = matched gain / gain, {r['model']}",
                      close(r["matched_share_of_gain"], float(r["matched_gain"]) / float(r["gain"])), "")
        else:
            length_ds.setdefault(r["model"], {})[r["dataset"]] = d
    consistency = {m: {"did_below0": sum(v["did_ci_high"] < 0 for v in length_ds[m].values()),
                       "did_spans0": sum(v["did_ci_low"] <= 0 <= v["did_ci_high"] for v in length_ds[m].values()),
                       "did_above0": sum(v["did_ci_low"] > 0 for v in length_ds[m].values()),
                       "rer_diff_above0": sum(v["rer_diff_ci_low"] > 0 for v in length_ds[m].values()),
                       "matched_above0": sum(v["matched_gain_ci_low"] > 0 for v in length_ds[m].values())}
                   for m in length_ds if m != "length_only"}

    # confusion (row shares with CIs), pooled
    conf = {}
    for r in read_rq3(RQ3F / "full_ext_confusion.csv"):
        if r["dataset"] != "all" or r["model"] not in ("tfidf_char", "tfidf_word", "stylometric", "length_only"):
            continue
        conf.setdefault(r["model"], {}).setdefault(r["stage"], {}).setdefault(PARAPHRASERS[r["true"]], {})[
            PARAPHRASERS[r["predicted"]]] = {"share": n6(r["share"]), "lo": n6(r["share_ci_low"]),
                                             "hi": n6(r["share_ci_high"]), "count": int(r["count"])}
    for m in conf:
        for p in PARAPHRASERS.values():
            check(f"rq3 full: T3 recall = confusion diagonal, {m} {p}",
                  close(conf[m]["T3"][p][p]["share"], recall[m][p]["T3"], 5e-6) if m in recall else True, "")
    per_class = {}
    for r in read_rq3(RQ3F / "full_ext_per_class_by_round.csv"):
        if r["dataset"] == "all":
            per_class.setdefault(r["model"], {}).setdefault(r["stage"], {})[PARAPHRASERS[r["class"]]] = {
                "precision": n6(r["precision"]), "recall": n6(r["recall"]), "f1": n6(r["f1"])}
    sam_pc = {}
    for r in read_rq3(RQ3F / "full_per_class.csv"):
        sam_pc.setdefault(r["model"], {})[PARAPHRASERS[r["class"]]] = {
            "precision": n6(r["precision"]), "recall": n6(r["recall"]), "f1": n6(r["f1"])}

    # Sam's other published tables
    cross = {}
    for r in read_rq3(RQ3F / "full_scores_cross_round.csv"):
        cross.setdefault(r["model"], {}).setdefault(r["train_stage"], {})[r["stage"]] = {
            "f1": n6(r["macro_f1"]), "lo": n6(r["macro_f1_ci_low"]), "hi": n6(r["macro_f1_ci_high"]),
            "corrected": n6(r["corrected"])}
    loso = {}
    for r in read_rq3(RQ3F / "full_scores_leave_one_source_out.csv"):
        loso.setdefault(r["model"], {})[r["held_out_source"]] = {"f1": n6(r["macro_f1"]), "corrected": n6(r["corrected"])}
    typo = [{"control": r["control"], "full": n6(r["full"]), "control_score": n6(r["control_score"]),
             "lo": n6(r["control_ci_low"]), "hi": n6(r["control_ci_high"])}
            for r in read_rq3(RQ3F / "full_typography_controls.csv")]
    ident = {r["dataset"]: {k: n6(v) for k, v in r.items() if k != "dataset"}
             for r in read_rq3(RQ3F / "full_identifiability_by_dataset.csv")}
    desc = {}
    for r in read_rq3(RQ3F / "full_descriptives.csv"):
        desc.setdefault(PARAPHRASERS[r["rewriter"]], {})[r["stage"]] = {k: n6(v) for k, v in r.items()
                                                                       if k not in ("rewriter", "stage")}

    # permutation importance (stylometric classifier, held-out folds, all datasets pooled)
    perm_rows = read_rq3(RQ3F / "full_ext_permutation_importance.csv")
    pa = [r for r in perm_rows if r["dataset"] == "all" and r["stage"] == "T1-T3"]
    fams = sorted({r["family"] for r in pa if r["metric"] == "macro_f1"},
                  key=lambda f: -float(next(r["drop_mean"] for r in pa if r["family"] == f and r["metric"] == "macro_f1")))
    perm = []
    for f in fams:
        g = {r["metric"]: r for r in pa if r["family"] == f}
        m = g["macro_f1"]
        check(f"rq3 full: permutation drop = baseline - permuted, {f}",
              close(float(m["baseline"]) - float(m["permuted_mean"]), m["drop_mean"], 1e-9), "")
        per_d = [float(r["drop_mean"]) for r in perm_rows if r["dataset"] not in ("all",) and r["stage"] == "T1-T3"
                 and r["metric"] == "macro_f1" and r["family"] == f]
        by_stage = {s: n6(next(r["drop_mean"] for r in perm_rows if r["dataset"] == "all" and r["stage"] == s
                               and r["metric"] == "macro_f1" and r["family"] == f)) for s in STAGES3}
        perm.append({"family": f, "n_features": int(m["n_features"]), "baseline": n6(m["baseline"]),
                     "permuted": n6(m["permuted_mean"]), "drop": n6(m["drop_mean"]), "drop_sd": n6(m["drop_sd"]),
                     "ds_min": n6(min(per_d)), "ds_max": n6(max(per_d)), "by_stage": by_stage,
                     "recall_drop": {PARAPHRASERS[k[7:]]: n6(v["drop_mean"]) for k, v in g.items() if k.startswith("recall_")}})
    check("rq3 full: permutation families cover the 187 stylometric features",
          sum(x["n_features"] for x in perm) == 187 and len(perm) == 9, str(sum(x["n_features"] for x in perm)))

    # paired fingerprint verdicts (v2 criterion)
    fps = read_rq3(RQ3F / "full_ext_fingerprints.csv")
    vs = {"chatgpt": "chatgpt", "palm": "palm", "dipper": "dipper", "pegasus(full)": "pegasus"}
    fcount, flists, fall = {}, {}, {}
    for p_raw, p in PARAPHRASERS.items():
        rows = [r for r in fps if r["class"] == p_raw]
        dd = [r for r in rows if r["distinctive"] == "True"]
        others = [vs[q] for q in PARAPHRASERS if q != p_raw]
        for r in dd:
            check(f"rq3 full: distinctive = separates from each other paraphraser, {p} {r['feature']}",
                  all(r[f"status_vs_{o}"] == "separates" for o in others), "")
        fcount[p] = {"T3": len(dd), "T1": sum(r["distinctive_T1"] == "True" for r in rows),
                     **{f"min_d_{t}": sum(float(r["min_separation"]) >= t for r in dd) for t in (0.3, 0.5, 0.8)},
                     "moves_away": sum(r["relation_to_original"] == "moves away from its originals" for r in dd),
                     "non_typography": sum(r["family"] != "typography (curly quotes, long dashes)" for r in dd)}

        def frow(r):
            out = {"feature": r["feature"], "name": r["name"], "unit": r["unit"] or None, "family": r["family"],
                   "direction": r["direction"], "min_separation": n6(r["min_separation"]), "verdict": r["verdict"],
                   "distinctive_T1": r["distinctive_T1"] == "True", "relation": r["relation_to_original"],
                   "mean": n6(r["mean_class_T3"]), "mean_original": n6(r["mean_original"]), "d": {}, "means": {}}
            for o in others + ["original"]:
                out["d"][o] = {"v": n6(r[f"d_vs_{o}"]), "lo": n6(r[f"d_vs_{o}_ci_low"]), "hi": n6(r[f"d_vs_{o}_ci_high"]),
                               "status": r[f"status_vs_{o}"]}
                out["means"][o] = n6(r[f"mean_{o}"])
            return out
        top = sorted(dd if dd else rows, key=lambda r: -float(r["min_separation"]))
        flists[p] = [frow(r) for r in top[:12]]
        fall[p] = {r["feature"]: frow(r) for r in rows if r["feature"] in SLIDE_FEATURES}
    pats = read_rq3(RQ3F / "full_ext_feature_patterns.csv")
    v1 = [r for r in pats if r["verdict_v1"] == "verified"]
    patterns = {"n_candidates": len(pats), "n_v1_verified": len(v1),
                "n_v1_verified_not_distinctive": sum(r["verdict"] != "distinctive" for r in v1),
                "changed": [{"class": PARAPHRASERS[r["class"]], "name": r["name"], "direction": r["direction"],
                             "verdict": r["verdict"], "separates_from": r["separates_from"]}
                            for r in v1 if r["verdict"] != "distinctive"]}
    check("rq3 full: distinctive-feature counts (paired check)", sum(v["T3"] for v in fcount.values()) > 0,
          str({k: v["T3"] for k, v in fcount.items()}))

    return {"cohort": {"n_texts": pool["n_texts"], "per_round": main["tfidf_char"]["T3"]["n_texts"],
                       "n_originals": n_originals, "n_articles": pool["n_articles"], "n_datasets": len(DATASETS),
                       "repeats": pool["repeats"], "folds": 5, "chance": pool["chance"], "k": 4},
            # model settings as implemented (Sam/src/pilot/attribution.py make_model, scripts/rq3_full.py)
            "protocol": {"char": {"analyzer": "char_wb", "ngram": [2, 5], "min_df": 2, "max_features": 200000, "C": 10},
                         "word": {"ngram": [1, 2], "min_df": 2, "C": 10},
                         "stylometric": {"n_features": sum(x["n_features"] for x in perm), "C": 1,
                                         "prep": "median imputation, standardisation"},
                         "length": {"features": ["log word count", "log sentence count", "mean sentence length",
                                                 "mean word length"], "C": 1},
                         "classifier": "multinomial logistic regression, balanced class weights, max_iter 5000",
                         "folds": "5 article-grouped folds (seed 6120), 1 repeat; separate classifiers per dataset",
                         "train_test": "train on pooled T1-T3 of the training articles; score each round on the "
                                       "held-out articles"},
            "main": main, "per_dataset": per_ds, "round_gain": rounds, "round_gain_ds": ds_pos,
            "datasets_positive": n_pos, "recall": recall, "length": length, "length_ds": length_ds,
            "length_consistency": consistency, "confusion": conf, "per_class": per_class, "per_class_sam": sam_pc,
            "cross_round": cross, "loso": loso, "typography": typo, "identifiability_by_dataset": ident,
            "descriptives": desc, "permutation": perm, "fingerprint_counts": fcount, "fingerprints": flists,
            "fingerprint_features": fall, "patterns": patterns,
            "reproduction": [{"table": r["table"], "status": r["status"], "rows": int(r["rows"]),
                              "max_abs_diff": float(r["max_abs_diff"])} for r in rep],
            "internal_checks": len(ext_checks),
            "refit": {"agreement": n6(refit["value"]), "n": int(refit["n"]), "n_disagree": dis["n_disagree"],
                      "by_dataset_fold": dis["by_dataset_fold"], "margin_all_median": n6(dis["margin_all_median"]),
                      "margin_dis_median": n6(dis["margin_disagreeing_median"]),
                      "margin_dis_max": n6(dis["margin_disagreeing_max"])},
            "manifest": {"copied": manifest["copied"], "provenance": manifest["provenance"]}}


if __name__ == "__main__":
    r1, r2 = rq1(), rq2()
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
        "rq1": r1, "rq2": r2, "multilingual": manual,
    }
    check("corpus: pairs equal the RQ1 report's 583,870", out["corpus"]["n_pairs"] == 583_870, str(out["corpus"]["n_pairs"]))
    # RQ3: paraphraser fingerprint on the full corpus (Sam's run + the extended analysis)
    out["rq3_full"] = rq3_full(r1["n_originals"], r2["full_meta"]["n_articles"])
    out["_meta"]["sources_rq3"] = sources_rq3
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(f"wrote {OUT.relative_to(REPO)}: {len(sources)} sources (+{len(sources_rq3)} RQ3 full corpus), "
          f"{len(checks)} checks passed, missing: {missing or 'none'}")
