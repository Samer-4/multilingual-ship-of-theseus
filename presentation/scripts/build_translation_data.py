"""Build presentation/data/translation.json: the translation pathway's RQ3 results, kept apart from the paraphrase data.

The paraphrase and translation pathways are analysed and reported separately, never compared head to head (CLAUDE.md,
README.md). So the translation experiments have their own data file, built here, and build_data.py (paraphrase data,
results.json) does not read any translation result. This file holds two independent experiments that are never pooled:

  round_trip   Samer Ahmed: EN -> ES -> EN round trips iterated T1-T3, MADLAD-400-3B / NLLB-200-1.3B / Qwen3-4B,
               193 XSum documents (results/translation_pilot/rq3/*.csv, committed)
  shushruth    Shushruth Vijay Kallutla: one round trip, 4 translators x 2 pivots (Spanish, Chinese), 3,047 XSum texts
               (PR #2, not merged: data/sources/rq3_translation_shushruth/, see scripts/sync_shushruth_sources.py).
               PROVISIONAL until he confirms which run is authoritative.

    python3 presentation/scripts/build_translation_data.py        # from the repo root
    npm run data:translation                                      # from presentation/

Standard library only. Every check is written to _meta.checks; a failed check stops the build.
"""
import csv
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SAMER = REPO / "results" / "translation_pilot" / "rq3"
SHU = REPO / "presentation" / "data" / "sources" / "rq3_translation_shushruth"
OUT = REPO / "presentation" / "data" / "translation.json"

ROUND_TRIP_TRANSLATORS = {"madlad-3b": "madlad", "nllb": "nllb", "qwen3-4b": "qwen"}
SHU_TRANSLATORS = ["Qwen3-4B", "Gemma3-4B", "Phi4-mini", "NLLB-600M"]
SHU_LABELS = {"Qwen3-4B": "Qwen3-4B", "Gemma3-4B": "Gemma-3-4B", "Phi4-mini": "Phi-4-mini", "NLLB-600M": "NLLB-200-600M"}
SHU_PIVOTS = {"es": "Spanish", "zh": "Chinese"}

sources, checks = [], []


def check(name: str, ok: bool, detail: str = ""):
    checks.append({"check": name, "ok": bool(ok), "detail": detail})
    if not ok:
        raise SystemExit(f"CHECK FAILED: {name} {detail}")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: Path):
    rows = list(csv.DictReader(path.open(newline="", encoding="utf-8")))
    sources.append({"path": str(path.relative_to(REPO)), "sha256": sha(path)[:16], "rows": len(rows)})
    return rows


def n6(x):
    if x is None or x == "":
        return None
    v = float(x)
    return None if math.isnan(v) else round(v, 6)


def round_trip():
    """Samer's round-trip translator fingerprint (scores_main, per_class, typography controls, cross-round)."""
    main = {}
    for r in read(SAMER / "scores_main.csv"):
        main.setdefault(r["model"], {})[r["stage"]] = {"f1": n6(r["macro_f1"]), "lo": n6(r["macro_f1_ci_low"]),
                                                       "hi": n6(r["macro_f1_ci_high"]), "acc": n6(r["accuracy"]),
                                                       "n_texts": int(r["n_texts"]), "n_articles": int(r["n_articles"]),
                                                       "repeats": int(r["repeats"]), "chance": n6(r["chance"])}
    c = main["tfidf_char"]["T3"]
    check("round trip: chance = 1/3 (3 translators) and 579 = 193 documents x 3 translators per round",
          abs(c["chance"] - 1 / 3) < 1e-6 and c["n_texts"] == 193 * 3, f'{c["chance"]} {c["n_texts"]}')
    check("round trip: every model and round scored on the same 31 articles with 5 repeats",
          all(v["n_articles"] == c["n_articles"] and v["repeats"] == c["repeats"] for m in main.values() for v in m.values()),
          f'{c["n_articles"]} articles, {c["repeats"]} repeats')
    pc = {}
    for r in read(SAMER / "per_class.csv"):
        pc.setdefault(r["model"], {}).setdefault(r["stage"], {})[ROUND_TRIP_TRANSLATORS[r["class"]]] = {
            "recall": n6(r["recall"]), "f1": n6(r["f1"]), "precision": n6(r["precision"])}
    for m, stages in pc.items():
        for s, cls in stages.items():
            if m in main and s in main[m]:
                f1 = sum(v["f1"] for v in cls.values()) / len(cls)
                check(f"round trip: per-class F1 average to macro-F1 ({m} {s})", abs(f1 - main[m][s]["f1"]) < 2e-3,
                      f"{f1:.4f} vs {main[m][s]['f1']:.4f}")
    typo = {}
    for r in read(SAMER / "scores_typography_controls.csv"):
        typo.setdefault(r["model"], {})[r["stage"]] = {"f1": n6(r["macro_f1"]), "lo": n6(r["macro_f1_ci_low"]),
                                                       "hi": n6(r["macro_f1_ci_high"])}
    cross = {}
    for r in read(SAMER / "scores_cross_round.csv"):
        cross.setdefault(r["model"], {}).setdefault(r["train_stage"], {})[r["stage"]] = {"f1": n6(r["macro_f1"])}
    return {"experiment": "EN -> ES -> EN round trips, iterated T1-T3 (Samer Ahmed)",
            "translators": list(ROUND_TRIP_TRANSLATORS.values()), "documents": 193, "articles": c["n_articles"],
            "repeats": c["repeats"], "chance": c["chance"], "metric": "macro-F1", "main": main, "per_class": pc,
            "typography": typo, "cross_round": cross}


def shushruth():
    """Shushruth's translator- and pivot-identification (C_identification), from the PR #2 snapshot. Not recomputed."""
    manifest = json.loads((SHU / "MANIFEST.json").read_text())
    for f in manifest["files"]:
        got = sha(SHU / f["file"])
        check(f"shushruth: snapshot {f['file']} matches MANIFEST.json", got == f["sha256"], got[:12])
        sources.append({"path": str((SHU / f["file"]).relative_to(REPO)), "sha256": got[:16], "rows": None,
                        "origin": f"PR #{manifest['pull_request']['number']} @ "
                                  f"{manifest['pull_request']['commit'][:10]}:{f['origin']}"})
    s = json.loads((SHU / "theseus_summary.json").read_text())
    n = s["n_items"]
    check("shushruth: 3,047 XSum texts", n == 3047, str(n))
    cells = [f"{t}·{p}" for p in SHU_PIVOTS for t in SHU_TRANSLATORS]
    check("shushruth: 8 cells = 4 translators x 2 pivots", sorted(s["cells"]) == sorted(cells), str(s["cells"]))
    check("shushruth: protocol evidence found in the notebook (classifier, folds, grouping, typography, filter)",
          len(manifest["protocol_evidence"]) == 11, str(len(manifest["protocol_evidence"])))
    C = s["C_identification"]

    def entry(task: str, feats: str, k: int, per_cell: int):
        v = C[f"{task} | {feats}"]
        N = n * per_cell
        acc, kap = v["acc"], v["kappa"]
        check(f"shushruth: {task} | {feats}: {k} classes", int(v["classes"]) == k, str(v["classes"]))
        check(f"shushruth: {task} | {feats}: accuracy x {N:,} predictions is a whole number (balanced classes)",
              abs(acc * N - round(acc * N)) < 1e-6, f"{acc * N:.6f}")
        check(f"shushruth: {task} | {feats}: reported kappa = (acc - 1/k) / (1 - 1/k)",
              abs(kap - (acc - 1 / k) / (1 - 1 / k)) < 1e-12, f"{kap}")
        return {"accuracy": round(acc, 6), "correct": round(acc * N), "n": N, "classes": k, "chance": round(1 / k, 6),
                "uniform_chance_corrected": round(kap, 6)}

    ident = {
        "translator": {"all": entry("translator-ID (all cells)", "char 2-4", 4, 8),
                       "es": entry("translator-ID within es", "char 2-4", 4, 4),
                       "zh": entry("translator-ID within zh", "char 2-4", 4, 4)},
        "pivot": {"all": entry("pivot-ID (all cells)", "char 2-4", 2, 8),
                  "within": {t: entry(f"pivot-ID within {t}", "char 2-4", 2, 2) for t in SHU_TRANSLATORS}},
        "mfw": {"translator_all": entry("translator-ID (all cells)", "MFW-500", 4, 8),
                "translator_es": entry("translator-ID within es", "MFW-500", 4, 4),
                "translator_zh": entry("translator-ID within zh", "MFW-500", 4, 4),
                "pivot_all": entry("pivot-ID (all cells)", "MFW-500", 2, 8),
                "pivot_within": {t: entry(f"pivot-ID within {t}", "MFW-500", 2, 2) for t in SHU_TRANSLATORS}},
    }
    check("shushruth: all 16 C_identification entries read", len(C) == 16, str(len(C)))
    quoted = {"translator all cells": (ident["translator"]["all"], 67.5), "translator within Spanish":
              (ident["translator"]["es"], 66.7), "translator within Chinese": (ident["translator"]["zh"], 72.1),
              "pivot all cells": (ident["pivot"]["all"], 79.0)}
    for name, (e, pct) in quoted.items():
        check(f"shushruth: {name} accuracy rounds to the quoted {pct}%", round(100 * e["accuracy"], 1) == pct,
              f"{100 * e['accuracy']:.2f}%")
    return {
        "status": "pending teammate confirmation",
        "status_note": manifest["status"],
        "experiment": "one round trip EN -> pivot -> EN, 4 translators x 2 pivots (Shushruth Vijay Kallutla)",
        "source": {"pull_request": manifest["pull_request"], "file": "Shushruth/results/theseus_summary.json",
                   "key": "C_identification", "notebook_cells": sorted({e["cell"] for e in manifest["protocol_evidence"]})},
        "n_texts": n, "translators": SHU_TRANSLATORS, "translator_labels": SHU_LABELS, "pivots": SHU_PIVOTS,
        "n_cells": len(cells), "rounds": 1, "dataset": "xsum (Ship of Theseus test texts, 7 source authors)",
        "protocol": {
            "features": "character 2-4-gram TF-IDF (char_wb, min_df 3, 50,000 features, sublinear tf)",
            "classifier": "logistic regression, C = 1",
            "folds": "5 grouped folds (scikit-learn GroupKFold, one run, no confidence intervals)",
            "grouping": manifest["grouping_key"]["what"],
            "typography": "curly quotes, dashes and ellipses normalised in every round trip before analysis",
            "metric": "accuracy (share of round trips whose translator, or pivot, is predicted correctly)",
            "kappa": "the summary's 'kappa' is (accuracy - 1/k) / (1 - 1/k), a correction against fixed uniform "
                     "chance. Because every text appears in all 8 cells, the true classes are exactly balanced, and "
                     "under exact balance this equals Cohen's kappa; it is not computed from the predicted marginals.",
        },
        "grouping_evidence": {k: manifest["grouping_key"][k] for k in ("evidence_in_pr", "evidence_in_corpus")},
        "identification": ident,
    }


if __name__ == "__main__":
    out = {"_meta": {"generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                     "generator": "presentation/scripts/build_translation_data.py",
                     "rule": "translation pathway only; never pooled or compared with the paraphrase results",
                     "sources": sources, "checks": checks},
           "round_trip": round_trip(), "shushruth": shushruth()}
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {OUT.relative_to(REPO)}: {len(sources)} sources, {len(checks)} checks passed")
