"""RQ3 full corpus, extended analysis of Sam's published run (rq3_full.py, 5 article-grouped folds x 1 repeat,
notebook rq3_rewriter_fingerprint.ipynb §5-§6). It reads the cached predictions and text-free features only: it never
re-runs the experiment and never overwrites Sam's tables (every output is named full_ext_*).

Steps, in order; a step's outputs are only written once the checks before it pass (--force overrides):
  1 reproduce   recompute Sam's published full-corpus tables from the predictions with his code path (same functions,
                seeds, grouping and rounding as notebook §5) and compare them with the committed CSVs.
  2 rounds      paired article-cluster bootstrap of the round effect in the main experiment (train on pooled T1-T3,
                evaluate each round): T3-T1, T2-T1 and T3-T2 for macro-F1, accuracy and per-paraphraser recall, per
                dataset and pooled. Both rounds are scored on the same resampled articles.
  3 length      the round effect against the length-only baseline, on the same resampled articles:
                  did      difference in differences: (model T3 - T1) - (length-only T3 - T1)
                  rer      gain relative to the remaining error, (F1_T3 - F1_T1) / (1 - F1_T1), model vs length-only
                  matched  SENSITIVITY ANALYSIS, not a length-independence test: within each paraphraser, T3 texts
                           are reweighted so that the length-only classifier's predictions are distributed as at T1
                           (its accuracy is then exactly the T1 value). It matches on that classifier's decision, not
                           on document length: residual length differences within its decision cells, and length
                           information the other models use non-linearly or through correlated features, remain.
  4 confusion   confusion matrices per dataset, model and round (counts, row shares, bootstrap CI of each share) and
                per-class precision / recall / F1 per round (ship_of_theseus.attribution.per_class).
  5 importance  the stylometric classifier only. Refit Sam's fold models (same cohort builder, folds, columns and
                pipeline) and require that they reproduce his held-out predictions; then
                  coefficients  standardised logistic-regression coefficients per paraphraser, mean over folds,
                                sign consistency over the 7 datasets
                  permutation   held-out permutation importance per feature family (columns permuted jointly within
                                the test fold): drop in macro-F1 and in each paraphraser's recall, per round
                  pairwise      paired comparisons of every feature (5b): each paraphraser against each other
                                paraphraser on the same original documents and round, and against those documents'
                                originals (T0). Effect size d = mean paired difference / SD of the feature over all
                                rewrites of the dataset and round; 95% article-cluster bootstrap CI.
                  patterns      each top coefficient checked with those paired comparisons: 'distinctive' only if it
                                separates the paraphraser from each of the other three individually (|d| >= 0.2 in the
                                coefficient's direction, CI excludes 0, same sign in >= 6 of 7 datasets); otherwise
                                partly distinctive / intermediate / conditional only. The relation to the originals is
                                reported separately. (v1 compared with the mean of the other three, so one extreme
                                paraphraser could make the others look distinctive; its verdict is kept as verdict_v1.)
                  fingerprints  the same paired verdict for all 187 features, independent of the classifier.
                Coefficients and permutation drops describe what the classifier uses (predictive associations), not
                why a paraphraser writes that way; paired d's describe the outputs.

Inputs in --derived: rq3_full_predictions{sfx}.parquet and rq3_full_pool_features{sfx}.parquet (steps 1-4), plus
rq2_full_texts_meta{sfx}.parquet and rq2_full_features{sfx}.parts/full_text_*.parquet (step 5). None contains text.
Usage:
  python experiments/rq3_fingerprints/rq3_full_extended.py [--derived DIR] [--limit N] [--reference DIR] [--out DIR]
      [--n-boot 1000] [--n-perm 5] [--workers N] [--skip importance] [--force] [--replication-tol T] [--label TEXT]
The four inputs are committed in data/derived/, so `python experiments/rq3_fingerprints/rq3_full_extended.py` runs as is
(reference and outputs default to results/rq3_fingerprints/; ~2-5 min on a laptop).
Regenerated predictions (e.g. a rerun of rq3_full.py): pass --replication-tol. A table then counts as "close" when its
row keys and columns match Sam's exactly and every number is within T of his; counts are integers, so any T < 1 keeps them exact.
Step 1 always writes the recomputed tables to <out>/recomputed/, so a mismatch can be inspected.
Smoke test before the real caches exist: experiments/rq3_fingerprints/rq3_full_extended_smoke.py.
"""
import argparse
import multiprocessing as mp
import os
import sys
import time
import warnings
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")                                  # one BLAS thread per worker process
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np                                                  # noqa: E402
import pandas as pd                                                 # noqa: E402

from ship_of_theseus.attribution import (article_folds, chance_corrected, macro_f1, make_model, per_class,  # noqa: E402
                                         scores_fast)
from ship_of_theseus.config import ROOT, load_config  # noqa: E402
from ship_of_theseus.stylometry import PUNCT, style_columns  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rq3_full import PARAPHRASERS, STAGES, TYPO_COLS, build_pool    # noqa: E402  Sam's runner (no __main__ run)

L = K = len(PARAPHRASERS)
LABEL = {"chatgpt": "ChatGPT", "palm": "PaLM", "dipper": "Dipper", "pegasus(full)": "Pegasus"}
MODELS = ["tfidf_word", "tfidf_char", "stylometric", "stylometric_no_sentence", "length_only"]
TEXT_MODELS = MODELS[:-1]
MODEL_NAME = {"tfidf_word": "Word n-grams", "tfidf_char": "Char n-grams", "stylometric": "Stylometric",
              "stylometric_no_sentence": "Stylometric, no sentence feats", "length_only": "Length only",
              "tfidf_char_typography_normalised": "Char n-grams, typography normalised",
              "stylometric_no_typography": "Stylometric, no typography"}
COMPARISONS = [("T1", "T3"), ("T1", "T2"), ("T2", "T3")]


def corr(f):
    return chance_corrected(f, K)


G = {}                                                               # step 5 worker state, filled before forking


# -- 1. reproduce Sam's published tables (notebook §5.1-§5.2, same code path) ----------------------------------

def load_predictions(path: Path) -> pd.DataFrame:
    fp = pd.read_parquet(path)
    fp = pd.concat([fp, fp.assign(dataset="all")], ignore_index=True)   # 'all' = pooled over the 7 datasets
    for c in ("dataset", "experiment", "model", "stage", "y_true", "y_pred"):
        fp[c] = fp[c].astype(str)
    return fp


def fscores(p, by, n_boot, seed):
    with warnings.catch_warnings():   # 1 repeat: the SD over repeats is undefined (dropped, as in §5.1)
        warnings.simplefilter("ignore", RuntimeWarning)
        s = scores_fast(p, by, PARAPHRASERS, n_boot=n_boot, seed=seed)
    s = s.drop(columns=["accuracy_sd", "macro_f1_sd"])
    for c in ("macro_f1", "macro_f1_ci_low", "macro_f1_ci_high"):
        s[c.replace("macro_f1", "corrected")] = corr(s[c])
    return s


def sam_tables(fp, pf, n_boot, seed) -> dict:
    fm = fp[fp.experiment == "main"]
    fsm = pd.concat([fscores(fm, ["dataset", "model", "stage"], n_boot, seed),
                     fscores(fm, ["dataset", "model"], n_boot, seed).assign(stage="T1-T3")], ignore_index=True)
    datasets = sorted(set(fp.dataset) - {"all"}) + ["all"]
    T = {"full_scores_main": fsm,
         "full_identifiability_by_dataset": fsm[fsm.stage == "T1-T3"].pivot(index="dataset", columns="model",
                                                                            values="corrected")
         .reindex(index=datasets, columns=MODELS).round(4).reset_index(),
         "full_per_class": per_class(fm[fm.dataset == "all"], ["model"], PARAPHRASERS)}
    t0 = pf[pf.stage == "T0"].drop_duplicates("item_id").set_index("item_id")[["n_words", "n_sentences"]]
    d = pf[pf.stage != "T0"].join(t0, on="item_id", rsuffix="_t0")
    d["word_ratio"], d["sentence_ratio"] = d.n_words / d.n_words_t0, d.n_sentences / d.n_sentences_t0
    T["full_descriptives"] = (d.groupby(["rewriter", "stage"])[["word_ratio", "sentence_ratio", "sent_len_mean",
                                                                 "punct_01", "mattr", "has_typography"]].mean()
                              .rename(columns={"punct_01": "comma rate",
                                               "has_typography": "share with curly quotes/dashes"})
                              .reset_index().round(4))
    T["full_scores_cross_round"] = fscores(fp[(fp.experiment == "cross_round") & (fp.dataset == "all")],
                                           ["model", "train_stage", "stage"], n_boot, seed)
    T["full_scores_leave_one_source_out"] = fscores(
        fp[(fp.experiment == "loso") & (fp.dataset == "all")].assign(
            held_out_source=lambda x: x.held_out_source.astype(str)), ["model", "held_out_source"], n_boot, seed)
    fty = fscores(fp[(fp.experiment == "typography") & (fp.dataset == "all")], ["model"], n_boot, seed) \
        .set_index("model")
    fref = fsm[(fsm.dataset == "all") & (fsm.stage == "T1-T3")].set_index("model")
    T["full_typography_controls"] = pd.DataFrame(
        [{"control": MODEL_NAME[ctrl], "full": fref.corrected[full], "control_score": fty.corrected[ctrl],
          "control_ci_low": fty.corrected_ci_low[ctrl], "control_ci_high": fty.corrected_ci_high[ctrl]}
         for full, ctrl in [("tfidf_char", "tfidf_char_typography_normalised"),
                            ("stylometric", "stylometric_no_typography")]]).round(4)
    return T


REPRO_KEYS = {"full_scores_main": ["dataset", "model", "stage"], "full_identifiability_by_dataset": ["dataset"],
              "full_per_class": ["model", "class"], "full_descriptives": ["rewriter", "stage"],
              "full_scores_cross_round": ["model", "train_stage", "stage"],
              "full_scores_leave_one_source_out": ["model", "held_out_source"], "full_typography_controls": ["control"]}


EXACT_COLS = {"n_texts", "n_articles", "repeats", "chance", "support_per_repeat"}   # counts: never tolerated


def shown(path: Path) -> str:
    """Repository-relative path when possible, so no machine-specific path ends up in a result file."""
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def compare(T: dict, ref_dir: Path, sfx: str, tol: float, atol: float | None = None, rtol: float = 0.0) -> pd.DataFrame:
    """match: same keys and columns, every number within tol (exact reproduction).
    close (only when atol is given; regenerated predictions): same keys and columns, counts (EXACT_COLS) identical,
    every other number within atol + rtol * |Sam's value| (tol_ratio <= 1). Else MISMATCH."""
    rows = []
    for name, mine in T.items():
        path = ref_dir / f"{name}{sfx}.csv"
        if not path.exists():
            rows.append({"table": name, "status": "reference missing", "reference": shown(path)})
            continue
        ref, mine, keys = pd.read_csv(path), mine.copy(), REPRO_KEYS[name]
        for k in keys:
            ref[k], mine[k] = ref[k].astype(str), mine[k].astype(str)
        m = mine.merge(ref, on=keys, how="outer", suffixes=("_new", "_ref"), indicator=True)
        num = [c for c in ref.columns if c not in keys and c in mine.columns]
        diff, worst, ratio, counts_equal = 0.0, "", 0.0, True
        for c in num:
            a, b = m[f"{c}_new"].astype(float).to_numpy(), m[f"{c}_ref"].astype(float).to_numpy()
            both_nan = np.isnan(a) & np.isnan(b)
            dc = np.where(both_nan, 0.0, np.abs(a - b))
            dc = np.where(np.isnan(dc), np.inf, dc)                  # a value on one side only
            dmax = float(dc.max()) if len(dc) else 0.0
            if dmax > diff:
                diff, worst = dmax, c
            if c in EXACT_COLS:
                counts_equal &= dmax == 0
            elif atol is not None and len(dc):
                ratio = max(ratio, float((dc / (atol + rtol * np.abs(np.nan_to_num(b)))).max()))
        unmatched = int((m._merge != "both").sum())
        same_cols = set(mine.columns) == set(ref.columns)
        same_shape = unmatched == 0 and same_cols
        status = ("match" if same_shape and diff <= tol else
                  "close" if same_shape and atol is not None and counts_equal and ratio <= 1 else "MISMATCH")
        rows.append({"table": name, "status": status, "rows": len(ref),
                     "unmatched_rows": unmatched, "same_columns": same_cols, "counts_equal": counts_equal,
                     "max_abs_diff": diff, "max_diff_column": worst,
                     "tol_ratio": ratio if atol is not None else np.nan, "reference": shown(path)})
    return pd.DataFrame(rows)


# -- 2-4. paired article-cluster bootstrap on per-article confusion counts --------------------------------------

def tensor(df, dims):
    """Per-article counts: array [article, repeat, *dims] where dims = [(column, categories), ...]."""
    art, a_idx = np.unique(df.article_id.astype(str).to_numpy(), return_inverse=True)
    reps, r_idx = np.unique(df.repeat.to_numpy(), return_inverse=True)
    shape = [len(art), len(reps)] + [len(c) for _, c in dims]
    codes = [a_idx, r_idx]
    for col, cats in dims:
        cd = pd.Categorical(df[col].astype(str), categories=cats).codes
        assert (cd >= 0).all(), f"unexpected value in {col}"
        codes.append(cd)
    C = np.bincount(np.ravel_multi_index(codes, shape), minlength=int(np.prod(shape)))
    return art, C.reshape(shape).astype(float)


def boot(C, W):
    """Bootstrap totals: multinomial article weights W [n_boot, articles] times counts summed over repeats."""
    return np.tensordot(W, C.sum(1), axes=(1, 0))


def f1(M):
    tp = np.diagonal(M, axis1=-2, axis2=-1)
    den = 2 * tp + (M.sum(-2) - tp) + (M.sum(-1) - tp)
    return np.where(den > 0, 2 * tp / np.where(den > 0, den, 1), 0.0).mean(-1)


def acc(M):
    return np.trace(M, axis1=-2, axis2=-1) / M.sum((-2, -1))


def recall(M, i):
    return M[..., i, i] / M[..., i, :].sum(-1)


METRICS = {"macro_f1": f1, "macro_f1_corrected": lambda M: corr(f1(M)), "accuracy": acc,
           **{f"recall_{p}": (lambda i: lambda M: recall(M, i))(i) for i, p in enumerate(PARAPHRASERS)}}


def ci(x):
    lo, hi = np.percentile(x, [2.5, 97.5])
    return float(lo), float(hi)


def stat(point_reps, boots, prefix):
    lo, hi = ci(boots)
    return {prefix: float(np.mean(point_reps)), f"{prefix}_ci_low": lo, f"{prefix}_ci_high": hi,
            f"p_{prefix}_le0": float(np.mean(boots <= 0))}


def matched_conf(S):
    """S [..., 2 (T1, T3), true, length-only prediction, model prediction] -> (T1 confusion, length-matched T3
    confusion, share of T1 mass in cells with no T3 text). Within each true class, T3 texts are reweighted so that
    the length-only predictions are distributed as at T1."""
    S1, S3 = S[..., 0, :, :, :], S[..., 1, :, :, :]
    n1, n3 = S1.sum(-1), S3.sum(-1)
    s1 = n1 / n1.sum(-1, keepdims=True)
    s3 = n3 / n3.sum(-1, keepdims=True)
    w = np.where(n3 > 0, s1 / np.where(s3 > 0, s3, 1), 0.0)
    return S1.sum(-2), (w[..., None] * S3).sum(-2), (s1 * (n3 == 0)).sum(-1).mean(-1)


def paired_analyses(fm, n_boot, seed):
    """Steps 2-4 on the main experiment, one bootstrap draw of articles per dataset shared by every statistic."""
    rng = np.random.default_rng(seed)
    lp = fm[fm.model == "length_only"][["dataset", "text_id", "repeat", "y_pred"]].rename(columns={"y_pred": "y_len"})
    rounds, length, conf, checks = [], [], [], []
    dims = [("model", MODELS), ("stage", STAGES), ("y_true", PARAPHRASERS), ("y_pred", PARAPHRASERS)]
    for d, part in fm.groupby("dataset", sort=True):
        art, C = tensor(part, dims)
        A, R = C.shape[:2]
        W = rng.multinomial(A, np.full(A, 1 / A), size=n_boot).astype(float)
        B, P = boot(C, W), C.sum(0)                                 # [n_boot, M, S, L, L], [R, M, S, L, L]
        base = {"dataset": d, "n_articles": A, "repeats": R}
        # internal check: per-round macro-F1 equals ship_of_theseus.attribution.macro_f1 on the raw predictions
        for mi, m in enumerate(MODELS):
            sub = part[(part.model == m) & (part.stage == "T3")]
            ref = np.mean([macro_f1(g.y_true.to_numpy(), g.y_pred.to_numpy(), PARAPHRASERS)
                           for _, g in sub.groupby("repeat")])
            checks.append({"check": f"macro-F1 from counts = macro_f1(), {d} {m} T3",
                           "value": float(f1(P[:, mi, 2]).mean()), "expected": ref})
        for mi, m in enumerate(MODELS):
            for a, b in COMPARISONS:
                ia, ib = STAGES.index(a), STAGES.index(b)
                for name, fn in METRICS.items():
                    pa, pb, ba, bb = fn(P[:, mi, ia]), fn(P[:, mi, ib]), fn(B[:, mi, ia]), fn(B[:, mi, ib])
                    rows = {**base, "model": m, "comparison": f"{b}-{a}", "metric": name,
                            "value_a": float(pa.mean()), "value_b": float(pb.mean()), **stat(pb - pa, bb - ba, "delta")}
                    rounds.append(rows)
        # 3. against the length-only baseline (T3 vs T1)
        li, i1, i3 = MODELS.index("length_only"), 0, 2
        gl_p, gl_b = f1(P[:, li, i3]) - f1(P[:, li, i1]), f1(B[:, li, i3]) - f1(B[:, li, i1])
        rl_p, rl_b = gl_p / (1 - f1(P[:, li, i1])), gl_b / (1 - f1(B[:, li, i1]))
        for m in MODELS:
            mi = MODELS.index(m)
            g_p, g_b = f1(P[:, mi, i3]) - f1(P[:, mi, i1]), f1(B[:, mi, i3]) - f1(B[:, mi, i1])
            r_p, r_b = g_p / (1 - f1(P[:, mi, i1])), g_b / (1 - f1(B[:, mi, i1]))
            row = {**base, "model": m, "f1_T1": float(f1(P[:, mi, i1]).mean()), "f1_T3": float(f1(P[:, mi, i3]).mean()),
                   **stat(g_p, g_b, "gain"), **stat(g_p - gl_p, g_b - gl_b, "did"),
                   **stat(r_p, r_b, "rer"), **stat(r_p - rl_p, r_b - rl_b, "rer_diff")}
            # length-matched gain: the same articles and bootstrap weights
            mp_ = part[(part.model == m) & part.stage.isin(["T1", "T3"])].merge(
                lp[lp.dataset == d].drop(columns="dataset"), on=["text_id", "repeat"], validate="1:1")
            art2, C2 = tensor(mp_, [("stage", ["T1", "T3"]), ("y_true", PARAPHRASERS), ("y_len", PARAPHRASERS),
                                    ("y_pred", PARAPHRASERS)])
            assert np.array_equal(art, art2), "articles differ between the main and length-matched tensors"
            m1p, m3p, un_p = matched_conf(C2.sum(0))
            m1b, m3b, _ = matched_conf(boot(C2, W))
            row.update(stat(f1(m3p) - f1(m1p), f1(m3b) - f1(m1b), "matched_gain"))
            row.update(stat(acc(m3p) - acc(m1p), acc(m3b) - acc(m1b), "matched_acc_gain"))
            row["acc_gain"] = float((acc(P[:, mi, i3]) - acc(P[:, mi, i1])).mean())
            row["matched_unmatched_mass"] = float(np.max(un_p))
            row["matched_share_of_gain"] = row["matched_gain"] / row["gain"] if row["gain"] else np.nan
            for k in ("gain", "did", "matched_gain"):
                for s in ("", "_ci_low", "_ci_high"):
                    row[f"{k}_corrected{s}"] = row[f"{k}{s}"] / (1 - 1 / K)
            length.append(row)
            if m == "length_only":
                checks.append({"check": f"length-only matched gain is 0 by construction, {d}",
                               "value": row["matched_gain"], "expected": 0.0})
        # 4. confusion matrices, per round and pooled T1-T3, with bootstrap CIs of the row shares
        for si, s in enumerate(STAGES + ["T1-T3"]):
            cp = P.sum(0)[:, si] if s != "T1-T3" else P.sum(0).sum(1)       # [M, L, L]
            cb = B[:, :, si] if s != "T1-T3" else B.sum(2)                    # [n_boot, M, L, L]
            sh_b = cb / np.where(cb.sum(-1, keepdims=True) > 0, cb.sum(-1, keepdims=True), 1)
            for mi, m in enumerate(MODELS):
                for ti, t in enumerate(PARAPHRASERS):
                    for pi, p in enumerate(PARAPHRASERS):
                        lo, hi = ci(sh_b[:, mi, ti, pi])
                        conf.append({"dataset": d, "model": m, "stage": s, "true": t, "predicted": p,
                                     "count": int(cp[mi, ti, pi]), "share": cp[mi, ti, pi] / cp[mi, ti].sum(),
                                     "share_ci_low": lo, "share_ci_high": hi})
    return pd.DataFrame(rounds), pd.DataFrame(length), pd.DataFrame(conf), pd.DataFrame(checks)


# -- 5. stylometric feature importance ------------------------------------------------------------------------

SCALAR_NAME = {"sent_len_mean": "mean sentence length (words)", "sent_len_sd": "sentence-length SD (words)",
               "word_len_mean": "mean word length (characters)", "mattr": "lexical diversity (MATTR)",
               "ttr": "type-token ratio", "cap_rate": "capitalised-word rate",
               "dep_dist_mean": "mean dependency distance", "dep_depth_mean": "mean parse-tree depth"}
PUNCT_NAME = ["full stops", "commas", "semicolons", "colons", "exclamation marks", "question marks",
              "straight double quotes", "straight apostrophes / single quotes", "opening parentheses",
              "closing parentheses", "hyphens", "em dashes", "en dashes", "left curly double quotes",
              "right curly double quotes", "left curly single quotes", "right curly apostrophes"]
UPOS_NAME = {"ADJ": "adjectives", "ADP": "prepositions", "ADV": "adverbs", "AUX": "auxiliary verbs",
             "CCONJ": "coordinating conjunctions", "DET": "determiners", "INTJ": "interjections", "NOUN": "nouns",
             "NUM": "numerals", "PART": "particles", "PRON": "pronouns", "PROPN": "proper nouns",
             "PUNCT": "punctuation tokens", "SCONJ": "subordinating conjunctions", "SYM": "symbols", "VERB": "verbs",
             "X": "other tokens"}
DEP_NAME = {"ROOT": "sentence roots", "acl": "noun-modifying clauses", "acomp": "adjectival complements",
            "advcl": "adverbial clauses", "advmod": "adverbial modifiers", "agent": "passive agents ('by')",
            "amod": "adjectival modifiers", "appos": "appositions", "attr": "attributes", "aux": "auxiliaries",
            "auxpass": "passive auxiliaries", "case": "possessive markers", "cc": "coordinators",
            "ccomp": "clausal complements", "compound": "compound modifiers", "conj": "conjuncts",
            "csubj": "clausal subjects", "dative": "datives", "dep": "unclassified dependents",
            "det": "determiners", "dobj": "direct objects", "expl": "expletives ('there', 'it')",
            "intj": "interjections", "mark": "subordinating markers", "neg": "negations", "nmod": "nominal modifiers",
            "npadvmod": "noun-phrase adverbials", "nsubj": "nominal subjects", "nsubjpass": "passive subjects",
            "nummod": "numeric modifiers", "oprd": "object predicates", "parataxis": "parataxis",
            "pcomp": "prepositional complements", "pobj": "prepositional objects", "poss": "possessives",
            "preconj": "pre-correlative conjunctions", "predet": "predeterminers", "prep": "prepositions",
            "prt": "verb particles", "punct": "punctuation", "quantmod": "quantifier modifiers",
            "relcl": "relative clauses", "xcomp": "open clausal complements"}


def family(c):
    if c in ("sent_len_mean", "sent_len_sd"):
        return "sentence length"
    if c in ("word_len_mean", "mattr", "ttr"):
        return "word length and lexical diversity"
    if c == "cap_rate":
        return "capitalisation"
    if c in ("dep_dist_mean", "dep_depth_mean"):
        return "syntactic distance and depth"
    if c in TYPO_COLS:
        return "typography (curly quotes, long dashes)"
    if c.startswith("punct_"):
        return "punctuation (ASCII)"
    if c.startswith("fw_"):
        return "function words"
    if c.startswith("pos_"):
        return "part-of-speech rates"
    if c.startswith("dep_"):
        return "dependency-label rates"
    raise ValueError(c)


def feature_name(c):
    """Readable name and unit. Punctuation counts are character occurrences per token (Samer's definition)."""
    if c in SCALAR_NAME:
        return SCALAR_NAME[c], ""
    if c.startswith("punct_"):
        return f"{PUNCT_NAME[int(c[6:])]} ({PUNCT[int(c[6:])]})", "per 100 tokens"
    if c.startswith("fw_"):
        return f'function word "{c[3:]}"', "per 100 words"
    if c.startswith("pos_"):
        return UPOS_NAME.get(c[4:], c[4:]), "per 100 tokens"
    return f"{DEP_NAME.get(c[4:], c[4:])} [{c[4:]}]", "per 100 tokens"


def conf_by_stage(y, p, st):
    code = {c: i for i, c in enumerate(PARAPHRASERS)}
    idx = np.ravel_multi_index([pd.Series(st).map({s: i for i, s in enumerate(STAGES)}).to_numpy(),
                                pd.Series(y).map(code).to_numpy(), pd.Series(p).map(code).to_numpy()], (3, L, L))
    return np.bincount(idx, minlength=3 * L * L).reshape(3, L, L).astype(float)


def permutation_confusions(est, X, y, st, fam_idx, n_perm, rng):
    """Confusion matrices per round of the frozen model `est` when the columns of one feature family are shuffled
    jointly across the held-out rows X, n_perm times per family. Neither X nor the model is modified."""
    perm = np.zeros((len(fam_idx), n_perm, 3, L, L))
    for fi, idx in enumerate(fam_idx):
        for j in range(n_perm):
            Xp = X.copy()
            Xp[:, idx] = X[rng.permutation(len(X))][:, idx]
            perm[fi, j] = conf_by_stage(y, est.predict(Xp), st)
    return perm


def fold_job(job):
    """Refit one of Sam's stylometric fold models; held-out predictions, coefficients and permutation confusions."""
    di, d, r, k = job
    part = G["pool"][G["pool"].dataset == d]
    folds = article_folds(set(part.article_id), 5, G["seed"] + r)    # as grouped_cv: all articles of the pool
    f = part.article_id.map(folds)
    tr, te = part[f != k], part[f == k]
    t = time.time()
    _, est = make_model("stylometric")
    est.fit(tr[G["cols"]].to_numpy(float), tr.rewriter.to_numpy())
    secs = time.time() - t
    X, y, st = te[G["cols"]].to_numpy(float), te.rewriter.to_numpy(), te.stage.to_numpy()
    pred = est.predict(X)
    order = [list(est.classes_).index(p) for p in PARAPHRASERS]
    coef = est.named_steps["clf"].coef_[order]
    rng = np.random.default_rng([G["seed"], r, k, di])
    perm = permutation_confusions(est, X, y, st, G["fam_idx"], G["n_perm"], rng)
    return d, r, k, te.text_id.to_numpy(), pred, coef, conf_by_stage(y, pred, st), perm, secs


def importance(D, sfx, fp, workers, n_perm, seed):
    meta = pd.read_parquet(D / f"rq2_full_texts_meta{sfx}.parquet")
    parts = sorted((D / f"rq2_full_features{sfx}.parts").glob("full_text_*.parquet"))
    feats = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    assert len(feats) == len(meta), "RQ2 full_text features incomplete"
    pool = build_pool(meta, feats)                                   # Sam's cohort builder (asserts balance)
    cols = style_columns(pool)
    sty = fp[(fp.experiment == "main") & (fp.model == "stylometric") & (fp.dataset != "all")]
    assert set(pool.text_id) == set(sty.text_id.astype(str)), "feature pool and predictions cover different texts"
    fams = sorted({family(c) for c in cols})
    G.update(pool=pool, cols=cols, seed=seed, n_perm=n_perm,
             fam_idx=[np.array([i for i, c in enumerate(cols) if family(c) == fa]) for fa in fams])
    datasets = sorted(pool.dataset.unique())
    jobs = [(di, d, r, k) for di, d in enumerate(datasets) for r in sorted(sty.repeat.unique()) for k in range(5)]
    t = time.time()
    with mp.get_context("fork").Pool(workers) as p:
        res = p.map(fold_job, jobs)
    print(f"importance: {len(jobs)} stylometric fold fits, {time.time() - t:.0f}s wall, "
          f"{sum(x[-1] for x in res):.0f}s of fitting", flush=True)

    # check: the refit models reproduce Sam's held-out predictions
    mine = pd.DataFrame({"text_id": np.concatenate([x[3] for x in res]),
                         "repeat": np.concatenate([np.full(len(x[3]), x[1]) for x in res]),
                         "y_mine": np.concatenate([x[4] for x in res])})
    j = mine.merge(sty.assign(text_id=sty.text_id.astype(str))[["text_id", "repeat", "y_pred"]],
                   on=["text_id", "repeat"], validate="1:1")
    agree = float((j.y_mine == j.y_pred).mean())
    check = {"check": "refit stylometric fold models reproduce Sam's held-out predictions",
             "value": agree, "expected": 1.0, "n": len(j), "n_expected": len(sty)}

    # coefficients: per dataset mean (and SD) over folds and repeats; across datasets
    co = pd.DataFrame([{"dataset": x[0], "repeat": x[1], "fold": x[2], "class": c, "feature": f, "coef": x[5][ci_, fi]}
                       for x in res for ci_, c in enumerate(PARAPHRASERS) for fi, f in enumerate(cols)])
    per_d = co.groupby(["dataset", "class", "feature"]).coef.agg(coef_mean="mean", coef_sd="std").reset_index()
    across = per_d.groupby(["class", "feature"]).agg(
        coef_mean=("coef_mean", "mean"), coef_min=("coef_mean", "min"), coef_max=("coef_mean", "max"),
        n_positive=("coef_mean", lambda s: int((s > 0).sum())), n_negative=("coef_mean", lambda s: int((s < 0).sum())),
        n_datasets=("coef_mean", "size")).reset_index()
    across["sign_consistency"] = across[["n_positive", "n_negative"]].max(axis=1)
    coefs = pd.concat([per_d, across.assign(dataset="all")], ignore_index=True)
    coefs["family"] = coefs.feature.map(family)
    coefs["name"] = coefs.feature.map(lambda c: feature_name(c)[0])

    # permutation importance: confusions summed over folds and repeats; 'all' pools the datasets
    base = {d: sum(x[6] for x in res if x[0] == d) for d in datasets}
    perm = {d: sum(x[7] for x in res if x[0] == d) for d in datasets}
    base["all"], perm["all"] = sum(base.values()), sum(perm.values())
    nf = {fa: int(sum(family(c) == fa for c in cols)) for fa in fams}
    prow = []
    for d in datasets + ["all"]:
        for s, sl in [("T1-T3", slice(None))] + [(s, i) for i, s in enumerate(STAGES)]:
            b = base[d][sl].sum(0) if s == "T1-T3" else base[d][sl]
            pm = perm[d][:, :, sl].sum(2) if s == "T1-T3" else perm[d][:, :, sl]   # [fam, n_perm, L, L]
            for name, fn in [("macro_f1", f1)] + [(f"recall_{p}", (lambda i: lambda M: recall(M, i))(i))
                                                   for i, p in enumerate(PARAPHRASERS)]:
                bv, pv = float(fn(b)), fn(pm)
                for fi, fa in enumerate(fams):
                    prow.append({"dataset": d, "stage": s, "metric": name, "family": fa, "n_features": nf[fa],
                                 "baseline": bv, "permuted_mean": float(pv[fi].mean()),
                                 "drop_mean": float(bv - pv[fi].mean()), "drop_sd": float((bv - pv[fi]).std(ddof=1))
                                 if n_perm > 1 else np.nan})
    perm_tab = pd.DataFrame(prow)

    # actual feature distributions: per dataset, round and group (paraphraser, or the originals at T0)
    t0 = meta[(meta.stage == "T0") & meta.item_id.isin(pool.item_id)].drop(columns=["n_words", "opening_words"]) \
        .merge(feats, on="text_id", validate="1:1")
    long = pd.concat([pool.assign(group=pool.rewriter), t0.assign(group="original")], ignore_index=True)
    long = pd.concat([long, long.assign(dataset="all")], ignore_index=True)
    means = long.groupby(["dataset", "stage", "group"])[cols].mean()
    sd_all = long[long.stage != "T0"].groupby(["dataset", "stage"])[cols].std()
    dist = []
    for (d, s), sdv in sd_all.iterrows():
        mrow = means.loc[(d, s)]
        for p in PARAPHRASERS:
            others = mrow.loc[[q for q in PARAPHRASERS if q != p]].mean()
            dval = (mrow.loc[p] - others) / sdv.replace(0, np.nan)
            orig = means.loc[(d, "T0", "original")]
            for c in cols:
                dist.append({"dataset": d, "stage": s, "class": p, "feature": c, "mean": mrow.loc[p, c],
                             "others_mean": others[c], "original_mean": orig[c], "sd_all": sdv[c],
                             "d_vs_mean_of_others": dval[c]})
    dist = pd.DataFrame(dist)    # v1 descriptive table, kept for reference: one paraphraser vs the mean of the others
    return check, coefs, perm_tab, dist, means.reset_index(), pool, t0


# -- 5b. fingerprint verification: paired comparisons ----------------------------------------------------------

MIN_D = 0.2                                     # smallest standardised paired difference counted (a "small" effect)
VS = PARAPHRASERS + ["original"]                # comparison groups: each other paraphraser, and the originals (T0)
SHORT = {"chatgpt": "chatgpt", "palm": "palm", "dipper": "dipper", "pegasus(full)": "pegasus", "original": "original"}
VS_LABEL = {**LABEL, "original": "originals"}


def pairwise_tests(pool, t0, cols, n_boot, seed):
    """Paired comparisons of every stylometric feature, per round: each paraphraser against each other paraphraser on
    the same original document (item) and round, and against that document's original text (T0).

    d_paired = mean over documents of (x_class - x_vs) / SD, with SD the feature's SD over all rewrites of the same
    dataset and round. Standardising within dataset keeps between-dataset level differences out of the scale; the
    pooled d is the document-weighted mean of the per-dataset d's. 95% CI of the pooled d: article-cluster bootstrap,
    one set of resampled articles shared by every comparison, feature and round. Per-dataset rows carry d without a CI.
    A cell where the feature is missing (MATTR of a 1-word text) or constant within the dataset and round is skipped."""
    from scipy import sparse
    items = np.array(sorted(pool.item_id.unique()))
    im = pool.drop_duplicates("item_id").set_index("item_id").loc[items, ["dataset", "article_id"]]
    art, a_idx = np.unique(im.article_id.astype(str).to_numpy(), return_inverse=True)
    dsets, d_idx = np.unique(im.dataset.astype(str).to_numpy(), return_inverse=True)
    n = len(items)
    MA = sparse.csr_matrix((np.ones(n), (a_idx, np.arange(n))), shape=(len(art), n))
    MD = sparse.csr_matrix((np.ones(n), (d_idx, np.arange(n))), shape=(len(dsets), n))
    W = np.random.default_rng([seed, 5]).multinomial(len(art), np.full(len(art), 1 / len(art)),
                                                     size=n_boot).astype(float)
    X0 = t0.set_index("item_id").loc[items, cols].to_numpy(float)
    assert len(X0) == n, "every document needs its original"

    def means(X):                                                 # raw means, pooled and per dataset
        ok = ~np.isnan(X)
        Xz = np.where(ok, X, 0.0)
        return Xz.sum(0) / ok.sum(0), (MD @ Xz) / (MD @ ok.astype(float))

    blocks = []
    for s in STAGES:
        ps = pool[pool.stage == s]
        sd = ps.groupby("dataset")[cols].std().loc[dsets].to_numpy(float)          # [dataset, feature]
        sd[~(sd > 0)] = np.nan
        X = {p: ps[ps.rewriter == p].set_index("item_id").loc[items, cols].to_numpy(float) for p in PARAPHRASERS}
        X["original"] = X0
        M = {g: means(X[g]) for g in VS}
        for i, p in enumerate(PARAPHRASERS):
            for v in VS[i + 1:]:
                Dz = (X[p] - X[v]) / sd[d_idx]
                ok = ~np.isnan(Dz)
                Dz0, okf = np.where(ok, Dz, 0.0), ok.astype(float)
                S, N = MA @ Dz0, MA @ okf                                            # per-article sums [A, F]
                with np.errstate(invalid="ignore", divide="ignore"):
                    b = (W @ S) / (W @ N)                                            # [n_boot, F]
                    dd = (MD @ Dz0) / (MD @ okf)                                     # [dataset, F]
                lo, hi = np.nanpercentile(b, [2.5, 97.5], axis=0)
                d_all = S.sum(0) / N.sum(0)
                npos, nneg = (dd > 0).sum(0), (dd < 0).sum(0)
                pairs = [(p, v, 1.0)] + ([(v, p, -1.0)] if v != "original" else [])
                for c_, v_, sg in pairs:
                    flip = sg < 0
                    blocks.append(pd.DataFrame({
                        "dataset": "all", "stage": s, "class": c_, "vs": v_, "feature": cols,
                        "mean_class": M[c_][0], "mean_vs": M[v_][0], "d_paired": sg * d_all,
                        "d_ci_low": -hi if flip else lo, "d_ci_high": -lo if flip else hi,
                        "n_datasets_pos": nneg if flip else npos, "n_datasets_neg": npos if flip else nneg,
                        "n_datasets": len(dsets), "n_documents": N.sum(0).astype(int)}))
                    for di, d in enumerate(dsets):
                        blocks.append(pd.DataFrame({
                            "dataset": d, "stage": s, "class": c_, "vs": v_, "feature": cols,
                            "mean_class": M[c_][1][di], "mean_vs": M[v_][1][di], "d_paired": sg * dd[di],
                            "d_ci_low": np.nan, "d_ci_high": np.nan, "n_datasets_pos": np.nan,
                            "n_datasets_neg": np.nan, "n_datasets": 1,
                            "n_documents": np.asarray(MD @ okf)[di].astype(int)}))
    return pd.DataFrame(pd.concat(blocks, ignore_index=True))


def pairwise_checks(pw, pool, t0, cols):
    """Recompute two pooled paired d's directly from the texts (pandas merge on the document), as internal checks."""
    out = []
    rng = np.random.default_rng(11)
    for v in ("dipper", "original"):
        f = cols[int(rng.integers(len(cols)))]
        s = "T3"
        a = pool[(pool.stage == s) & (pool.rewriter == "chatgpt")][["item_id", "dataset", f]]
        b = (pool[(pool.stage == s) & (pool.rewriter == v)] if v != "original" else t0)[["item_id", f]]
        j = a.merge(b, on="item_id", suffixes=("_a", "_b"), validate="1:1")
        sd = pool[pool.stage == s].groupby("dataset")[f].std()
        z = (j[f"{f}_a"] - j[f"{f}_b"]) / j.dataset.map(sd).where(lambda x: x > 0)
        got = pw[(pw.dataset == "all") & (pw.stage == s) & (pw["class"] == "chatgpt") & (pw.vs == v)
                 & (pw.feature == f)].d_paired.iloc[0]
        out.append({"check": f"paired d recomputed from the texts, chatgpt vs {v}, {f}, {s}",
                    "value": float(got), "expected": float(z.mean())})
    return pd.DataFrame(out)


def compare_groups(A, s, p, f, direction, need, min_d=MIN_D):
    """Status of feature f for paraphraser p at round s against each comparison group, in the given direction:
    'separates' (pooled paired d in that direction, |d| >= min_d, 95% CI excludes 0, same sign in >= need datasets),
    'opposite' (the same in the other direction) or 'unclear'."""
    st, dv = {}, {}
    for v in VS:
        if v == p:
            continue
        r = A.loc[(s, p, v, f)]
        x, lo, hi = direction * r.d_paired, direction * r.d_ci_low, direction * r.d_ci_high
        agree, against = (r.n_datasets_pos, r.n_datasets_neg) if direction > 0 else (r.n_datasets_neg, r.n_datasets_pos)
        st[v] = ("separates" if x >= min_d and min(lo, hi) > 0 and agree >= need else
                 "opposite" if x <= -min_d and max(lo, hi) < 0 and against >= need else "unclear")
        dv[v] = r
    return st, dv


def classify(st, p, dv=None, min_d=MIN_D):
    """Verdict from the three paraphraser comparisons; the originals are described separately (relation):
    'moves away from its originals' (paired d vs its own originals passes in the same direction), 'between its
    originals and the others' (the opposite: the others change the feature further, this paraphraser changes it
    less), 'close to its originals' (|d| < min_d) or 'inconsistent vs its originals'."""
    others = [q for q in PARAPHRASERS if q != p]
    sep = [q for q in others if st[q] == "separates"]
    opp = [q for q in others if st[q] == "opposite"]
    verdict = ("distinctive" if len(sep) == len(others) else
               "partly distinctive" if sep and not opp else
               "intermediate" if sep and opp else
               "conditional only (paired differences point the other way)" if opp else
               "conditional only (no clear paired difference)")
    small = dv is not None and abs(dv["original"].d_paired) < min_d
    relation = {"separates": "moves away from its originals",
                "opposite": "between its originals and the others (changes them less)",
                "unclear": "close to its originals" if small else "inconsistent vs its originals"}[st["original"]]
    return verdict, relation, sep, opp


def wide(row, st, dv, prefix=""):
    for v, r in dv.items():
        k = SHORT[v]
        row[f"{prefix}d_vs_{k}"], row[f"{prefix}d_vs_{k}_ci_low"] = r.d_paired, r.d_ci_low
        row[f"{prefix}d_vs_{k}_ci_high"], row[f"{prefix}status_vs_{k}"] = r.d_ci_high, st[v]
        row[f"{prefix}mean_{k}"] = r.mean_vs
    return row


def patterns(coefs, dist, pw, n_datasets, top=8, min_d=MIN_D):
    """The classifier's top coefficients per paraphraser (sign-consistent in >= 6 of 7 datasets), each checked against
    the paired feature differences at T3 (and T1) with compare_groups/classify. The v1 check (paraphraser vs the mean
    of the other three) is kept as verdict_v1 for comparison: one extreme paraphraser could make the others look
    distinctive under it."""
    need = int(np.ceil(0.85 * n_datasets))                           # 6 of 7 datasets
    a = coefs[coefs.dataset == "all"]
    A = pw[pw.dataset == "all"].set_index(["stage", "class", "vs", "feature"]).sort_index()
    d3 = dist[dist.stage == "T3"]
    agree = (d3[d3.dataset != "all"].merge(coefs[coefs.dataset != "all"][["dataset", "class", "feature", "coef_mean"]],
                                           on=["dataset", "class", "feature"])
             .assign(ok=lambda x: np.sign(x.d_vs_mean_of_others) == np.sign(x.coef_mean))
             .groupby(["class", "feature"]).ok.sum())
    rows = []
    for p in PARAPHRASERS:
        cand = a[(a["class"] == p) & (a.sign_consistency >= need)]
        cand = cand.reindex(cand.coef_mean.abs().sort_values(ascending=False).index).head(top)
        for _, c in cand.iterrows():
            s = float(np.sign(c.coef_mean))
            v1 = d3[(d3.dataset == "all") & (d3["class"] == p) & (d3.feature == c.feature)].iloc[0]
            n_ag = int(agree.get((p, c.feature), 0))
            same = np.sign(v1.d_vs_mean_of_others) == s
            verdict_v1 = ("verified" if same and abs(v1.d_vs_mean_of_others) >= min_d and n_ag >= need else
                          "weak marginal difference" if same else "conditional only (sign differs from marginal)")
            st3, dv3 = compare_groups(A, "T3", p, c.feature, s, need, min_d)
            st1, _ = compare_groups(A, "T1", p, c.feature, s, need, min_d)
            verdict, relation, sep, opp = classify(st3, p, dv3, min_d)
            name, unit = feature_name(c.feature)
            row = {"class": p, "feature": c.feature, "name": name, "unit": unit, "family": family(c.feature),
                   "coef_mean": c.coef_mean, "sign_consistency": int(c.sign_consistency), "n_datasets": n_datasets,
                   "direction": "higher" if s > 0 else "lower", "verdict": verdict, "relation_to_original": relation,
                   "separates_from": ", ".join(LABEL[q] for q in sep), "opposite_to": ", ".join(LABEL[q] for q in opp),
                   "verdict_T1": classify(st1, p)[0], "mean_class_T3": dv3["original"].mean_class}
            row = wide(row, st3, dv3)
            row.update({"d_vs_mean_of_others_T3_v1": v1.d_vs_mean_of_others, "verdict_v1": verdict_v1})
            rows.append(row)
    return pd.DataFrame(rows)


def fingerprints(pw, cols, n_datasets, min_d=MIN_D):
    """Descriptive scan, independent of the classifier: for every paraphraser and feature at T3, the direction in which
    it differs from the other three (sign of the summed paired d), the smallest separation over the three
    (min_separation = min over the others of direction x d) and the verdict. 'distinctive' = separates from each of
    the three individually (paired, |d| >= min_d, CI excludes 0, >= 6 of 7 datasets)."""
    need = int(np.ceil(0.85 * n_datasets))
    A = pw[pw.dataset == "all"].set_index(["stage", "class", "vs", "feature"]).sort_index()
    rows = []
    for p in PARAPHRASERS:
        others = [q for q in PARAPHRASERS if q != p]
        for f in cols:
            ds = [A.loc[("T3", p, q, f)].d_paired for q in others]
            if np.isnan(ds).any():
                continue
            s = float(np.sign(np.sum(ds))) or 1.0
            st3, dv3 = compare_groups(A, "T3", p, f, s, need, min_d)
            st1, _ = compare_groups(A, "T1", p, f, s, need, min_d)
            verdict, relation, sep, opp = classify(st3, p, dv3, min_d)
            name, unit = feature_name(f)
            row = {"class": p, "feature": f, "name": name, "unit": unit, "family": family(f),
                   "direction": "higher" if s > 0 else "lower", "min_separation": float(min(s * x for x in ds)),
                   "verdict": verdict, "distinctive_T1": classify(st1, p)[0] == "distinctive",
                   "relation_to_original": relation, "mean_class_T3": dv3["original"].mean_class}
            rows.append(wide(row, st3, dv3))
    out = pd.DataFrame(rows)
    out["distinctive"] = out.verdict == "distinctive"
    return out.sort_values(["class", "distinctive", "min_separation"], ascending=[True, False, False],
                           key=lambda c: c.map({p: i for i, p in enumerate(PARAPHRASERS)}) if c.name == "class" else c)


# -- figures (house style of the RQ3 notebook) --------------------------------------------------------------

def figures(out, sfx, length, conf, perm_tab=None, pat=None, coefs=None, fps=None):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    INK, MUTED, GRID, BLUE, ORANGE = "#0b0b0b", "#52514e", "#e6e5e1", "#257de0", "#f47230"
    DIV = LinearSegmentedColormap.from_list("div", ["#1757ac", "#84b9f3", "#efefef", "#f39b9b", "#c8292a"])
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight", "figure.facecolor": "#fcfcfb",
        "axes.facecolor": "#fcfcfb", "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "axes.titlecolor": INK,
        "axes.titlesize": 11, "axes.labelsize": 9, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "xtick.color": MUTED, "ytick.color": MUTED,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.frameon": False, "legend.fontsize": 8, "font.size": 9,
        "axes.axisbelow": True})
    names = [LABEL[p] for p in PARAPHRASERS]

    def err(r, key):   # whiskers from the CI; a point estimate can sit just outside a bootstrap CI
        return [np.clip(r[key] - r[f"{key}_ci_low"], 0, None), np.clip(r[f"{key}_ci_high"] - r[key], 0, None)]

    def heat(ax, M, cmap, vmin, vmax, fmt="{:.2f}", signed=False, aspect="equal"):
        ax.imshow(M, cmap=cmap, vmin=vmin, vmax=vmax, aspect=aspect)
        ax.grid(False)
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                v = M[i, j]
                dark = (abs(v) / max(abs(vmin), abs(vmax))) > 0.6
                ax.text(j, i, (f"{v:+.2f}" if signed else fmt.format(v)), ha="center", va="center", fontsize=8,
                        color="white" if dark else INK)

    # round gain, all datasets pooled: raw vs length-matched (chance-corrected), and relative error reduction
    a = length[length.dataset == "all"].set_index("model").reindex(MODELS)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.4), gridspec_kw={"width_ratios": [1.35, 1]})
    y = np.arange(len(MODELS))[::-1]
    for off, col, key, lab in [(0.13, BLUE, "gain_corrected", "T3 - T1 gain"),
                               (-0.13, ORANGE, "matched_gain_corrected", "length-matched (sensitivity analysis)")]:
        rows = a if key == "gain_corrected" else a.drop(index="length_only")
        yy = y[[MODELS.index(m) for m in rows.index]] + off
        ax1.errorbar(rows[key], yy, xerr=err(rows, key),
                     fmt="o", ms=5, color=col, ecolor=col, elinewidth=1.2, capsize=0, label=lab)
        for xv, yv in zip(rows[key], yy):
            ax1.annotate(f"{xv:+.3f}", (xv, yv), xytext=(0, 4 if off > 0 else -4), textcoords="offset points",
                         ha="center", va="bottom" if off > 0 else "top", fontsize=7, color=INK)
    ax1.axvline(0, color=MUTED, lw=0.8)
    ax1.set_yticks(y, [MODEL_NAME[m] for m in MODELS]); ax1.grid(axis="y", visible=False)
    ax1.set_xlabel("change in chance-corrected macro-F1, T1 to T3")
    ax1.set_title("Round effect, raw and length-matched (sensitivity)", loc="left")
    ax1.legend(loc="upper left", bbox_to_anchor=(0, -0.16), ncol=2)
    ax2.errorbar(a.rer, y, xerr=err(a, "rer"), fmt="o", ms=5, color=BLUE,
                 ecolor=BLUE, elinewidth=1.2, capsize=0)
    for xv, yv in zip(a.rer, y):
        ax2.annotate(f"{xv:.0%}", (xv, yv), xytext=(0, 4), textcoords="offset points", ha="center", va="bottom",
                     fontsize=7, color=INK)
    ax2.set_yticks(y, [""] * len(y)); ax2.grid(axis="y", visible=False)
    ax2.set_xlabel("share of the T1 error removed by T3 (same on the raw and chance-corrected scale)"); ax2.set_xlim(left=min(0, float(a.rer_ci_low.min()) * 1.1))
    ax2.set_title("Relative to the remaining error", loc="left")
    fig.suptitle("Round effect against length: all 7 datasets pooled, 95% paired article bootstrap",
                 x=0.01, ha="left", fontsize=12, color=INK, y=1.04)
    fig.savefig(out / f"full_ext_round_gain{sfx}.png"); plt.close(fig)

    # per dataset, char n-grams and stylometric
    ds = sorted(set(length.dataset) - {"all"}) + ["all"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    yd = np.arange(len(ds))[::-1]
    for ax, m in zip(axes, ["tfidf_char", "stylometric"]):
        r = length[length.model == m].set_index("dataset").reindex(ds)
        for off, col, key, lab in [(0.13, BLUE, "gain_corrected", "T3 - T1 gain"),
                                   (-0.13, ORANGE, "matched_gain_corrected", "length-matched (sensitivity analysis)")]:
            ax.errorbar(r[key], yd + off, xerr=err(r, key), fmt="o",
                        ms=4, color=col, ecolor=col, elinewidth=1.1, capsize=0, label=lab)
        ax.axvline(0, color=MUTED, lw=0.8); ax.grid(axis="y", visible=False)
        ax.set_yticks(yd, ds); ax.set_title(MODEL_NAME[m], loc="left")
        ax.set_xlabel("change in chance-corrected macro-F1, T1 to T3")
    axes[0].legend(loc="upper left", bbox_to_anchor=(0, -0.14), ncol=2)
    fig.suptitle("Round effect per dataset (95% paired article bootstrap)", x=0.01, ha="left", fontsize=12,
                 color=INK, y=1.03)
    fig.tight_layout(); fig.savefig(out / f"full_ext_round_gain_by_dataset{sfx}.png"); plt.close(fig)

    # confusion at T3 and its change from T1, all datasets pooled
    def cm(m, s):
        c = conf[(conf.dataset == "all") & (conf.model == m) & (conf.stage == s)]
        return c.pivot(index="true", columns="predicted", values="share").reindex(index=PARAPHRASERS,
                                                                                  columns=PARAPHRASERS).to_numpy()
    show = ["tfidf_char", "tfidf_word", "stylometric", "length_only"]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.5))
    for ax, m in zip(axes, show):
        heat(ax, cm(m, "T3"), "Blues", 0, 1)
        ax.set_xticks(range(L), names, rotation=20); ax.set_yticks(range(L), names if ax is axes[0] else [""] * L)
        ax.set_title(MODEL_NAME[m], loc="left"); ax.set_xlabel("predicted")
    axes[0].set_ylabel("true paraphraser")
    fig.suptitle("Who is mistaken for whom at T3? Share of each true paraphraser's texts per predicted label "
                 "(rows sum to 1; diagonal = recall), all 7 datasets pooled", x=0.01, ha="left",
                 fontsize=12, color=INK, y=1.03)
    fig.tight_layout(); fig.savefig(out / f"full_ext_confusion_T3{sfx}.png"); plt.close(fig)
    show = ["tfidf_char", "stylometric", "length_only"]
    diffs = [cm(m, "T3") - cm(m, "T1") for m in show]
    lim = max(0.05, float(np.nanmax(np.abs(diffs))))
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.5))
    for ax, m, dm in zip(axes, show, diffs):
        heat(ax, dm, DIV.reversed(), -lim, lim, signed=True)
        ax.set_xticks(range(L), names, rotation=20); ax.set_yticks(range(L), names if ax is axes[0] else [""] * L)
        ax.set_title(MODEL_NAME[m], loc="left"); ax.set_xlabel("predicted")
    axes[0].set_ylabel("true paraphraser")
    fig.suptitle("Change in row shares from T1 to T3, in shares of the true paraphraser's texts "
                 "(blue: more often, red: less often; diagonal = change in recall)", x=0.01, ha="left",
                 fontsize=12, color=INK, y=1.03)
    fig.tight_layout(); fig.savefig(out / f"full_ext_confusion_change{sfx}.png"); plt.close(fig)

    if perm_tab is None:
        return
    # permutation importance per family: macro-F1 drop, and recall drop per paraphraser
    pa = perm_tab[(perm_tab.dataset == "all") & (perm_tab.stage == "T1-T3")]
    f1d = pa[pa.metric == "macro_f1"].sort_values("drop_mean")
    fams = list(f1d.family)
    rec = (pa[pa.metric.str.startswith("recall_")].assign(cls=lambda x: x.metric.str[7:])
           .pivot(index="family", columns="cls", values="drop_mean").reindex(index=fams[::-1], columns=PARAPHRASERS))
    perd = (perm_tab[(perm_tab.dataset != "all") & (perm_tab.stage == "T1-T3") & (perm_tab.metric == "macro_f1")]
            .groupby("family").drop_mean.agg(["min", "max"]).reindex(fams))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={"width_ratios": [1.25, 1]})
    yy = np.arange(len(fams))
    ax1.barh(yy, f1d.drop_mean, height=0.55, color=BLUE)
    ax1.hlines(yy, perd["min"], perd["max"], color=MUTED, lw=1.2, label="range over the 7 datasets")
    for xv, yv, n, hi in zip(f1d.drop_mean, yy, f1d.n_features, perd["max"]):
        ax1.annotate(f"{xv:.3f}  ({n} features)", (max(xv, hi, 0), yv), xytext=(5, 0), textcoords="offset points",
                     va="center", fontsize=7, color=INK)
    ax1.set_xlim(right=float(max(perd["max"].max(), f1d.drop_mean.max())) * 1.35)
    ax1.set_yticks(yy, fams); ax1.grid(axis="y", visible=False); ax1.axvline(0, color=MUTED, lw=0.8)
    ax1.set_xlabel("drop in raw macro-F1 when the family is permuted in the held-out fold")
    ax1.set_title("Which feature families does the classifier need?", loc="left")
    ax1.legend(loc="upper left", bbox_to_anchor=(0, -0.13))
    lim = max(0.02, float(np.nanmax(np.abs(rec.to_numpy()))))
    heat(ax2, rec.to_numpy(), DIV.reversed(), -lim, lim, signed=True, aspect="auto")   # rows = bars, top down
    ax2.set_xticks(range(L), names, rotation=20); ax2.set_yticks(range(len(fams)), [""] * len(fams))
    ax2.set_title("Drop in each paraphraser's recall (raw)", loc="left")
    fig.suptitle("Stylometric classifier: held-out permutation importance, all 7 datasets pooled (T1-T3)", x=0.01,
                 ha="left", fontsize=12, color=INK, y=1.03)
    fig.tight_layout(); fig.savefig(out / f"full_ext_permutation_importance{sfx}.png"); plt.close(fig)

    # top standardised coefficients per paraphraser (the candidates in pat), tagged with the paired-check verdict
    a = coefs[coefs.dataset == "all"].set_index(["class", "feature"])
    need = int(np.ceil(0.85 * int(a.n_datasets.max())))
    TAG = {"distinctive": "distinctive", "partly distinctive": "partly", "intermediate": "intermediate"}
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 7.5))
    for ax, p in zip(axes.ravel(), PARAPHRASERS):
        c = pat[pat["class"] == p].iloc[::-1]
        rng_ = a.loc[[(p, f) for f in c.feature]]
        yy = np.arange(len(c))
        ax.barh(yy, c.coef_mean, height=0.55, color=BLUE)
        ax.hlines(yy, rng_.coef_min, rng_.coef_max, color=MUTED, lw=1.1)
        ax.axvline(0, color=MUTED, lw=0.8); ax.grid(axis="y", visible=False)
        tags = [TAG.get(v, "conditional") + (f" (vs {sf})" if v == "partly distinctive" else "")
                for v, sf in zip(c.verdict, c.separates_from)]
        ax.set_yticks(yy, [f"{n}  ·  {t}" for n, t in zip(c.name, tags)], fontsize=7)
        ax.set_title(f"{LABEL[p]}: pushes towards (+) or away (-)", loc="left", fontsize=10)
    for ax in axes[1]:
        ax.set_xlabel("standardised LR coefficient (per SD), mean over datasets; line = dataset range")
    fig.suptitle(f"Stylometric classifier: largest coefficients consistent in >= {need} datasets, tagged with the "
                 "paired check at T3 (predictive associations, not causes)", x=0.01, ha="left", fontsize=12,
                 color=INK, y=1.01)
    fig.tight_layout(); fig.savefig(out / f"full_ext_coefficients{sfx}.png"); plt.close(fig)

    # paired fingerprints (descriptive, classifier-free): per paraphraser, the features that separate it most from
    # the weakest-separated other paraphraser, with the paired d against each other paraphraser and the originals
    if fps is None:
        return
    PCOL = {"chatgpt": "#14b392", "palm": "#3d8fef", "dipper": "#e8742c", "pegasus(full)": "#d65ac0"}
    PMARK = {"chatgpt": "o", "palm": "s", "dipper": "^", "pegasus(full)": "D"}
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8))
    lim = 0
    for ax, p in zip(axes.ravel(), PARAPHRASERS):
        top = fps[fps["class"] == p].sort_values("min_separation", ascending=False).head(6).iloc[::-1]
        yy = np.arange(len(top))
        ax.axvline(0, color=MUTED, lw=0.8)
        for xv in (-MIN_D, MIN_D):
            ax.axvline(xv, color=MUTED, lw=0.6, ls=(0, (3, 3)))
        for v in VS:
            if v == p:
                continue
            x = top[f"d_vs_{SHORT[v]}"].to_numpy()
            lim = max(lim, float(np.nanmax(np.abs(x))))
            if v == "original":
                ax.scatter(x, yy, s=46, facecolors="none", edgecolors=MUTED, linewidths=1.3, zorder=3,
                           label="vs its originals (T0)")
            else:
                ax.scatter(x, yy, s=40, color=PCOL[v], marker=PMARK[v], edgecolors="#fcfcfb", linewidths=1.2,
                           zorder=4, label=f"vs {LABEL[v]}")
        ax.set_yticks(yy, [f"{n} ({d})  ·  {'distinctive' if dst else 'not distinctive'}"
                           for n, d, dst in zip(top.name, top.direction, top.distinctive)], fontsize=7)
        ax.grid(axis="y", visible=False)
        ax.set_title(f"{LABEL[p]}: largest paired differences at T3", loc="left", fontsize=10)
    for ax in axes.ravel():
        ax.set_xlim(-lim * 1.12, lim * 1.12)
    fig.supxlabel("paired effect size d at T3 = mean over the same original documents of (this paraphraser - "
                  "comparison) / SD of the feature over all rewrites of the dataset and round", fontsize=8.5,
                  color=MUTED, y=0.02)
    from matplotlib.lines import Line2D
    h, l_ = axes[0, 0].get_legend_handles_labels()
    h2, l2 = axes[0, 1].get_legend_handles_labels()
    keep = dict(zip(l_ + l2, h + h2))
    keep["|d| = 0.2 (smallest difference counted)"] = Line2D([], [], color=MUTED, lw=0.8, ls=(0, (3, 3)))
    order = [f"vs {LABEL[q]}" for q in PARAPHRASERS] + ["vs its originals (T0)", "|d| = 0.2 (smallest difference counted)"]
    fig.legend([keep[k] for k in order], order, loc="lower left", ncol=6, bbox_to_anchor=(0.01, -0.03))
    fig.suptitle("Paraphraser fingerprints, paired comparisons (descriptive, no classifier): 'distinctive' = "
                 "separates from each other paraphraser individually", x=0.01, ha="left", fontsize=12, color=INK,
                 y=1.01)
    fig.tight_layout(); fig.savefig(out / f"full_ext_fingerprints{sfx}.png"); plt.close(fig)


# -- summary --------------------------------------------------------------------------------------------------

def fmt_val(v, unit):
    return f"{100 * v:.2f}" if unit else f"{v:.3g}"


def _means(r, p):
    """'ChatGPT 5.17, PaLM 4.61, ... originals 4.62 per 100 tokens' at T3 (raw feature means, pooled)."""
    vals = [f"{LABEL[p]} {fmt_val(r['mean_class_T3'], r.unit)}"] + \
        [f"{VS_LABEL[v]} {fmt_val(r[f'mean_{SHORT[v]}'], r.unit)}" for v in VS if v != p]
    return "T3 means " + ", ".join(vals) + (f" {r.unit}" if r.unit else "")


def _ds(r, p):
    return "; ".join(f"vs {VS_LABEL[v]} {r[f'd_vs_{SHORT[v]}']:+.2f} [{r[f'd_vs_{SHORT[v]}_ci_low']:+.2f}, "
                     f"{r[f'd_vs_{SHORT[v]}_ci_high']:+.2f}]" for v in VS if v != p)


def summary(out, sfx, repro, checks, rounds, length, conf, imp_check=None, perm_tab=None, pat=None, forced=False,
            label="Sam's cached predictions (5 folds x 1 repeat)", tols=(None, 0.0), fps=None):
    L_ = []
    w = L_.append
    w(f"# RQ3 full corpus: extended analysis{' (SMOKE TEST: tiny sample, numbers meaningless)' if sfx else ''}\n")
    w(f"Generated by `experiments/rq3_fingerprints/rq3_full_extended.py` from {label}. "
      "All CIs: 95% article-cluster bootstrap, the same resampled articles for every compared quantity.\n")
    w("## Checks\n")
    exact, ok = (repro.status == "match").all(), repro.status.isin(["match", "close"]).all()
    worst = repro.loc[repro.max_abs_diff.idxmax()]
    verdict = ("all match exactly" if exact else
               f"replicated within the declared tolerance: counts identical, every other number within "
               f"{tols[0]:g} + {tols[1]:g} x |Sam's value| (largest absolute difference {worst.max_abs_diff:.2g}, "
               f"{worst.table}.{worst.max_diff_column})" if ok else "MISMATCH")
    w(f"- Reproduction of Sam's published tables: **{verdict}** "
      f"({', '.join(f'{r.table}: {r.status}' for r in repro.itertuples())})"
      + (" - run with --force, results NOT verified" if forced and not ok else ""))
    w(f"- Internal checks: {int((np.abs(checks.value - checks.expected) < 1e-9).sum())} of {len(checks)} exact")
    if imp_check is not None:
        w(f"- Refit stylometric fold models reproduce the held-out predictions they are checked against: "
          f"{imp_check['value']:.4%} of {imp_check['n']:,} texts")
    w("\n## Measures (the scale of every number below)\n")
    w("- **Raw macro-F1**: mean of the four per-paraphraser F1 scores. With 4 balanced classes, chance = 0.25.")
    w("- **Chance-corrected macro-F1** = (raw - 0.25) / 0.75: 0 = chance, 1 = perfect. A difference on this scale is "
      "the raw difference / 0.75.")
    w("- **Recall** of a paraphraser: share of its texts given its label (raw; chance 0.25). **Per-class F1**: raw.")
    w("- **Row share** (confusion): share of a true paraphraser's texts given each label; the diagonal is recall.")
    w("- **Share of T1 error removed** = (F1_T3 - F1_T1) / (1 - F1_T1); the same on the raw and the chance-corrected "
      "scale.")
    w("- **Paired d** (fingerprints): mean over the same original documents of (paraphraser - comparison group) / SD "
      "of the feature over all rewrites of that dataset and round. A standardised mean difference (effect size), not "
      "a test statistic; |d| >= 0.2 is the smallest difference counted. CI: 95% article-cluster bootstrap.")
    w("- **Permutation importance**: drop in raw macro-F1 (or raw recall) of the refit stylometric model on its "
      "held-out fold when one feature family is shuffled jointly across that fold's texts (mean of the shuffles).")
    w("- **Standardised coefficient**: multinomial logistic-regression weight of a class on the standardised feature, "
      "conditional on the other 186 features.")
    a = rounds[(rounds.dataset == "all") & (rounds.comparison == "T3-T1")]
    w("\n## 1. Round effect, T3 - T1 (all datasets pooled)\n")
    w("| Model | raw macro-F1 T1 | raw macro-F1 T3 | chance-corrected T1 | chance-corrected T3 | "
      "chance-corrected T3 - T1 [95% CI] |\n|---|---|---|---|---|---|")
    for m in MODELS:
        r = a[(a.model == m) & (a.metric == "macro_f1_corrected")].iloc[0]
        rr = a[(a.model == m) & (a.metric == "macro_f1")].iloc[0]
        w(f"| {MODEL_NAME[m]} | {rr.value_a:.3f} | {rr.value_b:.3f} | {r.value_a:.3f} | {r.value_b:.3f} | "
          f"{r.delta:+.3f} [{r.delta_ci_low:+.3f}, {r.delta_ci_high:+.3f}] |")
    per_ds = rounds[(rounds.dataset != "all") & (rounds.comparison == "T3-T1") & (rounds.metric == "macro_f1")]
    pos = per_ds.groupby("model").apply(lambda x: int((x.delta_ci_low > 0).sum()), include_groups=False)
    w("\nDatasets whose T3 - T1 CI excludes 0 (of 7): " + ", ".join(f"{MODEL_NAME[m]} {pos.get(m, 0)}" for m in MODELS))
    rc = a[a.metric.str.startswith("recall_") & a.model.isin(["tfidf_char", "stylometric", "length_only"])]
    w("\nRecall per paraphraser, T1 -> T3 (raw recall; change with 95% CI):\n")
    w("| Paraphraser | " + " | ".join(MODEL_NAME[m] for m in ["tfidf_char", "stylometric", "length_only"])
      + " |\n|---|---|---|---|")
    for p in PARAPHRASERS:
        cells = []
        for m in ["tfidf_char", "stylometric", "length_only"]:
            r = rc[(rc.model == m) & (rc.metric == f"recall_{p}")].iloc[0]
            cells.append(f"{r.value_a:.3f} -> {r.value_b:.3f} ({r.delta:+.3f} [{r.delta_ci_low:+.3f}, "
                         f"{r.delta_ci_high:+.3f}])")
        w(f"| {LABEL[p]} | " + " | ".join(cells) + " |")
    la = length[length.dataset == "all"].set_index("model")
    w("\n## 2. Against the length-only baseline (chance-corrected macro-F1, all datasets pooled)\n")
    w("| Model | gain T3 - T1 | gain minus length-only gain (difference in differences) [95% CI] | "
      "share of T1 error removed [95% CI] | length-matched gain, sensitivity analysis [95% CI] |\n|---|---|---|---|---|")
    for m in MODELS:
        r = la.loc[m]
        w(f"| {MODEL_NAME[m]} | {r.gain_corrected:+.3f} | {r.did_corrected:+.3f} [{r.did_corrected_ci_low:+.3f}, "
          f"{r.did_corrected_ci_high:+.3f}] | {r.rer:.0%} [{r.rer_ci_low:.0%}, {r.rer_ci_high:.0%}] | "
          f"{r.matched_gain_corrected:+.3f} [{r.matched_gain_corrected_ci_low:+.3f}, "
          f"{r.matched_gain_corrected_ci_high:+.3f}] |")
    ld = length[(length.dataset != "all") & (length.model != "length_only")]
    w("\nPer dataset (of 7), content models: difference in differences CI below 0 / spanning 0 / above 0; share of "
      "error removed larger than length-only's (CI above 0); length-matched gain CI above 0:\n")
    for m in TEXT_MODELS:
        g = ld[ld.model == m]
        w(f"- {MODEL_NAME[m]}: {int((g.did_ci_high < 0).sum())} / "
          f"{int(((g.did_ci_low <= 0) & (g.did_ci_high >= 0)).sum())} / {int((g.did_ci_low > 0).sum())}; "
          f"{int((g.rer_diff_ci_low > 0).sum())}; {int((g.matched_gain_ci_low > 0).sum())}")
    w("\nThe length-only classifier uses 4 features: log word count, log sentence count, mean sentence length and mean "
      "word length. The length-matched column is a sensitivity analysis: within each true paraphraser, T3 texts are "
      "reweighted so that the length-only classifier's predictions are distributed as at T1 (its own gain is then 0 by "
      "construction; the weights are re-estimated in every bootstrap replicate). It matches on that classifier's "
      "decision, not on document length; it cannot show that the fingerprint is length-independent, only how much of "
      "the gain survives this one adjustment. Largest share of T1 mass with no T3 text to reweight: "
      f"{la.matched_unmatched_mass.max():.3%}.")
    w("\n## 3. Confusion at T3 (row shares, all datasets pooled): largest confusion per model\n")
    c3 = conf[(conf.dataset == "all") & (conf.stage == "T3") & (conf.true != conf.predicted)]
    for m in MODELS:
        r = c3[c3.model == m].sort_values("share").iloc[-1]
        w(f"- {MODEL_NAME[m]}: {LABEL[r.true]} labelled {LABEL[r.predicted]}: {r.share:.1%} "
          f"[{r.share_ci_low:.1%}, {r.share_ci_high:.1%}] of {LABEL[r.true]}'s T3 texts")
    if perm_tab is not None:
        w("\n## 4. Stylometric feature importance (permutation, raw macro-F1)\n")
        pa = perm_tab[(perm_tab.dataset == "all") & (perm_tab.stage == "T1-T3") & (perm_tab.metric == "macro_f1")] \
            .sort_values("drop_mean", ascending=False)
        w("Drop in raw macro-F1 on the held-out folds when the family is shuffled, T1-T3 pooled (baseline raw macro-F1 "
          f"{pa.baseline.iloc[0]:.3f}): " + "; ".join(f"{r.family} {r.drop_mean:.3f}" for r in pa.itertuples()))
        w("\n## 5. The classifier's largest coefficients, checked with paired comparisons\n")
        w("Verdicts at T3 (paired d against each other paraphraser on the same documents; the originals are reported "
          "separately): **distinctive** = separates from each of the other three (|d| >= 0.2 in the coefficient's "
          "direction, 95% CI excludes 0, same sign in >= 6 of 7 datasets); **partly distinctive** = separates from some, "
          "contradicted by none (the feature is shared with the rest); **intermediate** = separates from some, the "
          "opposite against others; **conditional only** = no paired difference supports the coefficient's direction "
          "(the classifier uses it only together with the other features). Coefficients are predictive associations, "
          "not causes.\n")
        for p in PARAPHRASERS:
            rec = perm_tab[(perm_tab.dataset == "all") & (perm_tab.stage == "T1-T3")
                           & (perm_tab.metric == f"recall_{p}")].sort_values("drop_mean", ascending=False)
            w(f"**{LABEL[p]}** (families whose shuffling lowers its raw recall most: "
              + ", ".join(f"{r.family} {r.drop_mean:.3f}" for r in rec.head(3).itertuples()) + ")")
            for _, r in pat[pat["class"] == p].iterrows():
                extra = (f" vs {r.separates_from}" if r.verdict.startswith(("partly", "intermediate")) else "") + \
                        (f"; opposite to {r.opposite_to}" if r.opposite_to else "")
                w(f"- [{r.verdict}{extra}; {r.relation_to_original}] {r.direction} {r['name']}: "
                  f"{_means(r, p)}. Paired d {_ds(r, p)}. Coefficient {r.coef_mean:+.2f} (same sign in "
                  f"{r.sign_consistency}/{r.n_datasets} datasets). At T1: {r.verdict_T1}. v1 check: {r.verdict_v1}.")
            w("")
    if fps is not None:
        w("\n## 6. Distinctive features without the classifier (paired scan of all 187 features at T3)\n")
        w("min separation = the smallest |paired d| against the other three paraphrasers in the common direction; a "
          "feature is distinctive when every one of the three comparisons passes (see section 5).\n")
        for p in PARAPHRASERS:
            g = fps[fps["class"] == p]
            dd = g[g.distinctive]
            fam = dd.family.value_counts()
            w(f"**{LABEL[p]}**: {len(dd)} distinctive features at T3 ({int(g.distinctive_T1.sum())} at T1)"
              + (": " + ", ".join(f"{k} {v}" for k, v in fam.items()) if len(dd) else "")
              + (f"; {int((dd.relation_to_original == 'moves away from its originals').sum())} of them move away "
                 "from its originals" if len(dd) else ""))
            for _, r in (dd if len(dd) else g).sort_values("min_separation", ascending=False).head(6).iterrows():
                w(f"- {'' if r.distinctive else '[not distinctive] '}{r.direction} {r['name']} "
                  f"(min separation {r.min_separation:.2f}; {r.relation_to_original}): {_means(r, p)}. "
                  f"Paired d {_ds(r, p)}.")
            w("")
        if pat is not None:
            ch = pat[(pat.verdict_v1 == "verified") & (pat.verdict != "distinctive")]
            w("\n## 7. Changes from the v1 check (paraphraser vs the mean of the other three)\n")
            w(f"{len(ch)} of {int((pat.verdict_v1 == 'verified').sum())} coefficients that v1 marked 'verified' are not "
              "distinctive under the paired check:\n")
            for _, r in ch.iterrows():
                w(f"- {LABEL[r['class']]}: {r.direction} {r['name']} -> {r.verdict}"
                  + (f" (separates only from {r.separates_from})" if r.separates_from else ""))
    (out / f"full_ext_summary{sfx}.md").write_text("\n".join(L_) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--derived", type=Path)
    ap.add_argument("--limit", type=int, help="use the smoke-test files (rq3_full_*_limitN)")
    ap.add_argument("--reference", type=Path, help="Sam's published tables (default results/rq3_fingerprints)")
    ap.add_argument("--out", type=Path, help="output folder (default results/rq3_fingerprints)")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--n-perm", type=int, default=5)
    ap.add_argument("--workers", type=int, default=max(1, min(4, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--skip", nargs="*", default=[], choices=["importance"])
    ap.add_argument("--tol", type=float, default=1e-9)
    ap.add_argument("--replication-tol", type=float,
                    help="regenerated predictions: absolute part of the 'close' tolerance (counts stay exact)")
    ap.add_argument("--replication-rtol", type=float, default=0.0,
                    help="relative part of the 'close' tolerance, times |Sam's value|")
    ap.add_argument("--label", default="Sam's cached predictions (5 folds x 1 repeat)",
                    help="where the predictions come from, for the summary")
    ap.add_argument("--force", action="store_true", help="continue even if a check fails (outputs marked)")
    a = ap.parse_args()
    cfg = load_config()
    D = a.derived or cfg["paths"]["derived"]
    REF = a.reference or cfg["paths"]["results"] / "rq3_fingerprints"
    OUT = a.out or cfg["paths"]["results"] / "rq3_fingerprints"
    OUT.mkdir(parents=True, exist_ok=True)
    sfx, SEED = (f"_limit{a.limit}" if a.limit else ""), cfg["seed"]
    t0 = time.time()

    def gate(ok, what):
        if not ok and not a.force:
            sys.exit(f"STOP: {what}. Nothing further written (use --force to override).")

    fp = load_predictions(D / f"rq3_full_predictions{sfx}.parquet")
    pf = pd.read_parquet(D / f"rq3_full_pool_features{sfx}.parquet")
    print(f"{len(fp) // 2:,} predictions, {fp[fp.dataset != 'all'].article_id.nunique():,} articles, "
          f"{fp.repeat.nunique()} repeat(s)", flush=True)
    T = sam_tables(fp, pf, a.n_boot, SEED)
    (OUT / "recomputed").mkdir(exist_ok=True)
    for name, tab in T.items():   # Sam's 7 tables recomputed from these predictions, his file names
        tab.to_csv(OUT / "recomputed" / f"{name}{sfx}.csv", index=False)
    repro = compare(T, REF, sfx, a.tol, a.replication_tol, a.replication_rtol)
    repro.to_csv(OUT / f"full_ext_reproduction{sfx}.csv", index=False)
    print("1 reproduce:\n" + repro[["table", "status", "rows", "unmatched_rows", "max_abs_diff", "max_diff_column",
                                     "tol_ratio"]].to_string(index=False), flush=True)
    gate(repro.status.isin(["match", "close"]).all(), "Sam's published tables are not reproduced")

    fm = fp[fp.experiment == "main"]
    rounds, length, conf, checks = paired_analyses(fm, a.n_boot, SEED)
    bad = checks[np.abs(checks.value - checks.expected) > 1e-9]
    print(f"2-4 paired analyses: {len(checks)} internal checks, {len(bad)} failed, {time.time() - t0:.0f}s", flush=True)
    gate(bad.empty, f"internal checks failed:\n{bad.to_string()}")
    rounds.to_csv(OUT / f"full_ext_round_effects{sfx}.csv", index=False)
    length.to_csv(OUT / f"full_ext_length_comparison{sfx}.csv", index=False)
    conf.to_csv(OUT / f"full_ext_confusion{sfx}.csv", index=False)
    per_class(fm, ["dataset", "model", "stage"], PARAPHRASERS).to_csv(OUT / f"full_ext_per_class_by_round{sfx}.csv",
                                                                       index=False)
    checks.to_csv(OUT / f"full_ext_checks{sfx}.csv", index=False)

    imp_check = perm_tab = pat = coefs = fps = None
    if "importance" not in a.skip:
        imp_check, coefs, perm_tab, dist, means, pool, t0s = importance(D, sfx, fp, a.workers, a.n_perm, SEED)
        print(f"5 importance: refit agreement {imp_check['value']:.4%} on {imp_check['n']:,} texts "
              f"(expected {imp_check['n_expected']:,}), {time.time() - t0:.0f}s", flush=True)
        gate(imp_check["value"] >= 0.999 and imp_check["n"] == imp_check["n_expected"],
             "refit stylometric models do not reproduce Sam's predictions")
        cols = style_columns(pool)
        pw = pairwise_tests(pool, t0s, cols, a.n_boot, SEED)
        pc = pairwise_checks(pw, pool, t0s, cols)
        checks = pd.concat([checks, pc], ignore_index=True)
        checks.to_csv(OUT / f"full_ext_checks{sfx}.csv", index=False)
        bad = pc[np.abs(pc.value - pc.expected) > 1e-9]
        print(f"5b paired feature comparisons: {len(pw):,} rows, {len(pc)} checks, {len(bad)} failed, "
              f"{time.time() - t0:.0f}s", flush=True)
        gate(bad.empty, f"paired-comparison checks failed:\n{bad.to_string()}")
        n_ds = int(coefs[coefs.dataset == "all"].n_datasets.max())
        pat = patterns(coefs, dist, pw, n_ds)
        fps = fingerprints(pw, cols, n_ds)
        coefs.to_csv(OUT / f"full_ext_stylometric_coefficients{sfx}.csv", index=False)
        perm_tab.to_csv(OUT / f"full_ext_permutation_importance{sfx}.csv", index=False)
        dist.to_csv(OUT / f"full_ext_feature_differences{sfx}.csv", index=False)
        pw.to_csv(OUT / f"full_ext_feature_pairwise{sfx}.csv", index=False)
        pat.to_csv(OUT / f"full_ext_feature_patterns{sfx}.csv", index=False)
        fps.to_csv(OUT / f"full_ext_fingerprints{sfx}.csv", index=False)
        pd.DataFrame([imp_check]).to_csv(OUT / f"full_ext_refit_check{sfx}.csv", index=False)
    figures(OUT, sfx, length, conf, perm_tab, pat, coefs, fps)
    summary(OUT, sfx, repro, checks, rounds, length, conf, imp_check, perm_tab, pat, a.force, a.label,
            (a.replication_tol, a.replication_rtol), fps)
    print(f"done: outputs in {OUT} (full_ext_*{sfx}), {time.time() - t0:.0f}s", flush=True)
