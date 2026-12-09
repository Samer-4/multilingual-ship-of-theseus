"""Find and record the real-text example of the RQ3 fingerprint slide: one original (T0) and its four T3 rewrites
(ChatGPT, PaLM, Dipper, Pegasus) from the Ship of Theseus corpus, chosen so that the excerpts AND the full texts follow
the verified aggregate fingerprints (data/results.json -> rq3_full.fingerprints):

  ChatGPT  longer words                     mean word length of the rewrite > the original's
  Dipper   typographic (curly) quotes       at least one of ’ “ ” in the excerpt; none in the original
  Pegasus  shorter sentences, fewer commas  more sentences and fewer commas than the original
  PaLM     no single distinctive feature    no requirement (shown as is)

Nothing is edited: an excerpt is the first whole sentences of the text (verbatim, cut at a sentence end, ellipsis
added on the slide only when the text continues). Highlight spans are character offsets into the excerpt.
Feature values use the research definitions (pilot.attribution: spaCy en_core_web_sm alpha tokens for word length,
non-punctuation tokens per spaCy sentence, punctuation characters per token).

Usage (from the repo root; research environment with pilot and spaCy; ~1 min):
  PYTHONPATH=Sam/src Sam/.venv-research/bin/python presentation/scripts/find_fingerprint_example.py [--sot DIR]
      [--research-texts PATH/rq2_full_texts.parquet] [--top 15]          # list candidates
      ... --choose DATASET SOURCE KEY                                    # write data/fingerprint_example.json
--research-texts (optional) cross-checks every chosen text against the texts the RQ3 experiment actually used.
"""
import argparse
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "presentation" / "data" / "fingerprint_example.json"
CAND = REPO / "presentation" / "data" / "fingerprint_candidates.json"
PARA = ["chatgpt", "palm", "dipper", "pegasus(full)"]
CURLY = "’“”‘"
BLOCK = re.compile(r"\b(fuck|shit|bitch|cunt|nigg|rape|porn|sex|kill|suicide|nazi|hitler)", re.I)
SENT_END = re.compile(r"(?<=[.!?])[\"”’)]?\s+(?=[A-Z0-9\"“‘(])")


def sentences(text):
    t = re.sub(r"\s+", " ", text.strip())
    out, start = [], 0
    for m in SENT_END.finditer(t):
        out.append(t[start:m.start() + len(m.group(0).rstrip())].strip())
        start = m.end()
    out.append(t[start:].strip())
    return [s for s in out if s]


def excerpt(text, lo=95, hi=235):
    """First whole sentences of the text, between lo and hi characters (None if impossible)."""
    ss, ex = sentences(text), ""
    for s in ss:
        nxt = (ex + " " + s).strip()
        if len(nxt) > hi:
            break
        ex = nxt
        if len(ex) >= lo:
            break
    if not (lo <= len(ex) <= hi):
        return None, False
    return ex, len(ex) < len(re.sub(r"\s+", " ", text.strip()))


def wl(s):
    w = re.findall(r"[A-Za-z]+", s)
    return sum(map(len, w)) / max(len(w), 1)


def spacy_stats(nlp, text):
    """The research definitions (pilot.attribution._doc_features) for the features the slide talks about."""
    doc = nlp(text)
    toks = [t for t in doc if not t.is_space]
    n = max(len(toks), 1)
    alpha = [t.text for t in toks if t.is_alpha]
    sents = [s for s in doc.sents if any(not t.is_space for t in s)]
    sl = [sum(1 for t in s if not t.is_space and not t.is_punct) for s in sents] or [0]
    words = [w.lower() for w in re.findall(r"\b\w+\b", text)]
    nw = max(len(words), 1)
    return {"word_len_mean": sum(map(len, alpha)) / max(len(alpha), 1), "n_sentences": len(sents),
            "sent_len_mean": sum(sl) / len(sl), "commas_per_100_tokens": 100 * text.count(",") / n,
            "curly_per_100_tokens": 100 * sum(text.count(c) for c in CURLY) / n,
            "full_stops_per_100_tokens": 100 * text.count(".") / n,
            "but_very_per_100_words": 100 * sum(words.count(w) for w in ("but", "very")) / nw, "n_tokens": len(toks)}


def spans(ex, who):
    """Character spans to highlight in an excerpt, with the reason."""
    out = []
    if who == "chatgpt":
        out += [(m.start(), m.end(), "long word (≥ 8 letters)") for m in re.finditer(r"[A-Za-z]{8,}", ex)]
    if who == "dipper":
        out += [(m.start(), m.end(), "curly quote / apostrophe") for m in re.finditer(f"[{CURLY}]", ex)]
        out += [(m.start(), m.end(), "function word") for m in re.finditer(r"\b(?:[Bb]ut|[Vv]ery)\b", ex)]
    if who == "pegasus":
        out += [(m.start(), m.end(), "sentence end") for m in re.finditer(r"[.!?](?=\s|$|[\"”’])", ex)]
    if who in ("original", "pegasus"):
        out += [(m.start(), m.end(), "comma") for m in re.finditer(",", ex)]
    return sorted(out)


def load(a):
    from pilot.metrics import load_corpus
    c = load_corpus(a.sot)
    c = c[c.variant.isin(["original", *PARA])]
    c = c.drop_duplicates(["dataset", "source", "key", "variant", "round"])     # one text per version
    rounds = c[c.variant.isin(PARA)].groupby(["dataset", "source", "key"]).apply(
        lambda g: set(zip(g.variant, g["round"])), include_groups=False)
    full = {(v, r) for v in PARA for r in (1, 2, 3)}
    complete = set(rounds[rounds.map(lambda s: full <= s)].index)                # the research cohort rule
    c = c[c.set_index(["dataset", "source", "key"]).index.isin(complete) & c["round"].isin([0, 3])]
    piv = c.pivot_table(index=["dataset", "source", "key"], columns="variant", values="text", aggfunc="first")
    meta = c.set_index(["dataset", "source", "key", "variant"]).version_name.to_dict()
    return piv.dropna(subset=["original", *PARA]), meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sot", type=Path, default=REPO.parent / "Ship_of_theseus_paraphrased_copus")
    ap.add_argument("--research-texts", type=Path)
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--choose", nargs=3, metavar=("DATASET", "SOURCE", "KEY"))
    a = ap.parse_args()
    import spacy
    nlp = spacy.load("en_core_web_sm")
    piv, meta = load(a)
    print(f"{len(piv):,} originals with all 12 rewrites")

    cands = []
    for (ds, src, key), r in piv.iterrows():
        ex = {k: excerpt(r[k]) for k in ["original", *PARA]}
        if any(v[0] is None for v in ex.values()) or any(BLOCK.search(r[k]) for k in ["original", *PARA]):
            continue
        t0, cg, dp, pg = ex["original"][0], ex["chatgpt"][0], ex["dipper"][0], ex["pegasus(full)"][0]
        if any(c in t0 for c in CURLY) or not any(c in dp for c in CURLY):
            continue
        if not (t0.count(",") >= 1 and pg.count(",") < t0.count(",") and len(sentences(pg)) > len(sentences(t0))):
            continue
        if not (wl(cg) >= wl(t0) + 0.5):
            continue
        score = (wl(cg) - wl(t0)) + 0.6 * sum(dp.count(c) for c in CURLY) + 0.8 * bool(re.search(r"\b(but|very)\b", dp, re.I)) \
            + 0.4 * (len(sentences(pg)) - len(sentences(t0))) + 0.3 * (t0.count(",") - pg.count(","))
        cands.append((score, ds, src, key))
    cands.sort(reverse=True)
    print(f"{len(cands)} pass the excerpt filters")

    def full_check(r):
        st = {k: spacy_stats(nlp, r[k]) for k in ["original", *PARA]}
        ok = {"chatgpt longer words than T0 (full text)": st["chatgpt"]["word_len_mean"] > st["original"]["word_len_mean"],
              "dipper curly quotes (full text)": st["dipper"]["curly_per_100_tokens"] > 0,
              "pegasus shorter sentences than T0 (full text)": st["pegasus(full)"]["sent_len_mean"] < st["original"]["sent_len_mean"],
              "pegasus fewer commas than T0 (full text)": st["pegasus(full)"]["commas_per_100_tokens"] < st["original"]["commas_per_100_tokens"]}
        return st, ok

    rows = []
    for score, ds, src, key in cands[: max(a.top * 4, 60)]:
        st, ok = full_check(piv.loc[(ds, src, key)])
        if all(ok.values()):
            rows.append({"dataset": ds, "source": src, "key": key, "score": round(score, 3),
                         "excerpts": {k: excerpt(piv.loc[(ds, src, key)][k])[0] for k in ["original", *PARA]},
                         "full_text_stats": {k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in st.items()}})
        if len(rows) >= a.top:
            break
    CAND.write_text(json.dumps({"_generator": "presentation/scripts/find_fingerprint_example.py",
                                "n_cohort": len(piv), "n_pass_excerpt_filters": len(cands),
                                "n_listed": len(rows), "candidates": rows}, indent=1, ensure_ascii=False))
    for i, c in enumerate(rows):
        print(f"\n[{i}] {c['dataset']} | {c['source']} | {c['key']}  score {c['score']}")
        for k, v in c["excerpts"].items():
            print(f"   {k:14s} {v}")
    if not a.choose:
        return

    ds, src, key = a.choose
    r = piv.loc[(ds, src, key)]
    st, ok = full_check(r)
    assert all(ok.values()), ok
    research = None
    if a.research_texts:
        import pandas as pd
        t = pd.read_parquet(a.research_texts, columns=["text_id", "text"]).set_index("text_id").text
        item = f"{ds}|{src}|{key}"
        research = {}
        for k, stage in [("original", "T0")] + [(p, "T3") for p in PARA]:
            tid = f"{item}|{k}|{stage}"
            research[k] = tid in t.index and t[tid] == r[k]
        assert all(research.values()), f"corpus text differs from the experiment's text: {research}"
    out = {"_generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "_generator": "presentation/scripts/find_fingerprint_example.py",
           "_procedure": "Ship of Theseus corpus (paraphrased_datasets/<dataset>_paraphrased.csv via pilot.metrics."
                         "load_corpus), one text per (document, version); originals whose 4 research paraphrasers "
                         "completed T1-T3 (the RQ3 cohort rule); excerpts = first whole sentences, verbatim; "
                         "filters and ranking in this script's docstring; chosen by hand from the printed candidates.",
           "status": "illustration of aggregate tendencies, not proof that every rewrite behaves this way",
           "dataset": ds, "source": src, "key": key, "item_id": f"{ds}|{src}|{key}",
           "verified_against_research_texts": research,
           "versions": {}}
    for k in ["original", *PARA]:
        ex, cont = excerpt(r[k])
        assert ex and ex in re.sub(r"\s+", " ", r[k].strip()), k                # verbatim
        name = {"original": "original", "pegasus(full)": "pegasus"}.get(k, k)
        out["versions"][name] = {
            "round": "T0" if k == "original" else "T3", "version_name": meta[(ds, src, key, k)],
            "excerpt": ex, "continues": cont, "spans": [{"start": s, "end": e, "why": w} for s, e, w in spans(ex, name)],
            "excerpt_stats": {kk: round(vv, 3) for kk, vv in spacy_stats(nlp, ex).items()},
            "full_text_stats": {kk: round(vv, 3) for kk, vv in st[k].items()},
            "full_text_sha256": hashlib.sha256(r[k].encode()).hexdigest()[:16], "full_text_chars": len(r[k])}
    out["checks"] = ok
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(f"\nwrote {OUT.relative_to(REPO)}")


if __name__ == "__main__":
    main()
