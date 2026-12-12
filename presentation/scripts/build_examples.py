"""Worked examples for the method slides, computed with the same tools the research uses.

  * chain     slide 2: a real Ship of Theseus chain T0-T3 (first sentence of each), every word classified by the
                       content-word retention rule and checked against pilot.metrics.lexical_scores
  * bleu      slide 16: sacrebleu sentence BLEU for the toy pair, to check the slide's hand computation
  * bertscore slide 16: roberta-large layer-17 token cosine matrix for a toy pair (bert_score's own encoding),
                       P/R/F1 recomputed and cross-checked against bert_score.score, plus the baseline rescaling
  * parse     slide 17: spaCy en_core_web_sm POS tags and dependency arcs for a toy sentence

Writes presentation/data/examples.json. Needs the research venv (bert_score, sacrebleu, spaCy, torch) and the
cached roberta-large weights; ~1 min on a laptop.

Usage (from the repo root):
  PYTHONPATH=src python presentation/scripts/build_examples.py [--sot DIR]
      [--chain DATASET SOURCE KEY PARAPHRASER]   (default: sci_gen BigScience sci_gen-694 chatgpt)
"""
import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "presentation" / "data" / "examples.json"

BLEU_REF = "the old ship sailed across the dark sea"
BLEU_HYP = "the old ship sailed over the sea"
BERT_REF = "The old ship crossed the stormy sea."
BERT_HYP = "An ancient vessel sailed across rough waters."
PARSE_SENT = "However, the old ship still sails the same sea."


def first_sentence(text: str) -> str:
    m = re.match(r"(.+?[.!?])(\s|$)", text.strip().replace("\n", " "))
    return (m.group(1) if m else text.strip()).strip()


def chain_example(sot: Path, dataset: str, source: str, key: str, paraphraser: str):
    """One real chain, first sentence of each version, with every word classified by the research's retention rule.

    Chosen with find_chain_example.py (data/chain_candidates.json). Each whitespace token gets a class:
      kept = contains a T0 content word that the version still has (ivory on the slide),
      new  = contains a content word that T0 did not have (paraphraser colour),
      fn   = only stop words, numbers or punctuation: ignored by the metric (grey).
    The distinct kept words of each version must reproduce pilot.metrics.lexical_scores' word_retention exactly.
    """
    from ship_of_theseus.corpus import load_corpus
    from ship_of_theseus.lexical import WORD, lexical_scores
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

    sw = frozenset(ENGLISH_STOP_WORDS)
    c = load_corpus(sot, datasets=[dataset])
    c = c[(c.source == source) & (c.key == key) & c.variant.isin(["original", paraphraser])]
    rows = c.drop_duplicates(["variant", "round"]).sort_values("round")
    assert list(rows["round"]) == [0, 1, 2, 3], rows[["variant", "round"]]
    texts = [first_sentence(t) for t in rows.text]
    ref = {w.lower() for w in WORD.findall(texts[0])} - sw
    stages = []
    for k, t in enumerate(texts):
        hyp = {w.lower() for w in WORD.findall(t)}
        kept = sorted(ref & hyp)
        toks = []
        for w in t.split():
            ms = [m.lower() for m in WORD.findall(w)]
            cls = "kept" if any(m in ref and m in hyp for m in ms) else "new" if any(m not in sw for m in ms) else "fn"
            toks.append({"w": w, "cls": cls})
        assert {m.lower() for x in toks if x["cls"] == "kept" for m in WORD.findall(x["w"])} & ref == set(kept)
        wr = lexical_scores(texts[0], t, sw)["word_retention"]
        assert abs(wr - len(kept) / len(ref)) < 1e-12, (k, wr, kept)
        stages.append({"stage": f"T{k}", "text": t, "tokens": toks, "kept": kept,
                       "lost": sorted(ref - hyp), "word_retention": round(wr, 4)})
    return {"dataset": dataset, "source": source, "key": key, "paraphraser": paraphraser.split("(")[0],
            "ref_content": sorted(ref), "word_pattern": WORD.pattern,
            "stop_words": "sklearn ENGLISH_STOP_WORDS", "stages": stages,
            "retention_check": "word_retention recomputed with pilot.metrics.lexical_scores (exact match)",
            "selected_by": "scripts/find_chain_example.py -> data/chain_candidates.json",
            "note": "First sentence of each version; the full texts are longer."}


def bleu_check():
    import sacrebleu

    out = {}
    for smooth in ("none", "exp"):
        b = sacrebleu.sentence_bleu(BLEU_HYP, [BLEU_REF], smooth_method=smooth)
        out[smooth] = {"score": round(b.score / 100, 5), "precisions": [round(p / 100, 5) for p in b.precisions],
                       "bp": round(b.bp, 5), "sys_len": b.sys_len, "ref_len": b.ref_len}
    return {"reference": BLEU_REF, "candidate": BLEU_HYP, "sacrebleu": out, "sacrebleu_version": sacrebleu.__version__}


def bertscore_example():
    import bert_score
    import torch
    from bert_score.utils import get_model, get_tokenizer, sent_encode

    model_type, layer = "roberta-large", 17
    tok = get_tokenizer(model_type, use_fast=False)
    model = get_model(model_type, layer, all_layers=False).eval()

    def embed(sent):
        ids = sent_encode(tok, sent)
        with torch.no_grad():
            h = model(torch.tensor([ids]))[0][0]  # output of the truncated model = layer 17
        h = h / h.norm(dim=-1, keepdim=True)
        toks = [tok.convert_tokens_to_string([t]).strip() for t in tok.convert_ids_to_tokens(ids)]
        return toks, h

    rt, rh = embed(BERT_REF)
    ct, ch = embed(BERT_HYP)
    full = (ch @ rh.T).numpy()  # rows: candidate tokens, cols: reference tokens, incl. <s> and </s>
    # bert_score (idf=False) gives <s>/</s> zero weight in the averages, but they stay in the matrix as match
    # targets. "library" reproduces that exactly; "content" is the textbook version over word tokens only.
    lib_p = float(full[1:-1, :].max(axis=1).mean())
    lib_r = float(full[:, 1:-1].max(axis=0).mean())
    sim = full[1:-1, 1:-1]
    P, R = float(sim.max(axis=1).mean()), float(sim.max(axis=0).mean())
    F = 2 * P * R / (P + R)
    lib_f = 2 * lib_p * lib_r / (lib_p + lib_r)
    (bp, br, bf) = bert_score.score([BERT_HYP], [BERT_REF], model_type=model_type, num_layers=layer, idf=False)
    (sp, sr, sf) = bert_score.score([BERT_HYP], [BERT_REF], model_type=model_type, num_layers=layer, idf=False,
                                    lang="en", rescale_with_baseline=True)
    assert abs(float(bf[0]) - lib_f) < 1e-4, (float(bf[0]), lib_f)
    special_wins = {"precision": int((full[1:-1, :].argmax(axis=1) == 0).sum() + (full[1:-1, :].argmax(axis=1) == full.shape[1] - 1).sum()),
                    "recall": int((full[:, 1:-1].argmax(axis=0) == 0).sum() + (full[:, 1:-1].argmax(axis=0) == full.shape[0] - 1).sum())}
    base_file = Path(bert_score.__file__).parent / "rescale_baseline/en/roberta-large.tsv"
    base = [l.split(",") for l in base_file.read_text().splitlines()]
    hdr, rowl = base[0], next(r for r in base[1:] if r[0].strip() == str(layer))
    b = dict(zip([h.strip() for h in hdr], [float(x) for x in rowl]))
    return {"model": f"{model_type}, layer {layer}, no idf", "bert_score_version": bert_score.__version__,
            "reference": BERT_REF, "candidate": BERT_HYP, "ref_tokens": rt[1:-1], "cand_tokens": ct[1:-1],
            "sim": [[round(float(v), 4) for v in row] for row in sim],
            "full_ref_tokens": ["<s>", *rt[1:-1], "</s>"], "full_cand_tokens": ["<s>", *ct[1:-1], "</s>"],
            "full_sim": [[round(float(v), 4) for v in row] for row in full],
            "P": round(P, 4), "R": round(R, 4), "F1": round(F, 4),
            "library": {"P": round(lib_p, 4), "R": round(lib_r, 4), "F1": round(lib_f, 4),
                        "special_token_best_matches": special_wins,
                        "note": "bert_score keeps <s>/</s> as match targets (zero weight); values match bert_score.score"},
            "check_bert_score": {"P": round(float(bp[0]), 4), "R": round(float(br[0]), 4), "F1": round(float(bf[0]), 4)},
            "baseline": {"P": b["P"], "R": b["R"], "F": b["F"]},
            "rescaled": {"P": round(float(sp[0]), 4), "R": round(float(sr[0]), 4), "F1": round(float(sf[0]), 4)}}


def parse_example():
    import pandas as pd
    import spacy

    nlp = spacy.load("en_core_web_sm")
    doc = nlp(PARSE_SENT)
    cache = next((REPO / "data/translation_pilot/cache").glob("text_features__*.parquet"))
    fw = [c[3:] for c in pd.read_parquet(cache).columns if c.startswith("fw_")]
    return {"sentence": PARSE_SENT, "model": f"en_core_web_sm {nlp.meta['version']}",
            "function_words": fw, "function_words_from": "Samer's XSum list (fw_* columns of the research cache)",
            "tokens": [{"i": t.i, "text": t.text, "pos": t.pos_, "dep": t.dep_, "head": t.head.i,
                        "punct": t.is_punct, "ws": t.whitespace_ != ""} for t in doc]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sot", type=Path, default=REPO.parent / "Ship_of_theseus_paraphrased_copus")
    ap.add_argument("--chain", nargs=4, metavar=("DATASET", "SOURCE", "KEY", "PARAPHRASER"),
                    default=["sci_gen", "BigScience", "sci_gen-694", "chatgpt"])
    a = ap.parse_args()
    out = {"_generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "_generator": "presentation/scripts/build_examples.py",
           "chain": chain_example(a.sot, *a.chain), "bleu": bleu_check(), "bertscore": bertscore_example(),
           "parse": parse_example()}
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    ch = out["chain"]
    for st in ch["stages"]:
        print(st["stage"], f"{len(st['kept'])}/{len(ch['ref_content'])}", st["text"])
        print("   ", " ".join(f"{t['w']}[{t['cls'][0]}]" for t in st["tokens"]))
    print(json.dumps(out["bleu"], indent=1)[:800])
    bs = out["bertscore"]
    print("bertscore", bs["ref_tokens"], bs["cand_tokens"], bs["P"], bs["R"], bs["F1"], bs["check_bert_score"],
          bs["rescaled"], bs["baseline"])
    print("parse", [(t["text"], t["pos"], t["dep"], t["head"]) for t in out["parse"]["tokens"]])
