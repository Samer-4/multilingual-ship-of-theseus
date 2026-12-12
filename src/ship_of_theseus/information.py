"""Information measures: named-entity, number and quantity recall (heuristic warnings, not fact checks)."""

import re
from pathlib import Path

import numpy as np
import pandas as pd

from .corpus import text_hash

ENT_LABELS = {"PERSON", "ORG", "GPE", "LOC", "NORP", "FAC", "EVENT", "WORK_OF_ART", "LAW", "PRODUCT"}
UNITS = {"%", "percent", "per", "million", "billion", "trillion", "thousand", "hundred", "m", "km", "kg", "g",
         "mph", "kph", "km/h", "ft", "feet", "miles", "mile", "metres", "meters", "metre", "meter", "years", "year",
         "months", "month", "weeks", "week", "days", "day", "hours", "hour", "minutes", "minute", "seconds",
         "pounds", "dollars", "euros", "people", "tonnes", "tons", "cm", "mm", "litres", "liters", "bn", "mn", "pm",
         "am", "st", "nd", "rd", "th"}
CURRENCY = {"£": "gbp", "$": "usd", "€": "eur"}
NUMBER = re.compile(r"(?<![\w.])([£$€]?)(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?(?![\d])")


def numbers(text: str) -> tuple[list, list]:
    """Normalized numeric tokens ("11,200" -> "11200", "3.50" -> "3.5") and number+unit quantities."""
    nums, qty = [], []
    for m in NUMBER.finditer(text):
        cur, whole, frac = m.group(1), m.group(2).replace(",", ""), (m.group(3) or "").rstrip("0")
        n = whole.lstrip("0") or "0"
        n = f"{n}.{frac}" if frac else n
        nums.append(n)
        after = text[m.end():m.end() + 16].lstrip().lower()
        unit = re.match(r"(%|[a-z/]+)", after)
        u = unit.group(1) if unit and unit.group(1) in UNITS else ""
        if cur or u:
            qty.append(f"{CURRENCY.get(cur, '')}{n}{' ' + u if u else ''}".strip())
    return nums, qty


def norm_entity(s: str) -> str:
    s = re.sub(r"\s+", " ", s.strip().lower())
    s = re.sub(r"^(the|a|an) ", "", s)
    return re.sub(r"('s|’s)$", "", s).strip(" .,'\"’")


def extract_info(texts: list[str], n_process: int = 1) -> pd.DataFrame:
    """Named entities, numbers, quantities and spaCy sentences per text (keyed by text_hash).
    Use n_process > 1 only from a script with a __main__ guard (it deadlocks inside Jupyter on macOS)."""
    import json

    import spacy

    nlp = spacy.load("en_core_web_sm", disable=["lemmatizer"])
    nlp.max_length = 2_000_000
    rows = []
    for doc in nlp.pipe(texts, batch_size=64, n_process=n_process):
        ents = sorted({(norm_entity(e.text), e.label_) for e in doc.ents if e.label_ in ENT_LABELS})
        nums, qty = numbers(doc.text)
        sents = [s.text.strip() for s in doc.sents if any(not t.is_space for t in s)]
        rows.append({"entities_json": json.dumps([e for e in ents if e[0]]), "numbers_json": json.dumps(nums),
                     "quantities_json": json.dumps(qty), "sentences_json": json.dumps(sents)})
    return pd.DataFrame(rows).assign(text_hash=[text_hash(t) for t in texts])


def information_scores(ref_info: dict, hyp: str, hyp_info: dict) -> dict:
    """Entity recall (normalized ref entities found verbatim in the hyp), number and quantity recall (clipped
    multisets), numbers added. HEURISTIC warnings, not validated factual errors (Samer's definitions)."""
    import json
    from collections import Counter

    ents = [e for e, _ in json.loads(ref_info["entities_json"])]
    low = hyp.lower()
    lost = sum(re.search(r"(?<!\w)" + re.escape(e) + r"(?!\w)", low) is None for e in ents)
    rn, hn = Counter(json.loads(ref_info["numbers_json"])), Counter(json.loads(hyp_info["numbers_json"]))
    rq, hq = Counter(json.loads(ref_info["quantities_json"])), Counter(json.loads(hyp_info["quantities_json"]))
    kept_n, kept_q = sum(min(c, hn[k]) for k, c in rn.items()), sum(min(c, hq[k]) for k, c in rq.items())
    return {"entities_ref": len(ents), "entities_lost": lost,
            "entity_recall": 1 - lost / len(ents) if ents else np.nan,
            "numbers_ref": sum(rn.values()), "numbers_lost": sum(rn.values()) - kept_n,
            "numbers_added": sum(hn.values()) - kept_n,
            "number_recall": kept_n / sum(rn.values()) if rn else np.nan,
            "quantity_recall": kept_q / sum(rq.values()) if rq else np.nan}


def _info_worker(args):
    ref_info, hyp, hyp_info = args
    return information_scores(ref_info, hyp, hyp_info)


def score_information_chunked(pairs: pd.DataFrame, info: pd.DataFrame, out_path: Path, key_cols: list[str],
                              workers: int = 6, chunk: int = 20_000) -> pd.DataFrame:
    """Information scores for every pair, chunked and resumable like score_lexical_chunked."""
    import time
    from concurrent.futures import ProcessPoolExecutor

    out_path = Path(out_path)
    parts_dir = out_path.with_suffix(".parts")
    parts_dir.mkdir(exist_ok=True)
    cols = ["entities_json", "numbers_json", "quantities_json"]
    by_hash = info.drop_duplicates("text_hash").set_index("text_hash")[cols]
    started = time.time()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, start in enumerate(range(0, len(pairs), chunk)):
            part = parts_dir / f"part_{i:04d}.parquet"
            if part.exists():
                continue
            frame = pairs.iloc[start:start + chunk]
            ri = by_hash.loc[[text_hash(t) for t in frame.ref]].to_dict("records")
            hi = by_hash.loc[[text_hash(t) for t in frame.hyp]].to_dict("records")
            rows = list(pool.map(_info_worker, zip(ri, frame.hyp, hi), chunksize=200))
            pd.concat([frame[key_cols].reset_index(drop=True), pd.DataFrame(rows)], axis=1).to_parquet(part, index=False)
            print(f"information chunk {i + 1}/{-(-len(pairs) // chunk)} done, {time.time() - started:.0f}s", flush=True)
    out = pd.concat([pd.read_parquet(p) for p in sorted(parts_dir.glob("part_*.parquet"))], ignore_index=True)
    assert len(out) == len(pairs), "information parts don't cover all pairs"
    out.to_parquet(out_path, index=False)
    return out
