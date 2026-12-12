"""Semantic ("hull") scores: rescaled BERTScore for long texts, sentence-packed MPNet and E5 embeddings,
and sentence coverage. All scoring loops are resumable from a parquet cache."""

import re
from pathlib import Path

import numpy as np
import pandas as pd

from .corpus import text_hash

def half_precision(device: str, dtype: str) -> bool:
    """fp16 weights only on CUDA and only when asked for; fp32 is the reference (bit-comparable across machines)."""
    if dtype not in ("fp32", "fp16"):
        raise ValueError(f"dtype must be 'fp32' or 'fp16', not {dtype!r}")
    return dtype == "fp16" and device == "cuda"


def best_device(device: str = "auto") -> str:
    """'auto' -> cuda (e.g. Explorer GPU nodes), else mps (Apple silicon), else cpu."""
    if device != "auto":
        return device
    import torch

    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


class LongBertScore:
    """BERTScore as in bert_score 0.3.13 (roberta-large, layer 17, no idf, baseline rescaling), but
    texts longer than the 512-token window are embedded in overlapping windows instead of truncated.
    Each token's embedding comes from the window where it sits in the core region, so it always has
    at least `margin` tokens of context on each side (except at the text's ends).
    """

    def __init__(self, device: str = "auto", model_type: str = "roberta-large", layer: int = 17,
                 window: int = 510, step: int = 384, dtype: str = "fp32", batch_size: int = 16):
        import bert_score
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.device = device = best_device(device)
        self.tok = AutoTokenizer.from_pretrained(model_type)
        model = AutoModel.from_pretrained(model_type)
        model.encoder.layer = model.encoder.layer[:layer]  # bert_score truncates the encoder at `layer`
        self.half = half_precision(device, dtype)
        self.model = (model.half() if self.half else model).to(device).eval()
        self.batch_size = batch_size
        self.window, self.step, self.margin = window, step, (window - step) // 2
        base = Path(bert_score.__file__).parent / f"rescale_baseline/en/{model_type}.tsv"
        row = pd.read_csv(base).set_index("LAYER").loc[layer]
        self.baseline = {"P": row["P"], "R": row["R"], "F": row["F"]}
        self.truncation_avoided = 0

    def _windows(self, n: int):
        if n <= self.window:
            return [(0, n, 0, n)]
        out = []
        for c in range(0, n, self.step):
            d = min(c + self.step, n)
            a, b = max(0, c - self.margin), min(n, d + self.margin)
            out.append((a, b, c, d))
        return out

    def embed(self, texts: list[str], batch_size: int | None = None) -> list:
        """Unit-normalized layer embeddings per token (special tokens excluded), one fp32 tensor per text.
        Windows are batched in length order, so little compute goes to padding."""
        torch = self.torch
        batch_size = batch_size or self.batch_size
        pieces = []  # (text index, window index, window ids, core slice within window)
        # Same tokenization as bert_score.utils.sent_encode for RoBERTa: stripped, with a prefix space.
        all_ids = [self.tok(t.strip(), add_special_tokens=False, add_prefix_space=True)["input_ids"] for t in texts]
        for i, ids in enumerate(all_ids):
            wins = self._windows(len(ids))
            if len(wins) > 1:
                self.truncation_avoided += 1
            for j, (a, b, c, d) in enumerate(wins):
                pieces.append((i, j, ids[a:b], c - a, d - a))
        pieces.sort(key=lambda x: len(x[2]))
        parts = {i: {} for i in range(len(texts))}
        cls, sep, pad = self.tok.cls_token_id, self.tok.sep_token_id, self.tok.pad_token_id
        for k in range(0, len(pieces), batch_size):
            batch = pieces[k:k + batch_size]
            seqs = [[cls] + w + [sep] for _, _, w, _, _ in batch]
            L = max(len(s) for s in seqs)
            ids = torch.tensor([s + [pad] * (L - len(s)) for s in seqs], device=self.device)
            mask = torch.tensor([[1] * len(s) + [0] * (L - len(s)) for s in seqs], device=self.device)
            with torch.no_grad():
                h = self.model(input_ids=ids, attention_mask=mask).last_hidden_state.float()
            lens = mask.sum(dim=1)
            for (i, j, _, c, d), hi, n in zip(batch, h, lens):
                parts[i][j] = (hi[0], hi[1 + c:1 + d], hi[n - 1])  # (<s>, core tokens, </s>)
        out = []
        for i in range(len(texts)):
            # Rows: <s> of the first window, every token, </s> of the last window. bert_score keeps the
            # special tokens as match targets (zero weight only on the averaging side), so do we.
            wins = [parts[i][j] for j in sorted(parts[i])]
            e = torch.cat([wins[0][0][None], *[core for _, core, _ in wins], wins[-1][2][None]])
            out.append(torch.nn.functional.normalize(e, dim=-1))
        return out

    def score(self, cand, ref) -> dict:
        """Greedy-matching P/R/F between two embedded texts, baseline-rescaled."""
        sim = cand @ ref.T  # rows/cols 0 and -1 are the special tokens: targets, not averaged
        p = sim[1:-1].max(dim=1).values.mean().item()
        r = sim[:, 1:-1].max(dim=0).values.mean().item()
        f = 2 * p * r / (p + r) if p + r else 0.0
        b = self.baseline
        return {"bertscore_p_rescaled": (p - b["P"]) / (1 - b["P"]),
                "bertscore_r_rescaled": (r - b["R"]) / (1 - b["R"]),
                "bertscore_f1_rescaled": (f - b["F"]) / (1 - b["F"])}


SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


class SentenceChunkEmbedder:
    """Document cosine for texts of any length (same method as Samer's sot_research.neural.ChunkEmbedder).
    Each text is split into sentences, packed greedily into chunks that fit the encoder window, each chunk
    mean-pooled and L2-normalized; the document vector is the token-count-weighted mean of its chunk vectors,
    re-normalized. A text that fits one window gets the standard single-pass embedding. Nothing is truncated."""

    def __init__(self, model_name: str = "sentence-transformers/all-mpnet-base-v2", max_tokens: int = 384,
                 device: str = "auto", batch_size: int = 16, dtype: str = "fp32", prefix: str = ""):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.device = best_device(device)
        self.half = half_precision(self.device, dtype)
        model = AutoModel.from_pretrained(model_name)
        self.model = (model.half() if self.half else model).to(self.device).eval()
        self.max_tokens, self.batch_size, self.prefix = max_tokens, batch_size, prefix
        self.chunked_texts = 0
        self.split_words = 0  # over-long single words split by characters (see chunks)

    def _len(self, s: str) -> int:
        return len(self.tok(self.prefix + s, add_special_tokens=True)["input_ids"])

    def chunks(self, text: str) -> list[str]:
        def fit(parts):
            s = " ".join(parts)
            if self._len(s) <= self.max_tokens:
                return [s]
            if len(parts) > 1:
                h = len(parts) // 2
                return fit(parts[:h]) + fit(parts[h:])
            words = s.split()
            if len(words) <= 1:
                # One whitespace-free run longer than the window (repetition loops such as "f-f-f-...",
                # ");););..."): halve it by characters. Nothing is dropped; Samer's code raises here instead,
                # and gives identical results on every text that doesn't reach this branch.
                self.split_words += 1
                h = len(s) // 2
                return fit([s[:h]]) + fit([s[h:]])
            h = len(words) // 2
            return fit([" ".join(words[:h])]) + fit([" ".join(words[h:])])

        sents = [x for x in SENT_SPLIT.split(text.strip()) if x] or [text.strip()]
        if self._len(" ".join(sents)) <= self.max_tokens:
            return [" ".join(sents)]
        out, cur = [], []
        for s in sents:
            if cur and self._len(" ".join(cur + [s])) > self.max_tokens:
                out += fit(cur)
                cur = []
            cur.append(s)
        return out + fit(cur) if cur else out

    def embed(self, texts: list[str]) -> np.ndarray:
        torch = self.torch
        chunks, owner = [], []
        for i, t in enumerate(texts):
            c = self.chunks(t)
            self.chunked_texts += len(c) > 1
            chunks += c
            owner += [i] * len(c)
        order = sorted(range(len(chunks)), key=lambda k: len(chunks[k]))  # length-sorted batches: less padding
        v, n = np.zeros((len(chunks), self.model.config.hidden_size)), np.zeros(len(chunks))
        for k in range(0, len(order), self.batch_size):
            idx = order[k:k + self.batch_size]
            b = self.tok([self.prefix + chunks[i] for i in idx], padding=True, truncation=False,
                         return_tensors="pt").to(self.device)
            if b["input_ids"].shape[1] > self.max_tokens:
                raise ValueError("chunk exceeds the window")  # never truncate silently
            with torch.no_grad():
                h = self.model(**b).last_hidden_state.float()
            m = b["attention_mask"].unsqueeze(-1).float()
            v[idx] = torch.nn.functional.normalize((h * m).sum(1) / m.sum(1), dim=-1).cpu().numpy()
            n[idx] = b["attention_mask"].sum(1).cpu().numpy()
        owner = np.array(owner)
        out = np.stack([(v[owner == i] * n[owner == i, None]).sum(0) for i in range(len(texts))])
        return out / np.linalg.norm(out, axis=1, keepdims=True)


def chain_jobs(sample: pd.DataFrame, texts: pd.Series, variants: list[str], id_cols: list[str]):
    """One job per original: [T0, every Tn of every variant] plus the (ref, hyp, meta) index pairs to score.
    Embedding each text once and scoring all its pairs avoids re-embedding T0 and shared rounds."""
    for o in sample.itertuples(index=False):
        base = tuple(getattr(o, c) for c in id_cols)
        seq = [(v, n) for v in variants for n in (1, 2, 3) if (*base, v, n) in texts.index]
        tx = [texts[(*base, "original", 0)]] + [texts[(*base, v, n)] for v, n in seq]
        idx = {("original", 0): 0, **{s: i + 1 for i, s in enumerate(seq)}}
        prs = []
        for v, n in seq:
            prs.append((0, idx[(v, n)], {"variant": v, "round": n, "kind": "cumulative"}))
            if n > 1 and (v, n - 1) in idx:
                prs.append((idx[(v, n - 1)], idx[(v, n)], {"variant": v, "round": n, "kind": "step"}))
        yield dict(zip(id_cols, base)), tx, prs


def score_semantic(jobs, cache_path: Path, id_cols: list[str], device: str = "auto", flush_every: int = 50,
                   log_every: int = 200, dtype: str = "fp32", jobs_per_batch: int = 1, batch_size: int = 16) -> pd.DataFrame:
    """Rescaled BERTScore (P/R/F1) and MPNet cosine for every pair; appends to a parquet cache
    every `flush_every` jobs and skips jobs already cached, so an interrupted run resumes.
    On a large GPU, raise `jobs_per_batch` (texts of many jobs embedded together) and `batch_size`;
    `dtype="fp16"` halves the weights on CUDA (validate against fp32 first)."""
    import time

    cache_path = Path(cache_path)
    done = pd.read_parquet(cache_path) if cache_path.exists() else pd.DataFrame()
    done_ids = set(map(tuple, done[id_cols].drop_duplicates().to_numpy())) if len(done) else set()
    bs = LongBertScore(device, dtype=dtype, batch_size=batch_size)
    sb = SentenceChunkEmbedder(device=device, dtype=dtype, batch_size=batch_size)
    rows, n_jobs, started, group = [], 0, time.time(), []

    def flush():
        nonlocal done, rows
        if rows:
            done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
            tmp = cache_path.with_suffix(".tmp.parquet")
            done.to_parquet(tmp, index=False)
            tmp.replace(cache_path)  # atomic: a disconnect mid-write never corrupts the cache
            rows = []

    def run(group):
        nonlocal n_jobs
        texts = [t for _, tx, _ in group for t in tx]
        be, se = bs.embed(texts), sb.embed(texts)
        off = 0
        for meta, tx, prs in group:
            for r, h, pm in prs:
                rows.append({**meta, **pm, **bs.score(be[off + h], be[off + r]),
                             "mpnet_cosine": float(se[off + h] @ se[off + r])})
            off += len(tx)
            n_jobs += 1
            if n_jobs % flush_every == 0:
                flush()
            if n_jobs % log_every == 0:
                print(f"{n_jobs} jobs, {time.time() - started:.0f}s", flush=True)

    for job in jobs:
        if tuple(job[0][c] for c in id_cols) in done_ids:
            continue
        group.append(job)
        if len(group) >= jobs_per_batch:
            run(group)
            group = []
    if group:
        run(group)
    flush()
    print(f"semantic scoring done: {n_jobs} new jobs, {len(done):,} rows, {time.time() - started:.0f}s; "
          f"long texts windowed (BERTScore): {bs.truncation_avoided}, chunked (MPNet): {sb.chunked_texts}, over-long words split: {sb.split_words}", flush=True)
    return done


COVERAGE_THRESHOLD = 0.6  # an original sentence counts as covered when its best MPNet match reaches this


def coverage(ref_vecs: np.ndarray, hyp_vecs: np.ndarray, threshold: float = COVERAGE_THRESHOLD) -> dict:
    """Best-match MPNet cosine of each ref sentence in the hyp (and vice versa)."""
    if not len(ref_vecs) or not len(hyp_vecs):
        return {"sent_coverage": np.nan, "min_sent_sim": np.nan, "sentences_uncovered": np.nan,
                "sentences_unsupported": np.nan, "ref_sentences": len(ref_vecs)}
    S = ref_vecs @ hyp_vecs.T
    best_r, best_h = S.max(1), S.max(0)
    return {"sent_coverage": float((best_r >= threshold).mean()), "min_sent_sim": float(best_r.min()),
            "sentences_uncovered": int((best_r < threshold).sum()),
            "sentences_unsupported": int((best_h < threshold).sum()), "ref_sentences": len(ref_vecs)}


def score_neural_extra(jobs, sentences_of: dict, cache_path: Path, id_cols: list[str], device: str = "auto",
                       dtype: str = "fp32", jobs_per_batch: int = 1, batch_size: int = 16, flush_every: int = 50,
                       log_every: int = 200) -> pd.DataFrame:
    """E5 document cosine (intfloat/e5-base-v2, "query: " prefix, 512-token sentence-packed chunks,
    token-weighted) and MPNet sentence coverage for every pair. `sentences_of`: text_hash -> spaCy sentences.
    Resumable like score_semantic."""
    import time

    cache_path = Path(cache_path)
    done = pd.read_parquet(cache_path) if cache_path.exists() else pd.DataFrame()
    done_ids = set(map(tuple, done[id_cols].drop_duplicates().to_numpy())) if len(done) else set()
    e5 = SentenceChunkEmbedder("intfloat/e5-base-v2", max_tokens=512, prefix="query: ", device=device, dtype=dtype,
                               batch_size=batch_size)
    mp = SentenceChunkEmbedder(device=device, dtype=dtype, batch_size=max(batch_size, 64))
    rows, n_jobs, started, group = [], 0, time.time(), []

    def flush():
        nonlocal done, rows
        if rows:
            done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
            tmp = cache_path.with_suffix(".tmp.parquet")
            done.to_parquet(tmp, index=False)
            tmp.replace(cache_path)
            rows = []

    def run(group):
        nonlocal n_jobs
        texts = [t for _, tx, _ in group for t in tx]
        ve = e5.embed(texts)
        sents = [sentences_of[text_hash(t)] for t in texts]
        uniq = list(dict.fromkeys(x for ss in sents for x in ss))
        sv = dict(zip(uniq, mp.embed(uniq))) if uniq else {}
        dim = mp.model.config.hidden_size
        sm = [np.array([sv[x] for x in ss]) if ss else np.zeros((0, dim)) for ss in sents]
        off = 0
        for meta, tx, prs in group:
            for r, h, pm in prs:
                rows.append({**meta, **pm, "e5_cosine": float(ve[off + h] @ ve[off + r]),
                             **coverage(sm[off + r], sm[off + h])})
            off += len(tx)
            n_jobs += 1
            if n_jobs % flush_every == 0:
                flush()
            if n_jobs % log_every == 0:
                print(f"{n_jobs} jobs, {time.time() - started:.0f}s", flush=True)

    for job in jobs:
        if tuple(job[0][c] for c in id_cols) in done_ids:
            continue
        group.append(job)
        if len(group) >= jobs_per_batch:
            run(group)
            group = []
    if group:
        run(group)
    flush()
    print(f"neural extra done: {n_jobs} new jobs, {len(done):,} rows, {time.time() - started:.0f}s; "
          f"chunked (E5): {e5.chunked_texts}", flush=True)
    return done
