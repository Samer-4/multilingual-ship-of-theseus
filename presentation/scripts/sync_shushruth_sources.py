"""Snapshot Shushruth's translator-identification results from pull request #2 into the presentation.

The RQ3 translation slide shows his results PROVISIONALLY (pending his confirmation of which run is authoritative). His
study is not merged, so the deck reads a byte-identical copy of his committed summary, taken from the PR's git ref, plus
the notebook code that produced it. Nothing of his is edited or recomputed.

    git fetch origin pull/2/head:refs/remotes/origin/pr/2         # once, from the repo root
    python3 presentation/scripts/sync_shushruth_sources.py [--ref refs/remotes/origin/pr/2]

Writes presentation/data/sources/rq3_translation_shushruth/:
  theseus_summary.json          verbatim copy of Shushruth/results/theseus_summary.json at the PR commit
  identification_protocol.txt   verbatim source of the notebook cells behind C_identification (and the filters it relies on)
  MANIFEST.json                 PR number, commit, git blob ids, SHA-256, protocol evidence, status

Gates (the snapshot is refused if any fails): the summary has C_identification with the expected 16 entries, and the
notebook contains the classifier, fold, typography and grid-filter code the slides describe.
Standard library only (plus the git executable).
"""
import argparse
import hashlib
import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "presentation" / "data" / "sources" / "rq3_translation_shushruth"
SUMMARY = "Shushruth/results/theseus_summary.json"
NOTEBOOK = "Shushruth/notebooks/degree_zero_theseus.ipynb"
EXAMPLES = "Shushruth/results/examples/name_swap_candidates.csv"

# code the slides' description depends on: (label, regex that must match the notebook's code cells)
EVIDENCE = [
    ("typography normalised before analysis", r"^NORMALIZE_TYPOGRAPHY\s*=\s*True"),
    ("round trips normalised", r'grid\["T1"\]\s*=\s*grid\.T1\.map\(norm_typo\)'),
    ("only texts clean in every cell are kept", r"len\(g\)\s*==\s*n_cells"),
    ("character n-gram features", r'TfidfVectorizer\(analyzer="char_wb", ngram_range=\(2, 4\), min_df=3, '
                                  r'max_features=50000, sublinear_tf=True\)'),
    ("logistic regression on the n-grams", r"LogisticRegression\(C=1\.0, max_iter=3000\)"),
    ("word-frequency features (500 most frequent words, z-scored)", r"X_mfw = Z\(grid\.T1\)"),
    ("logistic regression on the word frequencies", r'"MFW-500": lambda idx: \(X_mfw\[idx\], LogisticRegression\(C=0\.1, max_iter=3000\)\)'),
    ("grouped five-fold cross-validation", r"cross_val_predict\(clf, X, y, groups=groups, cv=GroupKFold\(5\)\)"),
    ("grouping variable", r"groups = grid\[target\]\.values\[idx\], grid\.key\.values\[idx\]"),
    ("accuracy", r"acc = \(p == y\)\.mean\(\)"),
    ("kappa against a fixed uniform chance 1/k", r"kappa=\(acc - 1 / k\) / \(1 - 1 / k\)"),
]
EXPECTED_ENTRIES = 16


def git(*args: str) -> bytes:
    return subprocess.run(["git", "-C", str(REPO), *args], check=True, capture_output=True).stdout


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ref", default="refs/remotes/origin/pr/2", help="git ref of PR #2's head")
    a = ap.parse_args()
    commit = git("rev-parse", f"{a.ref}^{{commit}}").decode().strip()

    summary_bytes = git("show", f"{commit}:{SUMMARY}")
    summary = json.loads(summary_bytes)
    ident = summary.get("C_identification") or {}
    if len(ident) != EXPECTED_ENTRIES:
        raise SystemExit(f"refused: C_identification has {len(ident)} entries, expected {EXPECTED_ENTRIES}")

    nb = json.loads(git("show", f"{commit}:{NOTEBOOK}"))
    code = [(i, "".join(c["source"])) for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code"]
    evidence = []
    for label, pat in EVIDENCE:
        hits = [(i, m.group(0)) for i, src in code for m in re.finditer(pat, src, re.M)]
        if not hits:
            raise SystemExit(f"refused: notebook has no code for '{label}' ({pat})")
        evidence.append({"what": label, "cell": hits[0][0], "code": hits[0][1]})
    cells = sorted({e["cell"] for e in evidence})
    md = [i for i, c in enumerate(nb["cells"]) if c["cell_type"] == "markdown"
          and "".join(c["source"]).startswith("## C · Fingerprint")]
    proto = [f"# Verbatim notebook source, {NOTEBOOK} at {commit} (PR #2). Cells: {md + cells}.", ""]
    for i in md + cells:
        proto += [f"# ---- cell {i} ({nb['cells'][i]['cell_type']}) ----", "".join(nb["cells"][i]["source"]), ""]
    protocol_bytes = "\n".join(proto).encode()

    # what the grouping key is: item ids are "<dataset>|<source>|<key>"; one key spans several source authors
    rows = git("show", f"{commit}:{EXAMPLES}").decode().splitlines()[1:]
    ids = {r.split(",")[1] for r in rows if r.count("|") >= 2}
    by_key: dict[str, set] = {}
    for it in ids:
        _, src, key = it.split("|")
        by_key.setdefault(key, set()).add(src)
    shared = sum(len(v) > 1 for v in by_key.values())

    OUT.mkdir(parents=True, exist_ok=True)
    files = []
    for name, data, origin in [("theseus_summary.json", summary_bytes, SUMMARY),
                               ("identification_protocol.txt", protocol_bytes, NOTEBOOK)]:
        (OUT / name).write_bytes(data)
        blob = git("rev-parse", f"{commit}:{origin}").decode().strip()
        files.append({"file": name, "origin": origin, "origin_git_blob": blob,
                      "verbatim": name == "theseus_summary.json",
                      "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)})
    manifest = {
        "status": "PROVISIONAL: pending Shushruth's confirmation of which run is authoritative. report/sigplan.tex on "
                  "main describes an earlier run with different results (3 translators, 3,134 items); it is not "
                  "reconciled or edited here.",
        "pull_request": {"number": 2, "url": "https://github.com/Samer-4/multilingual-ship-of-theseus/pull/2",
                         "ref": a.ref, "commit": commit, "author": "Shushruth Vijay Kallutla"},
        "copied": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "files": files,
        "used_keys": ["n_items", "cells", "C_identification", "_provenance"],
        "provenance_note_in_summary": summary.get("_provenance", {}).get("note"),
        "protocol_evidence": evidence,
        "grouping_key": {
            "what": "GroupKFold groups on grid.key, the Ship of Theseus article key (e.g. 'xsum-4712'). Item ids are "
                    "'<dataset>|<source>|<key>', and in the corpus every source's version of one article shares the "
                    "key, so all versions and all round trips of one article stay in the same fold.",
            "evidence_in_pr": f"{EXAMPLES}: {len(ids)} item ids, {len(by_key)} keys, {shared} keys shared by more "
                              "than one source author",
            "evidence_in_corpus": "Tripto et al. corpus, paraphrased_datasets/xsum_paraphrased.csv: every key is "
                                  "written by 5-7 sources with a shared opening (checked 2026-12-08)",
        },
    }
    (OUT / "MANIFEST.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {OUT.relative_to(REPO)} from PR #2 @ {commit[:10]}: {len(files)} files, "
          f"{len(evidence)} protocol checks, {shared}/{len(by_key)} keys shared across sources")


if __name__ == "__main__":
    main()
