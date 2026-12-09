"""Copy the validated full-corpus RQ3 result tables into presentation/data/sources/rq3_full/ (non-destructive).

The full-corpus RQ3 tables (Sam's 7 published tables from scripts/rq3_full.py and the outputs of the extended analysis
scripts/rq3_full_extended.py v2) are compact, text-free CSVs. The deck snapshots the ones it reads, with a manifest of
SHA-256 hashes and their provenance, so build_data.py runs on any machine without the research worktree.

Nothing is copied unless the source passes the extended analysis's own gates: all 7 of Sam's tables reproduced
('match'), every internal check exact, refit agreement >= 99.9%.

Usage (standard library only; run once whenever the research results change):
  python3 presentation/scripts/sync_rq3_sources.py --from <path to Sam/results/rq3_fingerprint> [--script <path to
          rq3_full_extended.py>]
"""
import argparse
import csv
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DEST = REPO / "presentation" / "data" / "sources" / "rq3_full"

SAM_TABLES = ["full_scores_main.csv", "full_scores_cross_round.csv", "full_scores_leave_one_source_out.csv",
              "full_per_class.csv", "full_identifiability_by_dataset.csv", "full_typography_controls.csv",
              "full_descriptives.csv"]
EXTENDED = ["full_ext_reproduction.csv", "full_ext_checks.csv", "full_ext_refit_check.csv",
            "full_ext_round_effects.csv", "full_ext_length_comparison.csv", "full_ext_confusion.csv",
            "full_ext_per_class_by_round.csv", "full_ext_permutation_importance.csv", "full_ext_fingerprints.csv",
            "full_ext_feature_patterns.csv", "full_ext_refit_disagreements.json"]
PROVENANCE = {
    "sam_tables": "Sam Wong's published full-corpus RQ3 tables (scripts/rq3_full.py, GCP VM 2026-12-02; 5 article-grouped "
                  "folds x 1 repeat), committed on branch refactor (601c565) in Sam/results/rq3_fingerprint/",
    "extended": "Extended RQ3 analysis v2 (scripts/rq3_full_extended.py, worktree rq3-full-extended) run on Sam's cached "
                "full-corpus files (commit 44ff5e0, rq2_rq3_data/); reproduces all 7 of Sam's tables exactly",
}


RELATIVISE = {"full_ext_reproduction.csv": "reference"}   # file -> column holding absolute paths


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="src", type=Path, required=True, help="Sam/results/rq3_fingerprint of the run")
    ap.add_argument("--script", type=Path, help="rq3_full_extended.py that produced the outputs (hash recorded)")
    a = ap.parse_args()
    src = a.src.resolve()
    missing = [f for f in SAM_TABLES + EXTENDED if not (src / f).exists()]
    if missing:
        raise SystemExit(f"missing in {src}: {missing}")

    # gates of the extended analysis
    rep = list(csv.DictReader((src / "full_ext_reproduction.csv").open()))
    if len(rep) != 7 or any(r["status"] != "match" for r in rep):
        raise SystemExit(f"reproduction gate failed: {[(r['table'], r['status']) for r in rep]}")
    chk = list(csv.DictReader((src / "full_ext_checks.csv").open()))
    bad = [r["check"] for r in chk if abs(float(r["value"]) - float(r["expected"])) > 1e-9]
    if bad:
        raise SystemExit(f"internal checks failed: {bad}")
    ref = next(csv.DictReader((src / "full_ext_refit_check.csv").open()))
    if float(ref["value"]) < 0.999:
        raise SystemExit(f"refit agreement {ref['value']} < 0.999")

    DEST.mkdir(parents=True, exist_ok=True)
    files = []
    for f in SAM_TABLES + EXTENDED:
        entry = {"file": f, "origin": "sam_tables" if f in SAM_TABLES else "extended",
                 "origin_path": f"Sam/results/rq3_fingerprint/{f}"}
        if f in RELATIVISE:
            # the reproduction table records where each reference table was read; keep it repo-relative, so no
            # machine-specific path (or user name) is copied into the presentation
            rows = list(csv.DictReader((src / f).open(newline="", encoding="utf-8")))
            for r in rows:
                v = r[RELATIVISE[f]]
                r[RELATIVISE[f]] = v[v.index("Sam/results/"):] if "Sam/results/" in v else Path(v).name
            with (DEST / f).open("w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
                w.writeheader(); w.writerows(rows)
            entry |= {"transform": f"column '{RELATIVISE[f]}' made repo-relative; all other cells verbatim",
                      "origin_sha256": sha(src / f)}
        else:
            shutil.copy2(src / f, DEST / f)
            assert sha(src / f) == sha(DEST / f)
        files.append(entry | {"sha256": sha(DEST / f), "bytes": (DEST / f).stat().st_size})
    manifest = {
        "_note": "Snapshot of validated full-corpus RQ3 result tables read by presentation/scripts/build_data.py. "
                 "Regenerate with presentation/scripts/sync_rq3_sources.py; do not edit by hand.",
        "copied": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "provenance": PROVENANCE,
        "extended_script_sha256": sha(a.script) if a.script else None,
        "gates": {"reproduction": {r["table"]: r["status"] for r in rep}, "internal_checks": f"{len(chk)} of {len(chk)} exact",
                  "refit_agreement": float(ref["value"]), "refit_n": int(ref["n"])},
        "files": files,
    }
    (DEST / "MANIFEST.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"copied {len(files)} files ({sum(x['bytes'] for x in files) / 1e6:.2f} MB) to {DEST.relative_to(REPO)}")


if __name__ == "__main__":
    main()
