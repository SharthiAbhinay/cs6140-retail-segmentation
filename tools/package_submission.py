"""Build the submission zip with the recommended structure.

    python tools/package_submission.py
        -> creates Sharthi_Abhinay_CS6140_MiniProject.zip next to the project folder
    python tools/package_submission.py --name Machine_Learning_Project.zip

Included: code, configs, tests, tools, README, requirements, processed data, results for CA_1, TX_1 and the
replication, and the report (.tex and .pdf).
Excluded: Python environments (.ML, .venv), git history, caches, the raw Kaggle CSVs (only the placeholder note is
kept; they can be downloaded again), synthetic data, and fast/synthetic results.
"""
from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = ["README.md", "requirements.txt", ".gitignore", "config.yaml", "config_synthetic.yaml", "run.py",
         "compare_stores.py", "data/raw/PUT_M5_FILES_HERE.txt"]
FOLDERS = ["src", "tests", "tools", "data/processed", "results/CA_1", "results/TX_1", "results/replication",
           "report"]
SKIP_PARTS = {"__pycache__", ".ipynb_checkpoints"}
SKIP_SUFFIXES = {".pyc", ".aux", ".log", ".out", ".toc", ".synctex", ".zip"}


def collect() -> list:
    found = [ROOT / f for f in FILES if (ROOT / f).is_file()]
    for folder in FOLDERS:
        base = ROOT / folder
        if not base.exists():
            print(f"warning: {folder} not found, skipping it")
            continue
        for p in sorted(base.rglob("*")):
            rel_parts = set(p.relative_to(ROOT).parts)
            if p.is_file() and not rel_parts & SKIP_PARTS and p.suffix not in SKIP_SUFFIXES:
                found.append(p)
    return found


def main(argv=None):
    ap = argparse.ArgumentParser(description="Build the project submission zip.")
    ap.add_argument("--name", default="Sharthi_Abhinay_CS6140_MiniProject.zip", help="zip file name")
    ap.add_argument("--folder", default="Machine_Learning_Project", help="top-level folder inside the zip")
    ap.add_argument("--out-dir", default=str(ROOT.parent), help="where to write the zip (default: next to the project)")
    args = ap.parse_args(argv)

    if not (ROOT / "report" / "report.pdf").exists():
        print("note: report/report.pdf not found -- compile the report first if it should be included")
    files = collect()
    out = Path(args.out_dir) / args.name
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            z.write(p, Path(args.folder) / p.relative_to(ROOT))
    raw_mb = sum(p.stat().st_size for p in files) / 1e6
    print(f"Wrote {out}")
    print(f"  {len(files)} files, {raw_mb:.1f} MB uncompressed, {out.stat().st_size / 1e6:.1f} MB zipped")


if __name__ == "__main__":
    main()
