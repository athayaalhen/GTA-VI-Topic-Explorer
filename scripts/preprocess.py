"""
Langkah 3: preprocessing data mentah hasil scraping.

Input : data/raw/comments_raw.csv
Output: data/processed/comments_en.csv, data/processed/comments_id.csv,
        data/processed/preprocessing_stats.csv  (tabel jumlah data per tahap, untuk laporan)

Contoh:
    python scripts/preprocess.py
    python scripts/preprocess.py --min-words 5
"""
import argparse
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.preprocessing import run_pipeline  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=os.path.join(ROOT, "data", "raw", "comments_raw.csv"))
    parser.add_argument("--min-words", type=int, default=3)
    args = parser.parse_args()

    raw = pd.read_csv(args.input)
    results, stats = run_pipeline(raw, min_words=args.min_words)

    out_dir = os.path.join(ROOT, "data", "processed")
    os.makedirs(out_dir, exist_ok=True)
    for lang, df in results.items():
        path = os.path.join(out_dir, f"comments_{lang}.csv")
        df.to_csv(path, index=False)
        print(f"-> {path}: {len(df):,} komentar")
    stats.to_csv(os.path.join(out_dir, "preprocessing_stats.csv"), index=False)

    total = sum(len(df) for df in results.values())
    print(f"\nTotal data final: {total:,} ({' + '.join(f'{k}: {len(v):,}' for k, v in results.items())})")
    if total < 5000:
        print("!! Kurang dari 5.000. Tambah video di data/video_list.csv lalu scrape lagi.")


if __name__ == "__main__":
    main()
