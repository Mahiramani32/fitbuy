"""
Stream and filter Dataset B (Amazon Reviews 2023, Sports_and_Outdoors) for FitBuy.

Source URL:
  https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw/review_categories/Sports_and_Outdoors.jsonl

Notes:
  - Uses direct HTTPS line-by-line streaming via `requests` so the full ~9.26 GB
    JSONL file is NOT downloaded.
  - `datasets` library is not installed in this environment (Python 3.14), and
    `datasets >= 4.0` no longer supports `trust_remote_code=True` loading scripts.
  - Stops as soon as TARGET_ROWS (8,000) matching reviews are collected.

Writes:
  data/processed/amazon_bottles_raw.csv

Usage (from fitbuy/):
  python ml/stream_amazon_bottles.py
"""
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import time

import pandas as pd
import requests

URL = (
    "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/"
    "resolve/main/raw/review_categories/Sports_and_Outdoors.jsonl"
)
OUT_PATH = Path("data/processed/amazon_bottles_raw.csv")
TARGET_ROWS = 8000
SEED = 42

INCLUDE_RE = re.compile(r"\b(?:bottles?|flasks?|tumblers?|thermos(?:es)?)\b", re.IGNORECASE)
EXCLUDE_RE = re.compile(
    r"bottle opener|baby bottle|feeding bottle|bottle cage|spray bottle|\bwine\b",
    re.IGNORECASE,
)


def to_iso_date(ts_ms):
    if ts_ms is None:
        return ""
    try:
        return datetime.fromtimestamp(float(ts_ms) / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")
    except (ValueError, TypeError, OSError):
        return ""


def main():
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    scanned = 0
    matched_raw = 0
    excluded_count = 0
    empty_text_skipped = 0
    json_errors = 0
    rows = []

    print(f"Streaming from: {URL}")
    print(f"Target rows: {TARGET_ROWS:,}")

    with requests.get(URL, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        for raw_line in resp.iter_lines():
            if not raw_line:
                continue
            scanned += 1
            try:
                rec = json.loads(raw_line.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                json_errors += 1
                continue

            title = str(rec.get("title") or "")
            text = str(rec.get("text") or "")
            combined = f"{title}\n{text}"

            if not INCLUDE_RE.search(combined):
                continue
            matched_raw += 1

            if EXCLUDE_RE.search(combined):
                excluded_count += 1
                continue

            clean_text = text.strip()
            if not clean_text:
                empty_text_skipped += 1
                continue

            rows.append(
                {
                    "review_text": clean_text,
                    "rating_stars": rec.get("rating"),
                    "product_id": rec.get("parent_asin") or rec.get("asin") or "",
                    "review_date": to_iso_date(rec.get("timestamp")),
                    "source_marketplace": "amazon",
                }
            )

            if len(rows) % 1000 == 0:
                elapsed = time.time() - t0
                print(
                    f"  collected {len(rows):,}/{TARGET_ROWS:,} "
                    f"(scanned {scanned:,}, excluded {excluded_count:,}, elapsed {elapsed:.1f}s)",
                    flush=True,
                )

            if len(rows) >= TARGET_ROWS:
                break

    elapsed = time.time() - t0
    df = pd.DataFrame(rows)
    df.to_csv(OUT_PATH, index=False, encoding="utf-8")

    print("\n=== STREAMING SUMMARY ===")
    print(f"Elapsed: {elapsed:.1f}s")
    print(f"Lines scanned: {scanned:,}")
    print(f"Matched include filter: {matched_raw:,}")
    print(f"Dropped by exclude filter: {excluded_count:,}")
    print(f"Dropped empty text: {empty_text_skipped:,}")
    print(f"JSON/UTF-8 decode errors: {json_errors:,}")
    print(f"Saved: {OUT_PATH} ({len(df):,} rows)")
    print(f"Distinct products (parent_asin): {df['product_id'].nunique():,}")
    print(f"Duplicate review_text count: {int(df.duplicated(subset=['review_text']).sum()):,}")
    print(f"Date range: {df['review_date'].min()} to {df['review_date'].max()}")

    print("\nStar distribution:")
    star_counts = df["rating_stars"].value_counts().sort_index()
    for star, cnt in star_counts.items():
        print(f"  {star}: {cnt:,} ({cnt/len(df)*100:.1f}%)")

    word_lens = df["review_text"].str.split().str.len()
    char_lens = df["review_text"].str.len()
    print(f"Median review length: {word_lens.median():.1f} words ({char_lens.median():.1f} chars)")

    print("\n--- 5-row head sample ---")
    for i, row in df.head(5).iterrows():
        snippet = row["review_text"].replace("\n", " ")[:180]
        print(f"[{i}] {row['rating_stars']}* | {row['product_id']} | {row['review_date']} | {snippet}")

    print("\n--- 50 random rows (sanity check for real bottle reviews) ---")
    sample50 = df.sample(n=min(50, len(df)), random_state=SEED)
    for idx_num, (orig_idx, row) in enumerate(sample50.iterrows(), start=1):
        snippet = row["review_text"].replace("\n", " ")
        if len(snippet) > 200:
            snippet = snippet[:200] + "..."
        print(
            f"{idx_num:02d}. [row {orig_idx}] {row['rating_stars']}* | "
            f"{row['product_id']} | {row['review_date']} | {snippet}"
        )


if __name__ == "__main__":
    main()
