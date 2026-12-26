"""
Prepare Dataset A (Flipkart bottle reviews) for FitBuy.

Reads:
  data/raw/cleaned_reviews.csv (unchanged)

Writes:
  data/processed/product_stats.csv
  data/processed/flipkart_clean.csv
  data/labelled/labelling_sheet_flipkart.csv
  data/specs_starter.csv

Usage (from fitbuy/):
  python ml/prepare_flipkart.py
"""
from pathlib import Path
import re

import pandas as pd

RAW_PATH = Path("data/raw/cleaned_reviews.csv")
PROCESSED_DIR = Path("data/processed")
LABELLED_DIR = Path("data/labelled")

STATS_OUT = PROCESSED_DIR / "product_stats.csv"
CLEAN_OUT = PROCESSED_DIR / "flipkart_clean.csv"
LABEL_OUT = LABELLED_DIR / "labelling_sheet_flipkart.csv"
SPECS_OUT = Path("data/specs_starter.csv")

MIN_WORDS = 6
N_LABEL = 1000
N_TEST = 200
SEED = 42

# Keyword hints only (convenience for manual labelling, NOT final labels).
HINTS = {
    "insulation": r"\b(?:cold|hot|temperature|insulat|warm|chill|hours|hr|hrs)\b|insulat",
    "leakage": r"leak|spill|seal|drip",
    "weight": r"heavy|weight|light weight|lightweight",
    "portability": r"carry|portable|fit|bag|handle|size|compact",
    "durability": r"dent|paint|rust|break|broke|crack|strong|sturdy|quality|durab",
    "cleaning": r"clean|smell|stain|wash",
    "design_usability": r"look|color|colour|design|grip|lid|cap|open|easy use",
    "value": r"price|value|money|worth|cheap|costly",
}
SELLER_HINT = (
    r"deliver|courier|shipping|packag|packing|seller|refund|return|replace|"
    r"wrong|damaged|late"
)


def compute_hints(text: str) -> str:
    found = [aspect for aspect, pattern in HINTS.items() if re.search(pattern, text)]
    return ",".join(found)


def parse_capacity_ml(name: str):
    n = name.lower()
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:ml|millilit)", n)
    if m:
        return float(m.group(1))
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:l\b|lit|ltr|litre|liter)", n)
    if m:
        return float(m.group(1)) * 1000.0
    return None


def parse_material(name: str):
    n = name.lower()
    patterns = [
        ("stainless steel", r"stainless\s*steel|stainless|\bsteel\b|thermosteel"),
        ("copper", r"\bcopper\b"),
        ("glass", r"\bglass\b"),
        ("tritan plastic", r"\btritan\b"),
        ("plastic", r"\bplastic\b|\bbpa[- ]?free\b"),
        ("aluminium", r"\baluminium\b|\baluminum\b"),
    ]
    for label, pattern in patterns:
        if re.search(pattern, n):
            return label
    return None


def parse_brand(name: str):
    parts = name.strip().split()
    return parts[0] if parts else None


def show_sample(df: pd.DataFrame, title: str, n: int = 5):
    print(f"\n--- {title} (rows: {len(df):,}, cols: {len(df.columns)}) ---")
    print(df.head(n).to_string(index=False))


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    LABELLED_DIR.mkdir(parents=True, exist_ok=True)

    # Load raw file (never modified)
    df_raw = pd.read_csv(RAW_PATH)
    n_raw = len(df_raw)
    print(f"Loaded {RAW_PATH}: {n_raw:,} rows, {df_raw['product_name'].nunique():,} products")
    print(f"Columns: {list(df_raw.columns)}")
    print(f"Null counts before rename:\n{df_raw.isna().sum().to_dict()}")

    df = df_raw.rename(columns={"rating": "rating_stars"}).copy()
    df["cleaned_review"] = df["cleaned_review"].fillna("").astype(str).str.strip()

    # Check raw characteristics (for documentation)
    raw_words = df["cleaned_review"].str.split().str.len()
    n_empty = int((df["cleaned_review"] == "").sum())
    n_le3_words = int((raw_words <= 3).sum())
    n_dup_raw_text = int(df.duplicated(subset=["cleaned_review"]).sum())
    n_dup_raw_prod_text = int(df.duplicated(subset=["product_name", "cleaned_review"]).sum())
    print(
        f"Raw diagnostics: empty={n_empty:,}, <=3 words={n_le3_words:,} "
        f"({n_le3_words/n_raw*100:.1f}%), dup_text_global={n_dup_raw_text:,} "
        f"({n_dup_raw_text/n_raw*100:.1f}%), dup_prod_text={n_dup_raw_prod_text:,} "
        f"({n_dup_raw_prod_text/n_raw*100:.1f}%)"
    )

    # TASK A2: Product stats from ALL 77,405 rows (before cleaning)
    stats = (
        df.groupby("product_name", as_index=False)
        .agg(
            n_reviews=("rating_stars", "size"),
            mean_stars=("rating_stars", "mean"),
            overall_rating=("overall_rating", "first"),
        )
        .sort_values("n_reviews", ascending=False)
        .reset_index(drop=True)
    )
    stats["mean_stars"] = stats["mean_stars"].round(2)
    stats.to_csv(STATS_OUT, index=False)
    print(f"\n[TASK A2] Saved {STATS_OUT}: {len(stats):,} products")
    show_sample(stats, "product_stats.csv sample")

    # TASK A1: Clean Flipkart dataset
    df_nonempty = df[df["cleaned_review"] != ""].copy()
    n_after_nonempty = len(df_nonempty)

    df_nonempty["n_words"] = df_nonempty["cleaned_review"].str.split().str.len()
    df_len = df_nonempty[df_nonempty["n_words"] >= MIN_WORDS].copy()
    n_after_len = len(df_len)

    df_clean = df_len.drop_duplicates(subset=["product_name", "cleaned_review"]).copy()
    df_clean = df_clean.reset_index(drop=True)
    df_clean.insert(0, "review_id", [f"R{i:06d}" for i in range(len(df_clean))])
    df_clean["source_marketplace"] = "flipkart"

    clean_cols = [
        "review_id",
        "product_name",
        "source_marketplace",
        "rating_stars",
        "overall_rating",
        "title",
        "cleaned_review",
        "n_words",
    ]
    df_clean = df_clean[clean_cols]
    df_clean.to_csv(CLEAN_OUT, index=False)

    print(
        f"\n[TASK A1] Cleaning counts: raw={n_raw:,} -> non-empty={n_after_nonempty:,} "
        f"(-{n_raw - n_after_nonempty:,}) -> >={MIN_WORDS} words={n_after_len:,} "
        f"(-{n_after_nonempty - n_after_len:,}) -> dedup(product+text)={len(df_clean):,} "
        f"(-{n_after_len - len(df_clean):,})"
    )
    print(f"[TASK A1] Distinct products kept: {df_clean['product_name'].nunique():,}")
    show_sample(df_clean, "flipkart_clean.csv sample")

    # TASK A3: Labelling sheet (whole reviews, globally unique texts)
    pool = df_clean.drop_duplicates(subset=["cleaned_review"]).copy()
    print(f"\n[TASK A3] Globally unique text pool: {len(pool):,} rows")

    low = pool[pool["rating_stars"] <= 2]
    mid = pool[pool["rating_stars"] == 3]
    high = pool[pool["rating_stars"] >= 4]
    print(
        f"[TASK A3] Pool star buckets: 1-2 stars={len(low):,}, 3 stars={len(mid):,}, 4-5 stars={len(high):,}"
    )

    target_low = int(N_LABEL * 0.35)
    target_mid = int(N_LABEL * 0.20)
    n_low = min(len(low), target_low)
    n_mid = min(len(mid), target_mid)
    n_high = min(len(high), N_LABEL - n_low - n_mid)

    sample = pd.concat(
        [
            low.sample(n_low, random_state=SEED),
            mid.sample(n_mid, random_state=SEED),
            high.sample(n_high, random_state=SEED),
        ],
        ignore_index=True,
    )
    sample = sample.sample(frac=1, random_state=SEED).reset_index(drop=True)
    sample.insert(0, "item_id", [f"L{i:05d}" for i in range(1, len(sample) + 1)])
    sample["hint_aspects"] = sample["cleaned_review"].apply(compute_hints)
    sample["hint_seller_delivery"] = (
        sample["cleaned_review"].str.contains(SELLER_HINT, regex=True).astype(int)
    )

    test_idx = sample.sample(N_TEST, random_state=SEED).index
    sample["split"] = "train"
    sample.loc[test_idx, "split"] = "test"

    for col in ["review_type", "aspect", "sentiment", "notes"]:
        sample[col] = ""

    label_cols = [
        "item_id",
        "review_id",
        "split",
        "product_name",
        "rating_stars",
        "cleaned_review",
        "hint_aspects",
        "hint_seller_delivery",
        "review_type",
        "aspect",
        "sentiment",
        "notes",
    ]
    sample = sample[label_cols]
    sample.to_csv(LABEL_OUT, index=False)

    n_dup_texts_sheet = int(sample.duplicated(subset=["cleaned_review"]).sum())
    print(
        f"[TASK A3] Saved {LABEL_OUT}: {len(sample):,} rows "
        f"(1-2 stars={int((sample['rating_stars'] <= 2).sum())}, "
        f"3 stars={int((sample['rating_stars'] == 3).sum())}, "
        f"4-5 stars={int((sample['rating_stars'] >= 4).sum())}; "
        f"train={int((sample['split'] == 'train').sum())}, "
        f"test={int((sample['split'] == 'test').sum())})"
    )
    print(f"[TASK A3] Duplicate texts in labelling sheet: {n_dup_texts_sheet}")
    show_sample(sample, "labelling_sheet_flipkart.csv sample")

    # TASK A4: Specs starter table (top 30 products by n_reviews)
    top = stats.head(30).copy()
    top["brand"] = top["product_name"].apply(parse_brand)
    top["capacity_ml_parsed"] = top["product_name"].apply(parse_capacity_ml)
    top["material_parsed"] = top["product_name"].apply(parse_material)
    for col in ["weight_g", "price_inr", "fits_bottle_holder", "source_url_note"]:
        top[col] = ""
    top.to_csv(SPECS_OUT, index=False)

    cap_fail = top[top["capacity_ml_parsed"].isna()]
    mat_fail = top[top["material_parsed"].isna()]
    print(
        f"\n[TASK A4] Saved {SPECS_OUT}: {len(top)} rows "
        f"(brand parsed={top['brand'].notna().sum()}, "
        f"capacity parsed={top['capacity_ml_parsed'].notna().sum()}, "
        f"material parsed={top['material_parsed'].notna().sum()})"
    )
    print(f"[TASK A4] Capacity parse failed ({len(cap_fail)} rows):")
    for idx, row in cap_fail.iterrows():
        print(f"  - row {idx}: {row['product_name']}")
    print(f"[TASK A4] Material parse failed ({len(mat_fail)} rows):")
    for idx, row in mat_fail.iterrows():
        print(f"  - row {idx}: {row['product_name']}")
    show_sample(top, "specs_starter.csv sample")


if __name__ == "__main__":
    main()
