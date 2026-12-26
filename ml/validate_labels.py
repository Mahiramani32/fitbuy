"""
Read-only validator for FitBuy labelling sheets (Tasks 2, 3, and 5).

Checks progress, allowed label values, cross-column consistency rules, and
class balance WITHOUT modifying any CSV.

Usage (from fitbuy/):
  python ml/validate_labels.py
"""
from pathlib import Path
import pandas as pd

VALID_TYPES = {"product", "seller_delivery", "mixed", "irrelevant"}
VALID_ASPECTS = {
    "insulation",
    "leakage",
    "weight",
    "portability",
    "durability",
    "cleaning",
    "design_usability",
    "value",
    "other",
    "none",
}
VALID_SENTIMENTS = {"positive", "negative", "neutral", "none"}

SHEETS = [
    ("Flipkart main", Path("data/labelled/human/flipkart_main_1000_test200_labelled.csv"), "review_type", "item_id"),
    ("Flipkart extra test", Path("data/labelled/human/flipkart_extra_test_160_labelled.csv"), "review_type", "item_id"),
    ("Flipkart weight test", Path("data/labelled/human/flipkart_weight_test_40_labelled.csv"), "review_type", "item_id"),
    ("Amazon test", Path("data/labelled/human/amazon_test_400_labelled.csv"), "sentence_type", "sentence_id"),
]


def norm(series: pd.Series) -> pd.Series:
    return series.fillna("").astype(str).str.strip()


def validate_sheet(name: str, path: Path, type_col: str, id_col: str):
    print(f"\n=== {name}: {path} ===")
    if not path.exists():
        print("  FILE NOT FOUND")
        return

    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    for col in [type_col, "aspect", "sentiment", "notes"]:
        df[col] = norm(df[col])

    print(f"  Total rows: {len(df):,}")
    for split_name, grp in df.groupby("split"):
        done = (grp[type_col] != "") & (grp["aspect"] != "") & (grp["sentiment"] != "")
        partial = (
            (grp[type_col] != "") | (grp["aspect"] != "") | (grp["sentiment"] != "")
        ) & (~done)
        print(
            f"  split={split_name:<5} total={len(grp):>4}  "
            f"complete={int(done.sum()):>4}  partial={int(partial.sum()):>4}  "
            f"empty={int((~done & ~partial).sum()):>4}"
        )

    issues = []

    for idx, row in df.iterrows():
        t, a, s = row[type_col], row["aspect"], row["sentiment"]
        if t == "" and a == "" and s == "":
            continue
        rid = row[id_col]
        if t == "" or a == "" or s == "":
            issues.append((rid, f"incomplete row: {type_col}={t!r}, aspect={a!r}, sentiment={s!r}"))
            continue
        if t not in VALID_TYPES:
            issues.append((rid, f"invalid {type_col}: {t!r}"))
        if a not in VALID_ASPECTS:
            issues.append((rid, f"invalid aspect: {a!r}"))
        if s not in VALID_SENTIMENTS:
            issues.append((rid, f"invalid sentiment: {s!r}"))
        if t in {"seller_delivery", "irrelevant"} and (a != "none" or s != "none"):
            issues.append(
                (rid, f"{type_col}={t} should have aspect=none and sentiment=none (got {a}, {s})")
            )
        if t in {"product", "mixed"} and (a == "none" or s == "none"):
            issues.append(
                (rid, f"{type_col}={t} should not have aspect=none or sentiment=none (got {a}, {s})")
            )

    if issues:
        print(f"  Issues found: {len(issues)}")
        for rid, msg in issues[:25]:
            print(f"    - {rid}: {msg}")
        if len(issues) > 25:
            print(f"    ... and {len(issues) - 25} more")
    else:
        print("  Issues found: 0")

    labelled = df[(df[type_col] != "") & (df["aspect"] != "") & (df["sentiment"] != "")]
    if len(labelled) > 0:
        print(f"  {type_col} counts: {labelled[type_col].value_counts().to_dict()}")
        print(f"  aspect counts:    {labelled['aspect'].value_counts().to_dict()}")
        print(f"  sentiment counts: {labelled['sentiment'].value_counts().to_dict()}")


def main():
    for name, path, type_col, id_col in SHEETS:
        validate_sheet(name, path, type_col, id_col)


if __name__ == "__main__":
    main()
