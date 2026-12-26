"""
Task 4 helper: blind re-labelling consistency check (intra-annotator agreement).

Never modifies original labelling sheets.

Commands (from fitbuy/):
  python ml/check_consistency.py sample --sheet flipkart --n 50 --seed 99
  python ml/check_consistency.py sample --sheet amazon --n 50 --seed 99
  python ml/check_consistency.py compare --sheet flipkart
  python ml/check_consistency.py compare --sheet amazon
"""
import argparse
from pathlib import Path
import pandas as pd

CONFIG = {
    "flipkart": {
        "source": Path("data/labelled/human/flipkart_main_1000_test200_labelled.csv"),
        "sample_out": Path("data/labelled/consistency_sample_flipkart.csv"),
        "id_col": "item_id",
        "text_col": "cleaned_review",
        "star_col": "rating_stars",
        "type_col": "review_type",
    },
    "amazon": {
        "source": Path("data/labelled/human/amazon_test_400_labelled.csv"),
        "sample_out": Path("data/labelled/consistency_sample_amazon.csv"),
        "id_col": "sentence_id",
        "text_col": "sentence",
        "star_col": "stars",
        "type_col": "sentence_type",
    },
}


def cohen_kappa(a: pd.Series, b: pd.Series):
    if len(a) == 0:
        return None
    po = float((a == b).mean())
    labels = sorted(set(a) | set(b))
    pe = sum(float((a == lbl).mean()) * float((b == lbl).mean()) for lbl in labels)
    if pe == 1.0:
        return 1.0 if po == 1.0 else 0.0
    return (po - pe) / (1.0 - pe)


def cmd_sample(sheet: str, n: int, seed: int):
    cfg = CONFIG[sheet]
    df = pd.read_csv(cfg["source"], dtype=str, keep_default_na=False)
    type_col = cfg["type_col"]
    pool = df[
        (df["split"] == "test")
        & (df[type_col].str.strip() != "")
        & (df["aspect"].str.strip() != "")
        & (df["sentiment"].str.strip() != "")
    ]
    if len(pool) == 0:
        print(
            f"No fully labelled test rows found in {cfg['source']}. "
            f"Finish labelling test rows first, then re-run this command."
        )
        return

    k = min(n, len(pool))
    sub = pool.sample(n=k, random_state=seed).reset_index(drop=True)
    # Blind sheet: strip original labels so re-labelling is independent
    out = pd.DataFrame(
        {
            cfg["id_col"]: sub[cfg["id_col"]],
            cfg["star_col"]: sub[cfg["star_col"]],
            cfg["text_col"]: sub[cfg["text_col"]],
            type_col: "",
            "aspect": "",
            "sentiment": "",
            "notes": "",
        }
    )
    out.to_csv(cfg["sample_out"], index=False, encoding="utf-8")
    print(f"Wrote blind consistency sheet: {cfg['sample_out']} ({len(out)} rows from {len(pool)} labelled test rows)")


def cmd_compare(sheet: str):
    cfg = CONFIG[sheet]
    if not cfg["sample_out"].exists():
        print(f"Missing blind sample file: {cfg['sample_out']} (run 'sample' first)")
        return

    orig = pd.read_csv(cfg["source"], dtype=str, keep_default_na=False)
    relbl = pd.read_csv(cfg["sample_out"], dtype=str, keep_default_na=False)
    id_col = cfg["id_col"]
    type_col = cfg["type_col"]

    merged = relbl.merge(
        orig[[id_col, type_col, "aspect", "sentiment"]],
        on=id_col,
        suffixes=("_r2", "_r1"),
    )
    done = merged[
        (merged[f"{type_col}_r2"].str.strip() != "")
        & (merged["aspect_r2"].str.strip() != "")
        & (merged["sentiment_r2"].str.strip() != "")
    ].copy()
    if len(done) == 0:
        print(f"No re-labelled rows found in {cfg['sample_out']} yet.")
        return

    print(f"\n=== Consistency Report: {sheet} ({len(done)}/{len(merged)} re-labelled) ===")
    for col in [type_col, "aspect", "sentiment"]:
        a = done[f"{col}_r1"].str.strip()
        b = done[f"{col}_r2"].str.strip()
        agree = float((a == b).mean()) * 100.0
        kappa = cohen_kappa(a, b)
        print(f"  {col:<14} agreement={agree:5.1f}%  cohen_kappa={kappa:.3f}")

    exact_all = (
        (done[f"{type_col}_r1"].str.strip() == done[f"{type_col}_r2"].str.strip())
        & (done["aspect_r1"].str.strip() == done["aspect_r2"].str.strip())
        & (done["sentiment_r1"].str.strip() == done["sentiment_r2"].str.strip())
    )
    print(f"  {'ALL 3 EXACT':<14} agreement={float(exact_all.mean())*100.0:5.1f}% ({int(exact_all.sum())}/{len(done)})")

    dis = done[~exact_all]
    if len(dis) > 0:
        print(f"\nDisagreements ({len(dis)}):")
        for row in dis.itertuples(index=False):
            rid = getattr(row, id_col)
            txt = getattr(row, cfg["text_col"])[:100]
            r1 = (getattr(row, f"{type_col}_r1"), row.aspect_r1, row.sentiment_r1)
            r2 = (getattr(row, f"{type_col}_r2"), row.aspect_r2, row.sentiment_r2)
            print(f"  - {rid}: round1={r1} vs round2={r2} | {txt}")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_s = sub.add_parser("sample")
    p_s.add_argument("--sheet", choices=["flipkart", "amazon"], required=True)
    p_s.add_argument("--n", type=int, default=50)
    p_s.add_argument("--seed", type=int, default=99)

    p_c = sub.add_parser("compare")
    p_c.add_argument("--sheet", choices=["flipkart", "amazon"], required=True)

    args = parser.parse_args()
    if args.cmd == "sample":
        cmd_sample(args.sheet, args.n, args.seed)
    else:
        cmd_compare(args.sheet)


if __name__ == "__main__":
    main()
