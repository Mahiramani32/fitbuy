"""
FitBuy ranking engine (v1).

For each product it builds
  * a smoothed overall rating that accounts for how many reviews back it (Bayesian average),
  * aspect scores (insulation, leakage, ...) from what review TEXT says, ignoring reviews the
    model thinks are not about the product itself, and
  * a ranking against the user's hard constraints and weighted preferences, with review quotes as evidence.

Run from anywhere:
  python ml/ranking.py --top 15                         # list popular products with their ids
  python ml/ranking.py --ids 3 17 25 --prefs insulation=3,leakage=2,weight=1 --min-capacity 750

Notes
  * Models here are the TF-IDF models (fast, run anywhere). The DistilBERT models can replace them later.
  * Weights in the final score are design choices, not tuned. Check them with real users.
  * Specs (weight_g, price_inr) come from data/specs_starter.csv. Empty cells are NEVER guessed:
    a product with an unknown value for a hard constraint is reported as "unverified".
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parent.parent
TRAIN = ROOT / "data/labelled/train_final.csv"
REVIEWS = ROOT / "data/processed/flipkart_clean.csv"
STATS = ROOT / "data/processed/product_stats.csv"
SPECS = ROOT / "data/specs_starter.csv"
ASPECTS = ["insulation", "leakage", "weight", "portability", "durability", "cleaning", "design_usability", "value", "other"]
MIN_MENTIONS = 5          # fewer mentions than this = "not enough evidence" for an aspect
PRIOR_M = 100             # prior strength for the smoothed rating (acts like 100 average reviews)
W_QUALITY, W_PREFS = 0.4, 0.6


# ---------- pure functions (tested in tests/test_ranking.py) ----------
def smoothed_rating(R, v, C, m=PRIOR_M):
    """Bayesian average: W = v/(v+m)*R + m/(v+m)*C. Few reviews -> pulled toward global mean C."""
    return (v / (v + m)) * R + (m / (v + m)) * C


def aspect_score(pos, neg, prior=1.0):
    """Share of positive mentions among positive+negative, with a small prior so 1 mention is not 100%."""
    return (pos + prior) / (pos + neg + 2 * prior)


def parse_prefs(text):
    out = {}
    for part in filter(None, (text or "").split(",")):
        k, v = part.split("=")
        k = k.strip()
        if k not in ASPECTS:
            raise SystemExit(f"Unknown aspect '{k}'. Choose from: {', '.join(ASPECTS)}")
        out[k] = float(v)
    return out


def check_constraints(spec, min_capacity=None, max_price=None, max_weight=None, material=None):
    """Return (ok, unverified_list, failed_list). Unknown values are 'unverified', never assumed."""
    failed, unverified = [], []

    def num(x):
        try:
            return float(x)
        except (TypeError, ValueError):
            return None
    for name, val, test in [
        ("capacity", num(spec.get("capacity_ml_parsed")), (lambda v: v >= min_capacity) if min_capacity else None),
        ("price", num(spec.get("price_inr")), (lambda v: v <= max_price) if max_price else None),
        ("weight", num(spec.get("weight_g")), (lambda v: v <= max_weight) if max_weight else None),
    ]:
        if test is None:
            continue
        if val is None:
            unverified.append(name)
        elif not test(val):
            failed.append(name)
    if material:
        mv = str(spec.get("material_parsed") or "").lower()
        if not mv:
            unverified.append("material")
        elif material.lower() not in mv:
            failed.append("material")
    return (not failed), unverified, failed


def final_score(quality, aspect_scores, prefs):
    """quality in 0..1; aspect_scores {aspect: score or None}; prefs {aspect: weight}."""
    if not prefs:
        return quality
    tot = sum(prefs.values())
    p = sum(w * (aspect_scores.get(a) if aspect_scores.get(a) is not None else 0.5) for a, w in prefs.items()) / tot
    return W_QUALITY * quality + W_PREFS * p


# ---------- models ----------
def _lr(C):
    return make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                         LogisticRegression(C=C, max_iter=2000, class_weight="balanced", random_state=42))


def fit_models():
    tr = pd.read_csv(TRAIN, dtype=str, keep_default_na=False)
    prod = tr[tr.review_type.isin(["product", "mixed"])]
    gate = _lr(10).fit(tr.cleaned_review, tr.review_type.isin(["product", "mixed"]).astype(int))      # is it about the product?
    seller = _lr(10).fit(tr.cleaned_review, tr.review_type.isin(["seller_delivery", "mixed"]).astype(int))
    asp = _lr(1).fit(prod[prod.aspect.isin(ASPECTS)].cleaned_review, prod[prod.aspect.isin(ASPECTS)].aspect)
    sen = _lr(30).fit(prod[prod.sentiment.isin(["positive", "negative", "neutral"])].cleaned_review,
                      prod[prod.sentiment.isin(["positive", "negative", "neutral"])].sentiment)
    return gate, seller, asp, sen


def annotate_reviews(rev):
    gate, seller, asp, sen = fit_models()
    t = rev.cleaned_review
    rev = rev.copy()
    rev["p_product"] = gate.predict_proba(t)[:, 1]
    rev["p_seller"] = seller.predict_proba(t)[:, 1]
    pa, ps = asp.predict_proba(t), sen.predict_proba(t)
    rev["aspect"] = asp.classes_[pa.argmax(1)]; rev["p_aspect"] = pa.max(1)
    rev["sentiment"] = sen.classes_[ps.argmax(1)]; rev["p_sent"] = ps.max(1)
    rev["about_product"] = rev.p_product >= 0.5
    rev["seller_comment"] = rev.p_seller >= 0.5
    return rev


def product_table(rev, stats):
    C = stats.overall_rating.mean()
    rows = []
    for name, g in rev.groupby("product_name"):
        st = stats[stats.product_name == name]
        if st.empty:
            continue
        st = st.iloc[0]
        e = g[g.about_product]
        row = {"product_name": name, "platform_rating": st.overall_rating, "n_reviews": int(st.n_reviews),
               "smoothed_rating": smoothed_rating(st.overall_rating, st.n_reviews, C),
               "reviews_analysed": len(g), "seller_comment_share": g.seller_comment.mean()}
        for a in ASPECTS:
            x = e[e.aspect == a]
            pos, neg = int((x.sentiment == "positive").sum()), int((x.sentiment == "negative").sum())
            row[f"{a}_pos"], row[f"{a}_neg"] = pos, neg
            row[f"{a}_score"] = aspect_score(pos, neg) if pos + neg >= MIN_MENTIONS else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def quotes(rev, name, aspect, sentiment, k=2):
    g = rev[(rev.product_name == name) & rev.about_product & (rev.aspect == aspect) & (rev.sentiment == sentiment) & (rev.n_words >= 4)]
    g = g.assign(conf=g.p_aspect * g.p_sent).sort_values("conf", ascending=False)
    return g.cleaned_review.head(k).tolist()


def load_all():
    rev = annotate_reviews(pd.read_csv(REVIEWS))
    stats = pd.read_csv(STATS)
    table = product_table(rev, stats)
    specs = pd.read_csv(SPECS, dtype=str, keep_default_na=False)
    return rev, stats, table, specs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, help="list the N products with most reviews and their ids")
    ap.add_argument("--ids", type=int, nargs="+", help="ids (from --top) of the products to compare")
    ap.add_argument("--prefs", default="", help="e.g. insulation=3,leakage=2,weight=1")
    ap.add_argument("--min-capacity", type=float); ap.add_argument("--max-price", type=float)
    ap.add_argument("--max-weight", type=float); ap.add_argument("--material")
    a = ap.parse_args()
    rev, stats, table, specs = load_all()
    table = table.sort_values("n_reviews", ascending=False).reset_index(drop=True)
    if a.top:
        print(table[["product_name", "platform_rating", "n_reviews", "smoothed_rating", "reviews_analysed"]].head(a.top).to_string())
        return
    if not a.ids:
        raise SystemExit("Give --top N to list products, or --ids ... to compare them.")
    prefs = parse_prefs(a.prefs)
    sp = specs.set_index("product_name").to_dict("index")
    res = []
    for i in a.ids:
        r = table.loc[i]
        ok, unver, failed = check_constraints(sp.get(r.product_name, {}), a.min_capacity, a.max_price, a.max_weight, a.material)
        ascores = {x: (None if np.isnan(r[f"{x}_score"]) else r[f"{x}_score"]) for x in ASPECTS}
        res.append((final_score(r.smoothed_rating / 5, ascores, prefs), ok, unver, failed, r, ascores))
    res.sort(key=lambda t: (not t[1], -t[0]))
    for rank, (sc, ok, unver, failed, r, ascores) in enumerate(res, 1):
        print(f"\n#{rank}  {r.product_name[:90]}")
        print(f"   score {sc:.2f} | platform rating {r.platform_rating} from {r.n_reviews} reviews -> smoothed {r.smoothed_rating:.2f}")
        if not ok:
            print(f"   EXCLUDED: fails {', '.join(failed)}")
        if unver:
            print(f"   unverified (spec missing): {', '.join(unver)}")
        for asp_name in (prefs or {}):
            s = ascores[asp_name]
            if s is None:
                print(f"   {asp_name}: not enough evidence (<{MIN_MENTIONS} mentions)")
                continue
            print(f"   {asp_name}: {s:.2f} ({int(r[asp_name+'_pos'])} positive / {int(r[asp_name+'_neg'])} negative mentions)")
            for sent in ("negative", "positive"):
                for q in quotes(rev, r.product_name, asp_name, sent, 1):
                    print(f"      [{sent}] \"{q[:110]}\"")
    print("\nNote: review text is pre-stripped Flipkart text; aspect labels come from a model (~63% aspect accuracy on our test set).")


if __name__ == "__main__":
    main()
