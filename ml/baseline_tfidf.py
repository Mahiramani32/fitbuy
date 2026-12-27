"""
FitBuy baseline: TF-IDF + Logistic Regression vs trivial baselines.

Train : data/labelled/train_final.csv   (made by ml/build_training_set.py merge)
Test  : human-labelled sheets in data/labelled/human/ (never used for training or tuning)

Tasks
  1. seller_content : does the review contain seller/delivery content? (seller_delivery or mixed = yes)
  2. aspect         : which aspect (only rows whose true type is product/mixed)
  3. sentiment      : sentiment of that aspect (only product/mixed rows)

Run from the fitbuy/ folder:   python ml/baseline_tfidf.py
Writes results/baseline_results.md
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline

SEED = 42
ROOT = Path(__file__).resolve().parent.parent   # the fitbuy folder, wherever it is run from
H = ROOT / "data/labelled/human"
TRAIN = ROOT / "data/labelled/train_final.csv"
OUT = ROOT / "results/baseline_results.md"
ASPECTS_REAL = ["insulation", "leakage", "weight", "portability", "durability",
                "cleaning", "design_usability", "value", "other"]
SENTS = ["positive", "negative", "neutral"]
MIN_SUPPORT = 10


def seller_yes(t):
    return t.isin(["seller_delivery", "mixed"]).astype(int)


def load_tests():
    """Return {name: dataframe(text, stars, type, aspect, sentiment)} and a note on representativeness."""
    t = {}
    f = pd.read_csv(H / "flipkart_main_1000_test200_labelled.csv", dtype=str, keep_default_na=False)
    f = f[(f.split == "test") & (f.review_type != "")]
    t["Flipkart main test (representative)"] = f.rename(columns={"cleaned_review": "text", "rating_stars": "stars", "review_type": "type"})
    e = pd.read_csv(H / "flipkart_extra_test_160_labelled.csv", dtype=str, keep_default_na=False)
    t["Flipkart extra 160 (targeted, per-class only)"] = e.rename(columns={"cleaned_review": "text", "rating_stars": "stars", "review_type": "type"})
    w = pd.read_csv(H / "flipkart_weight_test_40_labelled.csv", dtype=str, keep_default_na=False)
    t["Flipkart weight 40 (targeted, per-class only)"] = w.rename(columns={"cleaned_review": "text", "rating_stars": "stars", "review_type": "type"})
    a = pd.read_csv(H / "amazon_test_400_labelled.csv", dtype=str, keep_default_na=False)
    t["Amazon test 400 (raw text, domain shift)"] = a.rename(columns={"sentence": "text", "sentence_type": "type"})
    for k, d in t.items():
        d["stars"] = pd.to_numeric(d["stars"], errors="coerce")
        t[k] = d[["text", "stars", "type", "aspect", "sentiment"]].reset_index(drop=True)
    return t


def stars_sentiment(stars):
    return np.where(stars >= 4, "positive", np.where(stars <= 2, "negative", "neutral"))


def tfidf_lr(C):
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        LogisticRegression(C=C, max_iter=2000, class_weight="balanced", random_state=SEED),
    )


def pick_C(X, y):
    """Choose C by 5-fold CV on TRAINING data only."""
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    y = pd.Series(y)
    n_min = y.value_counts().min()
    if n_min < 5:
        skf = StratifiedKFold(max(2, min(5, n_min)), shuffle=True, random_state=SEED)
    best, bc = -1, 1.0
    for C in [0.3, 1, 3, 10, 30]:
        s = cross_val_score(tfidf_lr(C), X, y, cv=skf, scoring="f1_macro").mean()
        if s > best:
            best, bc = s, C
    return bc, best


def per_class(y_true, y_pred, labels):
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    return pd.DataFrame({"class": labels, "precision": p, "recall": r, "f1": f, "support": s})


def md_table(df, floatcols=()):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if c in floatcols and isinstance(v, (float, np.floating)):
                cells.append(f"{v:.2f}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def check_files():
    need = [TRAIN] + [H / n for n in ["flipkart_main_1000_test200_labelled.csv", "flipkart_extra_test_160_labelled.csv", "flipkart_weight_test_40_labelled.csv", "amazon_test_400_labelled.csv"]]
    missing = [str(p) for p in need if not p.exists()]
    if missing:
        raise SystemExit("Missing files (upload them to the same paths):\n  " + "\n  ".join(missing))


def main():
    check_files()
    tr = pd.read_csv(TRAIN, dtype=str, keep_default_na=False)
    tr["stars"] = pd.to_numeric(tr["rating_stars"])
    tests = load_tests()

    # leakage check: identical texts in train and test
    train_texts = set(tr.cleaned_review.str.lower().str.strip())
    leak = {k: int(d.text.str.lower().str.strip().isin(train_texts).sum()) for k, d in tests.items()}

    out = ["# Baseline results: TF-IDF + Logistic Regression", "",
           f"Training rows: **{len(tr)}** (`train_final.csv`; labels = two AI drafts agreed, or human-checked where they disagreed). "
           f"Test sets are human-labelled and were never used for training or for choosing settings (C was chosen by 5-fold CV on training data only).", "",
           "Texts that also appear in the training data (leakage check): " + ", ".join(f"{k}: {v}" for k, v in leak.items()), "",
           "Targeted sheets (extra 160, weight 40) are NOT representative samples, so only per-class numbers are shown for them, never overall accuracy.", ""]

    # ---------- task 1: seller content ----------
    out += ["## Task 1: seller/delivery content (yes/no)", ""]
    ytr = seller_yes(tr.review_type)
    C, cv = pick_C(tr.cleaned_review, ytr)
    m = tfidf_lr(C).fit(tr.cleaned_review, ytr)
    out.append(f"Chosen C={C} (train CV macro-F1 {cv:.2f}). Positives in training: {int(ytr.sum())}.\n")
    rows = []
    for k, d in tests.items():
        y = seller_yes(d.type)
        pred = m.predict(d.text)
        maj = np.zeros(len(d), dtype=int)
        p, r, f, _ = precision_recall_fscore_support(y, pred, labels=[1], zero_division=0)
        rows.append({"test set": k, "n": len(d), "true yes": int(y.sum()),
                     "accuracy": accuracy_score(y, pred), "yes precision": p[0], "yes recall": r[0], "yes F1": f[0],
                     "always-no accuracy": accuracy_score(y, maj)})
    out.append(md_table(pd.DataFrame(rows), floatcols=["accuracy", "yes precision", "yes recall", "yes F1", "always-no accuracy"]))
    out.append("\nWith so few seller-content examples in the main test set, read precision/recall together with the 'true yes' count, not accuracy.\n")

    # ---------- task 2: aspect ----------
    out += ["## Task 2: aspect (only rows whose true type is product or mixed)", ""]
    atr = tr[tr.review_type.isin(["product", "mixed"]) & tr.aspect.isin(ASPECTS_REAL)]
    C, cv = pick_C(atr.cleaned_review, atr.aspect)
    m = tfidf_lr(C).fit(atr.cleaned_review, atr.aspect)
    maj_class = atr.aspect.value_counts().idxmax()
    out.append(f"Training rows: {len(atr)}. Chosen C={C} (train CV macro-F1 {cv:.2f}). Majority class = `{maj_class}`.\n")
    for k, d in tests.items():
        d = d[d.type.isin(["product", "mixed"]) & d.aspect.isin(ASPECTS_REAL)]
        if len(d) == 0:
            continue
        pred = m.predict(d.text)
        targeted = "targeted" in k
        head = f"### {k} (n={len(d)})"
        if not targeted:
            head += f": accuracy {accuracy_score(d.aspect, pred):.2f}, macro-F1 {f1_score(d.aspect, pred, average='macro', zero_division=0):.2f}; majority-class accuracy {(d.aspect == maj_class).mean():.2f}"
        out += [head, ""]
        pc = per_class(d.aspect, pred, ASPECTS_REAL)
        pc = pc[pc.support > 0].copy()
        pc["note"] = np.where(pc.support < MIN_SUPPORT, "too few to evaluate", "")
        out += [md_table(pc, floatcols=["precision", "recall", "f1"]), ""]

    # ---------- task 3: sentiment ----------
    out += ["## Task 3: sentiment (only rows whose true type is product or mixed)", ""]
    s_tr = tr[tr.review_type.isin(["product", "mixed"]) & tr.sentiment.isin(SENTS)]
    C, cv = pick_C(s_tr.cleaned_review, s_tr.sentiment)
    m = tfidf_lr(C).fit(s_tr.cleaned_review, s_tr.sentiment)
    maj_class = s_tr.sentiment.value_counts().idxmax()
    out.append(f"Training rows: {len(s_tr)}. Chosen C={C} (train CV macro-F1 {cv:.2f}). Compared with: majority class (`{maj_class}`) and a stars-only rule (4-5 positive, 3 neutral, 1-2 negative).\n")
    rows, tgt = [], []
    for k, d in tests.items():
        d = d[d.type.isin(["product", "mixed"]) & d.sentiment.isin(SENTS)]
        if len(d) == 0:
            continue
        pred = m.predict(d.text)
        sp = stars_sentiment(d.stars.fillna(3).values)
        if "targeted" in k:
            for name, pr in [("TF-IDF", pred), ("stars-only", sp)]:
                pc = per_class(d.sentiment, pr, SENTS)
                for r in pc.itertuples():
                    tgt.append({"test set": k, "method": name, "class": r.__dict__["_1"] if False else r[1], "F1": r.f1, "support": r.support})
            continue
        rows.append({"test set": k, "n": len(d),
                     "TF-IDF acc": accuracy_score(d.sentiment, pred),
                     "TF-IDF macro-F1": f1_score(d.sentiment, pred, average="macro", zero_division=0),
                     "stars-only acc": accuracy_score(d.sentiment, sp),
                     "stars-only macro-F1": f1_score(d.sentiment, sp, average="macro", zero_division=0),
                     "majority acc": (d.sentiment == maj_class).mean()})
    out.append(md_table(pd.DataFrame(rows), floatcols=["TF-IDF acc", "TF-IDF macro-F1", "stars-only acc", "stars-only macro-F1", "majority acc"]))
    if tgt:
        out += ["", "Targeted sheets, per-class F1 only:", "", md_table(pd.DataFrame(tgt), floatcols=["F1"])]
    out.append("\nAmazon stars belong to the whole review, not the labelled sentence, so the stars-only rule is weaker there by construction. Flipkart text has lost negation words, which limits any text-only model.\n")

    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
