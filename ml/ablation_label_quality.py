"""
Does label quality or quantity matter more?

Trains the same TF-IDF + Logistic Regression model twice:
  ALL   = every row in train_final.csv (agreed rows + human-checked disagreement rows)
  EASY  = only rows where the two AI drafts already agreed (the less ambiguous rows)
and scores both on the same human-labelled test sets.

Run from fitbuy/:  python ml/ablation_label_quality.py
Writes results/ablation_label_quality.md
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from baseline_tfidf import (ROOT, check_files, TRAIN, ASPECTS_REAL, SENTS, load_tests, seller_yes, tfidf_lr, pick_C, md_table)

OUT = ROOT / "results/ablation_label_quality.md"
MAIN = "Flipkart main test (representative)"
AMZ = "Amazon test 400 (raw text, domain shift)"


def evaluate(tr):
    tests = load_tests()
    res = {}
    # seller content
    y = seller_yes(tr.review_type)
    m = tfidf_lr(pick_C(tr.cleaned_review, y)[0]).fit(tr.cleaned_review, y)
    for k in (MAIN, AMZ):
        d = tests[k]; yt = seller_yes(d.type); p = m.predict(d.text)
        res[f"seller F1 / {k.split()[0]}"] = precision_recall_fscore_support(yt, p, labels=[1], zero_division=0)[2][0]
    # aspect
    a = tr[tr.review_type.isin(["product", "mixed"]) & tr.aspect.isin(ASPECTS_REAL)]
    m = tfidf_lr(pick_C(a.cleaned_review, a.aspect)[0]).fit(a.cleaned_review, a.aspect)
    for k in (MAIN, AMZ):
        d = tests[k]; d = d[d.type.isin(["product", "mixed"]) & d.aspect.isin(ASPECTS_REAL)]; p = m.predict(d.text)
        res[f"aspect macro-F1 / {k.split()[0]}"] = f1_score(d.aspect, p, average="macro", zero_division=0)
    # sentiment
    s = tr[tr.review_type.isin(["product", "mixed"]) & tr.sentiment.isin(SENTS)]
    m = tfidf_lr(pick_C(s.cleaned_review, s.sentiment)[0]).fit(s.cleaned_review, s.sentiment)
    for k in (MAIN, AMZ):
        d = tests[k]; d = d[d.type.isin(["product", "mixed"]) & d.sentiment.isin(SENTS)]; p = m.predict(d.text)
        res[f"sentiment macro-F1 / {k.split()[0]}"] = f1_score(d.sentiment, p, average="macro", zero_division=0)
    return res


def main():
    check_files()
    tr = pd.read_csv(TRAIN, dtype=str, keep_default_na=False)
    easy = tr[tr.source == "agreed_by_two_drafts"]
    rows = []
    for name, d in [("ALL (agreed + human-checked)", tr), ("EASY only (drafts agreed)", easy)]:
        r = {"training set": name, "rows": len(d)}
        r.update(evaluate(d))
        rows.append(r)
    df = pd.DataFrame(rows)
    txt = ["# Ablation: more rows vs only the easy rows", "",
           "Same model, same test sets. Only the training rows differ. Test sets are small, so differences under about 0.05 should be treated as noise.", "",
           md_table(df, floatcols=[c for c in df.columns if "F1" in c]), ""]
    OUT.parent.mkdir(exist_ok=True); OUT.write_text("\n".join(txt), encoding="utf-8"); print("\n".join(txt))


if __name__ == "__main__":
    main()
