"""
Build the final Flipkart TRAINING labels from the two AI drafts plus your checks.

Step 1 - prepare (makes the files you review):
  python ml/build_training_set.py prepare
  Writes into data/labelled/train_review/:
    train_to_review.csv     rows where the two drafts disagree (or one is blank). YOU decide these.
    train_spotcheck_40.csv  40 random rows where they agree. Mark each yes/no to measure draft quality.

Step 2 - merge (after you filled the final_* columns):
  python ml/build_training_set.py merge
  Writes data/labelled/train_final.csv = agreed rows + your decisions.
  Rows you leave blank in train_to_review.csv are left out (and counted).

Test rows are never touched. Only the 800 `train` rows are used.
"""
import sys
from pathlib import Path

import pandas as pd

D = Path("data/labelled")
OUT = D / "train_review"
A_PATH = D / "ai_drafts/flipkart_train800_draft_antigravity.csv"
C_PATH = D / "ai_drafts/flipkart_train800_draft_claude.csv"
TYPES = {"product", "seller_delivery", "mixed", "irrelevant"}
ASPECTS = {"insulation", "leakage", "weight", "portability", "durability", "cleaning",
           "design_usability", "value", "other", "none"}
SENTS = {"positive", "negative", "neutral", "none"}


def rd(p):
    return pd.read_csv(p, dtype=str, keep_default_na=False)


def load_pairs():
    a, c = rd(A_PATH), rd(C_PATH)
    m = a.merge(c, on="item_id", suffixes=("_a", "_c"))
    m["cleaned_review"] = m["cleaned_review_a"]
    for col in ["review_type", "aspect", "sentiment"]:
        m[f"{col}_a"] = m[f"{col}_a"].str.strip()
        m[f"{col}_c"] = m[f"{col}_c"].str.strip()
    m["blank_a"] = (m.review_type_a == "") | (m.aspect_a == "") | (m.sentiment_a == "")
    m["type_diff"] = m.review_type_a != m.review_type_c
    m["aspect_diff"] = m.aspect_a != m.aspect_c
    m["sent_diff"] = m.sentiment_a != m.sentiment_c
    m["agree"] = ~(m.blank_a | m.type_diff | m.aspect_diff | m.sent_diff)
    return m


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    m = load_pairs()
    dis = m[~m.agree].copy()
    dis["priority"] = 3
    dis.loc[dis.aspect_diff, "priority"] = 2
    dis.loc[dis.type_diff | dis.blank_a, "priority"] = 1
    dis = dis.sort_values(["priority", "item_id"])
    cols = pd.DataFrame({
        "item_id": dis.item_id, "priority": dis.priority,
        "rating_stars": dis.rating_stars, "cleaned_review": dis.cleaned_review,
        "A_type": dis.review_type_a, "A_aspect": dis.aspect_a, "A_sentiment": dis.sentiment_a,
        "A_notes": dis.notes,
        "B_type": dis.review_type_c, "B_aspect": dis.aspect_c, "B_sentiment": dis.sentiment_c,
        "B_confidence": dis.confidence_a,
    })
    for c in ["final_review_type", "final_aspect", "final_sentiment", "final_notes"]:
        cols[c] = ""
    cols.to_csv(OUT / "train_to_review.csv", index=False)
    agreed = m[m.agree]
    spot = agreed.sample(40, random_state=7)
    pd.DataFrame({
        "item_id": spot.item_id, "rating_stars": spot.rating_stars, "cleaned_review": spot.cleaned_review,
        "agreed_type": spot.review_type_a, "agreed_aspect": spot.aspect_a, "agreed_sentiment": spot.sentiment_a,
        "label_correct_yes_or_no": "", "your_correction": "",
    }).to_csv(OUT / "train_spotcheck_40.csv", index=False)
    print(f"Rows total: {len(m)} | both drafts agree on everything: {len(agreed)} | to review: {len(dis)}")
    print(f"  priority 1 (type differs or a draft is blank): {(dis.priority == 1).sum()}")
    print(f"  priority 2 (aspect differs):                   {(dis.priority == 2).sum()}")
    print(f"  priority 3 (only sentiment differs):           {(dis.priority == 3).sum()}")
    print(f"Wrote {OUT/'train_to_review.csv'} and {OUT/'train_spotcheck_40.csv'}")


def merge():
    m = load_pairs()
    rev = rd(OUT / "train_to_review.csv")
    bad, rows = [], []
    for r in rev.itertuples():
        t, a, s = r.final_review_type.strip(), r.final_aspect.strip(), r.final_sentiment.strip()
        if not (t or a or s):
            continue  # left undecided -> excluded
        err = []
        if t not in TYPES: err.append(f"type '{t}'")
        if a not in ASPECTS: err.append(f"aspect '{a}'")
        if s not in SENTS: err.append(f"sentiment '{s}'")
        if not err:
            if t in {"seller_delivery", "irrelevant"} and (a != "none" or s != "none"):
                err.append("seller_delivery/irrelevant needs aspect none and sentiment none")
            if t in {"product", "mixed"} and (a == "none" or s == "none"):
                err.append("product/mixed needs a real aspect and sentiment")
        if err:
            bad.append((r.item_id, "; ".join(err)))
        else:
            rows.append((r.item_id, r.rating_stars, r.cleaned_review, t, a, s, r.final_notes, "human_checked"))
    if bad:
        print("FIX THESE ROWS in train_to_review.csv, then run merge again:")
        for i, e in bad: print("  ", i, "->", e)
        sys.exit(1)
    ag = m[m.agree]
    auto = [(r.item_id, r.rating_stars, r.cleaned_review, r.review_type_a, r.aspect_a, r.sentiment_a, "", "agreed_by_two_drafts")
            for r in ag.itertuples()]
    out = pd.DataFrame(auto + rows, columns=["item_id", "rating_stars", "cleaned_review", "review_type", "aspect",
                                             "sentiment", "notes", "source"])
    out.to_csv(D / "train_final.csv", index=False)
    left = len(rev) - len(rows)
    print(f"train_final.csv: {len(out)} rows = {len(auto)} agreed + {len(rows)} human-checked ({left} left undecided, excluded)")
    print(out.review_type.value_counts().to_dict())


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in {"prepare", "merge"}:
        sys.exit(__doc__)
    prepare() if sys.argv[1] == "prepare" else merge()
