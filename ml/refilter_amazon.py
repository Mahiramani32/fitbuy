"""Tighten the Amazon bottle sample and rebuild the sentence labelling sheet.
Usage (from fitbuy/): python ml/refilter_amazon.py
Rules are keyword-based, so some noise can remain: skim the output."""
import html, re, sys
import pandas as pd

src = "data/processed/amazon_bottles_raw.csv"
df = pd.read_csv(src)

def clean(t):
    t = html.unescape(str(t))
    t = re.sub(r"<br\s*/?>", "\n", t, flags=re.I)
    t = re.sub(r"\[\[VIDEOID:[^\]]*\]\]", " ", t)
    t = re.sub(r"<[^>]+>", " ", t)
    return re.sub(r"[ \t]+", " ", t).strip()

df["review_text"] = df["review_text"].map(clean)
t = df["review_text"].str.lower()

# Must clearly describe a drinking bottle/flask...
GOOD = r"water bottle|insulated bottle|vacuum|thermos|flask|tumbler|hydro ?flask|nalgene|yeti|camelbak|stainless steel bottle|this bottle|the bottle|my bottle|bottle (?:keeps|leak|lid|cap)|keeps? (?:water|drinks?|ice|coffee)|ice cold|stays? cold"
# ...and not be mainly about accessories or unrelated gear.
BAD = r"bottle cage|bottle holder|bottle sleeve|water bottle holder|bottle opener|spray bottle|baby bottle|feeding bottle|hydration (?:pack|bladder)|backpack|knife|pistol|holster|saddle|griddle|scoop|tarp|sleeping|tent|\bmat\b|\bbike\b|\bbicycle\b"
keep = t.str.contains(GOOD) & ~t.str.contains(BAD)
print(f"Reviews: {len(df):,} -> {int(keep.sum()):,} after tighter filter")
df = df[keep].drop_duplicates("review_text").reset_index(drop=True)
df.insert(0, "review_id", [f"A{i:06d}" for i in range(len(df))])
print(f"After dedup: {len(df):,}")
df.to_csv("data/processed/amazon_bottles_filtered.csv", index=False)

SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
rows = [(r.review_id, r.product_id, s.strip(), r.rating_stars)
        for r in df.itertuples() for s in SPLIT.split(r.review_text) if len(s.strip()) >= 25]
sent = pd.DataFrame(rows, columns=["review_id","product_id","sentence","stars"]).drop_duplicates("sentence")
print(f"Sentences (>=25 chars, unique): {len(sent):,}")
low = sent[sent.stars <= 2]; rest = sent[sent.stars > 2]
pick = pd.concat([low.sample(min(150, len(low)), random_state=42),
                  rest.sample(min(250, len(rest)), random_state=42)]).sample(frac=1, random_state=42)
pick.insert(0, "sentence_id", [f"AS{i:04d}" for i in range(1, len(pick)+1)])
pick["split"] = "test"
for c in ["sentence_type","aspect","sentiment","notes"]: pick[c] = ""
pick.to_csv("data/labelled/labelling_sheet_amazon_test.csv", index=False)
print("Sheet:", len(pick), "| stars:", pick.stars.value_counts().sort_index().to_dict())
print("Unfiltered leftovers (accessory words) in sheet:",
      int(pick.sentence.str.lower().str.contains(BAD).sum()))
