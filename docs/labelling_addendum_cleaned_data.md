# Labelling addendum: this dataset (whole reviews, not sentences)

`cleaned_reviews.csv` has no punctuation, so sentences can't be split. In `data/labelled/human/flipkart_main_1000_test200_labelled.csv` each row is **one whole review**. Use `docs/labelling_guide.md` with these changes:

| Guide says | For this dataset |
|---|---|
| `sentence_type` | Fill the column `review_type` (same four values: product, seller_delivery, mixed, irrelevant) |
| One aspect per sentence | Pick the **main** product aspect in `aspect`. Put others in `notes`, e.g. `aspect2=leakage;sentiment2=positive` |
| Sentiment of the aspect | Same. For a review with no clear aspect, use `other` or `none` |

## Things to know
- `hint_aspects` and `hint_seller_delivery` are keyword guesses to speed you up. They are **not labels** and are often wrong. Never copy them blindly.
- The text has lost words like "not", "no", "but", "very". A review that reads "leak proof" may originally have said "not leak proof". Use `rating_stars` as a clue, and if a review is truly ambiguous, write `ambiguous` in `notes` and skip it (do not guess).
- `split` is already set: 200 rows are `test` (locked), 800 are `train`. Label the **test rows first**. Never train on them or change their labels afterwards.
- Texts are unique across the sheet, so the same review can't appear in both train and test.
- Many reviews are generic ("good quality product"). Label those `irrelevant` with aspect `none`.

## Limitations to state in the README
- Text is pre-processed (stop words and punctuation removed), so negation is lost.
- Single marketplace (Flipkart), one category (bottles).
- Parsed capacity and material in `specs_starter.csv` come from product names by pattern matching, and weight and price are filled in by hand.
