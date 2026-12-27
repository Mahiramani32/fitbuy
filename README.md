# FitBuy

Personalised product decision assistant for water bottles. It reads reviews, separates product feedback from seller/delivery feedback, extracts aspect-level sentiment, adjusts ratings for the number of buyers, and ranks 2 to 5 shortlisted products against the user's own constraints and preferences, with review evidence.

**Status:** datasets prepared, test sets hand-labelled, TF-IDF baseline and fine-tuned DistilBERT evaluated, ranking engine v1 working (command line). Next: fill product specs, API and web app, user testing.

## Main results (human-labelled test sets)
Fine-tuned DistilBERT clearly beats TF-IDF on aspect classification (Flipkart accuracy 0.63 -> 0.72, Amazon 0.42 -> 0.56). Seller-content detection improved but stays weak on Amazon text (recall 0.26). Sentiment from text does **not** beat a rule that uses only the star rating, so the system uses stars (smoothed by review count) for overall quality and the models for aspect evidence and product-vs-seller separation. Full tables and caveats: `docs/results_summary.md`, `results/`.

## Folder guide
| Path | What it holds |
|---|---|
| `data/raw/` | Original downloads (never edited, gitignored) |
| `data/processed/` | Cleaned data (gitignored) |
| `data/labelled/human/` | Hand-labelled test sets (the evaluation ground truth) |
| `data/labelled/ai_drafts/` | AI labels: blind second-annotator test labels and training drafts |
| `data/specs_starter.csv` | Top 30 products: fill in weight, price, bottle-holder fit |
| `docs/` | Labelling guide (v1.1), dataset notes, annotation agreement |
| `ml/` | Data preparation, training (`baseline_tfidf.py`, `train_distilbert.py`) and the ranking engine (`ranking.py`) |
| `results/` | Baseline, DistilBERT and ablation result tables |
| `tests/` | Unit tests for the ranking maths (`pytest tests`) |
| `backend/ frontend/ extension/ notebooks/` | Empty for now |

## Checks you can run (from this folder)
```
python ml/validate_labels.py          # validates all human label sheets
python ml/check_consistency.py --help # blind re-labelling for self-agreement
```

## Try the ranking engine
```
python ml/ranking.py --top 15                                              # list popular products and their ids
python ml/ranking.py --ids 4 6 8 --prefs insulation=3,leakage=2 --min-capacity 700
```
Unknown specs (price, weight) are reported as "unverified", never guessed. Aspect evidence needs at least 5 mentions, otherwise the output says "not enough evidence".

## Next steps
1. Fill weight and price in `data/specs_starter.csv` from product pages.
2. FastAPI backend and React front end on top of `ranking.py`.
3. Interview 10-15 buyers and check whether the rankings match what they would pick.
4. Optional: browser extension, price timing.

## Limitations (keep updated)
- Flipkart text is pre-stripped (no punctuation, negation words lost).
- One category (bottles), English and Hinglish only.
- Parsed specs need manual verification.
- Only ~20 reviews per product are available, so aspect evidence is thin (leakage has 5+ mentions for only 48 of 632 products; weight for 26).
- Several Flipkart size variants share the same reviews, so their aspect evidence is identical.
- Ranking weights (40% overall quality, 60% preferences) are design choices, not tuned.
- Targeted extra/weight test sets are not representative samples. Use them for per-class results only.

## Training labels workflow
1. `python ml/build_training_set.py prepare` writes `data/labelled/train_review/train_to_review.csv` (rows where the two AI drafts disagree) and a 40-row spot-check of agreed rows.
2. A human fills the `final_*` columns.
3. `python ml/build_training_set.py merge` writes `data/labelled/train_final.csv`.
