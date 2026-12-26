# FitBuy

Personalised product decision assistant for water bottles. It reads reviews, separates product feedback from seller/delivery feedback, extracts aspect-level sentiment, adjusts ratings for the number of buyers, and ranks 2 to 5 shortlisted products against the user's own constraints and preferences, with review evidence.

**Status:** datasets prepared and test sets hand-labelled. Next: training labels, TF-IDF baseline, DistilBERT, ranking engine. No model trained yet.

## Folder guide
| Path | What it holds |
|---|---|
| `data/raw/` | Original downloads (never edited, gitignored) |
| `data/processed/` | Cleaned data (gitignored) |
| `data/labelled/human/` | Hand-labelled test sets (the evaluation ground truth) |
| `data/labelled/ai_drafts/` | AI labels: blind second-annotator test labels and training drafts |
| `data/specs_starter.csv` | Top 30 products: fill in weight, price, bottle-holder fit |
| `docs/` | Labelling guide (v1.1), dataset notes, annotation agreement |
| `ml/` | Data preparation and validation scripts |
| `backend/ frontend/ extension/ notebooks/` | Empty for now |

## Checks you can run (from this folder)
```
python ml/validate_labels.py          # validates all human label sheets
python ml/check_consistency.py --help # blind re-labelling for self-agreement
```

## Next steps
1. Human-check the training drafts (start with rows the two AI drafts disagree on), then build one training set.
2. Run the consistency check on 50 of your own test rows and add the score to `docs/annotation_agreement.md`.
3. Fill weight and price in `data/specs_starter.csv`.
4. Train the TF-IDF baseline, then DistilBERT. Evaluate on the human test sets.

## Limitations (keep updated)
- Flipkart text is pre-stripped (no punctuation, negation words lost).
- One category (bottles), English and Hinglish only.
- Parsed specs need manual verification.
- Targeted extra/weight test sets are not representative samples. Use them for per-class results only.

## Training labels workflow
1. `python ml/build_training_set.py prepare` writes `data/labelled/train_review/train_to_review.csv` (rows where the two AI drafts disagree) and a 40-row spot-check of agreed rows.
2. A human fills the `final_*` columns.
3. `python ml/build_training_set.py merge` writes `data/labelled/train_final.csv`.
