# Results summary (first full run)

Training data: 791 labelled Flipkart reviews (`train_final.csv`: 592 rows where two AI drafts agreed + 199 rows a human checked; 40 agreed rows were spot-checked by a human with no clear errors found).
Test data: human-labelled, never used for training or tuning. Main Flipkart test = 200 reviews, Amazon test = 400 raw-text sentences (different site and text style, so this measures domain shift).
DistilBERT numbers are mean over 3 random seeds, fixed settings (5 epochs, lr 5e-5). TF-IDF + Logistic Regression is the baseline. Test sets are small, so differences of a few points are noise.

## 1. Seller/delivery content (yes/no), F1 on the "yes" class
| Test set | yes cases | TF-IDF | DistilBERT | DistilBERT precision / recall |
|---|---|---|---|---|
| Flipkart main | 17 | 0.67 | 0.73 | 0.75 / 0.73 |
| Amazon | 26 | 0.06 | 0.34 | 0.54 / 0.26 |

## 2. Aspect (product/mixed reviews only)
| Test set | n | TF-IDF acc / macro-F1 | DistilBERT acc / macro-F1 | Majority-class acc |
|---|---|---|---|---|
| Flipkart main | 189 | 0.63 / 0.52 | 0.72 / 0.62 | 0.32 |
| Amazon | 257 | 0.42 / 0.36 | 0.56 / 0.58 | 0.10 |

Strong aspects (DistilBERT F1, Flipkart main): insulation 0.90, leakage 0.79. Weaker: durability 0.60, design_usability 0.60, value 0.63. Aspects with fewer than 10 test examples (weight, portability, cleaning, other) are not reliably evaluated on the main test.

## 3. Sentiment (product/mixed reviews only)
| Test set | n | TF-IDF acc / macro-F1 | DistilBERT acc / macro-F1 | Stars-only acc / macro-F1 |
|---|---|---|---|---|
| Flipkart main | 189 | 0.84 / 0.57 | 0.85 / 0.61 | 0.82 / 0.69 |
| Amazon | 257 | 0.59 / 0.40 | 0.64 / 0.47 | 0.70 / 0.52 |

On positive and negative reviews DistilBERT is strong on Flipkart (F1 0.86 and 0.88). It almost never gets the "neutral" class right (F1 about 0.1; only 6 neutral reviews in the main test), which pulls macro-F1 down. A rule that uses only the star rating still scores as well or better overall, so the text model has not beaten stars on sentiment. Where stars mislead (reviews of one specific aspect such as weight, on the weight-40 sheet) the text model does better: macro-F1 0.34 vs 0.23.

## What this does and does not show
- Fine-tuning DistilBERT clearly helps aspect classification, including on Amazon text it was not trained on.
- Seller-content detection improved but is still weak on Amazon (recall 0.26).
- Sentiment from text alone does not beat the star-rating rule overall.
- Training labels are partly AI-drafted (human-checked where the drafts disagreed); the test labels are human-made.
- Flipkart text was pre-stripped (no punctuation, negation words removed), which limits any text model.
