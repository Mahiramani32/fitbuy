# Baseline results: TF-IDF + Logistic Regression

Training rows: **791** (`train_final.csv`; labels = two AI drafts agreed, or human-checked where they disagreed). Test sets are human-labelled and were never used for training or for choosing settings (C was chosen by 5-fold CV on training data only).

Texts that also appear in the training data (leakage check): Flipkart main test (representative): 0, Flipkart extra 160 (targeted, per-class only): 0, Flipkart weight 40 (targeted, per-class only): 0, Amazon test 400 (raw text, domain shift): 0

Targeted sheets (extra 160, weight 40) are NOT representative samples, so only per-class numbers are shown for them, never overall accuracy.

## Task 1: seller/delivery content (yes/no)

Chosen C=10 (train CV macro-F1 0.74). Positives in training: 62.

| test set | n | true yes | accuracy | yes precision | yes recall | yes F1 | always-no accuracy |
|---|---|---|---|---|---|---|---|
| Flipkart main test (representative) | 200 | 17 | 0.95 | 0.90 | 0.53 | 0.67 | 0.92 |
| Flipkart extra 160 (targeted, per-class only) | 160 | 49 | 0.90 | 0.97 | 0.69 | 0.81 | 0.69 |
| Flipkart weight 40 (targeted, per-class only) | 40 | 4 | 0.95 | 1.00 | 0.50 | 0.67 | 0.90 |
| Amazon test 400 (raw text, domain shift) | 400 | 26 | 0.93 | 0.20 | 0.04 | 0.06 | 0.94 |

With so few seller-content examples in the main test set, read precision/recall together with the 'true yes' count, not accuracy.

## Task 2: aspect (only rows whose true type is product or mixed)

Training rows: 722. Chosen C=1 (train CV macro-F1 0.60). Majority class = `insulation`.

### Flipkart main test (representative) (n=189): accuracy 0.63, macro-F1 0.52; majority-class accuracy 0.32

| class | precision | recall | f1 | support | note |
|---|---|---|---|---|---|
| insulation | 0.78 | 0.90 | 0.84 | 60 |  |
| leakage | 0.67 | 0.53 | 0.59 | 19 |  |
| weight | 0.50 | 0.62 | 0.56 | 8 | too few to evaluate |
| portability | 0.29 | 0.50 | 0.36 | 4 | too few to evaluate |
| durability | 0.77 | 0.50 | 0.61 | 48 |  |
| cleaning | 0.50 | 0.71 | 0.59 | 7 | too few to evaluate |
| design_usability | 0.47 | 0.39 | 0.43 | 23 |  |
| value | 0.45 | 0.62 | 0.53 | 16 |  |
| other | 0.17 | 0.25 | 0.20 | 4 | too few to evaluate |

### Flipkart extra 160 (targeted, per-class only) (n=142)

| class | precision | recall | f1 | support | note |
|---|---|---|---|---|---|
| insulation | 0.91 | 0.81 | 0.85 | 36 |  |
| leakage | 0.43 | 0.30 | 0.35 | 10 |  |
| weight | 0.38 | 0.69 | 0.49 | 13 |  |
| portability | 0.50 | 0.57 | 0.53 | 7 | too few to evaluate |
| durability | 0.71 | 0.28 | 0.40 | 36 |  |
| cleaning | 0.33 | 0.50 | 0.40 | 10 |  |
| design_usability | 0.37 | 0.56 | 0.44 | 18 |  |
| value | 0.33 | 0.33 | 0.33 | 9 | too few to evaluate |
| other | 0.00 | 0.00 | 0.00 | 3 | too few to evaluate |

### Flipkart weight 40 (targeted, per-class only) (n=40)

| class | precision | recall | f1 | support | note |
|---|---|---|---|---|---|
| insulation | 0.56 | 1.00 | 0.71 | 5 | too few to evaluate |
| weight | 0.62 | 0.28 | 0.38 | 18 |  |
| portability | 0.67 | 0.40 | 0.50 | 5 | too few to evaluate |
| durability | 0.80 | 0.40 | 0.53 | 10 |  |
| design_usability | 0.00 | 0.00 | 0.00 | 2 | too few to evaluate |

### Amazon test 400 (raw text, domain shift) (n=257): accuracy 0.42, macro-F1 0.36; majority-class accuracy 0.10

| class | precision | recall | f1 | support | note |
|---|---|---|---|---|---|
| insulation | 0.43 | 0.76 | 0.55 | 25 |  |
| leakage | 0.60 | 0.44 | 0.51 | 34 |  |
| weight | 0.25 | 0.33 | 0.29 | 3 | too few to evaluate |
| portability | 0.33 | 0.19 | 0.24 | 27 |  |
| durability | 0.31 | 0.50 | 0.38 | 40 |  |
| cleaning | 0.32 | 0.45 | 0.38 | 20 |  |
| design_usability | 0.53 | 0.45 | 0.49 | 76 |  |
| value | 1.00 | 0.15 | 0.27 | 13 |  |
| other | 0.20 | 0.11 | 0.14 | 19 |  |

## Task 3: sentiment (only rows whose true type is product or mixed)

Training rows: 722. Chosen C=30 (train CV macro-F1 0.62). Compared with: majority class (`negative`) and a stars-only rule (4-5 positive, 3 neutral, 1-2 negative).

| test set | n | TF-IDF acc | TF-IDF macro-F1 | stars-only acc | stars-only macro-F1 | majority acc |
|---|---|---|---|---|---|---|
| Flipkart main test (representative) | 189 | 0.84 | 0.57 | 0.82 | 0.69 | 0.51 |
| Amazon test 400 (raw text, domain shift) | 257 | 0.59 | 0.40 | 0.70 | 0.52 | 0.48 |

Targeted sheets, per-class F1 only:

| test set | method | class | F1 | support |
|---|---|---|---|---|
| Flipkart extra 160 (targeted, per-class only) | TF-IDF | positive | 0.92 | 112 |
| Flipkart extra 160 (targeted, per-class only) | TF-IDF | negative | 0.63 | 23 |
| Flipkart extra 160 (targeted, per-class only) | TF-IDF | neutral | 0.00 | 7 |
| Flipkart extra 160 (targeted, per-class only) | stars-only | positive | 0.96 | 112 |
| Flipkart extra 160 (targeted, per-class only) | stars-only | negative | 0.63 | 23 |
| Flipkart extra 160 (targeted, per-class only) | stars-only | neutral | 0.27 | 7 |
| Flipkart weight 40 (targeted, per-class only) | TF-IDF | positive | 0.63 | 20 |
| Flipkart weight 40 (targeted, per-class only) | TF-IDF | negative | 0.59 | 18 |
| Flipkart weight 40 (targeted, per-class only) | TF-IDF | neutral | 0.00 | 2 |
| Flipkart weight 40 (targeted, per-class only) | stars-only | positive | 0.69 | 20 |
| Flipkart weight 40 (targeted, per-class only) | stars-only | negative | 0.00 | 18 |
| Flipkart weight 40 (targeted, per-class only) | stars-only | neutral | 0.00 | 2 |

Amazon stars belong to the whole review, not the labelled sentence, so the stars-only rule is weaker there by construction. Flipkart text has lost negation words, which limits any text-only model.
