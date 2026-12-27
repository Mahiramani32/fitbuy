# DistilBERT results: aspect

Model `distilbert-base-uncased`, 5 epochs, lr 5e-05, batch 16, max length 96, seeds [1, 2, 3]. Train rows: 722. Values are mean (std over seeds). Fixed settings; the test sets were not used to choose them.

| test set | n | accuracy | macro-F1 |
|---|---|---|---|
| Flipkart main test (representative) | 189 | 0.72 (0.02) | 0.62 (0.04) |
| Flipkart extra 160 (targeted, per-class only) | 142 | n/a (targeted) | 0.48 (0.01) |
| Flipkart weight 40 (targeted, per-class only) | 40 | n/a (targeted) | 0.29 (0.02) |
| Amazon test 400 (raw text, domain shift) | 257 | 0.56 (0.00) | 0.58 (0.01) |

## Per-class F1 (mean over seeds)

### Flipkart main test (representative)

| class | F1 | support | note |
|---|---|---|---|
| insulation | 0.90 | 60 |  |
| leakage | 0.79 | 19 |  |
| weight | 0.52 | 8 | too few to evaluate |
| portability | 0.46 | 4 | too few to evaluate |
| durability | 0.60 | 48 |  |
| cleaning | 0.64 | 7 | too few to evaluate |
| design_usability | 0.60 | 23 |  |
| value | 0.63 | 16 |  |
| other | 0.46 | 4 | too few to evaluate |

### Flipkart extra 160 (targeted, per-class only)

| class | F1 | support | note |
|---|---|---|---|
| insulation | 0.80 | 36 |  |
| leakage | 0.44 | 10 |  |
| weight | 0.58 | 13 |  |
| portability | 0.43 | 7 | too few to evaluate |
| durability | 0.39 | 36 |  |
| cleaning | 0.50 | 10 |  |
| design_usability | 0.48 | 18 |  |
| value | 0.40 | 9 | too few to evaluate |
| other | 0.28 | 3 | too few to evaluate |

### Flipkart weight 40 (targeted, per-class only)

| class | F1 | support | note |
|---|---|---|---|
| insulation | 0.90 | 5 | too few to evaluate |
| weight | 0.74 | 18 |  |
| portability | 0.49 | 5 | too few to evaluate |
| durability | 0.45 | 10 |  |
| design_usability | 0.00 | 2 | too few to evaluate |

### Amazon test 400 (raw text, domain shift)

| class | F1 | support | note |
|---|---|---|---|
| insulation | 0.86 | 25 |  |
| leakage | 0.82 | 34 |  |
| weight | 0.38 | 3 | too few to evaluate |
| portability | 0.42 | 27 |  |
| durability | 0.57 | 40 |  |
| cleaning | 0.71 | 20 |  |
| design_usability | 0.46 | 76 |  |
| value | 0.63 | 13 |  |
| other | 0.34 | 19 |  |
