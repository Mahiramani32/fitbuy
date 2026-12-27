# DistilBERT results: sentiment

Model `distilbert-base-uncased`, 5 epochs, lr 5e-05, batch 16, max length 96, seeds [1, 2, 3]. Train rows: 722. Values are mean (std over seeds). Fixed settings; the test sets were not used to choose them.

| test set | n | accuracy | macro-F1 |
|---|---|---|---|
| Flipkart main test (representative) | 189 | 0.85 (0.00) | 0.61 (0.05) |
| Flipkart extra 160 (targeted, per-class only) | 142 | n/a (targeted) | 0.59 (0.05) |
| Flipkart weight 40 (targeted, per-class only) | 40 | n/a (targeted) | 0.34 (0.00) |
| Amazon test 400 (raw text, domain shift) | 257 | 0.64 (0.03) | 0.47 (0.02) |

## Per-class F1 (mean over seeds)

### Flipkart main test (representative)

| class | F1 | support | note |
|---|---|---|---|
| positive | 0.86 | 87 |  |
| negative | 0.88 | 96 |  |
| neutral | 0.08 | 6 | too few to evaluate |

### Flipkart extra 160 (targeted, per-class only)

| class | F1 | support | note |
|---|---|---|---|
| positive | 0.94 | 112 |  |
| negative | 0.75 | 23 |  |
| neutral | 0.08 | 7 | too few to evaluate |

### Flipkart weight 40 (targeted, per-class only)

| class | F1 | support | note |
|---|---|---|---|
| positive | 0.58 | 20 |  |
| negative | 0.44 | 18 |  |
| neutral | 0.00 | 2 | too few to evaluate |

### Amazon test 400 (raw text, domain shift)

| class | F1 | support | note |
|---|---|---|---|
| positive | 0.58 | 113 |  |
| negative | 0.73 | 123 |  |
| neutral | 0.11 | 21 |  |

## Reference: stars-only rule macro-F1

- Flipkart main test (representative): 0.69
- Flipkart extra 160 (targeted, per-class only): 0.62
- Flipkart weight 40 (targeted, per-class only): 0.23
- Amazon test 400 (raw text, domain shift): 0.52