# DistilBERT results: seller

Model `distilbert-base-uncased`, 5 epochs, lr 5e-05, batch 16, max length 96, seeds [1, 2, 3]. Train rows: 791. Values are mean (std over seeds). Fixed settings; the test sets were not used to choose them.

| test set | n | accuracy | yes precision | yes recall | yes F1 |
|---|---|---|---|---|---|
| Flipkart main test (representative) | 200 | 0.95 (0.01) | 0.75 (0.10) | 0.73 (0.03) | 0.73 (0.04) |
| Flipkart extra 160 (targeted, per-class only) | 160 | n/a (targeted) | 0.97 (0.01) | 0.90 (0.02) | 0.94 (0.01) |
| Flipkart weight 40 (targeted, per-class only) | 40 | n/a (targeted) | 1.00 (0.00) | 1.00 (0.00) | 1.00 (0.00) |
| Amazon test 400 (raw text, domain shift) | 400 | 0.94 (0.01) | 0.54 (0.15) | 0.26 (0.06) | 0.34 (0.03) |
