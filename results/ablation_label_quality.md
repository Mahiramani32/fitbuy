# Ablation: more rows vs only the easy rows

Same model, same test sets. Only the training rows differ. Test sets are small, so differences under about 0.05 should be treated as noise.

| training set | rows | seller F1 / Flipkart | seller F1 / Amazon | aspect macro-F1 / Flipkart | aspect macro-F1 / Amazon | sentiment macro-F1 / Flipkart | sentiment macro-F1 / Amazon |
|---|---|---|---|---|---|---|---|
| ALL (agreed + human-checked) | 791 | 0.67 | 0.06 | 0.52 | 0.36 | 0.57 | 0.40 |
| EASY only (drafts agreed) | 592 | 0.62 | 0.07 | 0.53 | 0.33 | 0.56 | 0.40 |
