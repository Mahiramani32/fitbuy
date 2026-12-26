# Annotation agreement (human vs independent AI annotator)

Test sets were labelled by hand. An AI annotator (see `ai_annotation_log.md`) labelled the same rows blind, without seeing the human labels, the hint columns or star ratings. Agreement shows how reliable the human labels are as a reference. It does **not** prove that either set is "correct".

| Test set | Rows compared | Label | Agreement | Cohen's kappa |
|---|---|---|---|---|
| Flipkart main (200 rows) | 189 (11 left ambiguous by the AI) | review type (4 classes) | 93.7% | 0.71 |
| | | aspect | 77.8% | 0.73 |
| | | sentiment | 89.9% | 0.82 |
| | | seller/delivery content, yes or no | 98.4% | 0.9 |
| Amazon (400 sentences) | 397 (3 left ambiguous) | sentence type (4 classes) | 90.4% | 0.82 |
| | | aspect | 88.9% | 0.86 |
| | | sentiment | 89.7% | 0.85 |
| | | seller/delivery content, yes or no | 97.7% | 0.8 |

## Training drafts: two AI annotators compared
`ai_drafts/flipkart_train800_draft_antigravity.csv` vs `ai_drafts/flipkart_train800_draft_claude.csv` (800 rows): review type 91.2% (kappa 0.7), aspect 80.9% (kappa 0.77), sentiment 87.1% (kappa 0.78). Neither draft has been fully human-checked yet.

## Caveats (state these in the README)
- The AI annotator labelled under guide v1.0. The human labels were later revised under v1.1 (stricter definition of `mixed`, no `seller_delivery` as an aspect), so four-class type agreement is **understated**. The yes/no seller-content question is unaffected by that change.
- The human labeller confirms they did not open any AI-label file before labelling the test rows, so the two sets of labels were made independently.
- Flipkart text has lost negation words ("not", "but"), which limits how well anyone can label sentiment there.
- Kappa between 0.6 and 0.8 is usually read as substantial agreement, and above 0.8 as almost perfect. Each class has few rows, so treat per-class figures as rough.
- The extra and weight sheets were not labelled by the AI, so they have no agreement score.
