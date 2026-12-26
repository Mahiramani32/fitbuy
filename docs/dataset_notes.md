# FitBuy Dataset Notes

Prepared on **2026-12-23**. Raw source files are preserved unchanged in `data/raw/` (gitignored).

---

## Dataset A: Flipkart Water Bottle Reviews (`cleaned_reviews.csv`)

- **Local raw file**: `data/raw/cleaned_reviews.csv` (kept unchanged)
- **Source URL**: `https://www.kaggle.com/datasets/tharunmss/water-bottle-dataset-flipkart` 
- **Licence**: `CC0: Public Domain`
- **Download date**: File timestamp on disk is **2026-12-22** (exact original download date to be confirmed by user)
- **Original columns**: `index`, `product_name`, `overall_rating`, `rating` (renamed to `rating_stars`), `title`, `cleaned_review`
- **Marketplace**: Flipkart (India)

### Row counts before and after each cleaning step

| Step | Rows | Change | Distinct products |
|---|---:|---:|---:|
| Raw (`data/raw/cleaned_reviews.csv`) | 77,405 | — | 674 |
| Drop empty `cleaned_review` | 77,206 | −199 | — |
| Keep reviews with `>= 6` words | 20,270 | −56,936 | — |
| Drop duplicates (`product_name` + `cleaned_review`) | **12,645** | −7,625 | **632** |
| Globally unique `cleaned_review` pool (for labelling) | 6,400 | −6,245 | — |
| Stratified labelling sample (`labelling_sheet_flipkart.csv`) | **1,000** | 350 (1–2★), 200 (3★), 450 (4–5★); 800 train / 200 test | — |

Raw quality diagnostics on all 77,405 rows:
- Empty `cleaned_review`: 199 (0.3%)
- 3 words or fewer: 46,378 (59.9%)
- Duplicate `cleaned_review` globally: 63,661 (82.2%)
- Duplicate (`product_name`, `cleaned_review`): 39,714 (51.3%)

### Derived files from Dataset A
- `data/processed/product_stats.csv`: **674** products aggregated from all 77,405 raw rows (`n_reviews`, `mean_stars`, `overall_rating`), sorted by `n_reviews` descending.
- `data/processed/flipkart_clean.csv`: **12,645** rows, **632** distinct products.
- `data/labelled/labelling_sheet_flipkart.csv`: **1,000** whole-review rows, `seed=42`, `split`: 800 `train` / 200 `test`, 0 duplicate texts, 4 label columns empty (`review_type`, `aspect`, `sentiment`, `notes`).
- `data/specs_starter.csv`: Top **30** products by `n_reviews`; regex parsed `brand` (30/30), `capacity_ml_parsed` (30/30), and `material_parsed` (17/30; 13 product names did not explicitly name a material). Manual columns (`weight_g`, `price_inr`, `fits_bottle_holder`, `source_url_note`) are empty.

### Known limitations
- **Pre-stripped text & lost negation**: Text is already lowercased with punctuation and stop words removed (`not`, `no`, `but`, `very` are missing). Phrases like `"leak proof"` may originally have been `"not leak proof"`. Because there is no punctuation, reviews are labelled as whole reviews rather than sentences.
- **High duplication and short reviews**: 82.2% of raw rows share globally duplicate texts and 59.9% have 3 words or fewer.
- **Single marketplace & category**: Only Flipkart India water bottles/flasks.
- **Keyword hints are guesses only**: `hint_aspects` and `hint_seller_delivery` are regex hints for convenience during manual labelling and are not final labels.
- **Regex-parsed specs**: `capacity_ml_parsed` and `material_parsed` in `specs_starter.csv` are parsed from product titles only and must be verified against official product pages.

---

## Dataset B: Amazon Reviews 2023 (`Sports_and_Outdoors`)

- **Source repository**: [McAuley-Lab/Amazon-Reviews-2023](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023)
- **Streamed file URL**: `https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw/review_categories/Sports_and_Outdoors.jsonl` (total file size on HF: 9,256,856,041 bytes; streamed line-by-line without downloading the full file)
- **Citation**: Hou, Y., Li, J., He, Z., Yan, A., Chen, X., & McAuley, J. (2024). *Bridging Language and Items for Retrieval and Recommendation*. arXiv:2403.03952.
- **Licence**: **No formal open-source license assigned** by McAuley Lab on Hugging Face (`cardData.license = None`). Companion code repository (`hyp1231/AmazonReviews2023`) is MIT licensed; the raw Amazon review data is provided strictly for **non-commercial academic and research use**.
- **Download / stream date**: **2026-12-23**
- **Marketplace**: Amazon (US / English)
- **Streaming method note**: The `datasets` Python package was not installed in the workspace Python 3.14 environment, and `datasets >= 4.0` deprecated `trust_remote_code=True` loading scripts. The script (`ml/stream_amazon_bottles.py`) streamed the official Hugging Face `.jsonl` file directly over HTTPS using `requests.get(..., stream=True)`.

### Filter rules
- **Include** (case-insensitive word match in `title` or `text`): `\b(?:bottles?|flasks?|tumblers?|thermos(?:es)?)\b`
- **Exclude** (case-insensitive match in `title` or `text`): `bottle opener`, `baby bottle`, `feeding bottle`, `bottle cage`, `spray bottle`, `\bwine\b`
- **Stop target**: 8,000 matching reviews with non-empty `text`.

### Row counts before and after each step

| Step | Count |
|---|---:|
| JSONL lines scanned (streamed from start of file) | 188,448 |
| Matched include filter | 8,274 |
| Dropped by exclude filter | −273 |
| Dropped empty `text` | −1 |
| JSON/UTF-8 decode errors | 0 |
| Saved (`data/processed/amazon_bottles_raw.csv`) | **8,000** |
| Distinct products (`parent_asin`) | 4,556 |
| Duplicate `review_text` inside `amazon_bottles_raw.csv` | 57 |
| Extracted sentences (`>= 8` chars) | 48,530 |
| Globally unique sentences | 46,390 (−2,140 dupes) |
| Test labelling sample (`labelling_sheet_amazon_test.csv`) | **400** (121 from 1–2★, 22 from 3★, 62 from 4★, 195 from 5★) |

Star distribution in `amazon_bottles_raw.csv` (date range: **2008-03-07** to **2023-03-19**, median length: **55.0 words / 288.0 chars**):
- 1.0★: 362 (4.5%)
- 2.0★: 358 (4.5%)
- 3.0★: 610 (7.6%)
- 4.0★: 1,340 (16.8%)
- 5.0★: 5,330 (66.6%)

### Known limitations
- **English only** (Amazon US marketplace; different brands, slang, and delivery patterns than Flipkart India).
- **Non-bottle products pass the filter**: Because the filter searches review `title`/`text` without joining product metadata (`meta_Sports_and_Outdoors`), reviews of non-bottle items that mention bottles (backpacks, bike bottle holders/straps, insulated bags, knives, pistols, dog food scoops, griddles, detergents, etc.) pass through. In a manual spot check of 50 random rows, roughly 12–14 rows (~25%) were non-bottle products or bottle accessories, plus a couple of very generic short reviews.
- **Raw formatting artefacts**: Original review text preserves punctuation, capitalisation, and negation as required, and may also include occasional HTML entities (`&#34;`), `<br />` tags, or Amazon `[[VIDEOID:...]]` markers. Sentence splitting in `ml/build_amazon_labelling_sheet.py` unescapes HTML entities and converts `<br />` tags to newlines before splitting, without altering `amazon_bottles_raw.csv`.
- **Stream order sample**: The 8,000 rows are the first 8,000 matches encountered in the JSONL stream (covering reviews from 2008–2023, sorted by user/stream order in the source file rather than globally shuffled).
- **Heavy 5-star skew**: 66.6% of reviews are 5 stars; `labelling_sheet_amazon_test.csv` oversamples 1–2 star sentences (121/400) so negative examples are well represented for evaluation.

---

## Scripts

All scripts are saved in `ml/`:
- `ml/prepare_flipkart.py` — Tasks A1, A2, A3, A4
- `ml/stream_amazon_bottles.py` — Task B1
- `ml/build_amazon_labelling_sheet.py` — Task B2
- `ml/verify_datasets.py` — Final integrity checks across all outputs

---

## Update 2026-12-23: tightened Amazon filter

A spot check showed about 21% of `amazon_bottles_raw.csv` mentioned accessories or unrelated gear (bike bottle holders, knives, tarps, mats), and 2,021 rows still had HTML artefacts. `ml/refilter_amazon.py` fixes both:
- strips HTML entities, `<br />` tags and video markers;
- keeps reviews that clearly describe a drinking bottle or flask and drops accessory/unrelated words;
- result: 8,000 -> 4,953 reviews (`data/processed/amazon_bottles_filtered.csv`);
- rebuilds `data/labelled/labelling_sheet_amazon_test.csv`: 400 unique sentences of 25+ characters, 150 target from 1-2 star reviews (150 requested, 150 included), seed 42, all marked `test`.

This replaces the earlier 400-sentence sheet. The filter is keyword-based, so a few non-bottle sentences can remain: mark them `irrelevant` while labelling. The numbers in the Dataset B tables above describe the first, unfiltered sample.

`ml/build_amazon_labelling_sheet.py` was removed because `refilter_amazon.py` replaces it.

---

## Final labelled files (as of 26 Dec 2026)

| File | Rows | What it is |
|---|---|---|
| `data/labelled/human/flipkart_main_1000_test200_labelled.csv` | 1,000 | 200 `test` rows hand-labelled; 800 `train` rows still blank (use the AI drafts, then human-check) |
| `data/labelled/human/flipkart_extra_test_160_labelled.csv` | 160 | Hand-labelled, targeted sample for rare classes. Use for per-class results only, not overall accuracy |
| `data/labelled/human/flipkart_weight_test_40_labelled.csv` | 40 | Hand-labelled "heavy/bulky" reviews. Per-class weight results only |
| `data/labelled/human/amazon_test_400_labelled.csv` | 400 | Hand-labelled raw-text Amazon sentences (test only) |
| `data/labelled/ai_drafts/*_blind_antigravity.csv` | 200 + 400 | Independent AI labels of the test rows, used only for agreement scores |
| `data/labelled/ai_drafts/flipkart_train800_draft_*.csv` | 800 each | Two AI drafts of the training labels (not yet human-checked) |

The scripts `ml/prepare_flipkart.py` and `ml/refilter_amazon.py` write blank sheets named `labelling_sheet_*.csv` into `data/labelled/`. They don't touch the `human/` folder. Amazon text is for non-commercial research use, so check the terms before publishing the labelled Amazon file.

