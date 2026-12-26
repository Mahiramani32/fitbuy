# FitBuy AI Second-Annotator Log

- **Date**: 2026-12-25
- **Model**: Gemini Helium (High)
- **Role**: Independent second annotator (text-only blind annotation)
- **Guides followed**:
  - `docs/labelling_guide.md`
  - `docs/labelling_addendum_cleaned_data.md`

## Protocol & Independence Guarantees
- Original sheets in `data/labelled/` were hashed (SHA-256) before annotation and re-verified unchanged afterward.
- Inputs were extracted strictly as text-only blind CSVs (`item_id, cleaned_review` and `sentence_id, sentence`) inside an external scratch directory.
- Did **not** read or use human-written labels, `hint_aspects`, `hint_seller_delivery`, `rating_stars` / `stars`, or other rows as evidence.
- Rows where meaning could not be reliably determined (especially Flipkart rows with lost negation) were marked `ambiguous` in `notes` with the three label columns left empty.
- No existing files in `data/labelled/` were modified, overwritten, or merged with AI labels.
- No models were trained and no comparison against human labels was performed.

## Output Files Generated
1. `data/labelled/ai_labels_flipkart_test.csv` — 200 Flipkart `test` rows (`item_id, cleaned_review, review_type, aspect, sentiment, notes`)
2. `data/labelled/ai_labels_amazon_test.csv` — 400 Amazon `test` sentences (`sentence_id, sentence, sentence_type, aspect, sentiment, notes`)
3. `data/labelled/ai_labels_flipkart_train_draft.csv` — 800 Flipkart `train` draft rows (`item_id, cleaned_review, review_type, aspect, sentiment, notes, confidence`)
   - `confidence = low` enforced for every `mixed` row, every `other` aspect row, every `ambiguous` row, and any row with hesitation/lost-negation risk.

## Known Annotation Caveats
- Flipkart `cleaned_review` text is lowercase with punctuation and stop words (`not`, `no`, `but`, `very`) removed; some clear polarity anchors (`waste money`, `worst`, `awesome`, `amazing`) allowed reliable labelling while genuinely flipped/contradictory texts were left empty and flagged `ambiguous`.
- Amazon sentences were judged strictly in isolation without surrounding review context, per the task rule; non-bottle items/accessories and generic filler sentences were marked `irrelevant` (`aspect = none`, `sentiment = none`).
- Regional-language phrases (e.g., Hinglish, Tamil/English, Telugu/English) were annotated directly where meaning was clear, with lower confidence where slang was uncertain.

**Note (26 Dec 2026):** the output files were moved to `data/labelled/ai_drafts/` as `flipkart_test200_blind_antigravity.csv` and `amazon_test400_blind_antigravity.csv`. The training drafts from this annotator are `flipkart_train800_draft_antigravity.csv`. A second draft by a different AI is `flipkart_train800_draft_claude.csv`.

## Third opinion on the 208 disagreement rows
A third AI labelled the 208 rows where the two drafts disagreed, without seeing drafts A or B (file: data/labelled/ai_drafts/flipkart_train208_disagreements_third_ai.csv). It is only a suggestion; final labels are typed by a human in the `final_*` columns.
