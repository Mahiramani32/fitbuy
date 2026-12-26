# FitBuy Labelling Guide (v1)

Label **one sentence at a time**. Each sentence gets three labels:
`sentence_type`, `aspect`, `sentiment`. Read the sentence alone first; look at the rest of the review only if the sentence is unclear (for example "It leaks too").

Fill the columns in `data/labelled/labelling_sheet.csv`. Use the exact lowercase words below, so the model code can read them.

---

## 1. `sentence_type` (what is the sentence about?)

| Label | Use when the sentence is about... | Examples |
|---|---|---|
| `product` | The item itself: how it works, looks, feels, performs | "Keeps water cold for 12 hours." / "The lid leaks inside my backpack." / "Too heavy for daily college use." |
| `seller_delivery` | Delivery, packaging, seller, courier, refund, customer service, wrong or damaged item on arrival, price/offer complaints | "Delivery took 8 days." / "Seller sent a damaged bottle." / "Packaging was terrible." / "Refund still not received." |
| `mixed` | One sentence clearly contains BOTH product and seller/delivery points | "Great bottle but the delivery guy was rude." |
| `irrelevant` | No usable information: greetings, praise with no detail, repeated words, other products, unrelated text | "Nice." / "Thanks Amazon" / "Bought for my brother, he likes cricket." |

Rules:
- Decide by **what the sentence is complaining about or praising**, not by the star rating.
- "Damaged/leaking on arrival" is `seller_delivery`. "Started leaking after two weeks" is `product`.
- If you hesitate between `mixed` and the other two, prefer splitting the sentence: put the product part in `notes` and label the sentence `mixed`.
- Generic praise ("Good product", "Value for money") is `irrelevant` for aspect analysis. If you want to track it, write `generic` in `notes`.

---

## 2. `aspect` (only for `product` and `mixed` sentences)

For `seller_delivery` and `irrelevant`, write `none`.

| Aspect | Covers | Examples |
|---|---|---|
| `insulation` | Keeps hot/cold, temperature over time | "Water stays cold all day." / "Not cold after 4 hours." |
| `leakage` | Leaks, spills, lid/cap seal | "The cap leaks in my bag." / "Completely leakproof." |
| `weight` | Heavy or light | "Too heavy to carry daily." |
| `portability` | Size, fit in bag/bottle holder, handle, carrying | "Does not fit my bag's side pocket." |
| `durability` | Build quality, dents, paint peeling, breaking | "Paint came off in a month." / "Survived many drops." |
| `cleaning` | Ease of cleaning, smell, stains | "Hard to clean the narrow mouth." |
| `design_usability` | Looks, colour, lid design, grip, one-hand opening | "Looks premium." / "Flip lid is easy to open." |
| `value` | Price versus quality, only when about the product | "Worth the price for steel quality." |
| `other` | Product point that fits none of the above (taste/smell of water, capacity, noise) | "Water tastes metallic." |

Rules:
- Pick the **main** aspect. If a sentence has two, e.g. "Keeps water cold but the cap leaks":
  - Put the first in `aspect` and `sentiment`.
  - Put the second in `notes` as `aspect2=leakage;sentiment2=negative`.
  (Later, we can use these for multi-aspect training.)
- Capacity ("1 litre is enough") goes under `other` for now. If many sentences mention it, we promote `capacity` to its own aspect in v2.

---

## 3. `sentiment` (for `product` and `mixed` sentences)

| Label | Meaning |
|---|---|
| `positive` | The writer is happy about this aspect |
| `negative` | The writer is unhappy about this aspect |
| `neutral` | Mentions the aspect without a clear opinion ("It is made of steel.") |

For `seller_delivery` and `irrelevant`, write `none`.

Rules:
- Label the sentiment **of the aspect**, not the whole review.
- Sarcasm ("Great, it leaked on my laptop"): label the real meaning, `negative`.
- Hinglish: label normally ("Bahut heavy hai" = weight, negative).
- Negations count ("not leakproof" = leakage, negative).

---

## 4. `split` column

Leave empty while labelling. After about 600 to 1,000 rows are labelled:
- Mark ~150 rows `test` (random pick, covering all sentence types and aspects). **Never train on these, and never edit their labels again.**
- Mark the rest `train` (and ~100 as `val` if you want tuning data).

---

## 5. Quality checks

1. **Double-label 100 sentences** (a random subset) again after 3 to 4 days without looking at your first answers. Compare. Report the agreement percentage in the README. Where you disagree, fix the guide wording.
2. **Check class balance.** If 80% of rows are `product`, deliberately label more sentences from 1 to 2 star reviews, which have more delivery and seller complaints.
3. **LLM-suggested labels** are allowed for speed, but you must check every row yourself, and the **test set must be fully human-labelled**.

---

## 6. Quick examples table (copy this into your head)

| Sentence | sentence_type | aspect | sentiment |
|---|---|---|---|
| Keeps water cold for 12 hours. | product | insulation | positive |
| The lid leaks inside my backpack. | product | leakage | negative |
| Too heavy for daily college use. | product | weight | negative |
| Hard to clean the narrow mouth. | product | cleaning | negative |
| It is made of stainless steel. | product | other | neutral |
| Delivery took 8 days. | seller_delivery | none | none |
| Seller sent a damaged bottle. | seller_delivery | none | none |
| Great bottle but delivery was late. | mixed | other | positive (put delivery in notes) |
| Nice product. | irrelevant | none | none |


---

## 8. Rules added after reviewing the first labelled test set (v1.1, Dec 2026)

1. **`mixed` means product AND seller/delivery content only.** A review that talks about several *product* aspects (for example "looks good, dents, leaks") is `product`, with the extra aspects in `notes`.
2. **`aspect` never takes the value `seller_delivery`.** For `mixed` rows, put the *product* aspect in `aspect` and the seller/delivery point in `notes`.
3. **Several product aspects:** choose the strongest complaint; if there is no complaint, choose the aspect the writer spends the most words on. Write the others as `aspect2=...;sentiment2=...` in `notes`.
4. **Thanks to the platform or brand alone** ("thanks flipkart") is not seller content. Label it `irrelevant` unless a delivery, packaging, seller or return point is actually made.
5. **Generic praise** ("good product", "nice") is `irrelevant`, aspect `none`, sentiment `none`.
6. **Sentiment follows the aspect, not the star rating.** Check rows where the two disagree, because stripped text may have lost a "not".
7. **Weight:** a statement that the bottle is heavy or bulky-to-carry counts as `negative` for weight, even when the buyer is happy overall (this applies to `aspect2=weight` in `notes` as well). Saying it is light counts as `positive`. `neutral` only if weight is mentioned without a direction. "Bulky" about size and carrying goes under `portability`.
8. **Evaluation scope:** report results mainly for (a) "does this review contain seller/delivery content (`seller_delivery` or `mixed`)?" and (b) aspects with at least 20 test examples. Aspects with fewer than 10 examples (portability, cleaning, other) are reported as "too few to evaluate".

## 7. Version log

- v1 (Dec 2026): initial labels and aspects. After reading your first 50 reviews, update the aspect list if reviews mention something frequent that is missing, and note the change here with the date.
- v1.1 (25 Dec 2026): rules in section 8 added after the first labelled test set was reviewed (`mixed` definition, aspect values, weight direction).
