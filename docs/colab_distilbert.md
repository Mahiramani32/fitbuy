# Running DistilBERT on Google Colab (free GPU)

1. Go to colab.research.google.com -> New notebook.
2. Runtime -> Change runtime type -> **T4 GPU** -> Save.
3. Run these cells one by one:

```python
!git clone https://github.com/Mahiramani32/fitbuy.git
%cd fitbuy
!pip install -q transformers scikit-learn pandas
```
(If the repo is private, upload the `fitbuy` folder as a zip instead and unzip it.)

```python
!python ml/train_distilbert.py --task seller
!python ml/train_distilbert.py --task aspect
!python ml/train_distilbert.py --task sentiment
```
Each task trains 3 times (3 seeds) and takes roughly 3-6 minutes on a T4.

4. Results are written to `results/distilbert_seller.md`, `distilbert_aspect.md`, `distilbert_sentiment.md`.
   Download those three files (Files panel on the left, right-click -> Download), copy them into your repo's `results/` folder, then commit and push.

Notes
- Settings (5 epochs, lr 5e-5, batch 16) are fixed in advance and are not tuned on the test sets.
- The training data is the stripped Flipkart text; Amazon raw text is a domain-shift test.
- Compare against `results/baseline_results.md` (TF-IDF) and the stars-only rule. Report it as it comes out.
