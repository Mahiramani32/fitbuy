"""
Fine-tune DistilBERT on FitBuy labels and score it on the human-labelled test sets.
Meant to run on a free GPU (Google Colab). See docs/colab_distilbert.md.

  python ml/train_distilbert.py --task seller      # seller/delivery content yes/no
  python ml/train_distilbert.py --task aspect
  python ml/train_distilbert.py --task sentiment

Rules kept: test sets are never used for training or for choosing settings.
Epochs/learning-rate are fixed in advance (not tuned on test). Each task is trained with
3 random seeds and reported as mean +- std, because the data is small.
Writes results/distilbert_<task>.md
"""
import argparse, random, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

sys.path.insert(0, str(Path(__file__).parent))
from baseline_tfidf import ROOT, check_files, TRAIN, ASPECTS_REAL, SENTS, load_tests, seller_yes, stars_sentiment, per_class, md_table

MODEL = "distilbert-base-uncased"
EPOCHS, LR, BATCH, MAXLEN = 5, 5e-5, 16, 96
SEEDS = [1, 2, 3]
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def task_data(task, tr, tests):
    """Return (train_texts, train_labels, label_list, {test_name: (texts, true_labels, stars)})."""
    out = {}
    if task == "seller":
        labels = [0, 1]
        X, y = tr.cleaned_review.tolist(), seller_yes(tr.review_type).tolist()
        for k, d in tests.items():
            out[k] = (d.text.tolist(), seller_yes(d.type).tolist(), d.stars.values)
    else:
        col, labels = ("aspect", ASPECTS_REAL) if task == "aspect" else ("sentiment", SENTS)
        t = tr[tr.review_type.isin(["product", "mixed"]) & tr[col].isin(labels)]
        X, y = t.cleaned_review.tolist(), [labels.index(v) for v in t[col]]
        for k, d in tests.items():
            d = d[d.type.isin(["product", "mixed"]) & d[col].isin(labels)]
            if len(d):
                out[k] = (d.text.tolist(), [labels.index(v) for v in d[col]], d.stars.values)
    return X, y, labels, out


def encode(tok, texts):
    e = tok(texts, truncation=True, padding="max_length", max_length=MAXLEN, return_tensors="pt")
    return e["input_ids"], e["attention_mask"]


def predict(model, tok, texts):
    ids, am = encode(tok, texts)
    model.eval(); preds = []
    with torch.no_grad():
        for i in range(0, len(texts), 64):
            lo = model(input_ids=ids[i:i+64].to(DEV), attention_mask=am[i:i+64].to(DEV)).logits
            preds += lo.argmax(-1).cpu().tolist()
    return np.array(preds)


def train_once(X, y, n_labels, tok, seed):
    set_seed(seed)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=n_labels).to(DEV)
    ids, am = encode(tok, X)
    ds = TensorDataset(ids, am, torch.tensor(y))
    dl = DataLoader(ds, batch_size=BATCH, shuffle=True)
    counts = np.bincount(y, minlength=n_labels).astype(float)
    w = torch.tensor(np.where(counts > 0, counts.sum() / (n_labels * np.maximum(counts, 1)), 0.0), dtype=torch.float).to(DEV)
    lossf = torch.nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    steps = EPOCHS * len(dl)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / (0.1 * steps)) * max(0.0, (steps - s) / steps))
    for ep in range(EPOCHS):
        model.train(); tot = 0
        for b_ids, b_am, b_y in dl:
            opt.zero_grad()
            lo = model(input_ids=b_ids.to(DEV), attention_mask=b_am.to(DEV)).logits
            loss = lossf(lo, b_y.to(DEV)); loss.backward(); opt.step(); sched.step(); tot += loss.item()
        print(f"  seed {seed} epoch {ep+1}/{EPOCHS} train loss {tot/len(dl):.3f}")
    return model


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--task", required=True, choices=["seller", "aspect", "sentiment"])
    a = ap.parse_args()
    check_files()
    tr = pd.read_csv(TRAIN, dtype=str, keep_default_na=False)
    tests = load_tests()
    X, y, labels, test_sets = task_data(a.task, tr, tests)
    print(f"task={a.task} device={DEV} train rows={len(X)}")
    tok = AutoTokenizer.from_pretrained(MODEL)
    per_seed = {k: [] for k in test_sets}; per_seed_cls = {k: [] for k in test_sets}
    for seed in SEEDS:
        model = train_once(X, y, len(labels), tok, seed)
        for k, (tx, ty, st) in test_sets.items():
            p = predict(model, tok, tx); ty = np.array(ty)
            if a.task == "seller":
                pr, rc, f1, _ = precision_recall_fscore_support(ty, p, labels=[1], zero_division=0)
                per_seed[k].append({"accuracy": accuracy_score(ty, p), "yes precision": pr[0], "yes recall": rc[0], "yes F1": f1[0]})
            else:
                per_seed[k].append({"accuracy": accuracy_score(ty, p), "macro-F1": f1_score(ty, p, average="macro", zero_division=0)})
            per_seed_cls[k].append(per_class([labels[i] for i in ty], [labels[i] for i in p], labels).set_index("class"))
        del model; torch.cuda.empty_cache()

    out = [f"# DistilBERT results: {a.task}", "",
           f"Model `{MODEL}`, {EPOCHS} epochs, lr {LR}, batch {BATCH}, max length {MAXLEN}, seeds {SEEDS}. Train rows: {len(X)}. Values are mean (std over seeds). Fixed settings; the test sets were not used to choose them.", ""]
    rows = []
    for k, lst in per_seed.items():
        df = pd.DataFrame(lst); r = {"test set": k, "n": len(test_sets[k][1])}
        for c in df.columns:
            if "targeted" in k and c == "accuracy": r[c] = "n/a (targeted)"; continue
            r[c] = f"{df[c].mean():.2f} ({df[c].std():.2f})"
        rows.append(r)
    out += [md_table(pd.DataFrame(rows)), ""]
    if a.task != "seller":
        out += ["## Per-class F1 (mean over seeds)", ""]
        for k in test_sets:
            m = sum(d["f1"] for d in per_seed_cls[k]) / len(SEEDS); sup = per_seed_cls[k][0]["support"]
            t = pd.DataFrame({"class": m.index, "F1": m.values, "support": sup.values}); t = t[t.support > 0]
            t["note"] = np.where(t.support < 10, "too few to evaluate", "")
            out += [f"### {k}", "", md_table(t, floatcols=["F1"]), ""]
    if a.task == "sentiment":
        out += ["## Reference: stars-only rule macro-F1", ""]
        for k, (tx, ty, st) in test_sets.items():
            sp = stars_sentiment(np.nan_to_num(st, nan=3))
            out.append(f"- {k}: {f1_score([labels[i] for i in ty], sp, average='macro', zero_division=0):.2f}")
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / f"results/distilbert_{a.task}.md").write_text("\n".join(out), encoding="utf-8"); print("\n".join(out))


if __name__ == "__main__":
    main()
