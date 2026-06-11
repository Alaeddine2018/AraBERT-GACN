"""
Baseline models for Arabic WSD comparison.

Implements simple fine-tuning pipelines for:
  * AraBERT v02      (aubmindlab/bert-base-arabertv02)
  * ARBERT           (UBC-NLP/ARBERT)
  * MARBERT          (UBC-NLP/MARBERT)
  * CAMeLBERT-MSA    (CAMeL-Lab/bert-base-arabic-camelbert-msa)
  * AraELECTRA       (aubmindlab/araelectra-base-discriminator)
  * mBERT            (bert-base-multilingual-cased)
  * XLM-RoBERTa      (xlm-roberta-base)

Each baseline is trained as a standard context-gloss binary classifier
(following the ArabGlossBERT recipe) so that the comparison with
AraBERT-GACN is apples-to-apples.

Usage:
    python code/baselines.py --model aubmindlab/bert-base-arabertv02 \\
        --train data/train.jsonl --valid data/valid.jsonl --test data/test.jsonl \\
        --out-dir results/baseline_arabertv02
"""

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support)
from tqdm import tqdm


BASELINE_MODELS = {
    "arabertv02":   "aubmindlab/bert-base-arabertv02",
    "arbert":       "UBC-NLP/ARBERT",
    "marbert":      "UBC-NLP/MARBERT",
    "camelbert":    "CAMeL-Lab/bert-base-arabic-camelbert-msa",
    "araelectra":   "aubmindlab/araelectra-base-discriminator",
    "mbert":        "bert-base-multilingual-cased",
    "xlm-r":        "xlm-roberta-base",
}


def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


class ContextGlossPairDataset(Dataset):
    """
    Each (context, candidate_gloss) pair is a separate example, labelled 1 if
    the candidate is the correct sense and 0 otherwise. At inference time,
    the model picks the candidate with the highest probability of class 1.
    """

    def __init__(self, data_path, tokenizer, max_length=256, max_candidates=6):
        self.examples = []
        with open(data_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                ex = json.loads(line)
                for k, gloss in enumerate(ex["candidates"][:max_candidates]):
                    self.examples.append({
                        "sentence": ex["sentence"],
                        "target": ex["target_word"],
                        "gloss": gloss,
                        "label": 1 if k == ex["correct_idx"] else 0,
                        "group_id": len(self.examples) // max_candidates,
                    })
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        ex = self.examples[idx]
        enc = self.tokenizer(
            ex["sentence"], ex["gloss"],
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids":      enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "label":          torch.tensor(ex["label"], dtype=torch.long),
            "group_id":       ex["group_id"],
        }


class GroupedWSDDataset(Dataset):
    """Same as above but keeps groups together for accuracy evaluation."""

    def __init__(self, data_path, tokenizer, max_length=256, max_candidates=6):
        self.groups = []
        with open(data_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                ex = json.loads(line)
                cands = ex["candidates"][:max_candidates]
                self.groups.append({
                    "sentence": ex["sentence"],
                    "target": ex["target_word"],
                    "candidates": cands,
                    "correct_idx": ex["correct_idx"],
                })
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.groups)

    def __getitem__(self, idx):
        return self.groups[idx]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="HuggingFace model name")
    p.add_argument("--train", required=True)
    p.add_argument("--valid", required=True)
    p.add_argument("--test",  required=True)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--max-length", type=int, default=256)
    p.add_argument("--max-candidates", type=int, default=6)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", required=True)
    return p.parse_args()


@torch.no_grad()
def evaluate_grouped(model, tokenizer, groups, device, max_length):
    """Evaluate accuracy by picking the candidate with highest class-1 probability."""
    model.eval()
    correct = total = 0
    all_pred, all_true = [], []

    for g in tqdm(groups, desc="eval", leave=False):
        scores = []
        for cand in g["candidates"]:
            enc = tokenizer(g["sentence"], cand,
                            max_length=max_length,
                            padding="max_length",
                            truncation=True,
                            return_tensors="pt").to(device)
            logits = model(**enc).logits.softmax(dim=-1)
            scores.append(logits[0, 1].item())
        pred = int(np.argmax(scores))
        all_pred.append(pred); all_true.append(g["correct_idx"])
        if pred == g["correct_idx"]:
            correct += 1
        total += 1

    acc = correct / max(total, 1)
    p, r, f1_macro, _ = precision_recall_fscore_support(all_true, all_pred, average="macro", zero_division=0)
    _, _, f1_micro, _ = precision_recall_fscore_support(all_true, all_pred, average="micro", zero_division=0)
    return {
        "accuracy": acc,
        "macro_p": p, "macro_r": r, "macro_f1": f1_macro, "micro_f1": f1_micro,
        "n_examples": total,
        "predictions": all_pred, "truths": all_true,
    }


def main():
    args = parse_args()
    set_seed(args.seed)
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Fine-tuning {args.model} on {device}")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=2).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    print(f"Trainable parameters: {n_params:.1f} M")

    # Pair dataset for training
    train_ds = ContextGlossPairDataset(args.train, tokenizer,
                                       max_length=args.max_length,
                                       max_candidates=args.max_candidates)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True, num_workers=2)

    # Grouped datasets for evaluation
    valid_groups = GroupedWSDDataset(args.valid, tokenizer,
                                     max_length=args.max_length,
                                     max_candidates=args.max_candidates).groups
    test_groups = GroupedWSDDataset(args.test, tokenizer,
                                    max_length=args.max_length,
                                    max_candidates=args.max_candidates).groups

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)

    best_val = 0.0
    best_ckpt = out_dir / "best.pt"
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        running_loss = 0.0
        for batch in tqdm(train_loader, desc=f"epoch {epoch}"):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)
            out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step(); scheduler.step(); optimizer.zero_grad()
            running_loss += out.loss.item()

        val_metrics = evaluate_grouped(model, tokenizer, valid_groups, device, args.max_length)
        elapsed = time.time() - t0
        print(f"[epoch {epoch}] loss={running_loss/len(train_loader):.4f} | "
              f"val_acc={val_metrics['accuracy']:.4f} val_f1={val_metrics['macro_f1']:.4f} "
              f"| {elapsed:.1f}s")
        history.append({"epoch": epoch, "train_loss": running_loss/len(train_loader),
                        "val_accuracy": val_metrics["accuracy"]})

        if val_metrics["accuracy"] > best_val:
            best_val = val_metrics["accuracy"]
            torch.save(model.state_dict(), best_ckpt)

    # Test
    model.load_state_dict(torch.load(best_ckpt, map_location=device))
    test_metrics = evaluate_grouped(model, tokenizer, test_groups, device, args.max_length)
    print("\n=== TEST RESULTS ===")
    for k in ("accuracy", "macro_p", "macro_r", "macro_f1", "micro_f1"):
        print(f"  {k}: {test_metrics.get(k):.4f}")

    results = {
        "model": args.model,
        "args": vars(args),
        "history": history,
        "best_val_acc": best_val,
        "test_metrics": {k: v for k, v in test_metrics.items() if k not in ("predictions", "truths")},
    }
    with open(out_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2)
    with open(out_dir / "test_predictions.json", "w") as f:
        json.dump({"predictions": test_metrics["predictions"],
                   "truths": test_metrics["truths"]}, f)

    print(f"\nResults saved to {out_dir.resolve()}")


if __name__ == "__main__":
    main()
