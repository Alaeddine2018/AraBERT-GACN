"""
Training script for AraBERT-GACN.

Usage (from the project root):
    python code/train.py --train data/train.jsonl --valid data/valid.jsonl \\
        --test data/test.jsonl --epochs 10 --batch-size 16 --lr 2e-5

The script will:
  * load train/valid/test JSONL datasets
  * train AraBERT-GACN with joint CE + supervised contrastive loss
  * evaluate on validation at the end of each epoch
  * save the best checkpoint by validation accuracy
  * evaluate on test with the best checkpoint
  * write a results JSON to the --out-dir directory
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
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             classification_report, confusion_matrix)
from tqdm import tqdm

from model import AraBERTGACN, SupervisedContrastiveLoss
from dataset import ArabicWSDDataset


# -----------------------------------------------------------------------------
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# -----------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--train", required=True, help="Path to training JSONL")
    p.add_argument("--valid", required=True, help="Path to validation JSONL")
    p.add_argument("--test",  required=True, help="Path to test JSONL")
    p.add_argument("--model-name", default="aubmindlab/bert-base-arabertv02")
    p.add_argument("--num-senses", type=int, default=500,
                   help="Size of the global sense inventory (for aux classifier)")
    p.add_argument("--max-candidates", type=int, default=6)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--head-lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-ratio", type=float, default=0.1)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--max-ctx", type=int, default=128)
    p.add_argument("--max-gloss", type=int, default=64)
    p.add_argument("--cl-weight", type=float, default=0.1,
                   help="Weight lambda for contrastive loss (0.1 to prevent nan)")
    p.add_argument("--cl-temperature", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", default="results/run")
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--num-workers", type=int, default=4,
                   help="DataLoader workers (4 for local GPU, 0 for Kaggle/Colab)")
    p.add_argument("--no-cl", action="store_true", help="Disable contrastive loss")
    p.add_argument("--no-cnn", action="store_true")
    p.add_argument("--no-lstm", action="store_true")
    return p.parse_args()


# -----------------------------------------------------------------------------
def build_dataloaders(args, tokenizer):
    train_ds = ArabicWSDDataset(args.train, tokenizer,
                                max_ctx_length=args.max_ctx,
                                max_gloss_length=args.max_gloss,
                                max_candidates=args.max_candidates)
    valid_ds = ArabicWSDDataset(args.valid, tokenizer,
                                max_ctx_length=args.max_ctx,
                                max_gloss_length=args.max_gloss,
                                max_candidates=args.max_candidates)
    test_ds  = ArabicWSDDataset(args.test,  tokenizer,
                                max_ctx_length=args.max_ctx,
                                max_gloss_length=args.max_gloss,
                                max_candidates=args.max_candidates)

    def collate(batch):
        return {
            "ctx_input_ids":        torch.stack([b["ctx_input_ids"]        for b in batch]),
            "ctx_attention_mask":   torch.stack([b["ctx_attention_mask"]   for b in batch]),
            "gloss_input_ids":      torch.stack([b["gloss_input_ids"]      for b in batch]),
            "gloss_attention_mask": torch.stack([b["gloss_attention_mask"] for b in batch]),
            "candidate_mask":       torch.stack([b["candidate_mask"]       for b in batch]),
            "label":                torch.stack([b["label"]                for b in batch]),
            "sense_id":             torch.stack([b["sense_id"]             for b in batch]),
        }

    nw = args.num_workers
    pin = nw > 0
    persist = nw > 0
    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True, collate_fn=collate, num_workers=nw,
                              pin_memory=pin, persistent_workers=persist)
    valid_loader = DataLoader(valid_ds, batch_size=args.batch_size,
                              shuffle=False, collate_fn=collate, num_workers=nw,
                              pin_memory=pin, persistent_workers=persist)
    test_loader  = DataLoader(test_ds,  batch_size=args.batch_size,
                              shuffle=False, collate_fn=collate, num_workers=nw,
                              pin_memory=pin, persistent_workers=persist)
    return train_loader, valid_loader, test_loader


# -----------------------------------------------------------------------------
def compute_loss(outputs, batch, ce_loss_fn, cl_loss_fn, cl_weight: float, no_cl: bool):
    """
    Compute the joint loss.

    - Cross-entropy is applied to the per-candidate scores (logits), with
      the candidate_mask preventing padded candidates from being selected.
    - Supervised contrastive loss is applied on the projection of the
      *correct* candidate's fused vector for each example.
    """
    logits = outputs["logits"]                         # (B, K)
    cand_mask = batch["candidate_mask"].to(logits.device)
    # Mask out padded candidates with a very negative value
    logits = logits.masked_fill(cand_mask == 0, -1e9)

    labels = batch["label"].to(logits.device)
    ce = ce_loss_fn(logits, labels)

    cl = torch.tensor(0.0, device=logits.device)
    if not no_cl:
        # Gather the correct candidate's projection for each example
        valid = labels != -100
        if valid.any():
            proj = outputs["projection"]                # (B, K, 128)
            valid_idx = torch.where(valid)[0]
            chosen = proj[valid_idx, labels[valid_idx]]  # (N_valid, 128)
            sense_ids = batch["sense_id"].to(logits.device)[valid_idx]
            # Contrastive loss only makes sense with at least 2 valid examples
            if chosen.size(0) >= 2 and (sense_ids >= 0).all():
                cl = cl_loss_fn(chosen, sense_ids)

    # Guard against nan from contrastive loss
    if torch.isnan(cl) or torch.isinf(cl):
        cl = torch.tensor(0.0, device=logits.device)

    total = ce + cl_weight * cl
    return total, ce.detach(), cl.detach() if isinstance(cl, torch.Tensor) else torch.tensor(0.0)


# -----------------------------------------------------------------------------
@torch.no_grad()
def evaluate(model, loader, device) -> dict:
    model.eval()
    all_pred, all_true = [], []
    for batch in tqdm(loader, desc="eval", leave=False):
        batch_dev = {k: (v.to(device) if isinstance(v, torch.Tensor) else v)
                     for k, v in batch.items()}
        out = model(batch_dev["ctx_input_ids"],
                    batch_dev["ctx_attention_mask"],
                    batch_dev["gloss_input_ids"],
                    batch_dev["gloss_attention_mask"])
        logits = out["logits"].masked_fill(batch_dev["candidate_mask"] == 0, -1e9)
        pred = logits.argmax(dim=1).cpu().numpy()
        lab  = batch_dev["label"].cpu().numpy()
        keep = lab != -100
        all_pred.extend(pred[keep].tolist())
        all_true.extend(lab[keep].tolist())

    if not all_true:
        return {"accuracy": 0.0, "macro_p": 0.0, "macro_r": 0.0, "macro_f1": 0.0, "micro_f1": 0.0}

    acc = accuracy_score(all_true, all_pred)
    p, r, f1_macro, _ = precision_recall_fscore_support(all_true, all_pred, average="macro", zero_division=0)
    _, _, f1_micro, _ = precision_recall_fscore_support(all_true, all_pred, average="micro", zero_division=0)
    return {
        "accuracy": acc,
        "macro_p": p,
        "macro_r": r,
        "macro_f1": f1_macro,
        "micro_f1": f1_micro,
        "n_examples": len(all_true),
        "predictions": all_pred,
        "truths": all_true,
    }


# -----------------------------------------------------------------------------
def main():
    args = parse_args()
    set_seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        n_gpus = torch.cuda.device_count()
        for i in range(n_gpus):
            print(f"GPU {i}: {torch.cuda.get_device_name(i)} "
                  f"({torch.cuda.get_device_properties(i).total_memory / 1e9:.1f} GB)")

    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    # Data
    train_loader, valid_loader, test_loader = build_dataloaders(args, tokenizer)
    print(f"Train: {len(train_loader.dataset)} | Valid: {len(valid_loader.dataset)} | "
          f"Test: {len(test_loader.dataset)}")

    # Model
    model = AraBERTGACN(
        model_name=args.model_name,
        num_senses=args.num_senses,
        dropout=args.dropout,
    ).to(device)

    # Multi-GPU support
    if device.type == "cuda" and torch.cuda.device_count() > 1:
        print(f"Using {torch.cuda.device_count()} GPUs with DataParallel!")
        model = nn.DataParallel(model)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    print(f"Trainable parameters: {n_params:.1f} M")

    # Optimizer: different LR for BERT vs. heads
    no_decay = ["bias", "LayerNorm.weight"]
    bert_prefix = "module.bert." if isinstance(model, nn.DataParallel) else "bert."
    bert_params = [(n, p) for n, p in model.named_parameters() if n.startswith(bert_prefix)]
    head_params = [(n, p) for n, p in model.named_parameters() if not n.startswith(bert_prefix)]
    param_groups = [
        {"params": [p for n, p in bert_params if not any(nd in n for nd in no_decay)],
         "lr": args.lr, "weight_decay": args.weight_decay},
        {"params": [p for n, p in bert_params if any(nd in n for nd in no_decay)],
         "lr": args.lr, "weight_decay": 0.0},
        {"params": [p for n, p in head_params if not any(nd in n for nd in no_decay)],
         "lr": args.head_lr, "weight_decay": args.weight_decay},
        {"params": [p for n, p in head_params if any(nd in n for nd in no_decay)],
         "lr": args.head_lr, "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(param_groups)

    total_steps = (len(train_loader) // args.grad_accum) * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    # Loss functions
    ce_fn = nn.CrossEntropyLoss(ignore_index=-100)
    cl_fn = SupervisedContrastiveLoss(temperature=args.cl_temperature)

    # Training loop
    best_val_acc = 0.0
    best_ckpt = out_dir / "best_model.pt"
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        running_loss = 0.0
        running_ce = 0.0
        running_cl = 0.0
        n_steps = 0

        optimizer.zero_grad()
        for step, batch in enumerate(tqdm(train_loader, desc=f"epoch {epoch}")):
            batch_dev = {k: (v.to(device) if isinstance(v, torch.Tensor) else v)
                         for k, v in batch.items()}

            out = model(batch_dev["ctx_input_ids"],
                        batch_dev["ctx_attention_mask"],
                        batch_dev["gloss_input_ids"],
                        batch_dev["gloss_attention_mask"])

            loss, ce, cl = compute_loss(out, batch_dev, ce_fn, cl_fn,
                                        args.cl_weight, args.no_cl)

            # Guard against nan loss
            if torch.isnan(loss) or torch.isinf(loss):
                optimizer.zero_grad()
                continue

            (loss / args.grad_accum).backward()

            if (step + 1) % args.grad_accum == 0:
                # Skip step if gradients contain nan
                has_nan = any(torch.isnan(p.grad).any() for p in model.parameters() 
                             if p.grad is not None)
                if has_nan:
                    optimizer.zero_grad()
                    continue
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            running_loss += loss.item()
            running_ce += ce.item()
            running_cl += cl.item() if isinstance(cl, torch.Tensor) else 0.0
            n_steps += 1

        train_loss = running_loss / max(n_steps, 1)
        train_ce = running_ce / max(n_steps, 1)
        train_cl = running_cl / max(n_steps, 1)

        val_metrics = evaluate(model, valid_loader, device)
        elapsed = time.time() - t0
        print(f"[epoch {epoch}] loss={train_loss:.4f} ce={train_ce:.4f} cl={train_cl:.4f} "
              f"| val_acc={val_metrics['accuracy']:.4f} val_f1={val_metrics['macro_f1']:.4f} "
              f"| {elapsed:.1f}s")

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_ce": train_ce,
            "train_cl": train_cl,
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
        })

        if val_metrics["accuracy"] > best_val_acc:
            best_val_acc = val_metrics["accuracy"]
            # Save without DataParallel wrapper
            state = model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict()
            torch.save(state, best_ckpt)
            print(f"    new best val accuracy: {best_val_acc:.4f} -> saved to {best_ckpt}")

    # Test with best checkpoint
    print(f"\nLoading best checkpoint from {best_ckpt}")
    # Load into unwrapped model
    if isinstance(model, nn.DataParallel):
        model.module.load_state_dict(torch.load(best_ckpt, map_location=device))
    else:
        model.load_state_dict(torch.load(best_ckpt, map_location=device))
    test_metrics = evaluate(model, test_loader, device)

    print("\n=== TEST RESULTS ===")
    for k in ("accuracy", "macro_p", "macro_r", "macro_f1", "micro_f1", "n_examples"):
        print(f"  {k}: {test_metrics.get(k)}")

    # Save results
    results = {
        "args": vars(args),
        "history": history,
        "best_val_acc": best_val_acc,
        "test_metrics": {k: v for k, v in test_metrics.items() if k not in ("predictions", "truths")},
    }
    with open(out_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2)
    # Save raw predictions separately
    with open(out_dir / "test_predictions.json", "w") as f:
        json.dump({"predictions": test_metrics["predictions"],
                   "truths": test_metrics["truths"]}, f)

    print(f"\nAll results saved to {out_dir.resolve()}")


if __name__ == "__main__":
    main()
