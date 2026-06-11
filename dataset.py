"""
Dataset and data-loading utilities for AraBERT-GACN.

Expected input format (JSON Lines):
    Each line is a JSON object with the following fields:
        "sentence":     str, the context sentence in Arabic
        "target_word":  str, the ambiguous target word
        "target_index": int, the token index of the target word in `sentence`
        "candidates":   list of str, the candidate sense glosses
        "correct_idx":  int, index of the correct sense in `candidates`
        "sense_id":     int, global ID of the correct sense (for contrastive loss)
"""

import json
import random
from pathlib import Path
from typing import List, Dict, Any

import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase


class ArabicWSDDataset(Dataset):
    """PyTorch Dataset for Arabic WSD with context-gloss pairs."""

    def __init__(self,
                 data_path: str,
                 tokenizer: PreTrainedTokenizerBase,
                 max_ctx_length: int = 128,
                 max_gloss_length: int = 64,
                 max_candidates: int = 6):
        """
        Args:
            data_path:        Path to a .jsonl file (see module docstring).
            tokenizer:        HuggingFace tokenizer.
            max_ctx_length:   Max tokens for the context sentence.
            max_gloss_length: Max tokens for each gloss.
            max_candidates:   Pad/truncate candidate list to this number.
        """
        self.data: List[Dict[str, Any]] = []
        with open(data_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.data.append(json.loads(line))

        self.tokenizer = tokenizer
        self.max_ctx = max_ctx_length
        self.max_gloss = max_gloss_length
        self.max_k = max_candidates

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        ex = self.data[idx]
        sentence = ex["sentence"]
        candidates = ex["candidates"][: self.max_k]
        correct_idx = ex["correct_idx"]

        # Pad candidate list to max_k with empty glosses, and track validity.
        num_real = len(candidates)
        candidate_mask = [1] * num_real + [0] * (self.max_k - num_real)
        while len(candidates) < self.max_k:
            candidates.append("")  # placeholder

        # If the true label index falls outside the truncated list, skip by marking -100
        label = correct_idx if correct_idx < num_real else -100

        # Tokenize context
        ctx_enc = self.tokenizer(
            sentence,
            max_length=self.max_ctx,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        # Tokenize each candidate gloss
        gloss_enc = self.tokenizer(
            candidates,
            max_length=self.max_gloss,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        return {
            "ctx_input_ids": ctx_enc["input_ids"].squeeze(0),            # (Tc,)
            "ctx_attention_mask": ctx_enc["attention_mask"].squeeze(0),  # (Tc,)
            "gloss_input_ids": gloss_enc["input_ids"],                   # (K, Tg)
            "gloss_attention_mask": gloss_enc["attention_mask"],         # (K, Tg)
            "candidate_mask": torch.tensor(candidate_mask, dtype=torch.long),  # (K,)
            "label": torch.tensor(label, dtype=torch.long),              # scalar
            "sense_id": torch.tensor(ex.get("sense_id", -1), dtype=torch.long),
            "target_word": ex["target_word"],
        }


def build_awn_dataset(
    awn_synsets_path: str,
    corpus_path: str,
    out_train: str,
    out_valid: str,
    out_test: str,
    seed: int = 42,
):
    """
    Placeholder utility for building an Arabic WSD dataset from:
        - Arabic WordNet synsets with glosses
        - A raw Arabic corpus (e.g., OSIAN)

    The real implementation should:
      1. For each ambiguous word in AWN, extract occurrences from the corpus.
      2. Manually or semi-automatically assign the correct sense.
      3. Write JSONL records with all candidate glosses.
      4. Split into train/valid/test stratified by target lemma.

    This function is intentionally kept as a scaffold — run it on your own
    resources and adapt to your annotation workflow.
    """
    raise NotImplementedError(
        "Implement AWN-to-JSONL conversion using your own AWN dump and corpus. "
        "See module docstring for the expected output schema."
    )


# -----------------------------------------------------------------------------
# Minimal example generator for smoke-testing the training pipeline
# -----------------------------------------------------------------------------
def generate_toy_jsonl(path: str, n: int = 200, seed: int = 42):
    """
    Generate a tiny synthetic Arabic-style dataset to verify that the pipeline
    trains end-to-end. NOT for publication-quality results.
    """
    random.seed(seed)

    templates = [
        ("ذهبت إلى البنك لإيداع النقود", "البنك",
         ["مؤسسة مالية تقبل الودائع", "ضفة النهر أو جانبه", "مقعد طويل للجلوس"], 0),
        ("جلست على بنك الحديقة لأستريح", "بنك",
         ["مؤسسة مالية تقبل الودائع", "ضفة النهر أو جانبه", "مقعد طويل للجلوس"], 2),
        ("رأيت بعيني الجمال من بعيد", "عين",
         ["عضو الإبصار في الجسم", "نبع ماء طبيعي", "جاسوس أو مراقب"], 0),
        ("شرب الناس من عين الماء الصافية", "عين",
         ["عضو الإبصار في الجسم", "نبع ماء طبيعي", "جاسوس أو مراقب"], 1),
        ("كتب الطالب واجبه بعناية", "كتب",
         ["فعل الكتابة بالقلم", "مجموعة من الكتب", "أمر بكتابة شيء"], 0),
        ("اشتريت كتب جديدة من المكتبة", "كتب",
         ["فعل الكتابة بالقلم", "مجموعة من الكتب", "أمر بكتابة شيء"], 1),
    ]

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for i in range(n):
            sent, tgt, cands, label = random.choice(templates)
            sense_id = label * 100 + hash(tgt) % 100
            rec = {
                "sentence": sent,
                "target_word": tgt,
                "target_index": sent.split().index(tgt) if tgt in sent.split() else 0,
                "candidates": cands,
                "correct_idx": label,
                "sense_id": sense_id,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"Generated {n} toy examples at {path}")


if __name__ == "__main__":
    generate_toy_jsonl("data/toy_train.jsonl", n=300)
    generate_toy_jsonl("data/toy_valid.jsonl", n=60)
    generate_toy_jsonl("data/toy_test.jsonl", n=60)
