"""
Convert SALMA corpus to AraBERT-GACN JSONL format.
===================================================

SALMA structure:
    - Each sentence has tokens, each token has candidate concepts with scores.
    - score=100 means the CORRECT sense for that token in that context.
    - Other scores (80, 60, 40, 20, 1, 0) indicate decreasing relevance.

We extract WSD examples only from AMBIGUOUS tokens (>1 concept).
The correct sense is the one with score=100.

Usage:
    python code/convert_salma.py --salma-path data/SALMA/SALMA_SingleWord_Annotations.json
    
Output:
    data/salma_all.jsonl         (all examples)
    data/salma_train.jsonl       (80%)
    data/salma_valid.jsonl       (10%)
    data/salma_test.jsonl        (10%)
    data/salma_stats.txt         (statistics for the paper)
"""

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path


def load_salma(path: str) -> list:
    """Load SALMA JSON file."""
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def convert_to_wsd_examples(data: list, min_candidates: int = 2, max_candidates: int = 6):
    """
    Convert SALMA token-level annotations to multi-way WSD examples.

    For each ambiguous token (>1 concept), we create one WSD example:
        - sentence: the full sentence text
        - target_word: the ambiguous token
        - candidates: list of gloss definitions (up to max_candidates)
        - correct_idx: index of the concept with score=100
        - sense_id: the concept_id of the correct sense (for contrastive loss)
    """
    examples = []
    skipped_no_correct = 0
    skipped_single_sense = 0
    concept_id_to_int = {}
    next_id = 0

    for sent in data:
        # Reconstruct sentence text
        tokens = sent['tokens']
        sentence = " ".join([t['token'] for t in tokens])

        for tok in tokens:
            concepts = tok.get('concepts', [])

            # Skip non-ambiguous tokens
            if len(concepts) < min_candidates:
                skipped_single_sense += 1
                continue

            # Find the correct sense (score=100)
            correct_concept_idx = None
            for i, c in enumerate(concepts):
                if c.get('score', 0) == 100:
                    correct_concept_idx = i
                    break

            if correct_concept_idx is None:
                # No score=100 found; use highest score
                scores = [c.get('score', 0) for c in concepts]
                max_score = max(scores)
                if max_score > 0:
                    correct_concept_idx = scores.index(max_score)
                else:
                    skipped_no_correct += 1
                    continue

            # Build candidate glosses (truncate to max_candidates)
            candidate_glosses = []
            for c in concepts[:max_candidates]:
                gloss = c.get('gloss', '')
                # Clean HTML entities
                gloss = gloss.replace('&lt;', '<').replace('&gt;', '>')
                gloss = gloss.replace('&amp;', '&')
                candidate_glosses.append(gloss)

            # Adjust correct_idx if it falls outside truncated list
            if correct_concept_idx >= len(candidate_glosses):
                # Move the correct concept into the list
                correct_concept = concepts[correct_concept_idx]
                gloss = correct_concept.get('gloss', '').replace('&lt;', '<').replace('&gt;', '>').replace('&amp;', '&')
                candidate_glosses[-1] = gloss
                correct_concept_idx = len(candidate_glosses) - 1

            # Map concept_id to integer for contrastive loss
            correct_cid = concepts[correct_concept_idx]['concept_id']
            if correct_cid not in concept_id_to_int:
                concept_id_to_int[correct_cid] = next_id
                next_id += 1

            examples.append({
                "sentence": sentence,
                "target_word": tok['token'],
                "target_index": tok.get('word_position', 0) - 1,  # 0-indexed
                "lemma": tok.get('lemma', ''),
                "pos": tok.get('pos', ''),
                "candidates": candidate_glosses,
                "correct_idx": correct_concept_idx,
                "sense_id": concept_id_to_int[correct_cid],
                "concept_id": correct_cid,
                "sentence_id": sent.get('sentence_id', 0),
            })

    print(f"Converted: {len(examples)} WSD examples")
    print(f"Skipped (single sense): {skipped_single_sense}")
    print(f"Skipped (no correct):   {skipped_no_correct}")
    print(f"Unique senses:          {len(concept_id_to_int)}")

    return examples


def stratified_split(examples: list, seed: int = 42,
                     train_ratio: float = 0.8,
                     valid_ratio: float = 0.1):
    """Split by lemma to prevent data leakage."""
    random.seed(seed)

    by_lemma = defaultdict(list)
    for ex in examples:
        by_lemma[ex['lemma']].append(ex)

    train, valid, test = [], [], []

    for lemma, exs in by_lemma.items():
        random.shuffle(exs)
        n = len(exs)
        n_test = max(1, int(n * (1 - train_ratio - valid_ratio)))
        n_valid = max(1, int(n * valid_ratio))

        if n <= 2:
            # Very few examples: put in train
            train.extend(exs)
        else:
            test.extend(exs[:n_test])
            valid.extend(exs[n_test:n_test + n_valid])
            train.extend(exs[n_test + n_valid:])

    random.shuffle(train)
    random.shuffle(valid)
    random.shuffle(test)

    return train, valid, test


def save_jsonl(examples: list, path: str):
    """Save examples to JSONL file."""
    with open(path, 'w', encoding='utf-8') as f:
        for ex in examples:
            # Remove internal fields not needed by training
            out = {
                "sentence": ex["sentence"],
                "target_word": ex["target_word"],
                "target_index": ex["target_index"],
                "candidates": ex["candidates"],
                "correct_idx": ex["correct_idx"],
                "sense_id": ex["sense_id"],
            }
            f.write(json.dumps(out, ensure_ascii=False) + "\n")
    print(f"  Saved {len(examples)} examples to {path}")


def print_statistics(examples: list, name: str):
    """Print detailed statistics for the paper."""
    n = len(examples)
    if n == 0:
        print(f"  {name}: empty")
        return

    unique_targets = len(set(ex['target_word'] for ex in examples))
    unique_lemmas = len(set(ex['lemma'] for ex in examples))
    unique_senses = len(set(ex['sense_id'] for ex in examples))
    unique_sentences = len(set(ex['sentence_id'] for ex in examples))

    cand_counts = [len(ex['candidates']) for ex in examples]
    avg_cands = sum(cand_counts) / len(cand_counts)

    pos_dist = Counter(ex['pos'] for ex in examples)

    print(f"\n{'='*55}")
    print(f"  {name}")
    print(f"{'='*55}")
    print(f"  Examples:              {n:,}")
    print(f"  Unique sentences:      {unique_sentences:,}")
    print(f"  Unique target words:   {unique_targets:,}")
    print(f"  Unique lemmas:         {unique_lemmas:,}")
    print(f"  Unique senses:         {unique_senses:,}")
    print(f"  Avg candidates/word:   {avg_cands:.2f}")
    print(f"  Min candidates:        {min(cand_counts)}")
    print(f"  Max candidates:        {max(cand_counts)}")
    print(f"  POS distribution:")
    for pos, cnt in pos_dist.most_common(10):
        print(f"    {pos:>20}: {cnt:>5} ({100*cnt/n:.1f}%)")

    # LaTeX table row
    print(f"\n  LaTeX row:")
    print(f"  SALMA & {n:,} & {unique_lemmas:,} & {avg_cands:.1f} & {unique_senses:,} \\\\")
    print(f"{'='*55}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--salma-path",
                        default="data/SALMA/SALMA_SingleWord_Annotations.json")
    parser.add_argument("--out-dir", default="data")
    parser.add_argument("--min-candidates", type=int, default=2)
    parser.add_argument("--max-candidates", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading SALMA from {args.salma_path}...")
    data = load_salma(args.salma_path)
    print(f"Loaded {len(data)} sentences")

    print(f"\nConverting to WSD examples...")
    examples = convert_to_wsd_examples(data,
                                        min_candidates=args.min_candidates,
                                        max_candidates=args.max_candidates)

    print_statistics(examples, "SALMA (all)")

    print(f"\nSplitting into train/valid/test (80/10/10)...")
    train, valid, test = stratified_split(examples, seed=args.seed)

    save_jsonl(examples, str(out_dir / "salma_all.jsonl"))
    save_jsonl(train,    str(out_dir / "salma_train.jsonl"))
    save_jsonl(valid,    str(out_dir / "salma_valid.jsonl"))
    save_jsonl(test,     str(out_dir / "salma_test.jsonl"))

    print_statistics(train, "SALMA (train)")
    print_statistics(valid, "SALMA (valid)")
    print_statistics(test,  "SALMA (test)")

    # Save stats to file for easy reference
    stats_path = out_dir / "salma_stats.txt"
    import sys, io
    old_stdout = sys.stdout
    sys.stdout = buffer = io.StringIO()
    print_statistics(examples, "SALMA (all)")
    print_statistics(train, "SALMA (train)")
    print_statistics(valid, "SALMA (valid)")
    print_statistics(test, "SALMA (test)")
    sys.stdout = old_stdout
    with open(stats_path, 'w', encoding='utf-8') as f:
        f.write(buffer.getvalue())
    print(f"\nStats saved to {stats_path}")

    print("\n" + "="*55)
    print("  DONE! Your data is ready.")
    print("  Next step: train the model:")
    print(f"    python code/train.py \\")
    print(f"      --train {out_dir}/salma_train.jsonl \\")
    print(f"      --valid {out_dir}/salma_valid.jsonl \\")
    print(f"      --test  {out_dir}/salma_test.jsonl \\")
    print(f"      --epochs 10 --batch-size 16")
    print("="*55)


if __name__ == "__main__":
    main()
