"""
Data preparation pipeline for AraBERT-GACN
==========================================

This script:
  1. Clones the SinaLab/WSD repo (ArabGlossBERT data)
  2. Explores the data format
  3. Converts available data to the JSONL format expected by our training code
  4. Handles SALMA corpus conversion (when you receive it)

Usage:
    python code/prepare_data.py --step explore     # Step 1: clone + explore
    python code/prepare_data.py --step convert-agl  # Step 2: convert ArabGlossBERT
    python code/prepare_data.py --step convert-salma --salma-path path/to/salma  # Step 3: convert SALMA
    python code/prepare_data.py --step split        # Step 4: create train/valid/test splits
    python code/prepare_data.py --step stats        # Step 5: print dataset statistics
"""

import argparse
import json
import os
import random
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import List, Dict, Any, Optional

# ============================================================================
# Step 1: Clone and explore the ArabGlossBERT repo
# ============================================================================
def step_explore(data_dir: str):
    """Clone the SinaLab/WSD repo and show what's inside."""
    repo_dir = Path(data_dir) / "SinaLab_WSD"

    if not repo_dir.exists():
        print("Cloning SinaLab/WSD repository...")
        try:
            subprocess.run(
                ["git", "clone", "https://github.com/SinaLab/WSD.git", str(repo_dir)],
                check=True
            )
            print(f"  Cloned to {repo_dir}")
        except FileNotFoundError:
            print("ERROR: git not found. Install git first:")
            print("  Windows: https://git-scm.com/download/win")
            sys.exit(1)
        except subprocess.CalledProcessError as e:
            print(f"ERROR cloning: {e}")
            print("Try manually: git clone https://github.com/SinaLab/WSD.git")
            sys.exit(1)
    else:
        print(f"  Repo already exists at {repo_dir}")

    # Explore contents
    print("\n=== Repository Structure ===")
    for root, dirs, files in os.walk(repo_dir):
        # Skip .git
        dirs[:] = [d for d in dirs if d != '.git']
        level = root.replace(str(repo_dir), '').count(os.sep)
        indent = ' ' * 2 * level
        print(f'{indent}{os.path.basename(root)}/')
        sub_indent = ' ' * 2 * (level + 1)
        for file in files:
            fpath = Path(root) / file
            size_kb = fpath.stat().st_size / 1024
            print(f'{sub_indent}{file}  ({size_kb:.1f} KB)')

    # Try to read data files
    data_subdir = repo_dir / "Data"
    if data_subdir.exists():
        print(f"\n=== Files in Data/ folder ===")
        for f in sorted(data_subdir.iterdir()):
            print(f"  {f.name} ({f.stat().st_size / 1024:.1f} KB)")
            # Preview first few lines
            if f.suffix in ('.tsv', '.csv', '.txt', '.jsonl', '.json'):
                try:
                    with open(f, 'r', encoding='utf-8') as fh:
                        lines = fh.readlines()[:5]
                    print(f"    First {min(5, len(lines))} lines:")
                    for line in lines:
                        print(f"    | {line.rstrip()[:120]}")
                except:
                    print("    (could not read file)")
            print()
    else:
        print("\n  No Data/ folder found in repo.")
        print("  The dataset might need to be requested separately.")
        print("  Check README.md in the cloned repo for instructions.")

    # Check for README
    readme = repo_dir / "README.md"
    if readme.exists():
        print("\n=== README.md contents ===")
        with open(readme, 'r', encoding='utf-8') as f:
            print(f.read()[:2000])


# ============================================================================
# Step 2: Convert ArabGlossBERT TSV format to our JSONL
# ============================================================================
def step_convert_arabglossbert(data_dir: str):
    """
    Convert ArabGlossBERT data to our JSONL format.

    ArabGlossBERT format (typically TSV):
        sentence \t gloss \t label (True/False) \t target_word

    Our JSONL format:
        {"sentence": "...", "target_word": "...", "target_index": N,
         "candidates": ["gloss1", "gloss2", ...], "correct_idx": K, "sense_id": M}

    The key challenge: ArabGlossBERT stores binary pairs (context, gloss, True/False).
    We need to GROUP these pairs by (sentence, target_word) to reconstruct multi-way
    classification examples.
    """
    repo_dir = Path(data_dir) / "SinaLab_WSD" / "Data"

    if not repo_dir.exists():
        print("ERROR: Data folder not found. Run --step explore first.")
        return

    # Find data files
    data_files = list(repo_dir.glob("*"))
    print(f"Found files: {[f.name for f in data_files]}")

    # Try to detect format automatically
    tsv_files = list(repo_dir.glob("*.tsv")) + list(repo_dir.glob("*.csv")) + list(repo_dir.glob("*.txt"))

    if not tsv_files:
        # Try all files
        tsv_files = [f for f in data_files if f.is_file() and f.suffix != '.py']

    if not tsv_files:
        print("\nNo data files found.")
        print("The ArabGlossBERT dataset might not be included in the repo.")
        print("\nAlternative: The dataset is likely available via the SALMA website.")
        print("Submit the Google Form at: https://sina.birzeit.edu/salma/")
        print("Or contact: mjarrar@birzeit.edu")
        return

    all_pairs = []
    for fpath in tsv_files:
        print(f"\nProcessing {fpath.name}...")
        try:
            with open(fpath, 'r', encoding='utf-8') as f:
                lines = f.readlines()

            # Auto-detect delimiter and format
            if len(lines) == 0:
                continue

            # Check if first line is header
            first = lines[0].strip()
            if '\t' in first:
                sep = '\t'
            elif ',' in first:
                sep = ','
            else:
                sep = '\t'

            # Try to parse
            parsed = 0
            for i, line in enumerate(lines):
                line = line.strip()
                if not line:
                    continue
                parts = line.split(sep)

                if len(parts) >= 3:
                    # Try different column layouts
                    # Layout 1: sentence, gloss, label, target_word
                    # Layout 2: sentence, target_word, gloss, label
                    # Layout 3: other...
                    # We'll try to auto-detect by checking which column has True/False

                    label_col = None
                    for j, p in enumerate(parts):
                        if p.strip().lower() in ('true', 'false', '1', '0', 'yes', 'no'):
                            label_col = j
                            break

                    if label_col is not None:
                        label_val = parts[label_col].strip().lower() in ('true', '1', 'yes')

                        # Remaining columns
                        other_cols = [parts[k].strip() for k in range(len(parts)) if k != label_col]

                        if len(other_cols) >= 2:
                            # Heuristic: longest text is likely the sentence
                            sorted_by_len = sorted(enumerate(other_cols), key=lambda x: len(x[1]), reverse=True)
                            sentence = sorted_by_len[0][1]
                            gloss = sorted_by_len[1][1]
                            target_word = other_cols[-1] if len(other_cols) >= 3 else ""

                            all_pairs.append({
                                "sentence": sentence,
                                "gloss": gloss,
                                "label": label_val,
                                "target_word": target_word,
                                "source_file": fpath.name,
                                "line_num": i,
                            })
                            parsed += 1

            print(f"  Parsed {parsed} pairs from {fpath.name}")
        except Exception as e:
            print(f"  Error reading {fpath.name}: {e}")

    if not all_pairs:
        print("\nCould not parse any data. The format may differ from expected.")
        print("Please check the data files manually and adapt this script.")
        return

    print(f"\n=== Total pairs parsed: {len(all_pairs)} ===")

    # Group by (sentence, target_word) to create multi-way examples
    groups = defaultdict(list)
    for pair in all_pairs:
        key = (pair["sentence"], pair["target_word"])
        groups[key].append(pair)

    # Convert groups to JSONL examples
    examples = []
    sense_id_map = {}
    next_sense_id = 0

    for (sentence, target_word), pairs in groups.items():
        candidates = []
        correct_idx = -1

        for i, pair in enumerate(pairs):
            candidates.append(pair["gloss"])
            if pair["label"]:
                correct_idx = i

        if correct_idx == -1:
            # No positive label found — skip or mark first as correct
            continue

        # Assign a global sense ID
        sense_key = f"{target_word}_{correct_idx}"
        if sense_key not in sense_id_map:
            sense_id_map[sense_key] = next_sense_id
            next_sense_id += 1

        # Find target index in sentence
        words = sentence.split()
        target_index = -1
        for j, w in enumerate(words):
            if target_word in w:
                target_index = j
                break

        examples.append({
            "sentence": sentence,
            "target_word": target_word,
            "target_index": max(target_index, 0),
            "candidates": candidates,
            "correct_idx": correct_idx,
            "sense_id": sense_id_map[sense_key],
        })

    print(f"Created {len(examples)} multi-way WSD examples from {len(all_pairs)} pairs")

    # Save
    out_path = Path(data_dir) / "arabglossbert_all.jsonl"
    with open(out_path, 'w', encoding='utf-8') as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    print(f"Saved to {out_path}")

    # Print statistics
    print_stats(examples, "ArabGlossBERT")


# ============================================================================
# Step 3: Convert SALMA corpus
# ============================================================================
def step_convert_salma(data_dir: str, salma_path: str):
    """
    Convert SALMA corpus to our JSONL format.

    SALMA format (from Jarrar et al. 2023):
        Each token is annotated with: Lemma, single-word sense, multi-word sense, NER.
        The corpus has 1,440 sentences, 34K tokens, 4,151 senses.

    Since SALMA format may vary, this function handles multiple possible formats:
        - JSON with sentences and token-level annotations
        - TSV/CoNLL-like format
        - XML format

    You will likely need to adapt this function once you see the actual file.
    """
    salma_dir = Path(salma_path)

    if not salma_dir.exists():
        print(f"ERROR: SALMA path not found: {salma_path}")
        print("Download SALMA from: https://sina.birzeit.edu/salma/")
        print("Then run: python code/prepare_data.py --step convert-salma --salma-path path/to/salma")
        return

    print(f"Exploring SALMA at: {salma_dir}")

    # List all files
    all_files = list(salma_dir.rglob("*"))
    for f in all_files:
        if f.is_file():
            print(f"  {f.relative_to(salma_dir)} ({f.stat().st_size / 1024:.1f} KB)")

    # Try to find the main data file
    candidates = [f for f in all_files if f.is_file() and f.suffix in ('.json', '.jsonl', '.tsv', '.csv', '.conll', '.xml', '.txt')]

    if not candidates:
        print("\nNo recognized data files found.")
        print("Please check the SALMA download and identify the main data file.")
        print("Then edit this function to handle its specific format.")
        return

    for fpath in candidates:
        print(f"\n--- Preview of {fpath.name} ---")
        try:
            with open(fpath, 'r', encoding='utf-8') as f:
                content = f.read(3000)
            print(content[:2000])
        except:
            print("(binary or unreadable)")

    print("\n" + "="*60)
    print("IMPORTANT: SALMA corpus format varies.")
    print("Once you can see the actual format, you have two options:")
    print()
    print("Option A: Send me (Claude) the first 20 lines of the data file,")
    print("          and I will write a custom converter for you.")
    print()
    print("Option B: Use the Google Colab notebook provided by the")
    print("          ArabicNLU 2024 shared task organizers.")
    print("          (mentioned at https://sina.birzeit.edu/salma/)")
    print("="*60)


# ============================================================================
# Step 4: Split data into train/valid/test
# ============================================================================
def step_split(data_dir: str, seed: int = 42):
    """Split the converted JSONL into train/valid/test (80/10/10), stratified by target_word."""
    random.seed(seed)
    data_path = Path(data_dir)

    # Find all JSONL files
    jsonl_files = list(data_path.glob("*_all.jsonl"))
    if not jsonl_files:
        print("No *_all.jsonl files found. Run conversion steps first.")
        return

    for jf in jsonl_files:
        print(f"\nSplitting {jf.name}...")
        with open(jf, 'r', encoding='utf-8') as f:
            examples = [json.loads(line) for line in f if line.strip()]

        # Group by target_word for stratified split
        by_word = defaultdict(list)
        for ex in examples:
            by_word[ex["target_word"]].append(ex)

        train, valid, test = [], [], []
        for word, exs in by_word.items():
            random.shuffle(exs)
            n = len(exs)
            n_test = max(1, int(n * 0.1))
            n_valid = max(1, int(n * 0.1))

            test.extend(exs[:n_test])
            valid.extend(exs[n_test:n_test + n_valid])
            train.extend(exs[n_test + n_valid:])

        random.shuffle(train)
        random.shuffle(valid)
        random.shuffle(test)

        prefix = jf.stem.replace("_all", "")
        for split_name, split_data in [("train", train), ("valid", valid), ("test", test)]:
            out = data_path / f"{prefix}_{split_name}.jsonl"
            with open(out, 'w', encoding='utf-8') as f:
                for ex in split_data:
                    f.write(json.dumps(ex, ensure_ascii=False) + "\n")
            print(f"  {split_name}: {len(split_data)} examples -> {out}")


# ============================================================================
# Step 5: Print statistics
# ============================================================================
def print_stats(examples: list, name: str = "Dataset"):
    """Print dataset statistics for the paper."""
    print(f"\n{'='*50}")
    print(f"  Statistics for: {name}")
    print(f"{'='*50}")
    print(f"  Total examples:        {len(examples)}")

    n_targets = len(set(ex["target_word"] for ex in examples))
    print(f"  Unique target words:   {n_targets}")

    cand_counts = [len(ex["candidates"]) for ex in examples]
    print(f"  Avg candidates/word:   {sum(cand_counts)/len(cand_counts):.1f}")
    print(f"  Min candidates:        {min(cand_counts)}")
    print(f"  Max candidates:        {max(cand_counts)}")

    sense_ids = set(ex.get("sense_id", -1) for ex in examples)
    print(f"  Unique senses:         {len(sense_ids)}")

    sent_lengths = [len(ex["sentence"].split()) for ex in examples]
    print(f"  Avg sentence length:   {sum(sent_lengths)/len(sent_lengths):.1f} words")

    # Correct label distribution
    correct_dist = Counter(ex["correct_idx"] for ex in examples)
    print(f"  Correct idx distribution: {dict(sorted(correct_dist.items()))}")

    print(f"{'='*50}")

    # LaTeX-ready row
    n_senses = f"{sum(cand_counts)/len(cand_counts):.1f}"
    print(f"\n  LaTeX table row:")
    print(f"  {name} & {len(examples)} & {n_targets} & {n_senses} & {len(sense_ids)} \\\\")


def step_stats(data_dir: str):
    """Print stats for all available JSONL files."""
    data_path = Path(data_dir)
    jsonl_files = sorted(data_path.glob("*.jsonl"))

    if not jsonl_files:
        print("No JSONL files found in data/")
        return

    for jf in jsonl_files:
        with open(jf, 'r', encoding='utf-8') as f:
            examples = [json.loads(line) for line in f if line.strip()]
        if examples:
            print_stats(examples, jf.stem)


# ============================================================================
# Main
# ============================================================================
def main():
    parser = argparse.ArgumentParser(description="Data preparation for AraBERT-GACN")
    parser.add_argument("--step", required=True,
                        choices=["explore", "convert-agl", "convert-salma", "split", "stats"],
                        help="Which step to run")
    parser.add_argument("--data-dir", default="data", help="Data directory")
    parser.add_argument("--salma-path", default="data/salma", help="Path to SALMA corpus")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    Path(args.data_dir).mkdir(parents=True, exist_ok=True)

    if args.step == "explore":
        step_explore(args.data_dir)
    elif args.step == "convert-agl":
        step_convert_arabglossbert(args.data_dir)
    elif args.step == "convert-salma":
        step_convert_salma(args.data_dir, args.salma_path)
    elif args.step == "split":
        step_split(args.data_dir, args.seed)
    elif args.step == "stats":
        step_stats(args.data_dir)


if __name__ == "__main__":
    main()
