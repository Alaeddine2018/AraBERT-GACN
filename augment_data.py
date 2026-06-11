"""
Data Augmentation for Arabic WSD
=================================

Implements 4 augmentation techniques to expand the SALMA dataset:

1. Synonym Replacement  - replace non-target words with synonyms
2. Random Deletion      - randomly remove non-target words
3. Random Swap          - swap positions of non-target words
4. Back-Translation     - Arabic → English → Arabic (requires internet)

Usage:
    # Offline augmentation (techniques 1-3, no internet needed):
    python code/augment_data.py --input data/salma_train.jsonl --output data/salma_train_aug.jsonl --factor 3

    # With back-translation (requires internet + Helsinki-NLP models):
    python code/augment_data.py --input data/salma_train.jsonl --output data/salma_train_aug.jsonl --factor 3 --back-translate

    # Then merge and train:
    python code/train.py --train data/salma_train_aug.jsonl --valid data/salma_valid.jsonl ...

Author: Mohammed Alaeddine Abderrahim
"""

import argparse
import json
import random
import copy
import re
from pathlib import Path
from typing import List, Dict, Optional
from collections import defaultdict


# ============================================================================
# Arabic stopwords (not to be used as replacements)
# ============================================================================
ARABIC_STOPWORDS = {
    "في", "من", "إلى", "على", "عن", "مع", "هذا", "هذه", "ذلك", "تلك",
    "التي", "الذي", "الذين", "اللذين", "اللتين", "هو", "هي", "هم", "هن",
    "أنا", "أنت", "نحن", "أنتم", "كان", "كانت", "يكون", "تكون", "ليس",
    "لا", "لم", "لن", "قد", "ما", "إن", "أن", "بل", "لكن", "و", "أو",
    "ثم", "حتى", "إذا", "لو", "كل", "بعض", "غير", "بين", "فوق", "تحت",
    "قبل", "بعد", "عند", "منذ", "خلال", "حول", "ضد", "أما", "إما",
    "هل", "كيف", "أين", "متى", "لماذا", "كم", "أي", "ال",
}

# Arabic punctuation
ARABIC_PUNCT = set("،؛؟!.,:;()[]{}«»\"'-–—…")


# ============================================================================
# Technique 1: Synonym Replacement
# ============================================================================
class ArabicSynonymReplacer:
    """
    Replace non-target words with simple morphological variants.

    Since we don't have a full Arabic thesaurus offline, we use two strategies:
    a) Build a pseudo-synonym table from the dataset itself (words sharing
       the same lemma or appearing in similar contexts).
    b) Apply simple Arabic morphological transformations:
       - Remove/add definite article "ال"
       - Switch common suffixes (ة/ه, ات/ين, ون/ين)
    """

    def __init__(self, examples: List[Dict]):
        """Build synonym table from the dataset."""
        self.synonyms = defaultdict(set)

        # Group words by lemma (from training data if available)
        # Since our JSONL doesn't have lemma, we use simple heuristics
        word_contexts = defaultdict(list)
        for ex in examples:
            words = ex["sentence"].split()
            for i, w in enumerate(words):
                clean = self._clean(w)
                if clean and clean not in ARABIC_STOPWORDS:
                    # Context = surrounding words
                    ctx = tuple(words[max(0,i-2):i] + words[i+1:min(len(words),i+3)])
                    word_contexts[clean].append(ctx)

        # Words with similar contexts are pseudo-synonyms
        # Simple approach: words that share the same root pattern
        by_root = defaultdict(set)
        for word in word_contexts:
            root = self._extract_root(word)
            if root and len(root) >= 2:
                by_root[root].add(word)

        for root, words in by_root.items():
            if len(words) > 1:
                for w in words:
                    self.synonyms[w] = words - {w}

    def _clean(self, word: str) -> str:
        """Remove punctuation and normalize."""
        word = word.strip()
        word = "".join(c for c in word if c not in ARABIC_PUNCT)
        # Normalize hamza
        word = re.sub(r'[إأآ]', 'ا', word)
        return word

    def _extract_root(self, word: str) -> str:
        """Simple 3-letter root extraction (heuristic)."""
        w = self._clean(word)
        # Remove common prefixes
        for prefix in ["ال", "وال", "بال", "كال", "فال", "لل"]:
            if w.startswith(prefix) and len(w) > len(prefix) + 2:
                w = w[len(prefix):]
                break
        # Remove common suffixes
        for suffix in ["ات", "ون", "ين", "ان", "ة", "ه", "ها", "هم", "هن", "نا", "كم"]:
            if w.endswith(suffix) and len(w) > len(suffix) + 2:
                w = w[:-len(suffix)]
                break
        return w[:3] if len(w) >= 3 else w

    def replace(self, sentence: str, target_word: str, n_replace: int = 1) -> str:
        """Replace n non-target words with pseudo-synonyms."""
        words = sentence.split()
        replaceable = []

        for i, w in enumerate(words):
            clean = self._clean(w)
            if (clean != self._clean(target_word) and
                clean not in ARABIC_STOPWORDS and
                clean in self.synonyms and
                len(clean) > 2):
                replaceable.append(i)

        if not replaceable:
            return sentence

        n_replace = min(n_replace, len(replaceable))
        chosen = random.sample(replaceable, n_replace)

        for idx in chosen:
            clean = self._clean(words[idx])
            syns = list(self.synonyms[clean])
            if syns:
                words[idx] = random.choice(syns)

        return " ".join(words)


# ============================================================================
# Technique 2: Random Deletion
# ============================================================================
def random_deletion(sentence: str, target_word: str, p: float = 0.1) -> str:
    """Randomly delete non-target, non-stopword tokens with probability p."""
    words = sentence.split()
    if len(words) <= 3:
        return sentence

    new_words = []
    target_clean = re.sub(r'[إأآ]', 'ا', target_word.strip())

    for w in words:
        w_clean = re.sub(r'[إأآ]', 'ا', w.strip())
        # Keep target word and stopwords
        if target_clean in w_clean or w_clean in ARABIC_STOPWORDS:
            new_words.append(w)
        elif random.random() > p:
            new_words.append(w)

    # Ensure we didn't delete everything
    if len(new_words) < 3:
        return sentence

    return " ".join(new_words)


# ============================================================================
# Technique 3: Random Swap
# ============================================================================
def random_swap(sentence: str, target_word: str, n_swaps: int = 1) -> str:
    """Randomly swap positions of two non-target words."""
    words = sentence.split()
    if len(words) <= 3:
        return sentence

    target_clean = re.sub(r'[إأآ]', 'ا', target_word.strip())
    swappable = []
    for i, w in enumerate(words):
        w_clean = re.sub(r'[إأآ]', 'ا', w.strip())
        if target_clean not in w_clean:
            swappable.append(i)

    if len(swappable) < 2:
        return sentence

    new_words = words.copy()
    for _ in range(n_swaps):
        i, j = random.sample(swappable, 2)
        new_words[i], new_words[j] = new_words[j], new_words[i]

    return " ".join(new_words)


# ============================================================================
# Technique 4: Back-Translation (requires internet + models)
# ============================================================================
def back_translate_batch(sentences: List[str], batch_size: int = 32) -> List[str]:
    """
    Arabic → English → Arabic back-translation using Helsinki-NLP models.

    Requires:
        pip install transformers sentencepiece
        + internet connection to download models (~500 MB each)

    Models used:
        Helsinki-NLP/opus-mt-ar-en  (Arabic → English)
        Helsinki-NLP/opus-mt-en-ar  (English → Arabic)
    """
    try:
        from transformers import MarianMTModel, MarianTokenizer
    except ImportError:
        print("ERROR: transformers not installed. Run: pip install transformers sentencepiece")
        return sentences

    print("  Loading Arabic→English model...")
    ar_en_name = "Helsinki-NLP/opus-mt-ar-en"
    ar_en_tok = MarianTokenizer.from_pretrained(ar_en_name)
    ar_en_model = MarianMTModel.from_pretrained(ar_en_name)

    print("  Loading English→Arabic model...")
    en_ar_name = "Helsinki-NLP/opus-mt-en-ar"
    en_ar_tok = MarianTokenizer.from_pretrained(en_ar_name)
    en_ar_model = MarianMTModel.from_pretrained(en_ar_name)

    results = []
    for i in range(0, len(sentences), batch_size):
        batch = sentences[i:i + batch_size]

        # Arabic → English
        encoded = ar_en_tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=256)
        translated = ar_en_model.generate(**encoded, max_length=256)
        english = ar_en_tok.batch_decode(translated, skip_special_tokens=True)

        # English → Arabic
        encoded2 = en_ar_tok(english, return_tensors="pt", padding=True, truncation=True, max_length=256)
        back = en_ar_model.generate(**encoded2, max_length=256)
        arabic_back = en_ar_tok.batch_decode(back, skip_special_tokens=True)

        results.extend(arabic_back)

        if (i // batch_size) % 10 == 0:
            print(f"    Back-translated {min(i + batch_size, len(sentences))}/{len(sentences)}")

    return results


# ============================================================================
# Main augmentation pipeline
# ============================================================================
def augment_dataset(examples: List[Dict],
                    factor: int = 3,
                    use_back_translate: bool = False,
                    deletion_prob: float = 0.1,
                    n_swaps: int = 1,
                    n_synonym_replace: int = 1,
                    seed: int = 42) -> List[Dict]:
    """
    Augment the dataset by generating `factor` new examples per original.

    Args:
        examples: List of JSONL-parsed examples
        factor: How many augmented copies per original (e.g., 3 → 4x total)
        use_back_translate: Whether to use back-translation (needs internet)
    """
    random.seed(seed)

    print(f"  Original examples: {len(examples)}")
    print(f"  Augmentation factor: {factor}")
    print(f"  Back-translation: {'ON' if use_back_translate else 'OFF'}")

    # Build synonym replacer
    print("  Building synonym table...")
    replacer = ArabicSynonymReplacer(examples)
    print(f"    Synonym table: {len(replacer.synonyms)} words with synonyms")

    # Techniques to cycle through
    techniques = ["synonym", "deletion", "swap"]
    if use_back_translate:
        techniques.append("backtranslate")

    augmented = []

    # Back-translate all sentences first if needed
    bt_cache = {}
    if use_back_translate:
        unique_sentences = list(set(ex["sentence"] for ex in examples))
        print(f"  Back-translating {len(unique_sentences)} unique sentences...")
        bt_results = back_translate_batch(unique_sentences)
        bt_cache = dict(zip(unique_sentences, bt_results))

    for aug_round in range(factor):
        tech = techniques[aug_round % len(techniques)]
        print(f"  Round {aug_round + 1}/{factor}: {tech}")
        round_count = 0

        for ex in examples:
            new_ex = copy.deepcopy(ex)

            if tech == "synonym":
                new_sent = replacer.replace(ex["sentence"], ex["target_word"], n_synonym_replace)
            elif tech == "deletion":
                new_sent = random_deletion(ex["sentence"], ex["target_word"], deletion_prob)
            elif tech == "swap":
                new_sent = random_swap(ex["sentence"], ex["target_word"], n_swaps)
            elif tech == "backtranslate":
                bt = bt_cache.get(ex["sentence"], ex["sentence"])
                # Ensure target word still exists in back-translated sentence
                if ex["target_word"] in bt:
                    new_sent = bt
                else:
                    # Fallback to synonym replacement
                    new_sent = replacer.replace(ex["sentence"], ex["target_word"], n_synonym_replace)
            else:
                new_sent = ex["sentence"]

            # Only keep if the augmented sentence is different enough
            if new_sent != ex["sentence"] and len(new_sent.split()) >= 3:
                new_ex["sentence"] = new_sent
                # Recalculate target_index
                words = new_sent.split()
                target_idx = -1
                for j, w in enumerate(words):
                    if ex["target_word"] in w:
                        target_idx = j
                        break
                new_ex["target_index"] = max(target_idx, 0)
                augmented.append(new_ex)
                round_count += 1

        print(f"    Generated {round_count} new examples")

    total = examples + augmented
    random.shuffle(total)

    print(f"\n  Final dataset: {len(total)} examples ({len(examples)} original + {len(augmented)} augmented)")
    return total


# ============================================================================
# Main
# ============================================================================
def main():
    parser = argparse.ArgumentParser(description="Augment Arabic WSD data")
    parser.add_argument("--input", required=True, help="Input JSONL file")
    parser.add_argument("--output", required=True, help="Output JSONL file")
    parser.add_argument("--factor", type=int, default=3,
                        help="Augmentation factor (3 = 4x total)")
    parser.add_argument("--back-translate", action="store_true",
                        help="Enable back-translation (needs internet)")
    parser.add_argument("--deletion-prob", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print(f"Loading {args.input}...")
    with open(args.input, 'r', encoding='utf-8') as f:
        examples = [json.loads(line) for line in f if line.strip()]

    print(f"Augmenting...")
    augmented = augment_dataset(
        examples,
        factor=args.factor,
        use_back_translate=args.back_translate,
        deletion_prob=args.deletion_prob,
        seed=args.seed,
    )

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, 'w', encoding='utf-8') as f:
        for ex in augmented:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    print(f"\nSaved {len(augmented)} examples to {args.output}")
    print(f"\n{'='*50}")
    print(f"  Summary")
    print(f"{'='*50}")
    print(f"  Original:     {len(examples):>8}")
    print(f"  Augmented:    {len(augmented) - len(examples):>8}")
    print(f"  Total:        {len(augmented):>8}")
    print(f"  Factor:       {len(augmented)/len(examples):.1f}x")
    print(f"{'='*50}")
    print(f"\n  Next: train with augmented data:")
    print(f"    python code/train.py --train {args.output} ...")


if __name__ == "__main__":
    main()
