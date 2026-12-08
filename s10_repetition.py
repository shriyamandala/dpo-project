"""
Step 10: Text quality / repetition metrics on saved generation files.

Metrics per file:
  distinct-1   fraction of unique unigrams
  distinct-2   fraction of unique bigrams
  rep-3        fraction of completions containing any repeated 3-gram
  adj-rep      fraction of completions containing an adjacent repeated token

Reads every JSON file in outputs/generations/, computes metrics, and writes
outputs/repetition.csv.
"""

import csv
import glob
import json
import os
import sys

from common import GENERATIONS_DIR, OUT_DIR


def distinct_n(tokens_list, n):
    """Fraction of unique n-grams across all completions."""
    total, unique = 0, set()
    for tokens in tokens_list:
        ngrams = [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]
        total += len(ngrams)
        unique.update(ngrams)
    return len(unique) / total if total > 0 else 0.0


def rep_3(tokens_list):
    """Fraction of completions containing at least one repeated 3-gram."""
    count = 0
    for tokens in tokens_list:
        trigrams = [tuple(tokens[i:i + 3]) for i in range(len(tokens) - 2)]
        if len(trigrams) != len(set(trigrams)):
            count += 1
    return count / len(tokens_list) if tokens_list else 0.0


def adj_rep(tokens_list):
    """Fraction of completions containing an adjacent repeated token."""
    count = 0
    for tokens in tokens_list:
        if any(tokens[i] == tokens[i + 1] for i in range(len(tokens) - 1)):
            count += 1
    return count / len(tokens_list) if tokens_list else 0.0


def tokenize(text):
    """Simple whitespace + punctuation tokenizer."""
    return text.lower().split()


# ---------------------------------------------------------------------------
# Self-test on hand-crafted strings
# ---------------------------------------------------------------------------

def self_test():
    print("Self-test on hand-crafted strings:")

    clean = ["the cat sat on the mat by the river"]
    repetitive = ["the the the cat cat cat dog dog dog"]
    trigram_rep = ["I love this movie I love this show"]  # "I love this" repeated

    clean_tok = [tokenize(s) for s in clean]
    rep_tok = [tokenize(s) for s in repetitive]
    tri_tok = [tokenize(s) for s in trigram_rep]

    # adj-rep: clean has no adjacent repeats, repetitive does
    assert adj_rep(clean_tok) == 0.0, f"expected 0, got {adj_rep(clean_tok)}"
    assert adj_rep(rep_tok) == 1.0, f"expected 1, got {adj_rep(rep_tok)}"
    print("  adj-rep:    PASS")

    # rep-3: clean has no repeated trigrams (check manually), trigram_rep does
    assert rep_3(clean_tok) == 0.0, f"expected 0, got {rep_3(clean_tok)}"
    assert rep_3(tri_tok) == 1.0, f"expected 1, got {rep_3(tri_tok)}"
    print("  rep-3:      PASS")

    # distinct-1: repetitive has 3 unique unigrams out of 9 tokens
    d1 = distinct_n(rep_tok, 1)
    assert abs(d1 - 3 / 9) < 1e-6, f"expected {3/9:.4f}, got {d1:.4f}"
    print("  distinct-1: PASS")

    # distinct-2: repetitive "the the the cat cat cat dog dog dog" -> bigrams:
    # (the,the) (the,the) (the,cat) (cat,cat) (cat,cat) (cat,dog) (dog,dog) (dog,dog)
    # unique: (the,the) (the,cat) (cat,cat) (cat,dog) (dog,dog) = 5 out of 8
    d2 = distinct_n(rep_tok, 2)
    assert abs(d2 - 5 / 8) < 1e-6, f"expected {5/8:.4f}, got {d2:.4f}"
    print("  distinct-2: PASS")
    print()


# ---------------------------------------------------------------------------
# Main: process generation files
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    self_test()

    pattern = os.path.join(GENERATIONS_DIR, "*.json")
    files = sorted(glob.glob(pattern))
    if not files:
        print(f"No generation files found in {GENERATIONS_DIR}")
        sys.exit(1)

    print(f"Found {len(files)} generation files.")
    rows = []

    for fpath in files:
        fname = os.path.basename(fpath)
        with open(fpath) as f:
            data = json.load(f)

        completions = [g["completion"] for g in data["generations"]]
        tokens_list = [tokenize(c) for c in completions]

        d1 = distinct_n(tokens_list, 1)
        d2 = distinct_n(tokens_list, 2)
        r3 = rep_3(tokens_list)
        ar = adj_rep(tokens_list)

        row = {
            "file": fname,
            "method": data.get("method", ""),
            "setting": data.get("setting", ""),
            "n_completions": len(completions),
            "distinct_1": round(d1, 4),
            "distinct_2": round(d2, 4),
            "rep_3": round(r3, 4),
            "adj_rep": round(ar, 4),
        }
        rows.append(row)
        print(f"  {fname:<40}  d1={d1:.3f}  d2={d2:.3f}  rep3={r3:.3f}  adj={ar:.3f}")

    out_path = os.path.join(OUT_DIR, "repetition.csv")
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved {len(rows)} rows to {out_path}")
