"""
Step 2: Build the preference dataset and the held-out evaluation prompts.

For each training prompt, sample two completions from the SFT model and label
the one the sentiment classifier rates more positive as "chosen".
Evaluation prompts come from the IMDb *test* split and are never trained on.
"""

import argparse
import json
import time

from datasets import load_dataset

from common import (
    EVAL_PROMPTS_PATH, IMDB, PAIRS_PATH, SEED, SFT_DIR, SentimentReward,
    expand, generate, load_lm, load_tokenizer, make_prompts, set_seed,
)

parser = argparse.ArgumentParser()
parser.add_argument("--n_pairs", type=int, default=2000)
parser.add_argument("--n_eval", type=int, default=256)
args = parser.parse_args()

set_seed()
start = time.time()
tok = load_tokenizer()
sft = load_lm(SFT_DIR)
reward = SentimentReward()

train_texts = load_dataset(IMDB, split="train").shuffle(seed=SEED + 1)["text"]
test_texts = load_dataset(IMDB, split="test").shuffle(seed=SEED)["text"]
train_prompts = make_prompts(tok, train_texts, args.n_pairs, seed=SEED + 1)
eval_prompts = make_prompts(tok, test_texts, args.n_eval, seed=SEED + 2)

completions = generate(sft, tok, train_prompts, n_per_prompt=2)
texts = [tok.decode(p + c) for p, c in zip(expand(train_prompts, 2), completions)]
scores = reward(texts)

pairs = []
for i, prompt in enumerate(train_prompts):
    a, b = completions[2 * i], completions[2 * i + 1]
    sa, sb = scores[2 * i], scores[2 * i + 1]
    if sa >= sb:
        pairs.append({"prompt": prompt, "chosen": a, "rejected": b, "chosen_score": sa, "rejected_score": sb})
    else:
        pairs.append({"prompt": prompt, "chosen": b, "rejected": a, "chosen_score": sb, "rejected_score": sa})

with open(PAIRS_PATH, "w") as f:
    json.dump(pairs, f)
with open(EVAL_PROMPTS_PATH, "w") as f:
    json.dump(eval_prompts, f)

gaps = [p["chosen_score"] - p["rejected_score"] for p in pairs]
print(f"Saved {len(pairs)} pairs to {PAIRS_PATH} and {len(eval_prompts)} eval prompts")
print(f"Mean reward of SFT samples:        {sum(scores) / len(scores):.3f}")
print(f"Mean chosen - rejected score gap:  {sum(gaps) / len(gaps):.3f}")
print(f"Pairs with gap > 0.5 (clear-cut):  {sum(g > 0.5 for g in gaps) / len(gaps):.1%}")
print(f"Time: {time.time() - start:.0f} s")
print("\nExample pair:")
print("  CHOSEN:  ", tok.decode(pairs[0]["prompt"] + pairs[0]["chosen"]))
print("  REJECTED:", tok.decode(pairs[0]["prompt"] + pairs[0]["rejected"]))
