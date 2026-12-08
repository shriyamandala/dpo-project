"""
Step 8 (optional): Held-out preference accuracy.

For each held-out eval prompt, sample 2 completions from SFT, label the more
positive one as chosen using the sentiment classifier, then check whether the
DPO model's implicit reward margin h > 0 for that pair.

Reports:
  - held-out accuracy (fraction of held-out pairs with h > 0)
  - training accuracy (same metric on 256 training pairs, for comparison)
"""

import json
import os

import torch

from common import (
    EVAL_PROMPTS_PATH, OUT_DIR, PAIRS_PATH, SFT_DIR, SentimentReward,
    build_batch, generate, load_lm, load_tokenizer, seq_logprob, set_seed,
)

DPO_DIR = os.path.join(OUT_DIR, "dpo_beta0.1")
set_seed()
tok = load_tokenizer()
pad = tok.pad_token_id

sft = load_lm(SFT_DIR)
dpo = load_lm(DPO_DIR)
reward_fn = SentimentReward()

eval_prompts = json.load(open(EVAL_PROMPTS_PATH))


def make_pairs_from_prompts(prompts):
    completions = generate(sft, tok, prompts, n_per_prompt=2, batch_size=16)
    texts = [tok.decode(p + c) for p, c in zip(
        [p for p in prompts for _ in range(2)], completions)]
    scores = reward_fn(texts)
    pairs = []
    for i, prompt in enumerate(prompts):
        a, b = completions[2 * i], completions[2 * i + 1]
        sa, sb = scores[2 * i], scores[2 * i + 1]
        if sa >= sb:
            pairs.append({"prompt": prompt, "chosen": a, "rejected": b})
        else:
            pairs.append({"prompt": prompt, "chosen": b, "rejected": a})
    return pairs


def compute_accuracy(pairs, label):
    correct = 0
    for i in range(0, len(pairs), 8):
        batch = pairs[i:i + 8]
        prompts = [p["prompt"] for p in batch]
        chosen = [p["chosen"] for p in batch]
        rejected = [p["rejected"] for p in batch]
        with torch.no_grad():
            ids_c, attn_c, lm_c = build_batch(prompts, chosen, pad)
            ids_r, attn_r, lm_r = build_batch(prompts, rejected, pad)
            h = (seq_logprob(dpo, ids_c, attn_c, lm_c) - seq_logprob(sft, ids_c, attn_c, lm_c)) - \
                (seq_logprob(dpo, ids_r, attn_r, lm_r) - seq_logprob(sft, ids_r, attn_r, lm_r))
        correct += (h > 0).sum().item()
    acc = correct / len(pairs)
    print(f"{label}: {correct}/{len(pairs)} = {acc:.3f}")
    return acc


print("=== Held-out preference accuracy ===\n")
print("Generating held-out pairs from eval prompts...")
heldout_pairs = make_pairs_from_prompts(eval_prompts)
heldout_acc = compute_accuracy(heldout_pairs, "Held-out accuracy")

print("\nLoading 256 training pairs...")
with open(PAIRS_PATH) as f:
    train_pairs = json.load(f)[:256]
train_acc = compute_accuracy(train_pairs, "Training accuracy")

print(f"\nHeld-out: {heldout_acc:.3f}  |  Training: {train_acc:.3f}")
print(f"Gap (train - heldout): {train_acc - heldout_acc:+.3f}")
