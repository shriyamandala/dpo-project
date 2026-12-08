"""
Step 5: Baselines that need no training.

  * SFT:       the reference model itself. Its KL is 0 by definition (sanity check).
  * Best-of-N: sample N completions from SFT, keep the one the classifier likes best.
               Its KL has a known closed form, KL = log N - (N - 1) / N
               (Stiennon et al., 2020), which we report as the KL value.

Example:
  python s5_baselines.py
"""

import argparse
import json
import math
import time

from common import (
    GENERATIONS_DIR, SFT_DIR, SentimentReward, evaluate_model, expand, generate,
    load_eval_prompts, load_lm, load_tokenizer, log_result, save_generations,
    set_seed,
)

parser = argparse.ArgumentParser()
parser.add_argument("--max_n", type=int, default=16)
args = parser.parse_args()

set_seed()
start = time.time()
tok = load_tokenizer()
sft = load_lm(SFT_DIR)
reward_fn = SentimentReward()
prompts = load_eval_prompts()

# ---- SFT baseline (KL to itself should come out as ~0)
rew, kl, _, sft_details = evaluate_model(sft, sft, tok, reward_fn, prompts)
log_result({"method": "SFT", "reward": rew, "kl": kl})
save_generations("sft.json", "SFT", "baseline", None, sft_details)

# ---- Best-of-N
completions = generate(sft, tok, prompts, n_per_prompt=args.max_n)
exp_prompts = expand(prompts, args.max_n)
texts = [tok.decode(p + c) for p, c in zip(exp_prompts, completions)]
scores = reward_fn(texts)
per_prompt_scores = [scores[i * args.max_n:(i + 1) * args.max_n] for i in range(len(prompts))]
per_prompt_completions = [completions[i * args.max_n:(i + 1) * args.max_n] for i in range(len(prompts))]

n = 1
while n <= args.max_n:
    best = [max(s[:n]) for s in per_prompt_scores]
    log_result({
        "method": "Best-of-N", "n": n,
        "reward": sum(best) / len(best),
        "kl": math.log(n) - (n - 1) / n,
    })

    if n in (4, 16):
        bon_details = []
        for pi, prompt in enumerate(prompts):
            subset_scores = per_prompt_scores[pi][:n]
            best_idx = subset_scores.index(max(subset_scores))
            bon_details.append({
                "prompt": tok.decode(prompt),
                "completion": tok.decode(per_prompt_completions[pi][best_idx]),
                "reward": subset_scores[best_idx],
            })
        save_generations(f"bon_n{n}.json", "Best-of-N", f"N={n}", None, bon_details)

    n *= 2

print(f"Time: {time.time() - start:.0f} s")
