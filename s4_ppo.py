"""
Step 4: PPO baseline (own implementation, no TRL dependency).

Differences from the paper's PPO, to state in the report:
  * The reward is the TRUE sentiment classifier, not a reward model learned from
    the preference pairs. This matches the paper's "PPO-GT" oracle baseline, which
    is a stronger baseline than plain PPO.
  * Instead of a learned value network, the advantage uses a group-mean baseline:
    sample K completions per prompt and subtract their mean total reward.
  * The KL penalty coefficient adapts toward a target KL (Ziegler et al., 2019),
    which is how the paper's PPO sweep is parameterized (target KL in {3, 6, 9, 12}).

Example:
  python s4_ppo.py --target_kl 6
"""

import argparse
import json
import random
import time

import torch

from common import (
    PAIRS_PATH, SFT_DIR, SentimentReward, build_batch, evaluate_model, expand,
    generate, load_eval_prompts, load_lm, load_tokenizer, log_result,
    save_generations, seq_kl, set_seed, token_logprobs,
)

parser = argparse.ArgumentParser()
parser.add_argument("--target_kl", type=float, default=6.0)
parser.add_argument("--init_kl_coef", type=float, default=0.05)
parser.add_argument("--iters", type=int, default=150)
parser.add_argument("--prompts_per_iter", type=int, default=16)
parser.add_argument("--k", type=int, default=4, help="completions per prompt")
parser.add_argument("--ppo_epochs", type=int, default=2)
parser.add_argument("--minibatch", type=int, default=16)
parser.add_argument("--clip", type=float, default=0.2)
parser.add_argument("--lr", type=float, default=1e-5)
parser.add_argument("--eval_every", type=int, default=0)
args = parser.parse_args()

set_seed()
start = time.time()
tok = load_tokenizer()
policy = load_lm(SFT_DIR, trainable=True)
ref = load_lm(SFT_DIR)
reward_fn = SentimentReward()
eval_prompts = load_eval_prompts()

with open(PAIRS_PATH) as f:
    train_prompts = [x["prompt"] for x in json.load(f)]  # same prompts as DPO

opt = torch.optim.AdamW(policy.parameters(), lr=args.lr)
kl_coef = args.init_kl_coef
rng = random.Random(0)


def run_eval(it):
    rew, kl, texts, details = evaluate_model(policy, ref, tok, reward_fn, eval_prompts)
    log_result({
        "method": "PPO", "target_kl": args.target_kl, "step": it,
        "reward": rew, "kl": kl, "lr": args.lr, "iters": args.iters,
    })
    gen_name = f"ppo_kl{args.target_kl}_step{it}.json"
    save_generations(gen_name, "PPO", f"target_kl={args.target_kl}", it, details)
    return texts


# ---- Task 3 diagnostics
max_ratio_dev = 0.0
total_clipped_tokens = 0
total_tokens = 0
last_eval_it = -1

for it in range(1, args.iters + 1):
    # ---- rollout
    prompts = rng.sample(train_prompts, args.prompts_per_iter)
    completions = generate(policy, tok, prompts, n_per_prompt=args.k)
    exp_prompts = expand(prompts, args.k)
    texts = [tok.decode(p + c) for p, c in zip(exp_prompts, completions)]
    rewards = torch.tensor(reward_fn(texts))

    ids, attn, lm = build_batch(exp_prompts, completions, tok.pad_token_id)
    mask = lm[:, 1:]
    with torch.no_grad():
        old_lp = token_logprobs(policy, ids, attn)
        ref_lp = token_logprobs(ref, ids, attn)
    kl_seq = ((old_lp - ref_lp) * mask).sum(-1).cpu()  # sampled KL estimate per sequence

    # ---- exact KL diagnostic every 10 iters
    if it % 10 == 0:
        with torch.no_grad():
            exact_kl_vals = seq_kl(policy, ref, ids, attn, lm)
        exact_mean = exact_kl_vals.mean().item()
        sampled_mean = kl_seq.mean().item()
        print(f"iter {it}  sampled_KL {sampled_mean:.2f}  exact_KL {exact_mean:.2f}  diff {sampled_mean - exact_mean:+.3f}")

    # ---- advantages: total reward minus the mean of its prompt group, normalized
    total = rewards - kl_coef * kl_seq
    grouped = total.view(-1, args.k)
    adv = (grouped - grouped.mean(1, keepdim=True)).view(-1)
    adv = (adv / (adv.std() + 1e-8)).to(ids.device)

    # ---- clipped policy-gradient updates
    n = ids.shape[0]
    first_mb_first_epoch = True
    for ppo_ep in range(args.ppo_epochs):
        for mb in torch.randperm(n).split(args.minibatch):
            mb = mb.to(ids.device)
            new_lp = token_logprobs(policy, ids[mb], attn[mb])
            ratio = torch.exp(new_lp - old_lp[mb])

            # Task 3 diagnostic: check ratio == 1 on first minibatch of first epoch
            if first_mb_first_epoch:
                with torch.no_grad():
                    dev = ((ratio - 1.0).abs() * mask[mb]).max().item()
                    max_ratio_dev = max(max_ratio_dev, dev)
                first_mb_first_epoch = False

            a = adv[mb].unsqueeze(1)
            clipped_ratio = ratio.clamp(1 - args.clip, 1 + args.clip)
            objective = torch.min(ratio * a, clipped_ratio * a)

            # Task 3 diagnostic: count clipped tokens
            with torch.no_grad():
                was_clipped = ((ratio != clipped_ratio) & (mask[mb] > 0)).sum().item()
                total_clipped_tokens += was_clipped
                total_tokens += mask[mb].sum().item()

            loss = -(objective * mask[mb]).sum() / mask[mb].sum()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()

    # ---- adaptive KL controller (Ziegler et al., 2019)
    mean_kl = kl_seq.mean().item()
    error = max(min(mean_kl / args.target_kl - 1.0, 0.2), -0.2)
    kl_coef *= 1.0 + 0.1 * error

    if it % 10 == 0:
        print(f"iter {it}  reward {rewards.mean():.3f}  KL {mean_kl:.2f}  kl_coef {kl_coef:.4f}")
    if args.eval_every and it % args.eval_every == 0:
        run_eval(it)
        last_eval_it = it

if last_eval_it != args.iters:
    texts = run_eval(args.iters)
    print("\nSample generations:")
    for t in texts[:3]:
        print("  -", t.replace("\n", " "))

clip_frac = total_clipped_tokens / total_tokens if total_tokens > 0 else 0
print(f"\n=== PPO Diagnostics (target_kl={args.target_kl}) ===")
print(f"Max |ratio - 1| on first minibatch of first epoch: {max_ratio_dev:.6f}  {'PASS' if max_ratio_dev < 1e-4 else 'FAIL'}")
print(f"Clip fraction (tokens where clipping was active):   {clip_frac:.4f}")
print(f"Time: {time.time() - start:.0f} s")
