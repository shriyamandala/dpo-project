"""
Step 3: Train on the preference pairs with DPO, IPO, or SimPO (own implementations).

  h = [log pi(y_w) - log ref(y_w)] - [log pi(y_l) - log ref(y_l)]
  DPO   (Rafailov et al. 2023, Eq. 7):  -log sigmoid(beta * h)
  IPO   (Azar et al. 2023):             (h - 1 / (2 * beta))^2
  SimPO (Meng et al. 2024):             -log sigmoid(beta * (avg log pi(y_w) - avg log pi(y_l)) - gamma)
                                        (no reference model; length-normalized log-probs)

Examples:
  python s3_train_pref.py --loss dpo --beta 0.1
  python s3_train_pref.py --loss ipo --beta 0.1
  python s3_train_pref.py --loss simpo --beta 2.0 --gamma 1.0
"""

import argparse
import json
import os
import time

import torch
import torch.nn.functional as F

from common import (
    OUT_DIR, PAIRS_PATH, SFT_DIR, SentimentReward, build_batch, evaluate_model,
    load_eval_prompts, load_lm, load_tokenizer, log_result, save_generations,
    seq_logprob, set_seed,
)

parser = argparse.ArgumentParser()
parser.add_argument("--loss", choices=["dpo", "ipo", "simpo"], default="dpo")
parser.add_argument("--beta", type=float, default=0.1)
parser.add_argument("--gamma", type=float, default=1.0, help="SimPO target margin")
parser.add_argument("--lr", type=float, default=5e-6)
parser.add_argument("--epochs", type=int, default=3)
parser.add_argument("--bs", type=int, default=16)
parser.add_argument("--eval_every", type=int, default=0, help="also evaluate every N steps (0 = only at end)")
parser.add_argument("--save", action="store_true", help="save the trained model")
parser.add_argument("--eval_only", type=str, default=None, help="load model from this dir, evaluate, and exit")
args = parser.parse_args()

set_seed()
start = time.time()
tok = load_tokenizer()
pad = tok.pad_token_id

with open(PAIRS_PATH) as f:
    pairs = json.load(f)
P = [x["prompt"] for x in pairs]
C = [x["chosen"] for x in pairs]
R = [x["rejected"] for x in pairs]

policy = load_lm(SFT_DIR, trainable=True)
ref = load_lm(SFT_DIR)  # used for the DPO/IPO loss and always for measuring KL
reward_fn = SentimentReward()
eval_prompts = load_eval_prompts()


def pair_logps(model, idx):
    """Summed log-probs of chosen and rejected completions, plus their lengths."""
    prompts = [P[i] for i in idx]
    ids, attn, lm = build_batch(prompts + prompts, [C[i] for i in idx] + [R[i] for i in idx], pad)
    lp = seq_logprob(model, ids, attn, lm)
    lengths = lm[:, 1:].sum(-1)
    n = len(idx)
    return lp[:n], lp[n:], lengths[:n], lengths[n:]


# Reference log-probs never change, so compute them once.
ref_c, ref_r = torch.zeros(len(pairs)), torch.zeros(len(pairs))
with torch.no_grad():
    for i in range(0, len(pairs), args.bs):
        idx = list(range(i, min(i + args.bs, len(pairs))))
        c, r, _, _ = pair_logps(ref, idx)
        ref_c[idx], ref_r[idx] = c.cpu(), r.cpu()


def compute_loss(idx):
    pc, pr, len_c, len_r = pair_logps(policy, idx)
    if args.loss == "simpo":
        margin = args.beta * (pc / len_c - pr / len_r) - args.gamma
        loss = -F.logsigmoid(margin)
    else:
        h = (pc - ref_c[idx].to(pc.device)) - (pr - ref_r[idx].to(pr.device))
        margin = args.beta * h
        if args.loss == "dpo":
            loss = -F.logsigmoid(margin)
        else:  # ipo
            loss = (h - 1.0 / (2.0 * args.beta)) ** 2
    accuracy = (margin > 0).float().mean()
    return loss.mean(), accuracy, margin.mean()


def run_eval(step):
    rew, kl, texts, details = evaluate_model(policy, ref, tok, reward_fn, eval_prompts)
    log_result({
        "method": args.loss.upper(), "beta": args.beta,
        "gamma": args.gamma if args.loss == "simpo" else None,
        "step": step, "reward": rew, "kl": kl,
        "lr": args.lr, "epochs": args.epochs, "n_pairs": len(pairs),
    })
    gen_name = f"{args.loss}_beta{args.beta}_step{step}.json"
    save_generations(gen_name, args.loss.upper(), f"beta={args.beta}", step, details)
    return texts


# --eval_only mode: load a saved model, evaluate once, and exit
if args.eval_only:
    policy = load_lm(args.eval_only)
    ref = load_lm(SFT_DIR)
    rew, kl, texts, details = evaluate_model(policy, ref, tok, reward_fn, eval_prompts)
    log_result({
        "method": args.loss.upper(), "beta": args.beta,
        "gamma": args.gamma if args.loss == "simpo" else None,
        "step": "eval_only", "reward": rew, "kl": kl,
        "lr": args.lr, "epochs": args.epochs, "n_pairs": len(pairs),
    })
    gen_name = f"{args.loss}_beta{args.beta}_eval_only.json"
    save_generations(gen_name, args.loss.upper(), f"beta={args.beta}", "eval_only", details)
    print("\nSample generations:")
    for t in texts[:3]:
        print("  -", t.replace("\n", " "))
    print(f"Time: {time.time() - start:.0f} s")
    exit()

with torch.no_grad():
    loss0, _, _ = compute_loss(list(range(min(args.bs, len(pairs)))))
print(f"Initial {args.loss.upper()} loss on first batch: {loss0.item():.4f}"
      + ("  (DPO theory: ln 2 = 0.6931)" if args.loss == "dpo" else ""))

opt = torch.optim.AdamW(policy.parameters(), lr=args.lr)
step = 0
last_eval_step = -1
for epoch in range(args.epochs):
    order = torch.randperm(len(pairs)).tolist()
    for i in range(0, len(order), args.bs):
        idx = order[i:i + args.bs]
        loss, acc, margin = compute_loss(idx)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 10.0)
        opt.step()
        step += 1
        if step % 20 == 0:
            print(f"epoch {epoch}  step {step}  loss {loss.item():.4f}  acc {acc.item():.2f}  margin {margin.item():.3f}")
        if args.eval_every and step % args.eval_every == 0:
            run_eval(step)
            last_eval_step = step

if last_eval_step != step:
    texts = run_eval(step)
    print("\nSample generations:")
    for t in texts[:3]:
        print("  -", t.replace("\n", " "))

if args.save:
    name = f"{args.loss}_beta{args.beta}"
    policy.save_pretrained(os.path.join(OUT_DIR, name))
    print("Saved model to", os.path.join(OUT_DIR, name))
print(f"Time: {time.time() - start:.0f} s")
