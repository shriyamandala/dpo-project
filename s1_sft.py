"""
Step 1: Supervised fine-tuning (SFT) of GPT-2 small on IMDb reviews.

The paper trains "until convergence" without a stopping rule. Here we evaluate
validation loss every --eval_every steps, keep the best checkpoint, and stop
after --patience evaluations without improvement.
"""

import argparse
import json
import os
import time

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM

from common import BASE_MODEL, DEVICE, IMDB, OUT_DIR, SEED, SFT_DIR, clean, load_tokenizer, set_seed

parser = argparse.ArgumentParser()
parser.add_argument("--n_train", type=int, default=10000)
parser.add_argument("--n_val", type=int, default=500)
parser.add_argument("--max_len", type=int, default=128)
parser.add_argument("--epochs", type=int, default=2)
parser.add_argument("--bs", type=int, default=16)
parser.add_argument("--lr", type=float, default=5e-5)
parser.add_argument("--eval_every", type=int, default=200)
parser.add_argument("--patience", type=int, default=3)
args = parser.parse_args()

set_seed()
start = time.time()
tok = load_tokenizer()

ds = load_dataset(IMDB, split="train").shuffle(seed=SEED)
texts = list(ds.select(range(args.n_train + args.n_val))["text"])
encoded = [tok(clean(t), truncation=True, max_length=args.max_len)["input_ids"] for t in texts]
train, val = encoded[: args.n_train], encoded[args.n_train:]


def lm_batch(seqs):
    width = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), width), tok.pad_token_id, dtype=torch.long)
    attn = torch.zeros((len(seqs), width), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s)
        attn[i, :len(s)] = 1
    labels = ids.clone()
    labels[attn == 0] = -100
    return ids.to(DEVICE), attn.to(DEVICE), labels.to(DEVICE)


model = AutoModelForCausalLM.from_pretrained(BASE_MODEL).to(DEVICE)
opt = torch.optim.AdamW(model.parameters(), lr=args.lr)


@torch.no_grad()
def val_loss():
    model.eval()
    total, n = 0.0, 0
    for i in range(0, len(val), args.bs):
        ids, attn, labels = lm_batch(val[i:i + args.bs])
        total += model(input_ids=ids, attention_mask=attn, labels=labels).loss.item() * len(ids)
        n += len(ids)
    model.train()
    return total / n


history = [{"step": 0, "val_loss": val_loss()}]
print(f"step 0  val loss {history[0]['val_loss']:.4f}  (base GPT-2)")
best, bad_evals, step, stop = history[0]["val_loss"], 0, 0, False
model.train()

for epoch in range(args.epochs):
    order = torch.randperm(len(train)).tolist()
    for i in range(0, len(order), args.bs):
        ids, attn, labels = lm_batch([train[j] for j in order[i:i + args.bs]])
        loss = model(input_ids=ids, attention_mask=attn, labels=labels).loss
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1

        if step % args.eval_every == 0:
            v = val_loss()
            history.append({"step": step, "val_loss": v})
            print(f"step {step}  train loss {loss.item():.4f}  val loss {v:.4f}")
            if v < best - 1e-3:
                best, bad_evals = v, 0
                model.save_pretrained(SFT_DIR)
                tok.save_pretrained(SFT_DIR)
            else:
                bad_evals += 1
                if bad_evals >= args.patience:
                    print("Validation loss plateaued; stopping early.")
                    stop = True
                    break
    if stop:
        break

if not os.path.isdir(SFT_DIR):  # never improved: save the final model anyway
    model.save_pretrained(SFT_DIR)
    tok.save_pretrained(SFT_DIR)

with open(os.path.join(OUT_DIR, "sft_log.json"), "w") as f:
    json.dump({"args": vars(args), "history": history, "best_val_loss": best}, f, indent=2)

print(f"\nBest val loss {best:.4f} (base GPT-2: {history[0]['val_loss']:.4f})")
print(f"Saved SFT model to {SFT_DIR}  |  {time.time() - start:.0f} s")
