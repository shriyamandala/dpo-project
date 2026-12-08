"""
Shared settings and helpers for the DPO reproduction pipeline.

Every script imports from here, so all methods use the same prompts,
generation settings, reward function, and KL measurement.
"""

import json
import os
import random

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

# ------------------------------------------------------------------ paths
OUT_DIR = os.environ.get(
    "OUT_DIR", "/kaggle/working" if os.path.isdir("/kaggle/working") else "./outputs"
)
os.makedirs(OUT_DIR, exist_ok=True)

SFT_DIR = os.path.join(OUT_DIR, "sft")                    # SFT reference model
PAIRS_PATH = os.path.join(OUT_DIR, "pairs.json")          # preference pairs
EVAL_PROMPTS_PATH = os.path.join(OUT_DIR, "eval_prompts.json")
RESULTS_PATH = os.path.join(OUT_DIR, "results.jsonl")     # one line per evaluated model

# ----------------------------------------------------------------- models
BASE_MODEL = "gpt2"                       # GPT-2 small, 124M parameters
REWARD_MODEL = "lvwerra/distilbert-imdb"  # sentiment classifier = "true reward"
IMDB = "stanfordnlp/imdb"

# ------------------------------------------------------------- settings
PROMPT_MIN_TOKENS = 2   # prompts are the first 2-8 tokens of a review
PROMPT_MAX_TOKENS = 8
GEN_TOKENS = 48         # every completion is exactly this many tokens
SEED = 0

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(seed=SEED):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def clean(text):
    return text.replace("<br />", " ").strip()


def load_tokenizer():
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    tok.pad_token = tok.eos_token
    return tok


def load_lm(path, trainable=False):
    """Load a causal LM. Dropout is always off (eval mode), which is standard
    for DPO so that policy and reference agree exactly at initialization.
    Gradients still flow when trainable=True."""
    model = AutoModelForCausalLM.from_pretrained(path).to(DEVICE)
    model.eval()
    if not trainable:
        for p in model.parameters():
            p.requires_grad_(False)
    return model


# ----------------------------------------------------------------- reward
class SentimentReward:
    """Reward = classifier's probability that the text is POSITIVE."""

    def __init__(self):
        self.tok = AutoTokenizer.from_pretrained(REWARD_MODEL)
        self.model = AutoModelForSequenceClassification.from_pretrained(REWARD_MODEL).to(DEVICE)
        self.model.eval()
        label2id = {v.upper(): k for k, v in self.model.config.id2label.items()}
        self.pos_id = label2id.get("POSITIVE", 1)

    @torch.no_grad()
    def __call__(self, texts, batch_size=64):
        scores = []
        for i in range(0, len(texts), batch_size):
            enc = self.tok(
                texts[i:i + batch_size], return_tensors="pt",
                padding=True, truncation=True, max_length=512,
            ).to(DEVICE)
            probs = self.model(**enc).logits.softmax(-1)[:, self.pos_id]
            scores.extend(probs.tolist())
        return scores


# ---------------------------------------------------------------- prompts
def make_prompts(tok, texts, n, seed):
    """First k tokens of each review, with k drawn uniformly from 2..8."""
    rng = random.Random(seed)
    prompts = []
    for text in texts:
        ids = tok(clean(text)[:400])["input_ids"]
        k = rng.randint(PROMPT_MIN_TOKENS, PROMPT_MAX_TOKENS)
        if len(ids) >= k:
            prompts.append(ids[:k])
        if len(prompts) == n:
            break
    return prompts


def expand(prompts, k):
    """Repeat each prompt k times: [p1, p1, p2, p2, ...]."""
    return [p for p in prompts for _ in range(k)]


# ------------------------------------------------------------- generation
@torch.no_grad()
def generate(model, tok, prompts, n_per_prompt=1, batch_size=32):
    """Sample n_per_prompt completions per prompt (pure sampling, temperature 1).
    Returns a list of completion token-id lists in the order of expand(prompts, n)."""
    expanded = expand(prompts, n_per_prompt)
    completions = []
    for i in range(0, len(expanded), batch_size):
        batch = expanded[i:i + batch_size]
        width = max(len(p) for p in batch)
        ids = torch.full((len(batch), width), tok.pad_token_id, dtype=torch.long)
        mask = torch.zeros((len(batch), width), dtype=torch.long)
        for j, p in enumerate(batch):       # left padding for generation
            ids[j, width - len(p):] = torch.tensor(p)
            mask[j, width - len(p):] = 1
        out = model.generate(
            ids.to(DEVICE), attention_mask=mask.to(DEVICE),
            do_sample=True, top_k=0, top_p=1.0, temperature=1.0,
            max_new_tokens=GEN_TOKENS, min_new_tokens=GEN_TOKENS,
            pad_token_id=tok.eos_token_id,
        )
        completions.extend(out[:, width:].tolist())
    return completions


# ------------------------------------------------------- log-probabilities
def build_batch(prompts, completions, pad_id):
    """Right-padded prompt+completion batch. loss_mask marks completion tokens."""
    seqs = [p + c for p, c in zip(prompts, completions)]
    width = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), width), pad_id, dtype=torch.long)
    attn = torch.zeros((len(seqs), width), dtype=torch.long)
    loss_mask = torch.zeros((len(seqs), width), dtype=torch.float)
    for i, (p, c) in enumerate(zip(prompts, completions)):
        s = p + c
        ids[i, :len(s)] = torch.tensor(s)
        attn[i, :len(s)] = 1
        loss_mask[i, len(p):len(s)] = 1
    return ids.to(DEVICE), attn.to(DEVICE), loss_mask.to(DEVICE)


def token_logprobs(model, ids, attn):
    """lp[:, t] = log p(ids[:, t+1] | ids[:, :t+1])."""
    logits = model(input_ids=ids, attention_mask=attn).logits[:, :-1].float()
    return torch.log_softmax(logits, -1).gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)


def seq_logprob(model, ids, attn, loss_mask):
    """Sum of log-probabilities of the completion tokens."""
    return (token_logprobs(model, ids, attn) * loss_mask[:, 1:]).sum(-1)


@torch.no_grad()
def seq_kl(policy, ref, ids, attn, loss_mask):
    """Sequence-level KL as in the paper: the sum over completion positions of the
    exact per-token KL( policy(.|prefix) || ref(.|prefix) ), on sampled prefixes."""
    lp_pol = torch.log_softmax(policy(input_ids=ids, attention_mask=attn).logits[:, :-1].float(), -1)
    lp_ref = torch.log_softmax(ref(input_ids=ids, attention_mask=attn).logits[:, :-1].float(), -1)
    kl_per_token = (lp_pol.exp() * (lp_pol - lp_ref)).sum(-1)
    return (kl_per_token * loss_mask[:, 1:]).sum(-1)


# ------------------------------------------------------------- evaluation
def load_eval_prompts():
    with open(EVAL_PROMPTS_PATH) as f:
        return json.load(f)


@torch.no_grad()
def evaluate_model(policy, ref, tok, reward_fn, prompts, n_per_prompt=2, batch_size=16):
    """Mean true reward and mean sequence-level KL to the reference (SFT) model.
    Returns (mean_reward, mean_kl, full_texts, per_item_details) where per_item_details
    is a list of dicts with prompt, completion, and reward for each generation."""
    completions = generate(policy, tok, prompts, n_per_prompt)
    exp_prompts = expand(prompts, n_per_prompt)
    texts = [tok.decode(p + c) for p, c in zip(exp_prompts, completions)]
    rewards = reward_fn(texts)
    kls = []
    for i in range(0, len(completions), batch_size):
        ids, attn, lm = build_batch(exp_prompts[i:i + batch_size], completions[i:i + batch_size], tok.pad_token_id)
        kls.extend(seq_kl(policy, ref, ids, attn, lm).tolist())
    details = [
        {"prompt": tok.decode(p), "completion": tok.decode(c), "reward": r}
        for p, c, r in zip(exp_prompts, completions, rewards)
    ]
    return sum(rewards) / len(rewards), sum(kls) / len(kls), texts, details


GENERATIONS_DIR = os.path.join(OUT_DIR, "generations")
os.makedirs(GENERATIONS_DIR, exist_ok=True)


def save_generations(filename, method, setting, step, details):
    """Save generation details to outputs/generations/<filename>.json."""
    path = os.path.join(GENERATIONS_DIR, filename)
    with open(path, "w") as f:
        json.dump({"method": method, "setting": setting, "step": step, "generations": details}, f, indent=1)
    print(f"Saved {len(details)} generations to {path}")


def log_result(record):
    with open(RESULTS_PATH, "a") as f:
        f.write(json.dumps(record) + "\n")
    print("RESULT:", json.dumps(record))
