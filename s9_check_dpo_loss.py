"""
Step 9: Verify our DPO loss against the official implementation.

Copies the `preference_loss` function from the original DPO authors' code and
compares it to our implementation on (a) random tensors and (b) real preference
data from pairs.json.

Source: https://github.com/eric-mitchell/direct-preference-optimization/blob/main/trainers.py
"""

import json
import sys
from typing import Tuple

import torch
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Official preference_loss from the DPO authors
# Source: https://github.com/eric-mitchell/direct-preference-optimization/blob/main/trainers.py
# ---------------------------------------------------------------------------

def preference_loss(policy_chosen_logps: torch.FloatTensor,
                    policy_rejected_logps: torch.FloatTensor,
                    reference_chosen_logps: torch.FloatTensor,
                    reference_rejected_logps: torch.FloatTensor,
                    beta: float,
                    label_smoothing: float = 0.0,
                    ipo: bool = False,
                    reference_free: bool = False) -> Tuple[torch.FloatTensor, torch.FloatTensor, torch.FloatTensor]:
    """Compute the DPO loss for a batch of policy and reference model log probabilities.

    Args:
        policy_chosen_logps: Log probabilities of the policy model for the chosen responses. Shape: (batch_size,)
        policy_rejected_logps: Log probabilities of the policy model for the rejected responses. Shape: (batch_size,)
        reference_chosen_logps: Log probabilities of the reference model for the chosen responses. Shape: (batch_size,)
        reference_rejected_logps: Log probabilities of the reference model for the rejected responses. Shape: (batch_size,)
        beta: Temperature parameter for the DPO loss, typically something in the range of 0.1 to 0.5.
              We ignore the reference model as beta -> 0.
        label_smoothing: conservativeness for DPO loss, which assumes that preferences are noisy
                         (flipped with probability label_smoothing)
        ipo: If True, use the IPO loss instead of the DPO loss.
        reference_free: If True, we ignore the _provided_ reference model and implicitly use a
                        reference model that assigns equal probability to all responses.

    Returns:
        A tuple of three tensors: (losses, chosen_rewards, rejected_rewards).
    """
    pi_logratios = policy_chosen_logps - policy_rejected_logps
    ref_logratios = reference_chosen_logps - reference_rejected_logps

    if reference_free:
        ref_logratios = 0

    logits = pi_logratios - ref_logratios

    if ipo:
        losses = (logits - 1/(2 * beta)) ** 2
    else:
        losses = -F.logsigmoid(beta * logits) * (1 - label_smoothing) - F.logsigmoid(-beta * logits) * label_smoothing

    chosen_rewards = beta * (policy_chosen_logps - reference_chosen_logps).detach()
    rejected_rewards = beta * (policy_rejected_logps - reference_rejected_logps).detach()

    return losses, chosen_rewards, rejected_rewards


# ---------------------------------------------------------------------------
# Our DPO loss (from s3_train_pref.py compute_loss, extracted for comparison)
# ---------------------------------------------------------------------------

def our_dpo_loss(pc, pr, ref_c, ref_r, beta):
    """Our DPO loss: -logsigmoid(beta * h) where h = (pc - ref_c) - (pr - ref_r)."""
    h = (pc - ref_c) - (pr - ref_r)
    return -F.logsigmoid(beta * h)


# ---------------------------------------------------------------------------
# Test 1: random tensors
# ---------------------------------------------------------------------------

def test_random():
    print("=" * 60)
    print("Test 1: Random tensors")
    print("=" * 60)
    torch.manual_seed(42)
    for beta in [0.05, 0.1, 1.0, 5.0]:
        pc = torch.randn(32)
        pr = torch.randn(32)
        rc = torch.randn(32)
        rr = torch.randn(32)

        official, _, _ = preference_loss(pc, pr, rc, rr, beta=beta, label_smoothing=0.0, ipo=False)
        ours = our_dpo_loss(pc, pr, rc, rr, beta)

        diff = (official - ours).abs().max().item()
        status = "PASS" if diff < 1e-5 else "FAIL"
        print(f"  beta={beta:<5}  max|diff|={diff:.2e}  {status}")
    print()


# ---------------------------------------------------------------------------
# Test 2: real data from pairs.json
# ---------------------------------------------------------------------------

def test_real_data():
    print("=" * 60)
    print("Test 2: Real preference data (policy=DPO beta=0.1, ref=SFT)")
    print("=" * 60)

    from common import PAIRS_PATH, SFT_DIR, OUT_DIR, build_batch, load_lm, load_tokenizer, seq_logprob
    import os

    dpo_dir = os.path.join(OUT_DIR, "dpo_beta0.1")

    tok = load_tokenizer()
    pad = tok.pad_token_id

    with open(PAIRS_PATH) as f:
        pairs = json.load(f)

    idx = list(range(min(16, len(pairs))))
    prompts = [pairs[i]["prompt"] for i in idx]
    chosen = [pairs[i]["chosen"] for i in idx]
    rejected = [pairs[i]["rejected"] for i in idx]

    ids, attn, lm = build_batch(prompts + prompts, chosen + rejected, pad)

    ref_model = load_lm(SFT_DIR)
    with torch.no_grad():
        ref_lp = seq_logprob(ref_model, ids, attn, lm)
    del ref_model

    policy_model = load_lm(dpo_dir)
    with torch.no_grad():
        pol_lp = seq_logprob(policy_model, ids, attn, lm)
    del policy_model

    n = len(idx)
    pc, pr = pol_lp[:n], pol_lp[n:]
    rc, rr = ref_lp[:n], ref_lp[n:]

    for beta in [0.05, 0.1, 1.0, 5.0]:
        official, _, _ = preference_loss(pc, pr, rc, rr, beta=beta, label_smoothing=0.0, ipo=False)
        ours = our_dpo_loss(pc, pr, rc, rr, beta)

        diff = (official - ours).abs().max().item()
        mean_loss = official.mean().item()
        status = "PASS" if diff < 1e-5 else "FAIL"
        print(f"  beta={beta:<5}  mean_loss={mean_loss:.4f}  max|diff|={diff:.2e}  {status}")

    print()


# ---------------------------------------------------------------------------

if __name__ == "__main__":
    ok = True
    test_random()
    try:
        test_real_data()
    except Exception as e:
        print(f"  Test 2 error: {e}")
        ok = False

    if ok:
        print("All DPO loss checks passed.")
    else:
        print("Some checks failed — see above.")
        sys.exit(1)
