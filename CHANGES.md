# Changes made during pipeline execution

## s7_check_vs_trl.py — DPOConfig CPU fix

**Why:** TRL's `DPOConfig` defaults to bf16/GPU training. On a CPU-only machine it raises:
`ValueError: Your setup doesn't support bf16/gpu. You need to assign use_cpu if you want to train the model on CPU.`

**Before (line 59-62):**
```python
cfg = DPOConfig(
    output_dir=os.path.join(OUT_DIR, "trl_check"), beta=BETA,
    per_device_eval_batch_size=8, report_to="none",
)
```

**After:**
```python
cfg = DPOConfig(
    output_dir=os.path.join(OUT_DIR, "trl_check"), beta=BETA,
    per_device_eval_batch_size=8, report_to="none",
    use_cpu=True, bf16=False,
)
```

**Effect on results:** None. This only tells TRL to run on CPU, which is the only available device. The loss computation is identical.

---

## Task 1: Save generated texts to JSON files

### common.py — added `save_generations` and `GENERATIONS_DIR`

Added `GENERATIONS_DIR = outputs/generations/` and a `save_generations(filename, method, setting, step, details)` helper. `evaluate_model` now returns 4 values: `(mean_reward, mean_kl, texts, details)` where `details` is a list of dicts with prompt, completion, and reward per generation.

**Effect on results:** None. Only adds output files; no change to any loss or metric.

### s3_train_pref.py — save DPO generations, add `--eval_only` mode

- Updated `run_eval` to call `save_generations` after each evaluation.
- Added `--eval_only <dir>` flag: loads a saved model, evaluates once, saves generations, and exits.
- Added `last_eval_step` tracking to prevent double-eval at end of training.

**Effect on results:** None. Only adds generation output files and a convenience flag.

### s5_baselines.py — save SFT and Best-of-N generations

- SFT baseline now saves generations to `sft.json`.
- Best-of-N saves selected completions for N=4 (`bon_n4.json`) and N=16 (`bon_n16.json`).

**Effect on results:** None. Only adds output files.

### s4_ppo.py — save PPO generations

Updated `run_eval` to call `save_generations` after each evaluation, saving to files like `ppo_kl6.0_step150.json`.

**Effect on results:** None. Only adds output files.

---

## Task 3: PPO diagnostic checks (s4_ppo.py)

Added three diagnostics to the PPO training loop:

1. **Max ratio deviation**: On the first minibatch of the first PPO epoch each iteration, records `max |ratio - 1|`. Should be ~0 since old_lp was computed from the same policy weights. Prints PASS/FAIL at end (threshold: 1e-4).

2. **Exact vs sampled KL**: Every 10 iterations, computes exact KL via `seq_kl(policy, ref, ids, attn, lm)` and prints alongside the sampled KL estimate (from `(old_lp - ref_lp) * mask`). Verifies the sampled estimate tracks the true KL.

3. **Clip fraction**: Every minibatch, counts tokens where `ratio != clipped_ratio`. Prints total clip fraction at end of run.

Also added `last_eval_it` tracking to prevent double-eval at end of training.

**Effect on results:** None. Only adds diagnostic prints; no change to any update or loss.

---

## Task 2: s9_check_dpo_loss.py (new file)

New script that copies the official `preference_loss` function from https://github.com/eric-mitchell/direct-preference-optimization/blob/main/trainers.py and compares it to our implementation on random tensors and real preference data.

**Effect on results:** None. Standalone verification script.

---

## Report fixes: s9_check_dpo_loss.py Test 2 updated

Previously Test 2 used SFT as both policy and reference (`rc, rr = pc.clone(), pr.clone()`), making it a trivial test where loss = ln(2) for all betas. Updated to load the trained DPO beta=0.1 model as policy and SFT as reference, producing non-trivial losses (beta=0.05: 0.378, beta=0.1: 0.205, beta=1.0: 0.0001, beta=5.0: 0.0000). Max |diff| remains 0.00 for all betas.

**Effect on results:** None. Only changes the verification test, not any training or evaluation.

---

## Task 4: s10_repetition.py (new file)

New script computing text quality metrics (distinct-1, distinct-2, rep-3, adjacent repeats) on all generation JSON files in `outputs/generations/`. Outputs `outputs/repetition.csv`. Includes a self-test on hand-crafted strings.

**Effect on results:** None. Standalone analysis script.
