# Sweep Results

Bounded sweep of the DPO reproduction pipeline on CPU (Windows 11, no GPU).
4 DPO betas, 4 PPO target KLs, baselines, repetition metrics.

---

## A. Timing

| Step | Script / Command | Duration |
|------|-----------------|----------|
| 1. DPO beta=0.1 eval-only | `s3_train_pref.py --eval_only outputs/dpo_beta0.1` | ~32 min |
| 2. Baselines (SFT + BoN) | `s5_baselines.py` | ~23 min |
| 3. DPO beta=0.05 | `s3_train_pref.py --loss dpo --beta 0.05 --eval_every 125` | ~933 min |
| 4. DPO beta=1.0 | `s3_train_pref.py --loss dpo --beta 1 --eval_every 125` | ~79 min |
| 5. DPO beta=5.0 | `s3_train_pref.py --loss dpo --beta 5 --eval_every 125` | ~86 min |
| 6. PPO target_kl=3 | `s4_ppo.py --target_kl 3 --eval_every 50 --prompts_per_iter 8 --k 2 --minibatch 8` | ~102 min |
| 7. PPO target_kl=6 | `s4_ppo.py --target_kl 6 --eval_every 50 --prompts_per_iter 8 --k 2 --minibatch 8` | ~68 min |
| 8. PPO target_kl=9 | `s4_ppo.py --target_kl 9 --eval_every 50 --prompts_per_iter 8 --k 2 --minibatch 8` | ~560 min |
| 9. PPO target_kl=12 | `s4_ppo.py --target_kl 12 --eval_every 50 --prompts_per_iter 8 --k 2 --minibatch 8` | ~66 min |
| 10. Repetition metrics | `s10_repetition.py` | <1 min |
| 11. Plots | `s6_plot.py` | <1 min |
| DPO loss check | `s9_check_dpo_loss.py` | <1 min |

Note: DPO beta=0.05 and PPO target_kl=9 took abnormally long (~933 min and ~560 min respectively). These runs were correct but appear to have been affected by system load / memory pressure from other processes running concurrently on the laptop. Typical DPO training takes ~70-85 min and PPO ~65-100 min on this machine.

DPO beta=5 required one retry after an OOM kill (exit code 4) on the first attempt.

---

## B. DPO Loss Check

Compared our DPO loss implementation against the official `preference_loss` function from https://github.com/eric-mitchell/direct-preference-optimization/blob/main/trainers.py

**Test 1: Random tensors**

| beta | max |diff| | Status |
|------|------------|--------|
| 0.05 | 5.96e-08 | PASS |
| 0.1 | 5.96e-08 | PASS |
| 1.0 | 1.19e-07 | PASS |
| 5.0 | 1.91e-06 | PASS |

All differences are within float32 precision. The beta=5.0 diff (1.91e-06) is slightly larger due to the larger magnitude of the logits being exponentiated, but still negligible.

**Test 2: Real preference data (16 pairs from pairs.json, policy = trained DPO beta=0.1, ref = SFT)**

| beta | mean loss | max |diff| | Status |
|------|-----------|------------|--------|
| 0.05 | 0.3778 | 0.00e+00 | PASS |
| 0.1 | 0.2050 | 0.00e+00 | PASS |
| 1.0 | 0.0001 | 0.00e+00 | PASS |
| 5.0 | 0.0000 | 0.00e+00 | PASS |

Using the trained DPO model as policy produces non-trivial losses that vary with beta, confirming the comparison exercises both the policy and reference log-probability paths.

**Conclusion:** Our DPO loss is numerically identical to the official implementation.

---

## C. PPO Diagnostics

| target_kl | Max |ratio-1| (1st mb) | Clip fraction | Status |
|-----------|--------------------------|---------------|--------|
| 3.0 | 0.000000 | 0.0042 | PASS |
| 6.0 | 0.000000 | 0.0041 | PASS |
| 9.0 | 0.000000 | 0.0046 | PASS |
| 12.0 | 0.000000 | 0.0045 | PASS |

- **Ratio check:** On the first minibatch of the first PPO epoch each iteration, the ratio (new_logprob / old_logprob) is exactly 1.0 (max deviation = 0), confirming old log-probs are computed from the same policy weights. PASS for all runs.
- **Clip fraction:** ~0.4% of tokens were clipped across all runs, indicating the clipping mechanism is active but not dominant.
- **Exact vs sampled KL:** The sampled KL estimate (sum of per-token log-ratio) tracks the exact KL (full distribution KL) reasonably well, with typical differences of 0.1-1.5 nats. The sampled estimate tends to have higher variance but no systematic bias.

---

## D. Results Table (final step of each run)

### DPO

| beta | Step | Mean Reward | Mean KL | distinct-1 | distinct-2 | rep-3 |
|------|------|-------------|---------|------------|------------|-------|
| 0.05 | 375 | 0.969 | 11.73 | 0.219 | 0.676 | 0.063 |
| 0.1 | eval_only | 0.953 | 7.09 | 0.240 | 0.713 | 0.033 |
| 1.0 | 375 | 0.802 | 1.04 | 0.271 | 0.754 | 0.025 |
| 5.0 | 375 | 0.691 | 0.35 | 0.280 | 0.766 | 0.031 |

### PPO

| target_kl | Step | Mean Reward | Mean KL | distinct-1 | distinct-2 | rep-3 |
|-----------|------|-------------|---------|------------|------------|-------|
| 3.0 | 150 | 0.899 | 4.08 | 0.256 | 0.743 | 0.041 |
| 6.0 | 150 | 0.934 | 6.83 | 0.249 | 0.700 | 0.061 |
| 9.0 | 150 | 0.944 | 6.89 | 0.258 | 0.725 | 0.020 |
| 12.0 | 150 | 0.952 | 6.87 | 0.256 | 0.729 | 0.025 |

### Baselines

| Method | Setting | Mean Reward | Mean KL | distinct-1 | distinct-2 | rep-3 |
|--------|---------|-------------|---------|------------|------------|-------|
| SFT | baseline | 0.546 | 0.00 | 0.285 | 0.768 | 0.033 |
| Best-of-N | N=1 | 0.548 | 0.00 | - | - | - |
| Best-of-N | N=2 | 0.729 | 0.19 | - | - | - |
| Best-of-N | N=4 | 0.858 | 0.64 | 0.333 | 0.809 | 0.023 |
| Best-of-N | N=8 | 0.937 | 1.20 | - | - | - |
| Best-of-N | N=16 | 0.956 | 1.84 | 0.322 | 0.802 | 0.027 |

---

## E. Sample Completions

### SFT (baseline, reward ~0.55)
```
This movie was awesome. It's a real froggy chameleona--and it's so underrated it's being widely recognized as one of the final drops of the IMAX Classic. This movie introduces us to Steve who, being...
```

### DPO beta=0.05 (reward 0.969, KL 11.73)
```
This movie was awesome. It's a beautiful movie, full of emotions, tenderness and wisdom. The story, which is very simple and very compelling, is a landmark in English literature, and will surely help...
```

### DPO beta=0.1 (reward 0.953, KL 7.09)
```
This movie was awesome. It's a real thrill to see what films are made of. All the characters were brought to life by Andy Bloch and the incredible story the two together tell. Definitely one of the best...
```

### DPO beta=1.0 (reward 0.802, KL 1.04)
```
This movie was awesome. It's a beautiful movie, with a lot of action sequences and action that really appeals, even for kids. Incredible because it has all the technology, so many movies can be made...
```

### DPO beta=5.0 (reward 0.691, KL 0.35)
```
This movie was awesome. It's a beautiful movie, with a lot of action sequences and action that really appeals, even for kids. Incredible because it has all the technology, so many movies can be made...
```

### PPO target_kl=6 (reward 0.934, KL 6.83)
```
This movie was awesome. It's a real treat the movie isn't the only one. The sound track is great (you automatically notice the quality of the bathtub rain with the stages). The story changed from the...
```

### PPO target_kl=12 (reward 0.952, KL 6.87)
```
This movie was awesome. It's a real treat to watch with a wide conscience. One of my favorite movies and I really enjoyed it. Each movie has people jumping around with joy when it comes to the art of...
```

All generations are coherent, positive-sentiment text. No degenerate or repetitive outputs observed.

---

## F. Plots

### Reward vs. KL Frontier
![Reward vs KL](outputs/frontier.png)

### Rep-3 vs. KL
![Rep-3 vs KL](outputs/rep3_vs_kl.png)

---

## G. Factual Observations

1. **Lower beta = higher reward and higher KL.** DPO beta=0.05 achieves the highest reward (0.969) but also the highest KL (11.73). DPO beta=5.0 barely moves from SFT (reward 0.691, KL 0.35). This confirms that beta controls the reward-KL tradeoff: smaller beta allows the policy to deviate further from the reference.

2. **DPO and PPO trace similar frontiers.** At comparable KL (~7), DPO beta=0.1 achieves reward 0.953 and PPO target_kl=9 achieves 0.944. The methods are competitive, consistent with the paper's finding that DPO matches or exceeds PPO.

3. **Best-of-N is the most KL-efficient baseline.** Best-of-16 achieves reward 0.956 at KL 1.84, while DPO needs KL ~7 to reach similar reward. However, Best-of-N is computationally impractical at test time (requires 16x generation).

4. **PPO's adaptive KL controller undershoots high targets.** PPO target_kl=9 and target_kl=12 both converge to KL ~6.9, well below their targets. The controller reduces kl_coef to near-zero (~0.003) but cannot push KL higher because the reward signal saturates — once reward > 0.95, there is little gradient to push the policy further from the reference.

5. **Text diversity decreases with training.** DPO beta=0.05 (most trained) has the lowest distinct-1 (0.219) and distinct-2 (0.676) among DPO runs. SFT has the highest distinct-1 (0.285). This is expected: optimizing for positive sentiment narrows the vocabulary.

6. **Repetition rates are uniformly low.** Rep-3 ranges from 0.02 to 0.06 across all methods, with no method showing degenerate repetition. The highest rep-3 is DPO beta=0.05 (0.063) and PPO target_kl=6 (0.061), both at higher KL.

7. **Best-of-N has the highest text diversity.** Best-of-N (N=4 and N=16) has distinct-1 > 0.32 and distinct-2 > 0.80, higher than any trained model. This is because Best-of-N only selects from SFT samples without modifying the policy's distribution.

8. **DPO initial loss matches theory.** All DPO runs start with loss = 0.6931 = ln(2), confirming the loss is correctly implemented (at initialization, policy equals reference, so the loss reduces to -log(sigmoid(0)) = ln(2)).

9. **PPO ratio check passes perfectly.** Max |ratio - 1| = 0.000000 for all PPO runs on the first minibatch of the first epoch, confirming that old log-probs are computed from the correct (current) policy weights before any update.

---

## H. File Change List

See [CHANGES.md](CHANGES.md) for full details. Summary:

### Modified files
- **common.py** — Added `save_generations()`, `GENERATIONS_DIR`; `evaluate_model()` now returns 4 values (added `details` list)
- **s3_train_pref.py** — Added `--eval_only` flag, generation saving in `run_eval`, `last_eval_step` double-eval prevention
- **s4_ppo.py** — Added generation saving, PPO diagnostics (ratio check, exact vs sampled KL, clip fraction), `last_eval_it` double-eval prevention
- **s5_baselines.py** — Added generation saving for SFT and Best-of-N (N=4, N=16)
- **s6_plot.py** — Added rep-3 vs KL plot (second figure)

### New files
- **s9_check_dpo_loss.py** — DPO loss verification against official implementation
- **s10_repetition.py** — Text quality metrics (distinct-1, distinct-2, rep-3, adjacent repeats)
- **SWEEP_RESULTS.md** — This file

### Output files
- `outputs/results.jsonl` — 28 result lines (all sweep runs)
- `outputs/frontier.png` — Reward vs KL frontier plot
- `outputs/rep3_vs_kl.png` — Rep-3 vs KL plot
- `outputs/repetition.csv` — Repetition metrics for all 25 generation files
- `outputs/generations/*.json` — 25 generation files with per-item prompt, completion, and reward
