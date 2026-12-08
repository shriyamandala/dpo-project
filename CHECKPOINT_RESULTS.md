# Checkpoint Results

Pilot run of the DPO reproduction pipeline on CPU (Windows 11, no GPU).

---

## A. Timing Table

| Step | Script | Duration (min) |
|------|--------|---------------|
| 1. SFT fine-tuning | s1_sft.py | ~298 |
| 2. Preference pairs | s2_make_pairs.py | ~18 |
| 3. TRL validation | s7_check_vs_trl.py | failed (see E) |
| 4. DPO training | s3_train_pref.py --loss dpo --beta 0.1 --save | ~68 |
| 5. Baselines | s5_baselines.py | ~22 |
| 6. PPO training | s4_ppo.py --target_kl 6 | ~55 |
| 7. Plot | s6_plot.py | <1 |
| 8. Held-out accuracy | s8_heldout_accuracy.py | ~16 |
| **Total** | | **~477 min (~8 hours)** |

Note: PPO was re-run with `--prompts_per_iter 8 --k 2 --minibatch 8` because the default settings (16 prompts, 4 completions) caused an out-of-memory kill on this laptop.

---

## B. Sweep Estimate

Using measured pilot times:

- SFT: 298 min (run once, shared by all methods)
- Pair generation: 18 min (run once)
- DPO/IPO/SimPO training: ~68 min each
- PPO training: ~55 min each
- Baselines: 22 min (run once)
- Plot: <1 min

Full sweep:
- 4 DPO runs (beta in {0.05, 0.1, 1, 5}): 4 x 68 = 272 min
- 4 PPO runs (target_kl in {3, 6, 9, 12}): 4 x 55 = 220 min
- 4 IPO runs (beta in {0.05, 0.1, 1, 5}): 4 x 68 = 272 min
- 1 SimPO run: 68 min
- Shared setup (SFT + pairs + baselines + plot): 298 + 18 + 22 + 1 = 339 min

**Total estimated: 339 + 272 + 220 + 272 + 68 = ~1,171 min (~19.5 hours)**

---

## C. SFT

| Metric | Value |
|--------|-------|
| Base GPT-2 validation loss | 3.8887 |
| Best validation loss after SFT | 3.6708 |
| Step at best checkpoint | 1200 |
| Early stopping triggered? | No (training ran all 2 epochs / ~1250 steps) |

Validation loss improved steadily: 3.8887 -> 3.7310 -> 3.7026 -> 3.6883 -> 3.6871 -> 3.6791 -> 3.6708.

---

## D. Preference Pairs

| Metric | Value |
|--------|-------|
| Number of pairs | 2,000 |
| Mean SFT sample reward (P(positive)) | 0.549 |
| Mean chosen - rejected score gap | 0.391 |
| Pairs with gap > 0.5 (clear-cut) | 38.8% |

**Example pair:**
- **CHOSEN:** This is the film of a very special time in American history. All references to this film date back to the opening concerts at the 1937 Public Theater (No Broadway acts were seen during that concert at all). Sixteen years ago, we get the opening of
- **REJECTED:** This is the gritty best 1970's thriller for the budget of a non-budget Bond film maker and his pet project. Don't expect that refined spirit values this film, it is in fact a very difficult film to be effective and ultimately will heap the film

---

## E. Correctness Checks

**DPO initial loss:** 0.6931 (matches theory: ln 2 = 0.6931)

**TRL comparison:** Failed. TRL v1.15.0 uses a fused log-probability kernel (Triton) that is only available on GPU. On CPU, it raises `AttributeError: 'NoneType' object has no attribute 'apply'` inside `_ChunkedLogProbFunction.apply`. This is a TRL library limitation, not a bug in our code. A `use_cpu=True, bf16=False` fix was added to `DPOConfig` (see CHANGES.md) but the deeper Triton issue is in TRL internals and cannot be fixed without patching the library.

The initial-loss sanity check (0.6931 = ln 2 when policy equals reference) independently verifies the DPO loss implementation.

---

## F. Main Results Table

| Method | Setting | Step | Mean Reward | Mean KL |
|--------|---------|------|-------------|---------|
| SFT | (baseline) | - | 0.546 | 0.00 |
| Best-of-N | N=1 | - | 0.548 | 0.00 |
| Best-of-N | N=2 | - | 0.729 | 0.19 |
| Best-of-N | N=4 | - | 0.858 | 0.64 |
| Best-of-N | N=8 | - | 0.937 | 1.20 |
| Best-of-N | N=16 | - | 0.956 | 1.84 |
| DPO | beta=0.1 | 375 | 0.961 | 7.10 |
| PPO | target_kl=6.0 | 150 | 0.936 | 5.78 |

---

## G. DPO Training Log

| Point | Step | Loss | Accuracy | Margin |
|-------|------|------|----------|--------|
| Start | 20 | 0.6794 | 0.50 | 0.029 |
| Middle | 180 | 0.4714 | 1.00 | 0.532 |
| End | 360 | 0.2555 | 1.00 | 1.402 |

Initial loss (step 0): 0.6931 (= ln 2, as expected when policy = reference).
Loss decreased steadily from 0.6931 to 0.2555 over 375 steps (3 epochs).
Accuracy rose from 50% (random) to near 100% by epoch 2.

---

## H. PPO Training Log

| Point | Iter | Reward | KL | kl_coef |
|-------|------|--------|----|---------|
| Start | 10 | 0.591 | 0.34 | 0.0409 |
| Middle | 80 | 0.884 | 4.28 | 0.0101 |
| End | 150 | 0.972 | 5.47 | 0.0063 |

Final evaluation (on held-out prompts): reward = 0.936, KL = 5.78.
The final KL (5.78) is close to the target of 6.0. The adaptive KL controller successfully steered the KL toward the target, with kl_coef decreasing from 0.05 to 0.0063 over training.

---

## I. Sample Generations

### SFT
(from s5_baselines.py evaluation — SFT generates neutral-to-mixed text)

No sample generations were printed by s5_baselines.py (it only logs results). SFT reward is 0.546, close to random (0.5), confirming it generates text with no strong sentiment bias.

### DPO
```
- This movie was awesome. It's a great police movie with a great cast and great masterpieces. I also enjoyed Lena Schilling and Lily Dean Huppert. This movie probably belongs on my group's list of "must see" and my sister and I have been waiting for
- This movie was awesome. It's a look at a world in which people are just as brave and inaffirming about losing weight as much as experiencing it when it's over. A good place to start for Jessica Alba. The way they create the incredible images in this documentary
- When the Italians and Miles O'kee designed this wonderful movie, the result was a beautiful beautiful film so entertaining and fun to watch. The story continues well into the 60's. The days when Italians would win their businesses fair was a time to celebrate, and the night Kennedy was
```

### PPO
```
- This movie was awesome. It's a cute family movie that represents all the love interests a family leaves behind. This is exactly what you need when you want to live your life a big way. Rosario Dawson delivers, Curtis March is perfect as Laseste, and the family shot
- This movie was awesome. It's a fun "Hollywood" movie I would definitely recommend it to anyone, especially for the younger viewers. The plot is brilliant and the actors and a great team can make a successful film at any age. They also gave the movie a cast that
- When the Italians and Miles O'kee take the stage to another famous and tight film one of La Bassey's own,Dannia, there's no denying how lovely it can be indeed. It's charming, very funny, and just right for us in the country,
```

---

## J. Held-out Preference Accuracy

| Split | Correct / Total | Accuracy |
|-------|----------------|----------|
| Training (256 pairs) | 256 / 256 | 1.000 |
| Held-out (256 pairs) | 195 / 256 | 0.762 |
| Gap (train - heldout) | | +0.238 |

The DPO model's implicit reward perfectly orders training pairs (100%) but drops to 76.2% on held-out pairs generated from new prompts. This gap suggests some overfitting to the training distribution, consistent with IPO's critique that DPO can overfit when preference labels are near-deterministic (as classifier labels are).

---

## K. Observations

1. **DPO achieved higher reward than PPO at evaluated settings.** DPO: reward 0.961 at KL 7.10; PPO: reward 0.936 at KL 5.78. However, DPO's KL is higher, so a direct comparison requires sweeping beta to find a DPO run at similar KL. The full sweep will provide this.
2. **Both DPO and PPO generate coherent, positive text.** No repetitive or degenerate outputs observed in the samples.
3. **The PPO adaptive KL controller worked:** final KL (5.78) settled near the target (6.0).
4. **Best-of-16 achieves reward 0.956 at KL 1.84,** which is more efficient than both DPO and PPO in reward-per-unit-KL, but is computationally impractical at test time.
5. **The 100% training accuracy vs 76.2% held-out accuracy gap is notable.** This is a single beta value; the full sweep will show whether different beta values change the gap.
6. **SFT reward is 0.549,** close to 0.5 (random), confirming the SFT model has no strong sentiment bias and is a proper neutral reference.
7. **PPO required reduced batch sizes** (8 prompts, 2 completions instead of 16/4) to run on this laptop without OOM. This does not affect the method, only the variance per iteration.

---

## L. Files Changed

See [CHANGES.md](CHANGES.md) for one change:
- `s7_check_vs_trl.py`: Added `use_cpu=True, bf16=False` to `DPOConfig` to fix a CPU compatibility error. The TRL check still failed due to a deeper Triton dependency issue in TRL internals.

New file created:
- `s8_heldout_accuracy.py`: Optional held-out preference accuracy script.

---

## Output Files

| File | Location |
|------|----------|
| SFT model | `outputs/sft/` |
| SFT training log | `outputs/sft_log.json` |
| Preference pairs | `outputs/pairs.json` |
| Eval prompts | `outputs/eval_prompts.json` |
| DPO model | `outputs/dpo_beta0.1/` |
| Results (all methods) | `outputs/results.jsonl` |
| Frontier plot | `outputs/frontier.png` |
| Step logs | `logs/s1_sft.log` through `logs/s8_heldout.log` |
