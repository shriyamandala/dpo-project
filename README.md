# DPO reproduction pipeline

Reproduces the IMDb controlled-sentiment experiment from Rafailov et al. (2023), "Direct Preference Optimization," at GPT-2 small scale.

## Easiest way to run (Kaggle)

1. Upload `dpo_pipeline.ipynb` to Kaggle (Create → New Notebook → File → Import Notebook).
2. In the right sidebar, set **Accelerator: GPU T4** and **Internet: On**.
3. Run all cells top to bottom. The notebook writes every script to disk, then runs the pilot.

## Files

| File | What it does |
|---|---|
| `common.py` | Shared settings (prompt length 2–8 tokens, 48-token completions), reward function, generation, log-probs, KL, evaluation |
| `s1_sft.py` | Fine-tunes GPT-2 small on IMDb; keeps best checkpoint by validation loss, stops when it plateaus |
| `s2_make_pairs.py` | Samples 2 completions per prompt from SFT, labels the more positive one as chosen; saves 256 held-out eval prompts from the test split |
| `s3_train_pref.py` | Trains DPO, IPO, or SimPO with my own loss implementations, then evaluates reward and KL |
| `s4_ppo.py` | PPO baseline (own implementation, adaptive KL toward a target) |
| `s5_baselines.py` | SFT and Best-of-N baselines (no training) |
| `s6_plot.py` | Reward vs. KL plot (`frontier.png`) and a results table |
| `s7_check_vs_trl.py` | Checks my DPO loss against TRL's `DPOTrainer` on the same data |

All results are appended to `results.jsonl`, so you can run many experiments and plot them together.

## Pilot run order

```
python s1_sft.py
python s2_make_pairs.py
python s7_check_vs_trl.py
python s3_train_pref.py --loss dpo --beta 0.1
python s5_baselines.py
python s4_ppo.py --target_kl 6
python s6_plot.py
```

## Full sweep (after the checkpoint)

```
for b in 0.05 0.1 1 5; do python s3_train_pref.py --loss dpo --beta $b --eval_every 100; done
for k in 3 6 9 12;     do python s4_ppo.py --target_kl $k --eval_every 25; done
for b in 0.05 0.1 1 5; do python s3_train_pref.py --loss ipo --beta $b --eval_every 100; done
python s3_train_pref.py --loss simpo --beta 2.0 --gamma 1.0 --eval_every 100
python s6_plot.py
```

## Design choices to state in the report

- **Model size:** GPT-2 small instead of the paper's GPT-2-large, because large does not fit for training on a free 16 GB T4.
- **Reward:** the classifier's probability of POSITIVE.
- **KL:** the exact per-token KL between policy and SFT, summed over the completion, on sampled completions (the paper's definition).
- **SFT stopping rule:** best validation loss, early stopping after 3 evaluations without improvement (the paper only says "until convergence").
- **PPO:** uses the true classifier reward, which corresponds to the paper's PPO-GT oracle baseline rather than PPO with a learned reward model. It uses a group-mean baseline instead of a value network.
- **Best-of-N KL:** the analytic value log N − (N−1)/N.
- **Learning rate:** DPO uses AdamW at 5e-6 for 3 epochs on the pilot's 2,000 pairs.
