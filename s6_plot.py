"""
Step 6: Plot the reward vs. KL frontier from results.jsonl, plus rep-3 vs KL.
"""

import csv
import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import OUT_DIR, RESULTS_PATH

with open(RESULTS_PATH) as f:
    rows = [json.loads(line) for line in f if line.strip()]

print(f"{'method':<10} {'setting':<16} {'step':>6} {'KL':>8} {'reward':>8}")
for r in rows:
    setting = ""
    if r.get("beta") is not None:
        setting = f"beta={r['beta']}"
    if r.get("target_kl") is not None:
        setting = f"target_kl={r['target_kl']}"
    if r.get("n") is not None:
        setting = f"N={r['n']}"
    print(f"{r['method']:<10} {setting:<16} {str(r.get('step', '')):>6} {r['kl']:>8.2f} {r['reward']:>8.3f}")

groups = defaultdict(list)
for r in rows:
    groups[r["method"]].append(r)

# ---- Plot 1: Reward vs KL frontier
styles = {"DPO": "o", "PPO": "s", "IPO": "^", "SIMPO": "D", "SFT": "*", "Best-of-N": "x"}
plt.figure(figsize=(6, 4.5))
for method, rs in groups.items():
    rs = sorted(rs, key=lambda r: r["kl"])
    kls, rewards = [r["kl"] for r in rs], [r["reward"] for r in rs]
    if method == "Best-of-N":
        plt.plot(kls, rewards, "--x", label=method)
    else:
        plt.scatter(kls, rewards, marker=styles.get(method, "o"), label=method, s=60 if method == "SFT" else 30)

plt.xlabel("KL(policy || SFT reference)  [nats, summed over tokens]")
plt.ylabel("Mean reward  P(positive)")
plt.title("IMDb controlled sentiment: reward vs. KL")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
path = os.path.join(OUT_DIR, "frontier.png")
plt.savefig(path, dpi=150)
print("\nSaved plot to", path)

# ---- Plot 2: rep-3 vs KL (text quality)
rep_path = os.path.join(OUT_DIR, "repetition.csv")
if os.path.exists(rep_path):
    with open(rep_path) as f:
        rep_rows = list(csv.DictReader(f))

    # Match repetition rows to results rows by generation filename
    # Build a lookup: for each result row, find its final-step generation file
    final_results = {}
    for r in rows:
        method = r["method"]
        if method == "SFT":
            final_results["sft.json"] = r
        elif method == "Best-of-N" and r.get("n") == 4:
            final_results["bon_n4.json"] = r
        elif method == "Best-of-N" and r.get("n") == 16:
            final_results["bon_n16.json"] = r
        elif method == "DPO":
            step = r['step']
            if step == "eval_only":
                key = f"dpo_beta{r['beta']}_eval_only.json"
            else:
                key = f"dpo_beta{r['beta']}_step{step}.json"
            final_results[key] = r
        elif method == "PPO":
            key = f"ppo_kl{r['target_kl']}_step{r['step']}.json"
            final_results[key] = r

    plt.figure(figsize=(6, 4.5))
    method_points = defaultdict(lambda: ([], []))
    for rr in rep_rows:
        fname = rr["file"]
        if fname in final_results:
            res = final_results[fname]
            kl = res["kl"]
            rep3 = float(rr["rep_3"])
            m = res["method"]
            method_points[m][0].append(kl)
            method_points[m][1].append(rep3)

    for method, (kls, rep3s) in method_points.items():
        plt.scatter(kls, rep3s, marker=styles.get(method, "o"), label=method, s=60 if method == "SFT" else 30)

    plt.xlabel("KL(policy || SFT reference)  [nats]")
    plt.ylabel("rep-3 (fraction with repeated trigrams)")
    plt.title("Text repetition (rep-3) vs. KL")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    path2 = os.path.join(OUT_DIR, "rep3_vs_kl.png")
    plt.savefig(path2, dpi=150)
    print("Saved plot to", path2)
else:
    print("No repetition.csv found, skipping rep-3 plot.")
