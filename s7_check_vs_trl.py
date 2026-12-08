"""
Step 7: Check my DPO loss against TRL's DPOTrainer on the same data.

To make the check non-trivial, the policy (base GPT-2) differs from the reference
(SFT model), so the loss is not simply ln 2. TRL re-tokenizes text and may append
an end-of-sequence token to completions, so my loss is computed both ways and
one version should match TRL's eval loss closely.

Example:
  pip install trl
  python s7_check_vs_trl.py
"""

import json
import os

import torch
import torch.nn.functional as F
from datasets import Dataset
from transformers import AutoModelForCausalLM

from common import BASE_MODEL, DEVICE, OUT_DIR, PAIRS_PATH, SFT_DIR, build_batch, load_lm, load_tokenizer, seq_logprob

N, BETA = 64, 0.1
tok = load_tokenizer()
with open(PAIRS_PATH) as f:
    pairs = json.load(f)[:N]

prompt_text = [tok.decode(p["prompt"]) for p in pairs]
chosen_text = [tok.decode(p["chosen"]) for p in pairs]
rejected_text = [tok.decode(p["rejected"]) for p in pairs]


# ---------------------------------------------------------------- my loss
def my_dpo_loss(add_eos):
    policy, ref = load_lm(BASE_MODEL), load_lm(SFT_DIR)
    eos = [tok.eos_token_id] if add_eos else []
    P = [tok(t)["input_ids"] for t in prompt_text]
    C = [tok(t)["input_ids"] + eos for t in chosen_text]
    R = [tok(t)["input_ids"] + eos for t in rejected_text]
    losses = []
    with torch.no_grad():
        for i in range(0, N, 8):
            ids_c = build_batch(P[i:i + 8], C[i:i + 8], tok.pad_token_id)
            ids_r = build_batch(P[i:i + 8], R[i:i + 8], tok.pad_token_id)
            h = (seq_logprob(policy, *ids_c) - seq_logprob(ref, *ids_c)) - (
                seq_logprob(policy, *ids_r) - seq_logprob(ref, *ids_r))
            losses.append(-F.logsigmoid(BETA * h))
    return torch.cat(losses).mean().item()


mine_plain = my_dpo_loss(add_eos=False)
mine_eos = my_dpo_loss(add_eos=True)

# ---------------------------------------------------------------- TRL loss
from trl import DPOConfig, DPOTrainer

ds = Dataset.from_dict({"prompt": prompt_text, "chosen": chosen_text, "rejected": rejected_text})
cfg = DPOConfig(
    output_dir=os.path.join(OUT_DIR, "trl_check"), beta=BETA,
    per_device_eval_batch_size=8, report_to="none",
    use_cpu=True, bf16=False,
)
model = AutoModelForCausalLM.from_pretrained(BASE_MODEL).to(DEVICE)
ref_model = AutoModelForCausalLM.from_pretrained(SFT_DIR).to(DEVICE)
try:
    trainer = DPOTrainer(model=model, ref_model=ref_model, args=cfg,
                         train_dataset=ds, eval_dataset=ds, processing_class=tok)
except TypeError:  # older TRL versions
    trainer = DPOTrainer(model=model, ref_model=ref_model, args=cfg,
                         train_dataset=ds, eval_dataset=ds, tokenizer=tok)
trl_loss = trainer.evaluate()["eval_loss"]

print("\n===== DPO loss check (policy = base GPT-2, reference = SFT) =====")
print(f"My loss (no EOS):    {mine_plain:.5f}")
print(f"My loss (with EOS):  {mine_eos:.5f}")
print(f"TRL loss:            {trl_loss:.5f}")
best = min(abs(mine_plain - trl_loss), abs(mine_eos - trl_loss))
print(f"Closest difference:  {best:.5f}  ->  {'MATCH' if best < 1e-3 else 'check tokenization'}")
