"""
Checks for dpo.py, the last one against Hugging Face TRL's DPOTrainer.

Policy = Qwen3-0.6B + the step-3 SFT adapter. fp32, so differences are code, not rounding.
Checks 1-2 use the base model (adapter switched off) as reference, to get non-zero rewards.
For check 3, note TRL's convention: given a PEFT model that already has an adapter, its reference
is a frozen copy of that STARTING adapter (the SFT model), which is also what dpo.py does. So at
step 0 policy = reference, both losses are log 2, and the real comparison is the log-probabilities.
Pairs: the expert target (chosen) vs. the same target with the verdict flipped (rejected).

 1. at init (policy = reference) the loss is exactly log 2 for every pair
 2. dpo_loss matches a hand computation
 3. same token ids, log-probs, rewards and loss as TRL's DPOTrainer on the same pairs

    python test_dpo.py
"""
import math

import torch
from datasets import Dataset

from common import load_split
from dpo import dpo_loss, seq_logps, tokenize
from lora import DEFAULT_TARGETS, lora_layers, load_adapter
from models import load, prompt_text

ADAPTER, BETA, N = "checkpoints/sft_qwen3-0.6b.pt", 0.1, 4
results = []


def check(name, ok, detail=""):
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""))


def flip(target):
    v = target.rsplit("VERDICT: ", 1)
    return v[0] + "VERDICT: " + ("CONTRADICT" if v[1].strip() == "SUPPORT" else "SUPPORT")


def main():
    examples = [e for e in load_split("dev") if e["label"] != "NOT ENOUGH INFO"][:N]
    model, tok = load("qwen3-0.6b", dtype=torch.float32)
    load_adapter(model, ADAPTER).eval()
    data = [(tokenize(tok, e, e["target"], True), tokenize(tok, e, flip(e["target"]), True)) for e in examples]
    with torch.no_grad():
        pi = torch.tensor([[seq_logps(model, *c).item(), seq_logps(model, *r).item()] for c, r in data])
        loss0, _, _ = dpo_loss(pi[:, 0], pi[:, 1], pi[:, 0], pi[:, 1], BETA)
        check("loss = log 2 when policy = reference", torch.allclose(loss0, torch.full_like(loss0, math.log(2))),
              f"{loss0.tolist()}")
        scales = {n: m.scaling for n, m in lora_layers(model).items()}
        for m in lora_layers(model).values():
            m.scaling = 0.0  # adapter off = the reference (base) model
        ref = torch.tensor([[seq_logps(model, *c).item(), seq_logps(model, *r).item()] for c, r in data])
        for n, m in lora_layers(model).items():
            m.scaling = scales[n]
    ours, rc, rr = dpo_loss(pi[:, 0], pi[:, 1], ref[:, 0], ref[:, 1], BETA)
    by_hand = [-math.log(1 / (1 + math.exp(-BETA * ((a - c) - (b - d))))) for (a, b), (c, d) in zip(pi.tolist(), ref.tolist())]
    check("dpo_loss = hand computation", torch.allclose(ours, torch.tensor(by_hand), atol=1e-6),
          f"ours {[round(x, 5) for x in ours.tolist()]}")
    print(f"       policy log p chosen {pi[:, 0].tolist()}\n       policy log p rejected {pi[:, 1].tolist()}")
    del model
    torch.cuda.empty_cache()

    # TRL: same base model + the same adapter weights through PEFT, reference = adapter disabled.
    from peft import LoraConfig, get_peft_model
    from trl import DPOConfig, DPOTrainer
    base, _ = load("qwen3-0.6b", dtype=torch.float32)
    state = torch.load(ADAPTER, map_location="cpu")["state"]
    peft_model = get_peft_model(base, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules=list(DEFAULT_TARGETS)))
    with torch.no_grad():
        for key, value in state.items():
            name, p = key.rsplit(".", 1)
            mod = peft_model.base_model.model.get_submodule(name)
            (mod.lora_A if p == "A" else mod.lora_B)["default"].weight.copy_(value)
    tok.padding_side = "right"
    ds = Dataset.from_list([dict(prompt=prompt_text(tok, e), chosen=e["target"], rejected=flip(e["target"]))
                            for e in examples])
    cfg = DPOConfig(output_dir="checkpoints/trl_test", beta=BETA, per_device_eval_batch_size=1, report_to=[],
                    max_length=None, bf16=False, dataset_num_proc=None)
    trainer = DPOTrainer(model=peft_model, args=cfg, train_dataset=ds, eval_dataset=ds, processing_class=tok)
    row = trainer.train_dataset[0]
    ids_c, n_c = data[0][0]
    same_tokens = list(row["prompt_ids"]) + list(row["chosen_ids"]) == ids_c if "prompt_ids" in row else None
    print(f"       TRL row keys: {list(row.keys())}; same token ids as ours: {same_tokens}")
    m = trainer.evaluate()
    print("       TRL:", {k: round(v, 5) for k, v in m.items() if any(s in k for s in ("loss", "logps", "rewards"))})
    # reference = the starting adapter, as in TRL (and dpo.py): rewards 0, loss log 2
    l0, rc0, rr0 = dpo_loss(pi[:, 0], pi[:, 1], pi[:, 0], pi[:, 1], BETA)
    ours_m = {"loss": l0.mean().item(), "logps/chosen": pi[:, 0].mean().item(), "logps/rejected": pi[:, 1].mean().item(),
              "rewards/chosen": rc0.mean().item(), "rewards/rejected": rr0.mean().item()}
    print("       ours:", {k: round(v, 5) for k, v in ours_m.items()})
    diffs = {k: abs(m[f"eval_{k}"] - v) for k, v in ours_m.items() if f"eval_{k}" in m}
    check("vs. TRL DPOTrainer", same_tokens and len(diffs) >= 3 and all(d < 1e-3 * max(1, abs(ours_m[k])) for k, d in diffs.items()),
          f"max |diff| {max(diffs.values()) if diffs else 'n/a'} over {sorted(diffs)}")
    print(f"\n{sum(results)}/{len(results)} checks passed")


if __name__ == "__main__":
    main()
