"""
Step 6: GRPO (Group Relative Policy Optimization, Shao et al. 2024 / DeepSeek-R1) from scratch.

Reinforcement learning with a verifiable reward: no reward model, no preference labels.
For each train claim:
  1. sample G answers from the current model (temperature 1)
  2. reward each one: 1 if its VERDICT equals the gold label, else 0
  3. advantage A_i = (r_i - mean(r)) / (std(r) + eps) within the group: an answer is "good" only
     relative to the model's other attempts at the SAME claim (the group replaces PPO's value network)
  4. loss = -sum_i A_i * log pi(answer_i) / L: raise the probability of the better-than-average
     answers, lower the worse ones (L = max answer length, a constant: Dr. GRPO, no length bias)

Groups where all G answers get the same reward (all right or all wrong) have A = 0: no signal,
skipped. Learning happens exactly on the claims the model is unsure about.

Simplifications, each standard in recent work:
  - one gradient step per batch of samples (on-policy), so PPO's probability ratio is 1 and its
    clipping never activates; the loss reduces to REINFORCE with a group baseline
  - no KL penalty to the reference model (DAPO, Dr. GRPO); drift is watched on dev instead

    python grpo.py --adapter checkpoints/sft_qwen3-0.6b.pt
"""
import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch

from common import RESULTS_DIR, ROOT, load_split, parse
from dpo import seq_logps
from evaluate import evaluate, report
from lora import load_adapter, save_adapter
from models import generate, load, prompt_text
from train_sft import lr_at


@torch.no_grad()
def sample_ids(model, tok, examples, g, max_new_tokens, temperature=1.0):
    """For each example: g sampled answers as (prompt ids, answer ids incl. <|im_end|> if it stopped, text)."""
    model.eval()
    prompts = [prompt_text(tok, e) for e in examples]
    enc = tok(prompts, return_tensors="pt", padding=True).to("cuda")
    gen = model.generate(**enc, do_sample=True, temperature=temperature, top_p=1.0, top_k=0, num_return_sequences=g, use_cache=True,
                         max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id)
    new = gen[:, enc.input_ids.shape[1]:].tolist()
    out = []
    for j, p in enumerate(prompts):
        p_ids = tok(p).input_ids
        group = []
        for ids in new[j * g:(j + 1) * g]:
            if tok.eos_token_id in ids:
                ids = ids[:ids.index(tok.eos_token_id) + 1]
            ids = [t for t in ids if t != tok.pad_token_id]
            group.append((p_ids, ids, tok.decode(ids, skip_special_tokens=True)))
        out.append(group)
    return out


def advantages(rewards, eps=1e-4):
    r = np.asarray(rewards, dtype=np.float64)
    return (r - r.mean()) / (r.std() + eps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3-0.6b")
    ap.add_argument("--quant", default=None)
    ap.add_argument("--adapter", required=True, help="SFT adapter to start from")
    ap.add_argument("--g", type=int, default=6, help="answers sampled per claim (group size)")
    ap.add_argument("--prompts", type=int, default=8, help="claims per optimizer step")
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--max_new_tokens", type=int, default=192)
    ap.add_argument("--evals_per_epoch", type=int, default=3)
    ap.add_argument("--no_eval", action="store_true", help="at each eval point only SAVE the adapter (<name>_s<step>.pt); evaluate them afterwards with evaluate.py (avoids generation spilling past 6 GB next to training memory)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--hard_only", default=None, help="jsonl whose ids to train on, e.g. data/dpo_pairs.jsonl: claims the SFT model got wrong at least once in 4 samples (claims it always gets right give A = 0)")
    ap.add_argument("--dev_limit", type=int, default=None)
    ap.add_argument("--name", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mem_fraction", type=float, default=0.75)
    args = ap.parse_args()
    assert advantages([1, 1, 1]).tolist() == [0, 0, 0] and abs(advantages([1, 0]).sum()) < 1e-9  # self-check

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    name = args.name or "grpo_" + os.path.basename(args.adapter).removesuffix(".pt").removeprefix("sft_")
    torch.cuda.set_per_process_memory_fraction(args.mem_fraction)  # see dpo.py: stops silent spill to system RAM
    model, tok = load(args.model, args.quant)
    load_adapter(model, args.adapter)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    train = load_split("train")[:args.limit]
    if args.hard_only:
        hard = {json.loads(l)["id"] for l in open(os.path.join(ROOT, args.hard_only), encoding="utf-8")}
        print(f"--hard_only: {sum(e['id'] in hard for e in train)} of {len(train)} claims")
        train = [e for e in train if e["id"] in hard]
    dev = load_split("dev")[:args.dev_limit]
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    steps_per_epoch = math.ceil(len(train) / args.prompts)
    total = steps_per_epoch * args.epochs
    warmup = max(1, int(0.05 * total))
    eval_at = {round(steps_per_epoch * (k + 1) / args.evals_per_epoch) for k in range(args.evals_per_epoch)}
    print(f"{len(train)} claims, {args.prompts} per step x {args.g} samples, {total} steps, lr {args.lr}")

    ckpt = os.path.join(ROOT, "checkpoints", f"{name}.pt")
    config = torch.load(args.adapter, map_location="cpu")["config"]
    log = dict(args=vars(args), steps=[], evals=[])
    best, step, t0 = -1.0, 0, time.time()
    if not args.no_eval:
        outputs, _ = generate(model, tok, dev)
        m, _ = evaluate(dev, outputs)
        m.update(step=0, epoch=0.0)
        log["evals"].append(m)
        report("  dev @ step 0 (SFT start)", m)
        best = m["macro_f1"]
        save_adapter(model, ckpt, config)
    for epoch in range(args.epochs):
        order = list(range(len(train)))
        random.shuffle(order)
        for s in range(steps_per_epoch):
            batch = [train[i] for i in order[s * args.prompts:(s + 1) * args.prompts]]
            groups = []
            torch.cuda.empty_cache()  # same: sampling after a backward pass
            for i in range(0, len(batch), 1):  # sample one claim (g sequences) at a time: 2 at once ran out of memory
                try:
                    groups += sample_ids(model, tok, batch[i:i + 1], args.g, args.max_new_tokens)
                except torch.OutOfMemoryError:  # very long prompt: attention for g copies at once doesn't fit
                    torch.cuda.empty_cache()
                    try:
                        groups.append([sample_ids(model, tok, batch[i:i + 1], 1, args.max_new_tokens)[0][0]
                                       for _ in range(args.g)])
                    except torch.OutOfMemoryError:
                        torch.cuda.empty_cache()
                        groups.append([])  # skipped: no answers, no reward, no gradient
                        log["skipped_oom"] = log.get("skipped_oom", 0) + 1
            model.train()
            for g_ in opt.param_groups:
                g_["lr"] = lr_at(step, total, args.lr, warmup)
            rewards, informative, n_back = [], 0, 0
            todo = []
            for e, group in zip(batch, groups):
                if not group:
                    continue
                r = [float(parse(text, e["context"])["verdict"] == e["label"]) for _, _, text in group]
                rewards.append(r)
                if max(r) > min(r):
                    informative += 1
                    todo += [(p, a, adv) for (p, a, _), adv in zip(group, advantages(r))]
            for p_ids, a_ids, adv in todo:  # each answer's loss is independent: backward one at a time
                try:
                    logp = seq_logps(model, p_ids + a_ids, len(p_ids))
                    (-adv * logp / args.max_new_tokens / max(1, len(todo))).sum().backward()
                    n_back += 1
                except torch.OutOfMemoryError:
                    logp = None
                    torch.cuda.empty_cache()
                    log["skipped_oom"] = log.get("skipped_oom", 0) + 1
            gnorm = torch.nn.utils.clip_grad_norm_(params, 1.0).item() if n_back else 0.0
            if n_back:
                opt.step()
            opt.zero_grad(set_to_none=True)
            # On Windows the driver silently lends system RAM when the GPU is full, so PyTorch's cache never hits
            # a limit and keeps growing (varying sequence lengths fragment it): 5.5 GB spilled after 25 steps.
            torch.cuda.empty_cache()
            step += 1
            by_label = {}
            for e, r in zip(batch, rewards):
                by_label.setdefault(e["label"], []).append(np.mean(r))
            log["steps"].append(dict(step=step, reward=float(np.mean(rewards)), informative=informative,
                                     grad_norm=gnorm, reward_by_label={k: float(np.mean(v)) for k, v in by_label.items()}))
            if step % 5 == 0:
                recent = log["steps"][-5:]
                print(f"epoch {epoch + 1} step {step}/{total} | mean reward {np.mean([x['reward'] for x in recent]):.3f} | "
                      f"claims with signal {np.mean([x['informative'] for x in recent]):.1f}/{args.prompts} | "
                      f"{(time.time() - t0) / 60:.1f} min | peak {torch.cuda.max_memory_allocated() / 1e9:.2f} GB | "
                      f"skipped {log.get('skipped_oom', 0)}", flush=True)
            if (s + 1) in eval_at and args.no_eval:
                save_adapter(model, ckpt.replace(".pt", f"_s{step}.pt"), config)
                with open(os.path.join(RESULTS_DIR, f"{name}.json"), "w") as f:
                    json.dump(log, f, indent=1)
                print(f"  saved {os.path.basename(ckpt).replace('.pt', f'_s{step}.pt')}", flush=True)
            elif (s + 1) in eval_at:
                torch.cuda.empty_cache()  # return cached training memory first, or generation spills past 6 GB
                outputs, _ = generate(model, tok, dev)
                m, _ = evaluate(dev, outputs)
                m.update(step=step, epoch=round(step / steps_per_epoch, 2), minutes=(time.time() - t0) / 60)
                log["evals"].append(m)
                report(f"  dev @ epoch {m['epoch']}", m)
                if m["macro_f1"] > best:
                    best = m["macro_f1"]
                    save_adapter(model, ckpt, config)
                    print(f"  -> best so far, saved {os.path.relpath(ckpt, ROOT)}")
                with open(os.path.join(RESULTS_DIR, f"{name}.json"), "w") as f:
                    json.dump(log, f, indent=1)
    print(f"\ndone in {(time.time() - t0) / 60:.1f} min; best dev macro-F1 {best:.3f}")


if __name__ == "__main__":
    main()
