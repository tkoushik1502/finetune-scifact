"""
Step 5: DPO (Direct Preference Optimization, Rafailov et al. 2023) from scratch.

SFT taught the model to imitate correct answers. It never saw a WRONG answer and was never
told "this one is worse". DPO trains on pairs (chosen y+, rejected y-) for the same prompt:

    loss = -log sigmoid( beta * [ (log pi(y+) - log ref(y+)) - (log pi(y-) - log ref(y-)) ] )

pi = the model being trained, ref = a frozen copy of where it started (the SFT model).
log pi(y) is the summed log-probability of the answer tokens. The loss pushes up the
chosen answer's probability *relative to the reference* and pushes down the rejected one's.
Measuring against ref (and beta) keeps the model close to the SFT model: it is the closed-form
solution of "maximise reward minus beta * KL(pi || ref)", without training a reward model or
running RL.

Pairs come from the model's OWN mistakes ("on-policy"): sample 4 answers per train claim from
the SFT model; rejected = a sample with the wrong verdict, chosen = a sample with the right
verdict (else the expert target). So the pairs target exactly the errors the model makes
(e.g. quoting a contradicting finding and calling it SUPPORT).

    python dpo.py pairs --adapter checkpoints/sft_qwen3-0.6b.pt          # sample + build pairs
    python dpo.py train --adapter checkpoints/sft_qwen3-0.6b.pt          # DPO training
"""
import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from common import DATA_DIR, RESULTS_DIR, ROOT, load_split, parse
from evaluate import evaluate, report
from lora import load_adapter, save_adapter
from models import generate, load, prompt_text
from train_sft import lr_at


def seq_logps(model, ids, n_prompt):
    """Summed log-probability of the answer tokens (ids[n_prompt:]) given the prompt.
    Only the answer positions go through the LM head (as in bench_memory.answer_loss)."""
    x = torch.tensor([ids], device="cuda")
    logits = model(x, logits_to_keep=x.shape[1] - n_prompt + 1).logits[:, :-1].float()
    return torch.log_softmax(logits, -1).gather(-1, x[:, n_prompt:, None]).squeeze(-1).sum(-1)


def dpo_loss(pi_c, pi_r, ref_c, ref_r, beta):
    """The DPO loss and the implicit rewards r = beta * log(pi / ref) of each answer."""
    reward_c, reward_r = beta * (pi_c - ref_c), beta * (pi_r - ref_r)
    return -F.logsigmoid(reward_c - reward_r), reward_c.detach(), reward_r.detach()


def tokenize(tok, example, answer, ended):
    """prompt + answer (+ <|im_end|> if the answer finished on its own), and the prompt length."""
    prompt = prompt_text(tok, example)
    n_prompt = len(tok(prompt).input_ids)
    return tok(prompt + answer + (tok.eos_token if ended else "")).input_ids, n_prompt


@torch.no_grad()
def sample(model, tok, examples, k=4, temperature=1.0, max_new_tokens=192, batch_size=2):
    """k sampled answers per example: list of [(text, ended_with_eos)] * k."""
    model.eval()
    out = []
    for i in range(0, len(examples), batch_size):
        batch = examples[i:i + batch_size]
        enc = tok([prompt_text(tok, e) for e in batch], return_tensors="pt", padding=True).to("cuda")
        gen = model.generate(**enc, do_sample=True, temperature=temperature, top_p=1.0, top_k=0,
                             num_return_sequences=k, max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id)
        new = gen[:, enc.input_ids.shape[1]:]
        for j in range(len(batch)):
            rows = new[j * k:(j + 1) * k]
            out.append([(tok.decode(r, skip_special_tokens=True), bool((r == tok.eos_token_id).any())) for r in rows])
        print(f"  {min(i + batch_size, len(examples))}/{len(examples)}", end="\r", flush=True)
    print()
    return out


def build_pairs(args):
    torch.manual_seed(args.seed)
    model, tok = load(args.model, args.quant)
    load_adapter(model, args.adapter)
    train = load_split("train")
    t0 = time.time()
    samples = sample(model, tok, train, k=args.k)
    pairs, stats = [], dict(all_right=0, all_wrong=0, mixed=0)
    for e, s in zip(train, samples):
        right = [x for x in s if parse(x[0], e["context"])["verdict"] == e["label"]]
        wrong = [x for x in s if parse(x[0], e["context"])["verdict"] != e["label"]]
        stats["all_right" if not wrong else "all_wrong" if not right else "mixed"] += 1
        if wrong:
            chosen, source = (right[0], "sample") if right else ((e["target"], True), "expert")
            pairs.append(dict(id=e["id"], label=e["label"], chosen=chosen[0], chosen_ended=chosen[1],
                              chosen_source=source, rejected=wrong[0][0], rejected_ended=wrong[0][1],
                              rejected_verdict=parse(wrong[0][0], e["context"])["verdict"]))
    with open(os.path.join(DATA_DIR, "dpo_pairs.jsonl"), "w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p) + "\n")
    by_label = {c: sum(p["label"] == c for p in pairs) for c in ("SUPPORT", "CONTRADICT", "NOT ENOUGH INFO")}
    print(f"sampled {args.k} answers for {len(train)} claims in {(time.time() - t0) / 60:.1f} min: {stats}")
    print(f"{len(pairs)} pairs (gold label: {by_label}); chosen from a correct sample: "
          f"{sum(p['chosen_source'] == 'sample' for p in pairs)}, from the expert target: "
          f"{sum(p['chosen_source'] == 'expert' for p in pairs)}")


def train(args):
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    name = args.name or "dpo_" + os.path.basename(args.adapter).removesuffix(".pt").removeprefix("sft_")
    # Hard cap (~4.6 of 6 GB): at the cap PyTorch frees its cache and retries, instead of the Windows driver
    # silently lending system RAM (which made steps ~10x slower). A pair that truly needs more is skipped.
    torch.cuda.set_per_process_memory_fraction(args.mem_fraction)
    model, tok = load(args.model, args.quant)
    load_adapter(model, args.adapter)  # start from the SFT adapter; its A, B keep training
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    examples = {e["id"]: e for e in load_split("train")}
    dev = load_split("dev")[:args.dev_limit]
    pairs = [json.loads(l) for l in open(os.path.join(DATA_DIR, "dpo_pairs.jsonl"), encoding="utf-8")][:args.limit]
    data = [(tokenize(tok, examples[p["id"]], p["chosen"], p["chosen_ended"]),
             tokenize(tok, examples[p["id"]], p["rejected"], p["rejected_ended"])) for p in pairs]

    # The reference model is the starting point, so its log-probs never change: compute them once
    # (same as TRL's precompute_ref_log_probs) instead of keeping a second model in memory.
    model.eval()
    with torch.no_grad():
        ref = [(seq_logps(model, *c).item(), seq_logps(model, *r).item()) for c, r in data]
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    steps_per_epoch = math.ceil(len(data) / args.accum)
    total = steps_per_epoch * args.epochs
    warmup = max(1, int(0.1 * total))
    eval_at = {round(steps_per_epoch * (k + 1) / args.evals_per_epoch) for k in range(args.evals_per_epoch)}
    print(f"{len(data)} pairs, {args.accum} per step, {total} steps, beta {args.beta}, lr {args.lr}")

    ckpt = os.path.join(ROOT, "checkpoints", f"{name}.pt")
    config = torch.load(args.adapter, map_location="cpu")["config"]
    log = dict(args=vars(args), steps=[], evals=[])
    best, step, t0 = -1.0, 0, time.time()
    if args.evals_per_epoch:
        outputs, _ = generate(model, tok, dev)  # step 0 = the SFT model, for comparison
        m, _ = evaluate(dev, outputs)
        m.update(step=0, epoch=0.0)
        log["evals"].append(m)
        report("  dev @ step 0 (SFT start)", m)
        best = m["macro_f1"]
        save_adapter(model, ckpt, config)
    for epoch in range(args.epochs):
        order = list(range(len(data)))
        random.shuffle(order)
        for s in range(steps_per_epoch):
            model.train()
            for g in opt.param_groups:
                g["lr"] = lr_at(step, total, args.lr, warmup)
            batch = order[s * args.accum:(s + 1) * args.accum]
            stats = []
            for i in batch:
                (c, r), (rc, rr) = data[i], ref[i]
                try:
                    loss, wc, wr = dpo_loss(seq_logps(model, *c), seq_logps(model, *r), rc, rr, args.beta)
                    (loss.mean() / len(batch)).backward()
                    stats.append((loss.item(), wc.item(), wr.item()))
                except torch.OutOfMemoryError:
                    loss = None
                    torch.cuda.empty_cache()
                    log["skipped_oom"] = log.get("skipped_oom", 0) + 1
            gnorm = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
            opt.step()
            opt.zero_grad(set_to_none=True)
            # On Windows the driver silently lends system RAM when the GPU is full, so PyTorch's cache never hits
            # a limit and keeps growing (varying sequence lengths fragment it): 5.5 GB spilled after 25 steps.
            torch.cuda.empty_cache()
            step += 1
            l, wc, wr = np.mean(stats, axis=0)
            # reward accuracy: share of pairs where the chosen answer now has the higher implicit reward
            acc = float(np.mean([x[1] > x[2] for x in stats]))
            log["steps"].append(dict(step=step, loss=l, reward_chosen=wc, reward_rejected=wr, reward_acc=acc,
                                     grad_norm=gnorm))
            if step % 5 == 0:
                recent = log["steps"][-5:]
                print(f"epoch {epoch + 1} step {step}/{total} | loss {np.mean([x['loss'] for x in recent]):.4f} | "
                      f"reward chosen {np.mean([x['reward_chosen'] for x in recent]):+.3f} rejected "
                      f"{np.mean([x['reward_rejected'] for x in recent]):+.3f} | reward acc "
                      f"{np.mean([x['reward_acc'] for x in recent]):.2f} | {(time.time() - t0) / 60:.1f} min | peak "
                      f"{torch.cuda.max_memory_allocated() / 1e9:.2f} GB | skipped {log.get('skipped_oom', 0)}", flush=True)
            if (s + 1) in eval_at:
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
        if not args.evals_per_epoch:
            # --evals_per_epoch 0: no generation inside training (training memory + generation spilled past
            # 6 GB); save one adapter per epoch and pick the best afterwards with evaluate.py on dev.
            path = ckpt.replace(".pt", f"_e{epoch + 1}.pt")
            save_adapter(model, path, config)
            with open(os.path.join(RESULTS_DIR, f"{name}.json"), "w") as f:
                json.dump(log, f, indent=1)
            print(f"  saved {os.path.relpath(path, ROOT)}", flush=True)
    print(f"\ndone in {(time.time() - t0) / 60:.1f} min; best dev macro-F1 {best:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pairs", "train"])
    ap.add_argument("--model", default="qwen3-0.6b")
    ap.add_argument("--quant", default=None)
    ap.add_argument("--adapter", required=True, help="SFT adapter to start from (and the DPO reference)")
    ap.add_argument("--k", type=int, default=4, help="samples per claim when building pairs")
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--evals_per_epoch", type=int, default=2)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--dev_limit", type=int, default=None)
    ap.add_argument("--name", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mem_fraction", type=float, default=0.75)
    args = ap.parse_args()
    build_pairs(args) if args.cmd == "pairs" else train(args)


if __name__ == "__main__":
    main()
