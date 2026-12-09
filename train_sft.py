"""
Step 3: supervised fine-tuning (SFT) with our own LoRA.

The model sees  prompt (system + claim + 3 abstracts)  +  target (EVIDENCE quote [n] / VERDICT / <|im_end|>)
and learns to predict the target tokens. The loss is cross-entropy on the TARGET tokens only
("loss masking"): the prompt is given, not something the model should learn to write.

Training loop, written out instead of using a Trainer so every piece is visible:
  - batch size 1 + gradient accumulation: sequences are 600-3,300 tokens long, so padding
    them into a batch would waste most of the compute; accumulating gradients over `accum`
    examples gives the same averaged gradient as a batch of `accum`.
  - AdamW on the LoRA parameters only, linear warm-up then cosine decay, gradient clipping 1.0
  - gradient checkpointing + answer-only logits (bench_memory.py) so 1.7B fits in 6 GB
  - evaluation on dev (generation + metrics) several times per epoch; the adapter with the
    best dev macro-F1 is kept, so the number of epochs is chosen on dev, never on test.

    python train_sft.py --model qwen3-0.6b
    python train_sft.py --model qwen3-1.7b
"""
import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch

from bench_memory import answer_loss
from common import RESULTS_DIR, ROOT, load_split
from evaluate import evaluate, report
from lora import DEFAULT_TARGETS, count_parameters, inject_lora, save_adapter
from models import generate, load, training_ids


def lr_at(step, total, peak, warmup):
    """Linear warm-up (LoRA's B starts at 0; big first steps on a fresh optimizer are noisy), then cosine to 0."""
    if step < warmup:
        return peak * (step + 1) / warmup
    return peak * 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))


@torch.no_grad()
def dev_loss(model, data):
    model.eval()
    losses = [answer_loss(model, torch.tensor([ids], device="cuda"), n).item() for ids, n in data]
    return float(np.mean(losses))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3-0.6b")
    ap.add_argument("--quant", default=None, help="nf4 = QLoRA: frozen 4-bit base, LoRA trained in fp32 on top")
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--accum", type=int, default=8, help="examples per optimizer step")
    ap.add_argument("--evals_per_epoch", type=int, default=2)
    ap.add_argument("--limit", type=int, default=None, help="train on the first N examples (smoke test)")
    ap.add_argument("--max_len", type=int, default=None, help="skip train examples longer than this (tokens)")
    ap.add_argument("--dev_limit", type=int, default=None)
    ap.add_argument("--name", default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    name = args.name or f"sft_{args.model}" + (f"-{args.quant}" if args.quant else "")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    model, tok = load(args.model, args.quant)
    inject_lora(model, r=args.r, alpha=args.alpha, dropout=args.dropout)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    trainable, total = count_parameters(model)
    print(f"{args.model}: {trainable:,} trainable LoRA parameters of {total:,} ({100 * trainable / total:.2f}%)")

    train = load_split("train")[:args.limit]
    dev = load_split("dev")[:args.dev_limit]
    train_ids = [training_ids(tok, e) for e in train]
    if args.max_len:  # the longest few examples would spill past 6 GB (and run ~4x slower)
        keep = [i for i, (ids, _) in enumerate(train_ids) if len(ids) <= args.max_len]
        print(f"--max_len {args.max_len}: skipping {len(train) - len(keep)} of {len(train)} train examples")
        train, train_ids = [train[i] for i in keep], [train_ids[i] for i in keep]
    dev_ids = [training_ids(tok, e) for e in dev]
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    steps_per_epoch = math.ceil(len(train) / args.accum)
    total_steps = steps_per_epoch * args.epochs
    warmup = max(1, int(0.05 * total_steps))
    eval_at = {round(steps_per_epoch * (k + 1) / args.evals_per_epoch) for k in range(args.evals_per_epoch)}
    print(f"{len(train)} train examples, {args.accum} per step -> {steps_per_epoch} steps/epoch, "
          f"{total_steps} steps, warm-up {warmup}, dev eval after steps {sorted(eval_at)} of each epoch\n")

    os.makedirs(os.path.join(ROOT, "checkpoints"), exist_ok=True)
    ckpt_path = os.path.join(ROOT, "checkpoints", f"{name}.pt")
    config = dict(r=args.r, alpha=args.alpha, targets=list(DEFAULT_TARGETS), base=args.model, quant=args.quant)
    log = dict(args=vars(args), trainable=trainable, train_loss=[], evals=[])
    log["dev_loss_start"] = dev_loss(model, dev_ids)
    print(f"dev answer loss before training: {log['dev_loss_start']:.4f}")
    best, step, t0 = -1.0, 0, time.time()
    for epoch in range(args.epochs):
        order = list(range(len(train)))
        random.shuffle(order)
        for s in range(steps_per_epoch):
            model.train()
            batch = order[s * args.accum:(s + 1) * args.accum]
            for g in opt.param_groups:
                g["lr"] = lr_at(step, total_steps, args.lr, warmup)
            step_loss = 0.0
            for i in batch:
                ids, n_prompt = train_ids[i]
                # each example's mean answer-token loss, averaged over the step's examples
                loss = answer_loss(model, torch.tensor([ids], device="cuda"), n_prompt) / len(batch)
                loss.backward()
                step_loss += loss.item()
            gnorm = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            log["train_loss"].append(dict(step=step, loss=step_loss, grad_norm=gnorm, lr=opt.param_groups[0]["lr"]))
            if step % 10 == 0:
                recent = np.mean([x["loss"] for x in log["train_loss"][-10:]])
                print(f"epoch {epoch + 1} step {step}/{total_steps} | loss {recent:.4f} | grad norm {gnorm:.2f} | "
                      f"lr {opt.param_groups[0]['lr']:.1e} | {(time.time() - t0) / 60:.1f} min | "
                      f"peak {torch.cuda.max_memory_allocated() / 1e9:.2f} GB", flush=True)

            if (s + 1) in eval_at:
                dl = dev_loss(model, dev_ids)
                outputs, sec = generate(model, tok, dev)
                m, _ = evaluate(dev, outputs)
                m.update(step=step, epoch=round(step / steps_per_epoch, 2), dev_loss=dl,
                         minutes=(time.time() - t0) / 60)
                log["evals"].append(m)
                report(f"  dev @ epoch {m['epoch']} (dev loss {dl:.4f})", m)
                if m["macro_f1"] > best:
                    best = m["macro_f1"]
                    save_adapter(model, ckpt_path, config)
                    print(f"  -> best so far, saved {os.path.relpath(ckpt_path, ROOT)}")
                with open(os.path.join(RESULTS_DIR, f"{name}.json"), "w") as f:
                    json.dump(log, f, indent=1)
    print(f"\ndone in {(time.time() - t0) / 60:.1f} min; best dev macro-F1 {best:.3f}; "
          f"peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
