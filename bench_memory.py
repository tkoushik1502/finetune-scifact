"""
Why LoRA on a 6 GB GPU: training memory, estimated for full fine-tuning and
measured for LoRA (one forward + backward + AdamW step on a long training example).

Full fine-tuning, per parameter (mixed precision with AdamW):
    bf16 weights 2 B + bf16 gradients 2 B + fp32 Adam moments (m, v) 8 B = 12 bytes
    (+ often an fp32 master copy, 4 B more) -- before any activations.
LoRA: the frozen base needs only its 2-byte weights; gradients and Adam state exist
only for the ~1.7% LoRA parameters.

Gradient checkpointing: normally every layer's activations are kept for the
backward pass. Checkpointing keeps only each block's input and recomputes the rest
during backward: ~30% more compute for much less activation memory.

    python bench_memory.py
"""
import gc

import numpy as np
import torch

from common import load_split
from lora import count_parameters, inject_lora
from models import load, training_ids


def answer_loss(model, x, n_prompt):
    """Cross-entropy on the answer tokens only, computing logits ONLY for those positions.

    The LM head maps each position's hidden state to 151,936 vocabulary logits. For a
    2,200-token example that is a 2,200 x 151,936 matrix (1.3 GB in fp32), but the loss
    needs only the ~400 answer positions. logits_to_keep=N makes the model apply the LM
    head to the last N positions only (the answer sits at the end of the sequence)."""
    n_keep = x.shape[1] - n_prompt + 1  # +1: the last prompt position predicts the first answer token
    logits = model(x, logits_to_keep=n_keep).logits[:, :-1]  # position t predicts token t+1
    targets = x[:, n_prompt:]
    return torch.nn.functional.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1))


def step_peak(key, ids, n_prompt, checkpointing, answer_only=False):
    gc.collect()
    torch.cuda.empty_cache()
    model, _ = load(key)
    inject_lora(model, r=16, alpha=32, dropout=0.05).train()
    if checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-4)
    x = torch.tensor([ids], device="cuda")
    labels = x.clone()
    labels[:, :n_prompt] = -100
    torch.cuda.reset_peak_memory_stats()
    try:
        loss = answer_loss(model, x, n_prompt) if answer_only else model(x, labels=labels).loss
        loss.backward()
        opt.step()
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() / 1e9
    except torch.OutOfMemoryError:
        peak = float("nan")
    total = sum(p.numel() for p in model.parameters())
    del model, opt, params
    return peak, total


def main():
    _, tok = load("qwen3-0.6b", device="cpu")
    train = load_split("train")
    lens = [len(training_ids(tok, e)[0]) for e in train]
    p50, p95, mx = np.percentile(lens, 50), np.percentile(lens, 95), max(lens)
    print(f"training sequence length (tokens): median {p50:.0f}, 95th percentile {p95:.0f}, max {mx}")
    ex = train[int(np.argsort(lens)[int(0.95 * len(lens))])]  # a 95th-percentile-length example
    ids, n_prompt = training_ids(tok, ex)
    print(f"benchmark example: {len(ids)} tokens ({len(ids) - n_prompt} answer tokens)\n")
    # Sanity: both loss implementations give the same number.
    model, _ = load("qwen3-0.6b")
    x = torch.tensor([ids], device="cuda")
    labels = x.clone()
    labels[:, :n_prompt] = -100
    with torch.no_grad():
        a, b = model(x, labels=labels).loss.item(), answer_loss(model, x, n_prompt).item()
    print(f"answer-only loss {b:.5f} vs full-logits loss {a:.5f} (should match)\n")
    del model, x

    print("peak GPU memory for one LoRA training step (nan = out of memory; > 6.4 GB = spilled to system RAM)")
    print(f"{'model':12s} {'full FT est.':>12s} {'LoRA':>8s} {'+ checkpointing':>16s} {'+ answer-only logits':>21s}")
    for key in ("qwen3-0.6b", "qwen3-1.7b"):
        plain, total = step_peak(key, ids, n_prompt, False)
        ckpt, _ = step_peak(key, ids, n_prompt, True)
        both, _ = step_peak(key, ids, n_prompt, True, answer_only=True)
        print(f"{key:12s} {total * 12 / 1e9:9.1f} GB {plain:5.2f} GB {ckpt:13.2f} GB {both:18.2f} GB")


if __name__ == "__main__":
    main()
