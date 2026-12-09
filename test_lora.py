"""
Checks for lora.py on Qwen3-0.6B (real model, real GPU).

Checks 1-9 load the model in fp32 so they test the *math*: in bf16 (~3 significant
digits) rounding errors compound over 28 layers and would hide a real bug, or flag
a fake one. Check 10 trains in bf16, as real training will.

 1. identity at init      B = 0, so the LoRA model's logits equal the base model's exactly
 2. parameter count       trainable = sum of r * (d_in + d_out) over wrapped layers
 3. frozen base           only A and B are trainable
 4. gradient at init      B gets a gradient, A gets exactly zero (because B = 0)
 5. merge                 folding B A into W gives the same logits
 6. unmerge               restores the original weights
 7. save / load           adapter round-trips exactly
 8. vs. PEFT: count       same number of trainable parameters as Hugging Face PEFT
 9. vs. PEFT: outputs     same logits as PEFT given identical A and B
10. learns (bf16)         overfits a single training example: loss -> ~0, greedy output = target,
                          and generation STOPS after it (needs the end-of-turn token in the target)

    python test_lora.py
"""
import gc
import os
import tempfile

import torch

from common import build_messages, load_split
from lora import DEFAULT_TARGETS, count_parameters, inject_lora, lora_layers, load_adapter, save_adapter
from models import load, training_ids

R, ALPHA = 16, 32
results = []


def check(name, ok, detail=""):
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""))


def logits(model, ids):
    with torch.no_grad():
        return model(ids).logits.float()


def rel_diff(a, b):
    return ((a - b).abs().max() / b.abs().max()).item()


def free(*objs):
    for o in objs:
        del o
    gc.collect()
    torch.cuda.empty_cache()


def math_checks(prompt_ids):
    ids = prompt_ids[:, :256]  # short input: 256 x 151K-vocab logits = 155 MB in fp32
    base, tok = load("qwen3-0.6b", dtype=torch.float32)
    base.eval()
    ref = logits(base, ids)
    pristine = {k: v.detach().cpu().clone() for k, v in base.state_dict().items()}

    model = inject_lora(base, r=R, alpha=ALPHA, dropout=0.0).eval()
    layers = lora_layers(model)
    d = (logits(model, ids) - ref).abs().max().item()
    check("identity at init", d == 0.0, f"max |diff| = {d}")

    expected = sum(R * (m.in_features + m.out_features) for m in layers.values())
    trainable, total = count_parameters(model)
    check("parameter count", trainable == expected,
          f"{trainable:,} trainable of {total:,} ({100 * trainable / total:.2f}%), {len(layers)} layers wrapped")
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    check("frozen base", all(n.endswith(".A") or n.endswith(".B") for n in names), f"{len(names)} trainable tensors")

    model(ids, labels=ids).loss.backward()
    a_grad = max(m.A.grad.abs().max().item() for m in layers.values())
    b_grad = max(m.B.grad.abs().max().item() for m in layers.values())
    check("gradient at init", a_grad == 0.0 and b_grad > 0, f"max |dA| = {a_grad}, max |dB| = {b_grad:.2e}")
    model.zero_grad(set_to_none=True)

    # A realistic non-zero update (size of a trained adapter), so the next checks test real math.
    with torch.no_grad():
        for m in layers.values():
            m.B.normal_(0, 1e-3)
    unmerged = logits(model, ids)
    print(f"       (random update changes logits by {rel_diff(unmerged, ref):.1%} of their max)")
    for m in layers.values():
        m.merge()
    check("merge = unmerged", rel_diff(logits(model, ids), unmerged) < 1e-4,
          f"max relative diff {rel_diff(logits(model, ids), unmerged):.1e}")
    for m in layers.values():
        m.unmerge()
    wdiff = max((m.base.weight.cpu() - pristine[n + ".weight"]).abs().max().item() for n, m in layers.items())
    check("unmerge restores W", wdiff < 1e-6, f"max |W diff| = {wdiff:.1e}")

    path = os.path.join(tempfile.mkdtemp(), "adapter.pt")
    save_adapter(model, path, dict(r=R, alpha=ALPHA, targets=list(DEFAULT_TARGETS)))
    state = {n: (m.A.detach().clone(), m.B.detach().clone()) for n, m in layers.items()}
    free(model, base, layers)

    fresh, _ = load("qwen3-0.6b", dtype=torch.float32)
    load_adapter(fresh, path).eval()
    d = (logits(fresh, ids) - unmerged).abs().max().item()
    check("save / load round trip", d == 0.0, f"max |diff| = {d}, adapter file {os.path.getsize(path) / 1e6:.1f} MB")
    free(fresh)

    from peft import LoraConfig, get_peft_model
    pbase, _ = load("qwen3-0.6b", dtype=torch.float32)
    peft_model = get_peft_model(pbase, LoraConfig(r=R, lora_alpha=ALPHA, lora_dropout=0.0,
                                                  target_modules=list(DEFAULT_TARGETS))).eval()
    peft_trainable, _ = peft_model.get_nb_trainable_parameters()
    check("vs. PEFT: parameter count", peft_trainable == trainable, f"PEFT {peft_trainable:,}, ours {trainable:,}")
    with torch.no_grad():
        for n, (A, B) in state.items():
            pm = peft_model.base_model.model.get_submodule(n)
            pm.lora_A["default"].weight.copy_(A)
            pm.lora_B["default"].weight.copy_(B)
    check("vs. PEFT: same logits", rel_diff(logits(peft_model, ids), unmerged) < 1e-4,
          f"max relative diff {rel_diff(logits(peft_model, ids), unmerged):.1e}")
    free(peft_model, pbase)


def training_check(tok, ex, prompt):
    torch.manual_seed(0)
    model, _ = load("qwen3-0.6b")  # bf16, as in real training
    inject_lora(model, r=R, alpha=ALPHA, dropout=0.0).train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    seq, n_prompt = training_ids(tok, ex)  # prompt + target + <|im_end|>
    ids = torch.tensor([seq], device="cuda")
    labels = ids.clone()
    labels[:, :n_prompt] = -100  # loss only on the answer (EVIDENCE/VERDICT/<|im_end|>), not on the prompt
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    losses = []
    for _ in range(40):
        loss = model(ids, labels=labels).loss
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        losses.append(loss.item())
    model.eval()
    with torch.no_grad():
        p = tok(prompt, return_tensors="pt").to("cuda")
        gen = model.generate(**p, max_new_tokens=ids.shape[1] - n_prompt + 20, do_sample=False,
                             temperature=None, top_p=None, top_k=None)
    new = gen[0, p.input_ids.shape[1]:]
    text = tok.decode(new, skip_special_tokens=True).strip()
    same = text == ex["target"].strip()
    stopped = new[-1].item() == tok.eos_token_id
    check("learns (overfit 1 example, bf16)", losses[-1] < 0.05 and same and stopped,
          f"answer-token loss {losses[0]:.3f} -> {losses[-1]:.4f} in 40 steps; greedy output "
          f"{'matches' if same else 'differs from'} the target and {'stops' if stopped else 'does NOT stop'}; "
          f"peak VRAM {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
    free(model)


def main():
    _, tok = load("qwen3-0.6b", device="cpu")
    ex = next(e for e in load_split("train") if e["label"] == "CONTRADICT")
    prompt = tok.apply_chat_template(build_messages(ex["claim"], ex["abstracts"]), tokenize=False,
                                     add_generation_prompt=True, enable_thinking=False)
    ids = tok(prompt + ex["target"], return_tensors="pt").input_ids.cuda()
    gc.collect()
    math_checks(ids)
    torch.cuda.reset_peak_memory_stats()
    training_check(tok, ex, prompt)
    print(f"\n{sum(results)}/{len(results)} checks passed")


if __name__ == "__main__":
    main()
