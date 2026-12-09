"""Model loading and batched greedy generation, shared by evaluation and training."""
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from common import build_messages

MODELS = {
    "qwen3-0.6b": "Qwen/Qwen3-0.6B",
    "qwen3-1.7b": "Qwen/Qwen3-1.7B",
    "qwen3-4b": "Qwen/Qwen3-4B-Instruct-2507",  # Project 2's generator (reference to beat)
}


def load(key, quant=None, device="cuda", dtype=torch.bfloat16):
    """quant: None (dtype, default bf16) or "nf4" (4-bit, as in Project 2 / QLoRA)."""
    tok = AutoTokenizer.from_pretrained(MODELS[key])
    tok.padding_side = "left"  # decoder-only: rows must end where generation starts
    kwargs = dict(dtype=dtype)
    if quant == "nf4":
        kwargs.update(device_map=device, quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True))
    model = AutoModelForCausalLM.from_pretrained(MODELS[key], **kwargs)
    if quant is None:
        model.to(device)
    return model, tok


def prompt_text(tok, example):
    return tok.apply_chat_template(build_messages(example["claim"], example["abstracts"]), tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)


def training_ids(tok, example):
    """Token ids of prompt + target + end-of-turn, and the prompt length (for loss masking).

    The end-of-turn token (<|im_end|>) is part of the target: it's how the model learns
    to STOP after the verdict. Without it, a model trained to loss ~0 still keeps
    writing after "VERDICT: X" (found by test_lora.py)."""
    prompt = prompt_text(tok, example)
    n_prompt = len(tok(prompt).input_ids)
    ids = tok(prompt + example["target"] + tok.eos_token).input_ids
    return ids, n_prompt


@torch.no_grad()
def generate(model, tok, examples, batch_size=4, max_new_tokens=192):
    """Greedy answers for a list of examples, in input order. Returns (texts, seconds per example)."""
    model.eval()
    prompts = [prompt_text(tok, e) for e in examples]
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))  # similar lengths per batch
    out = [None] * len(prompts)
    t0 = time.time()
    for i in range(0, len(order), batch_size):
        idx = order[i:i + batch_size]
        enc = tok([prompts[j] for j in idx], return_tensors="pt", padding=True).to(model.device)
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, temperature=None,
                             top_p=None, top_k=None, pad_token_id=tok.pad_token_id)
        texts = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for j, t in zip(idx, texts):
            out[j] = t
        del gen, enc
        torch.cuda.empty_cache()  # Windows lends system RAM instead of OOM, so a growing cache silently slows everything
        print(f"  {min(i + batch_size, len(order))}/{len(order)}", end="\r")
    print()
    return out, (time.time() - t0) / len(prompts)
