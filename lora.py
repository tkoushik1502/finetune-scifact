"""
LoRA (Low-Rank Adaptation, Hu et al. 2021) from scratch.

Full fine-tuning updates every weight matrix W (d_out x d_in). LoRA freezes W and
learns a low-rank update instead:

    y = W x + (alpha / r) * B A x        A: r x d_in,  B: d_out x r,  r << d_in, d_out

Why it works: the change fine-tuning makes to a pretrained weight matrix has
low "intrinsic rank"; a rank-8 or 16 update captures most of it.
Why it's cheap: trainable parameters per layer go from d_out*d_in to r*(d_in+d_out),
e.g. 2048 x 2048 = 4.2M -> 65K at r = 16 (1.6%). AdamW keeps 2 extra fp32 numbers per
trainable parameter, so optimizer memory shrinks by the same factor.

Initialisation: A random, B = 0, so B A = 0 and the model starts out *exactly* the
pretrained model. Training starts from the base model's behaviour, not from noise.
(A side effect: at step 0 only B gets a gradient, since dL/dA = B^T(...) = 0.)

alpha / r scaling: makes the update's size roughly independent of r, so changing r
doesn't require retuning the learning rate.
"""
import math

import torch
import torch.nn as nn

# Every linear layer in a Qwen3 / Llama block: attention (q, k, v, o) and MLP (gate, up, down).
DEFAULT_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Module, r=16, alpha=32, dropout=0.05):
        super().__init__()
        self.base = base  # frozen; can be nn.Linear or a 4-bit bitsandbytes Linear4bit (QLoRA)
        self.r, self.scaling = r, alpha / r
        d_in, d_out = base.in_features, base.out_features
        dev = next(base.parameters()).device
        # LoRA weights in fp32 even when the base is bf16/4-bit: tiny, and updates of size
        # lr * grad (~1e-4) would partly round away in bf16's 8-bit mantissa.
        self.A = nn.Parameter(torch.empty(r, d_in, device=dev, dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros(d_out, r, device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))  # same as nn.Linear's default (and PEFT's)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.merged = False

    @property
    def in_features(self):
        return self.base.in_features

    @property
    def out_features(self):
        return self.base.out_features

    def forward(self, x):
        y = self.base(x)
        if self.merged:
            return y
        # x A^T B^T: two thin matmuls (d_in -> r -> d_out); never builds the d_out x d_in matrix B A.
        update = (self.dropout(x).to(self.A.dtype) @ self.A.T) @ self.B.T
        return y + (self.scaling * update).to(y.dtype)

    @torch.no_grad()
    def merge(self):
        """Fold B A into W for inference: same outputs, zero extra latency. Only for a bf16/fp32 base."""
        if not self.merged:
            self.base.weight += (self.scaling * self.B @ self.A).to(self.base.weight.dtype)
            self.merged = True

    @torch.no_grad()
    def unmerge(self):
        if self.merged:
            self.base.weight -= (self.scaling * self.B @ self.A).to(self.base.weight.dtype)
            self.merged = False


def inject_lora(model, r=16, alpha=32, dropout=0.05, targets=DEFAULT_TARGETS):
    """Freeze the whole model, then wrap every target linear layer with a trainable LoRALinear."""
    for p in model.parameters():
        p.requires_grad_(False)
    to_wrap = [(name, module) for name, module in model.named_modules()
               if name.split(".")[-1] in targets and not isinstance(module, LoRALinear)]
    for name, module in to_wrap:
        parent_name, child = name.rsplit(".", 1)
        setattr(model.get_submodule(parent_name), child, LoRALinear(module, r, alpha, dropout))
    return model


def lora_layers(model):
    return {n: m for n, m in model.named_modules() if isinstance(m, LoRALinear)}


def lora_state_dict(model):
    return {f"{n}.{p}": getattr(m, p).detach().cpu() for n, m in lora_layers(model).items() for p in ("A", "B")}


def count_parameters(model):
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def save_adapter(model, path, config):
    """Only the LoRA weights (a few MB), plus the settings needed to rebuild them."""
    torch.save({"config": config, "state": lora_state_dict(model)}, path)


def load_adapter(model, path):
    ckpt = torch.load(path, map_location="cpu")
    c = ckpt["config"]
    inject_lora(model, r=c["r"], alpha=c["alpha"], dropout=0.0, targets=tuple(c["targets"]))
    layers = lora_layers(model)
    for key, value in ckpt["state"].items():
        name, p = key.rsplit(".", 1)
        getattr(layers[name], p).data.copy_(value)
    return model
