"""
Evaluate a model (zero-shot or fine-tuned) on a split: verdict metrics + evidence checks.

Evidence checks (possible because the format asks for a quote):
  cites_gold   answer cites an abstract SciFact marks as evidence (labelled claims, evidence retrieved)
  verbatim     the quoted text really appears in the cited abstract (whitespace/case-insensitive,
               ignoring a trailing "..."): a cheap, exact faithfulness test

    python evaluate.py --model qwen3-0.6b --split dev
    python evaluate.py --model qwen3-4b --quant nf4 --split dev
    python evaluate.py --model qwen3-1.7b --adapter checkpoints/sft.pt --split dev   (later steps)
"""
import argparse
import json
import os
import re

import numpy as np
import torch

from common import RESULTS_DIR, load_split, parse, verdict_metrics
from models import generate, load


def normalise(s):
    return re.sub(r"\s+", " ", s).strip().lower()


def evidence_checks(example, p):
    quote = re.sub(r"\s*\[\d+(?:\s*[,;]\s*\d+)*\]\s*", " ", p["evidence"]).strip().strip('"').rstrip(".… ")
    labelled = example["label"] != "NOT ENOUGH INFO"
    retrieved = set(example["context"]) & set(example["evidence_docs"])
    verbatim = None
    if p["cited"] and quote.lower() != "none" and len(quote.split()) >= 4:
        texts = {d: normalise(t + ". " + x) for d, (t, x) in zip(example["context"], example["abstracts"])}
        # Per sentence: SciFact rationales are often NON-adjacent sentences, so a correct
        # multi-sentence quote is not one contiguous substring (whole-quote matching
        # failed 29-36% of the gold targets themselves).
        sents = [s.rstrip(".… ") for s in re.split(r"(?<=[.!?])\s+", quote) if len(s.split()) >= 4] or [quote]
        verbatim = all(any(normalise(s) in texts[d] for d in p["cited"]) for s in sents)
    return dict(cites_gold=bool(set(p["cited"]) & retrieved) if labelled and retrieved and p["verdict"] in
                ("SUPPORT", "CONTRADICT") else None, verbatim=verbatim)


def evaluate(examples, outputs):
    parsed = [parse(o, e["context"]) for e, o in zip(examples, outputs)]
    m = verdict_metrics([e["label"] for e in examples], [p["verdict"] for p in parsed])
    checks = [evidence_checks(e, p) for e, p in zip(examples, parsed)]
    for key in ("cites_gold", "verbatim"):
        vals = [c[key] for c in checks if c[key] is not None]
        m[key] = float(np.mean(vals)) if vals else None
        m[f"{key}_n"] = len(vals)
    return m, parsed


def report(name, m):
    pc = m["per_class"]
    print(f"{name}: accuracy {m['accuracy']:.3f} | macro-F1 {m['macro_f1']:.3f} | F1 SUP {pc['SUPPORT']['f1']:.3f} "
          f"CON {pc['CONTRADICT']['f1']:.3f} NEI {pc['NOT ENOUGH INFO']['f1']:.3f} | format {m['format_ok']:.3f} | "
          f"cites gold {m['cites_gold'] if m['cites_gold'] is None else round(m['cites_gold'], 3)} "
          f"(n={m['cites_gold_n']}) | verbatim quote "
          f"{m['verbatim'] if m['verbatim'] is None else round(m['verbatim'], 3)} (n={m['verbatim_n']})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--quant", default=None)
    ap.add_argument("--adapter", default=None, help="LoRA weights from a training step")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--name", default=None)
    ap.add_argument("--rescore", default=None, help="re-score a saved results/outputs/<name>.jsonl, no model")
    args = ap.parse_args()

    examples = load_split(args.split)
    if args.rescore:
        path = os.path.join(RESULTS_DIR, "eval.json")
        allres = json.load(open(path))
        rows = {r["id"]: r["output"] for r in map(json.loads, open(
            os.path.join(RESULTS_DIR, "outputs", f"{args.rescore}.jsonl"), encoding="utf-8"))}
        m, _ = evaluate(examples, [rows[e["id"]] for e in examples])
        allres[args.rescore].update(m)
        report(args.rescore, allres[args.rescore])
        json.dump(allres, open(path, "w"), indent=2)
        return
    model, tok = load(args.model, args.quant)
    if args.adapter:
        from lora import load_adapter  # step 2
        load_adapter(model, args.adapter)
    name = args.name or f"{args.model}{'-' + args.quant if args.quant else ''}" \
                        f"{'+' + os.path.basename(args.adapter).removesuffix('.pt') if args.adapter else ''}_{args.split}"
    outputs, sec = generate(model, tok, examples, args.batch_size)
    m, parsed = evaluate(examples, outputs)
    m.update(seconds_per_claim=sec, peak_vram_gb=torch.cuda.max_memory_allocated() / 1e9)
    report(name, m)

    os.makedirs(os.path.join(RESULTS_DIR, "outputs"), exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "outputs", f"{name}.jsonl"), "w", encoding="utf-8") as f:
        for e, o, p in zip(examples, outputs, parsed):
            f.write(json.dumps(dict(id=e["id"], label=e["label"], output=o, **p)) + "\n")
    path = os.path.join(RESULTS_DIR, "eval.json")
    allres = json.load(open(path)) if os.path.exists(path) else {}
    allres[name] = m
    with open(path, "w") as f:
        json.dump(allres, f, indent=2)


if __name__ == "__main__":
    main()
