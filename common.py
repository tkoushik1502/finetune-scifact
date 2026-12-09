"""
Shared pieces: paths, the prompt, the output parser and the verdict metrics.

Output format (used for every model in this project, zero-shot and fine-tuned):

    EVIDENCE: Eliminating BCL-2 yielded rapid loss of leukemic cells [2]
    VERDICT: SUPPORT

Evidence comes BEFORE the verdict. A language model writes left to right, so in
"verdict first" (Project 2's format) the verdict is decided before any evidence
is written down, and the explanation can only justify it afterwards. Quoting first
means the verdict token is predicted *conditioned on* the quoted finding: a small
built-in chain of thought. It also makes faithfulness checkable by string match:
a real quote must appear verbatim in the cited abstract.
"""
import json
import os
import re

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")
RESULTS_DIR = os.path.join(ROOT, "results")
VERDICTS = ("SUPPORT", "CONTRADICT", "NOT ENOUGH INFO")

SYSTEM = """You are a scientific fact-checker. You get a claim and a few numbered abstracts.
Using ONLY these abstracts, decide whether they SUPPORT the claim, CONTRADICT it,
or give NOT ENOUGH INFO. Ignore abstracts that are only on a related topic.

Answer in exactly this format:
EVIDENCE: <quote the one or two sentences that decide it, then the abstract number, like [2]. If no abstract reports a finding about the claim, write: none>
VERDICT: <SUPPORT | CONTRADICT | NOT ENOUGH INFO>"""


def build_messages(claim, abstracts):
    """abstracts: list of (title, text) in retrieval order."""
    blocks = "\n\n".join(f"[{i}] {t}. {x}" for i, (t, x) in enumerate(abstracts, 1))
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Claim: {claim}\n\nAbstracts:\n{blocks}"}]


def parse(text, doc_ids):
    m = re.search(r"VERDICT:\s*\**\s*(SUPPORT|CONTRADICT|NOT ENOUGH INFO)", text, re.I)
    e = re.search(r"EVIDENCE:\s*(.*?)(?:\n\s*VERDICT:|$)", text, re.S | re.I)
    evidence = e.group(1).strip() if e else ""
    nums = [int(n) for g in re.findall(r"\[(\d+(?:\s*[,;]\s*\d+)*)\]", evidence) for n in re.split(r"[,;]", g)]
    cited = list(dict.fromkeys(doc_ids[n - 1] for n in nums if 1 <= n <= len(doc_ids)))
    return dict(verdict=m.group(1).upper() if m else None, evidence=evidence, cited=cited)


def load_split(name):
    with open(os.path.join(DATA_DIR, f"{name}.jsonl"), encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def verdict_metrics(gold, pred):
    """gold, pred: lists of verdict strings (pred may contain None = unparseable)."""
    per_class = {}
    for c in VERDICTS:
        tp = sum(g == c and p == c for g, p in zip(gold, pred))
        prec = tp / max(1, sum(p == c for p in pred))
        rec = tp / max(1, sum(g == c for g in gold))
        per_class[c] = dict(precision=prec, recall=rec, f1=2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return dict(n=len(gold), accuracy=float(np.mean([g == p for g, p in zip(gold, pred)])),
                macro_f1=float(np.mean([v["f1"] for v in per_class.values()])),
                format_ok=float(np.mean([p is not None for p in pred])), per_class=per_class)
