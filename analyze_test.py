"""
Step 7: final comparison on the 300 SciFact test claims (the same claims, retrieval and top-3
abstracts as Project 2), with paired significance tests against Project 2's best system.

Each model's test answers come from `evaluate.py --split test` (results/outputs/<name>.jsonl).
Project 2's answers (Qwen3-4B NF4, verdict-first prompt v2) are read from its own results.

Significance: paired sign-flip permutation test on per-claim correctness (10,000 shuffles),
the same test Project 2 used: both systems answer the same claims, so we test the per-claim
differences, not two independent accuracies.

    python analyze_test.py qwen3-0.6b_test qwen3-0.6b+sft_qwen3-0.6b_test ...
"""
import json
import os
import sys

import numpy as np

from common import RESULTS_DIR, load_split, verdict_metrics

P2_RUN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "02-rag-scifact", "results", "generations",
                      "qwen3-4b-nf4_k3_v2_test.jsonl")


def sign_flip_test(a, b, n=10000, seed=0):
    """Mean of (b - a) over paired items and its two-sided p-value."""
    d = np.asarray(b, float) - np.asarray(a, float)
    flips = np.random.default_rng(seed).choice([-1, 1], size=(n, len(d)))
    null = np.abs((flips * d).mean(1))
    return d.mean(), (np.sum(null >= abs(d.mean())) + 1) / (n + 1)


def main():
    test = load_split("test")
    gold = {str(e["id"]): e["label"] for e in test}
    ids = list(gold)
    runs = {"Project 2: Qwen3-4B NF4, verdict-first (0.747)":
            {str(r["query_id"]): r["verdict"] for r in map(json.loads, open(P2_RUN, encoding="utf-8"))}}
    evals = json.load(open(os.path.join(RESULTS_DIR, "eval.json")))
    for name in sys.argv[1:]:
        runs[name] = {str(r["id"]): r["verdict"] for r in map(json.loads, open(
            os.path.join(RESULTS_DIR, "outputs", f"{name}.jsonl"), encoding="utf-8"))}
    ref_name = next(iter(runs))
    ref = [runs[ref_name][q] == gold[q] for q in ids]
    rows, out = [], {}
    for name, run in runs.items():
        m = verdict_metrics([gold[q] for q in ids], [run[q] for q in ids])
        correct = [run[q] == gold[q] for q in ids]
        diff, p = sign_flip_test(ref, correct) if name != ref_name else (0.0, None)
        verb = evals.get(name, {}).get("verbatim")
        pc = m["per_class"]
        out[name] = dict(m, vs_project2=diff, p=p, verbatim=verb)
        rows.append(f"| {name} | {m['accuracy']:.3f} | {m['macro_f1']:.3f} | {pc['SUPPORT']['f1']:.3f} | "
                    f"{pc['CONTRADICT']['f1']:.3f} | {pc['NOT ENOUGH INFO']['f1']:.3f} | "
                    f"{'—' if p is None else f'{diff:+.3f} (p = {p:.4f})'} | {'—' if verb is None else f'{verb:.2f}'} |")
    print("| Model (test, 300 claims) | Accuracy | Macro-F1 | F1 SUP | F1 CON | F1 NEI | vs. Project 2 | Verbatim quotes |")
    print("|---|---|---|---|---|---|---|---|")
    print("\n".join(rows))
    with open(os.path.join(RESULTS_DIR, "test_summary.json"), "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
