"""
Build train / dev / test examples from Project 2 (../02-rag-scifact): same corpus,
same claims, same retrieval (tuned BM25 + bge-base hybrid, top-3 abstracts), so
results here are directly comparable with Project 2's numbers.

Splits
  test  300 claims: SciFact's labelled dev set, = Project 2's test set. Touched once per model, at the end.
  dev   100 claims held out from SciFact train: model selection, early stopping, hyperparameters.
  train the other 709 SciFact train claims.

Training targets are SciFact's own expert annotations:
  SUPPORT / CONTRADICT -> EVIDENCE: <the annotated rationale sentence(s)> [n]
                          VERDICT: <label>
  NOT ENOUGH INFO      -> EVIDENCE: none
                          VERDICT: NOT ENOUGH INFO

Train-only context fix: if a SUPPORT/CONTRADICT claim's evidence abstract wasn't
retrieved, it replaces the 3rd retrieved abstract. Otherwise the target says
"SUPPORT, quoting [n]" about an abstract that isn't in the prompt, which teaches the
model to invent evidence. Dev and test keep pure retrieval (what the model faces live).

    python prepare_data.py
"""
import json
import os
import random
import re
import sys
from collections import Counter

from common import DATA_DIR

P2 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "02-rag-scifact")
sys.path.insert(0, P2)
from hybrid import rrf  # noqa: E402  (Project 2's fusion, same tuned settings)

HYBRID = dict(k=5, weights=[0.3, 0.7])
K = 3
N_DEV = 100


def split_sentences(text):
    """Project 2's splitter: reproduces SciFact's sentence indices."""
    return [s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])", text.strip()) if s.strip()]


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def qrel_ids(split):
    with open(os.path.join(P2, "data", "scifact", "qrels", f"{split}.tsv")) as f:
        return sorted({l.split("\t")[0] for l in f.read().splitlines()[1:]}, key=int)


def main():
    corpus = {d["_id"]: d for d in load_jsonl(os.path.join(P2, "data", "scifact", "corpus.jsonl"))}
    queries = {q["_id"]: q for q in load_jsonl(os.path.join(P2, "data", "scifact", "queries.jsonl"))}
    stats = Counter()

    def example(qid, ranking, inject):
        q = queries[qid]
        evidence = {d: ev for d, ev in q["metadata"].items()}
        labels = {e["label"] for ev in evidence.values() for e in ev}
        label = labels.pop() if len(labels) == 1 else "NOT ENOUGH INFO"
        context = ranking[:K]
        if label != "NOT ENOUGH INFO" and not set(context) & set(evidence):
            stats["evidence_not_retrieved"] += 1
            if inject:
                context = context[:K - 1] + [sorted(evidence)[0]]
                stats["evidence_injected"] += 1
        target_evidence = "none"
        for pos, d in enumerate(context, 1):
            if d in evidence and label != "NOT ENOUGH INFO":
                sents = split_sentences(corpus[d]["text"])
                idx = sorted({s for e in evidence[d] for s in e["sentences"]})
                if idx and max(idx) < len(sents):
                    target_evidence = " ".join(sents[i] for i in idx) + f" [{pos}]"
                    break
        if label != "NOT ENOUGH INFO" and target_evidence == "none":
            stats["no_quotable_rationale"] += 1  # rationale not recoverable (split mismatch / not in context)
        return dict(id=qid, claim=q["text"], label=label, context=context,
                    abstracts=[(corpus[d]["title"], corpus[d]["text"]) for d in context],
                    evidence_docs=sorted(evidence),
                    target=f"EVIDENCE: {target_evidence}\nVERDICT: {label}")

    def runs(split):
        r = [json.load(open(os.path.join(P2, "results", "runs", f"{m}_{split}.json"))) for m in ("bm25", "bge-base")]
        return {q: rrf([r[0][q], r[1][q]], **HYBRID) for q in r[0]}

    train_ids = qrel_ids("train")
    random.Random(0).shuffle(train_ids)
    splits = {"dev": train_ids[:N_DEV], "train": train_ids[N_DEV:], "test": qrel_ids("test")}
    rankings = {"train": runs("train"), "test": runs("test")}
    os.makedirs(DATA_DIR, exist_ok=True)
    for name, ids in splits.items():
        stats.clear()
        rank = rankings["test" if name == "test" else "train"]
        rows = [example(q, rank[q], inject=(name == "train")) for q in ids]
        rows = [r for r in rows if not (name == "train" and r["label"] != "NOT ENOUGH INFO"
                                         and r["target"].startswith("EVIDENCE: none"))]
        with open(os.path.join(DATA_DIR, f"{name}.jsonl"), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(f"{name:5s} {len(rows):4d} claims | {dict(Counter(r['label'] for r in rows))} | {dict(stats)}")
    ex = next(r for r in rows if r["label"] == "CONTRADICT")
    print(f"\nexample target ({ex['id']}: {ex['claim']}):\n{ex['target']}")


if __name__ == "__main__":
    main()
