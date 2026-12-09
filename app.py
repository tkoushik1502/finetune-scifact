"""
Demo: Project 2's retrieval (BM25 + bge-base hybrid, top-3 abstracts) with this project's
fine-tuned model. The answer quotes its evidence first, and the quote is highlighted in the
abstract it came from, so every verdict can be checked at a glance.

    python app.py        # then open http://127.0.0.1:7861
"""
import html
import os
import re
import sys
import time
from threading import Thread

import gradio as gr
from transformers import TextIteratorStreamer

# Project 2 first on the path only while importing its pipeline: both projects have an evaluate.py.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "02-rag-scifact"))
from pipeline import FactChecker  # noqa: E402  (Project 2: retrieval only)
sys.path.pop(0)

from common import parse  # noqa: E402
from lora import load_adapter  # noqa: E402
from models import load, prompt_text  # noqa: E402

# Best fine-tuned model on test (step 7). Choosing the demo model after the test run is fine because
# no reported number depends on it; the README's numbers were all fixed before.
MODEL, QUANT, ADAPTER = "qwen3-1.7b", "nf4", "checkpoints/sft_qwen3-1.7b-nf4.pt"
EXAMPLES = [  # test claims, one or two per gold label (same as Project 2's demo)
    ["In adult tissue, most T cells are memory T cells.", "SUPPORT"],
    ["Smc5/6 engagment drives the activation of SUMO E3 ligase Mms21 by ATP-dependent remolding.", "SUPPORT"],
    ["aPKCz causes tumour enhancement by affecting glutamine metabolism.", "CONTRADICT"],
    ["Albendazole is used to treat lymphatic filariasis.", "NOT ENOUGH INFO"],
    ["Activator-inhibitor pairs are provided dorsally by Admpchordin.", "NOT ENOUGH INFO"],
]
COLORS = {"SUPPORT": "#1a7f37", "CONTRADICT": "#cf222e", "NOT ENOUGH INFO": "#6e7781"}

fc = FactChecker(generator=None)
model, tok = load(MODEL, QUANT)
load_adapter(model, os.path.join(os.path.dirname(os.path.abspath(__file__)), ADAPTER)).eval()


def verdict_html(verdict, pending=False):
    label = verdict or ("Reading the abstracts…" if pending else "No verdict")
    return (f'<div style="display:inline-block;padding:6px 14px;border-radius:999px;background:'
            f'{COLORS.get(verdict, "#6e7781")};color:#fff;font-weight:600;font-size:1.05em">{label}</div>')


def highlight(text, quote):
    """Wrap each quoted sentence (if found verbatim) in <mark>."""
    out = html.escape(text)
    for s in re.split(r"(?<=[.!?])\s+", quote):
        s = re.sub(r"\s*\[\d+(?:\s*[,;]\s*\d+)*\]\s*", " ", s).strip().rstrip(".… ")
        if len(s.split()) >= 4 and html.escape(s) in out:
            out = out.replace(html.escape(s), f"<mark>{html.escape(s)}</mark>", 1)
    return out


def abstracts_html(docs, abstracts, cited=(), quote=""):
    parts = []
    for i, (d, (title, text)) in enumerate(zip(docs, abstracts), 1):
        is_cited = d in cited
        tag = (' <span style="background:#ddf4ff;color:#0550ae;padding:1px 8px;border-radius:999px;'
               'font-size:0.8em">cited</span>') if is_cited else ""
        body = highlight(text, quote) if is_cited else html.escape(text)
        parts.append(f"<details {'open' if is_cited else ''} style='margin-bottom:10px'><summary><b>[{i}]</b> "
                     f"{html.escape(title)}{tag}</summary><p style='margin:6px 0 0 0;line-height:1.45'>{body}</p></details>")
    return "".join(parts)


def run(claim):
    claim = (claim or "").strip()
    if not claim:
        yield verdict_html(None), "Type a claim first.", "", ""
        return
    t0 = time.time()
    docs = fc.retrieve(claim)[:3]
    abstracts = [(fc.corpus[d]["title"], fc.corpus[d]["text"]) for d in docs]
    t_ret = time.time() - t0
    prompt = prompt_text(tok, dict(claim=claim, abstracts=abstracts))
    streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
    enc = tok(prompt, return_tensors="pt").to(model.device)
    Thread(target=model.generate, kwargs=dict(**enc, streamer=streamer, max_new_tokens=256, do_sample=False,
                                              temperature=None, top_p=None, top_k=None)).start()
    text = ""
    for piece in streamer:
        text += piece
        yield verdict_html(None, pending=True), text, abstracts_html(docs, abstracts), f"retrieval {t_ret * 1000:.0f} ms · generating…"
    p = parse(text, docs)
    evidence = re.sub(r"\[(\d+(?:\s*[,;]\s*\d+)*)\]", r"**[\1]**", p["evidence"] or "–")
    yield (verdict_html(p["verdict"]), f"**Evidence:** {evidence}", abstracts_html(docs, abstracts, p["cited"], p["evidence"]),
           f"retrieval {t_ret * 1000:.0f} ms · generation {time.time() - t0 - t_ret:.1f} s · "
           f"{MODEL}{' ' + QUANT if QUANT else ''} + {os.path.basename(ADAPTER)}")


def run_example(claim, _gold):
    yield from run(claim)


with gr.Blocks(title="SciFact verifier (fine-tuned)") as demo:
    gr.Markdown("# Scientific claim checker, fine-tuned\nRetrieves the 3 most relevant of 5,183 SciFact abstracts; a "
                "small fine-tuned Qwen3 model quotes the deciding sentence (highlighted below) and gives a verdict. "
                "Research demo, not medical advice.")
    with gr.Row():
        claim = gr.Textbox(label="Claim", placeholder="e.g. Vitamin D supplementation reduces fracture risk.",
                           lines=1, scale=5)
        button = gr.Button("Check", variant="primary", scale=1)
    gold = gr.Textbox(label="SciFact gold label (examples only)", interactive=False, visible=False)
    verdict, answer, status, abstracts = (gr.HTML(verdict_html(None), render=False), gr.Markdown(render=False),
                                          gr.Markdown(render=False), gr.HTML(render=False))
    gr.Examples(EXAMPLES, inputs=[claim, gold], outputs=[verdict, answer, abstracts, status], fn=run_example,
                run_on_click=True, cache_examples=False, label="Test-set examples. Click to run.")
    verdict.render()
    answer.render()
    status.render()
    gr.Markdown("### Retrieved abstracts")
    abstracts.render()
    for trigger in (button.click, claim.submit):
        trigger(run, inputs=claim, outputs=[verdict, answer, abstracts, status], concurrency_limit=1)


if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=int(os.environ.get("PORT", 7861)))
