# How this project works, step by step

A study guide to the code in this repo. For each step: **what** we built, **how** it works, **why not** the obvious alternatives, and **why this** choice. Numbers come from [README.md](README.md) (dev = 100 held-out train claims; test = SciFact's 300 test claims, used only in step 7).

**The big picture.** Project 2 built a fact-checker whose best model (Qwen3-4B) got 74.7% of verdicts right, and found *where* it fails: it quotes the abstract correctly, then concludes something the abstract doesn't say, usually "SUPPORT" for a claim that is contradicted or not settled. Prompting can't fix this, so this project changes the model's weights, in three increasingly targeted ways:

1. **SFT** (supervised fine-tuning, steps 3–4): imitate expert answers.
2. **DPO** (step 5): prefer the right answer over the model's *own* wrong answer for the same claim.
3. **GRPO** (step 6): reinforcement learning, where the reward is simply "was the verdict right?".

Everything runs on a 6 GB laptop GPU, which drives several design choices (LoRA, QLoRA, answer-only logits). Every core method is written from scratch and checked against the standard library (PEFT for LoRA, TRL for DPO).

---

## Step 1: Data and zero-shot baselines

**What.**
- Splits: train 705, dev 100, test 300 claims, each with the same top-3 retrieved abstracts as Project 2.
- A new answer format:
  ```
  EVIDENCE: <the deciding sentence(s), quoted> [n]
  VERDICT: SUPPORT | CONTRADICT | NOT ENOUGH INFO
  ```
- Zero-shot scores to beat: 0.6B 0.350, 1.7B 0.560, 4B 0.690 accuracy.

**How.**
- **Targets are SciFact's expert "rationale" sentences** (the sentences scientists marked as deciding the claim).
- **On train only**, when retrieval missed the evidence abstract (25 claims), we put it in slot 3. Otherwise the target would quote text the model can't see, which would teach it to invent evidence.
- dev and test keep pure retrieval, so they measure the real system.

**Why evidence *before* verdict?** A language model writes left to right. In Project 2's format (verdict first), the verdict is chosen before any evidence is written, and the explanation can only justify it afterwards. Quoting first makes the verdict *conditional on the quote*, a tiny built-in chain of thought. It also makes faithfulness checkable by plain string matching: is the quote really in the abstract?

**Why not use the 4B model's answers as training targets (distillation)?** It paraphrases (only 47% of its quotes are verbatim) and it has the very bias we want to remove. Expert annotations are the better teacher.

**Why a dev split?** Every choice (epochs, checkpoint, method) is made on dev, so the test set stays untouched until step 7.

## Step 2: LoRA from scratch

**What.** `lora.py` replaces each linear layer W with `W·x + (α/r)·B·A·x`: W is frozen, A is r × d_in, B is d_out × r, with r = 16.

**How it works.**
- Fine-tuning changes a pretrained weight matrix by an update that is approximately low-rank, so a rank-16 product B·A captures most of it. A 2048 × 2048 matrix (4.2M numbers) becomes 65K trainable numbers.
- **B starts at zero**, so B·A = 0 and training starts from *exactly* the pretrained model. A side effect: at step 0, A gets zero gradient (it has to pass through B). The tests check this.
- **α/r scaling** keeps the update's size roughly independent of r.
- **A and B are kept in fp32**, because updates of about 1e-4 would partly round away in bf16.
- **Merging** (W ← W + (α/r)·B·A) gives zero-overhead inference.

**Verified:** `test_lora.py` passes 10/10 checks, and **our logits are identical to Hugging Face PEFT's** (difference 0.0).

Two bugs were caught along the way:
- **Math tests must run in fp32.** In bf16, rounding over 28 layers looked like 4–6% "errors".
- **The target must end with the end-of-turn token** `<|im_end|>`. Otherwise the model never learns to stop: it produced "VERDICT: CONTRADICT | CONTRADICT |…" forever.

**Why not full fine-tuning?** It needs about 12 bytes per parameter (weights + gradients + 2 Adam moments): 7.3 GB for even the 0.6B model, before activations.

**Why not prompt or prefix tuning?** Usually weaker on small models, and it can't be merged into the weights.

**Why write it ourselves?** Matching PEFT exactly proves we understand it, and it's how we found the two bugs above.

**A memory trick (`bench_memory.py`).** The LM head turns *every* position into 151,936 vocabulary scores: 1.3 GB for a 2,200-token example. But the loss only needs the ~400 answer positions. `logits_to_keep` computes only those, giving the identical loss at half the memory. With gradient checkpointing (store only each block's input, recompute the rest during the backward pass), 0.6B training fits in 2.8 GB.

## Step 3: Supervised fine-tuning (SFT)

**What.** `train_sft.py` trains our LoRA on 705 examples for 3 epochs (80 min) and keeps the adapter with the best dev macro-F1.

**How.**
- **Loss on the answer only.** The prompt (about 1,000 tokens of abstracts) is input, not something to learn to write.
- **Batch size 1 with gradient accumulation over 8.** Examples range from 600 to 3,300 tokens, and padding them into one batch would waste most of the compute. Summing 8 examples' gradients before one optimiser step gives the same averaged gradient.
- **Learning rate 2e-4**, about 10x full fine-tuning, because only a small update is learned. 5% warm-up, cosine decay, gradient clipping at 1.0.

**Result (0.6B).** Accuracy **0.350 → 0.690**, equal to the 4B model zero-shot. NOT ENOUGH INFO went from 0 to 35 of 39 correct, and quotes are now verbatim 96% of the time. **But CONTRADICT is still weak** (7 of 26): the model quotes "volume was *reduced*" and still says the claim "radioiodine *increases* volume" is SUPPORTED. It finds the evidence but doesn't reason about its direction.

**Why choose checkpoints by macro-F1, not dev loss?** The loss is lowest at epoch 2, but accuracy is best at epoch 3. The loss averages about 60 answer tokens, mostly the easy copied quote, so the one verdict token barely moves it.

**Lesson about the metric.** Our "verbatim quote" check first failed 29–36% of the *expert* answers, because experts join sentences that aren't next to each other. It now checks each sentence separately. Validate a metric on gold data before trusting it.

## Step 4: QLoRA (4-bit base)

**What.** The same SFT on Qwen3-1.7B, with the frozen base stored in 4-bit NF4.

**How.**
- **NF4 ("normal float 4")** uses 16 levels placed at the quantiles of a normal distribution, which matches how trained weights are distributed. Each block of weights is unpacked to bf16 just for its matrix multiply.
- Gradients still flow *through* the 4-bit weights into the fp32 LoRA matrices.
- No new code was needed: our `LoRALinear` wraps the 4-bit layer like any linear layer.

**Why not bf16 1.7B?** We tried. The weights alone are 4.1 GB, and with about 1.1 GB of the 6 GB GPU taken by the display, every step spilled into system memory (projected 8 hours). With NF4, the weights are about 1.2 GB, the peak is 5.05 GB, and the run took 107 minutes.

**Result.** Dev accuracy **0.720**, macro-F1 **0.710** (the 4B zero-shot model scores 0.708), CONTRADICT F1 0.615 (the 0.6B SFT model reached 0.378). The larger model can learn the *direction* of a finding.

**An interesting dynamic.** For the whole first epoch, both models answered NOT ENOUGH INFO to almost everything (below the majority-class baseline), then jumped up within half an epoch. "EVIDENCE: none" is the cheapest pattern to learn (short and always the same), so it's learned first. **A run stopped after epoch 1 would have looked like a failure.**

**Why not the 4B model with QLoRA?** It would take about 9 hours on this GPU. 1.7B shows the method works, and it already matches 4B zero-shot.

## Step 5: DPO (Direct Preference Optimization) from scratch

**What.** `dpo.py` teaches the SFT model to prefer a right answer over its *own* wrong answer for the same claim. `test_dpo.py` checks it against TRL.

**How.**
1. **Make pairs.** Sample 4 answers per training claim from the SFT model. A wrong one becomes *rejected*. A right one, or the expert answer if all 4 were wrong, becomes *chosen*. That gave 388 pairs.
2. **The loss:**
   ```
   loss = -log sigmoid( β · [ (log π(chosen) − log ref(chosen)) − (log π(rejected) − log ref(rejected)) ] )
   ```
   - π is the model being trained; ref is a frozen copy of the starting (SFT) model.
   - The loss grows the *gap* between chosen and rejected, measured relative to where the model started. β and ref stop it from drifting far from the SFT model.
   - Mathematically, it's the exact solution of "maximise reward − β·KL(π‖ref)", so no reward model and no RL loop are needed.
3. **The reference's log-probabilities never change,** so they're computed once at the start instead of keeping a second model in memory.

**Verified against TRL:** same token ids, log-probabilities (−5.02641 vs. −5.02642), rewards and loss. We found one TRL convention along the way: for a model that already has an adapter, TRL's reference is that starting adapter, which is the correct DPO setup and what we do too.

**Result.** CONTRADICT F1 0.378 → 0.615 on dev, the targeted fix worked. But NOT ENOUGH INFO collapsed from 0.833 to 0.407.

**Why it went wrong.** Only 23 of the 388 pairs were NOT ENOUGH INFO claims, and almost every chosen answer quoted a finding. So DPO learned "quote something and commit" and forgot "EVIDENCE: none". **Preference data teaches its own distribution; whatever isn't in the pairs isn't protected.** The failure replicated on test.

**Why not use DPO with an off-the-shelf preference dataset?** Generic chat preferences ("helpful, harmless") say nothing about scientific verdicts. Pairs from the model's own mistakes target exactly its errors.

**Why not skip straight to RL?** DPO is simpler, cheaper and very widely used (Llama, Zephyr), and seeing where it fails is what motivates GRPO.

**Engineering lesson.** On this Windows laptop, PyTorch never reports "out of memory". The driver quietly lends system RAM, and training slows about 10x. The fixes:
- Cap PyTorch's memory (`set_per_process_memory_fraction`), so at the limit it frees its cache and retries.
- Empty the cache every step.
- Skip the rare example that really doesn't fit.
- Never generate text inside a training process on 6 GB; save checkpoints and evaluate them in a fresh process.

## Step 6: GRPO (Group Relative Policy Optimization) from scratch

**What.** `grpo.py`: reinforcement learning where the reward is simply *"was the verdict right?"* (1 or 0). This is the method behind DeepSeek-R1.

**How.**
1. For each claim, sample a **group** of 4 answers from the current model.
2. Reward each one: 1 if its verdict matches the gold label, else 0.
3. **Advantage** = (reward − group mean) / group std. An answer is "good" only compared with the model's other attempts at the *same* claim. This group comparison replaces the separately trained value network that PPO needs, which is why GRPO is cheap.
4. **Loss** = −Σ advantage × log π(answer). This raises the probability of better-than-average answers and lowers the rest.

If all 4 answers get the same reward, every advantage is 0 and there's nothing to learn. So we train only on the 388 claims the SFT model sometimes gets wrong.

**Result (dev).**
- 0.690 → **0.770 accuracy**, the best dev score of the project.
- CONTRADICT went from 7 to 19 of 26.
- NOT ENOUGH INFO stayed intact (F1 0.806).
- Along the way it got *worse* first (step 16: 0.580), then recovered and passed SFT. Judge RL by its end, not its first checkpoint.

**Why GRPO did what DPO couldn't.** DPO learns from a fixed set of pairs built once, with whatever imbalance they have. GRPO keeps sampling from the *current* model and rewards every class the same way, so it keeps finding and fixing its current mistakes.

**Why not PPO?** It needs a value network as large as the policy (no room on 6 GB) and has many more hyperparameters.

**Why not a learned reward model?** Here the right answer is *checkable*. A verifiable reward can't be fooled the way a learned reward model can ("reward hacking").

**Simplifications, each standard in recent work:**
- **One gradient step per batch of samples.** That makes PPO's probability-ratio clipping a no-op, so the loss is REINFORCE with a group baseline.
- **No KL penalty to the reference** (as in DAPO and Dr. GRPO); drift is watched on dev instead.

## Step 7: Final test evaluation

**What.** Each selected model was run once on the 300 test claims Project 2 used, with paired significance tests against Project 2's best system (Qwen3-4B, 0.747).

**Results.**
- **Fine-tuning works:** 0.6B 0.400 → 0.640.
- **1.7B QLoRA 0.703 is statistically indistinguishable from Project 2's 4B model** (p = 0.21) at 2.3x fewer parameters.
- **Every fine-tuned model quotes real evidence 97–98% of the time.**
- **The evidence-first prompt alone *hurts* an untrained model.** The 4B model drops to 0.700 with it (0.747 with Project 2's prompt), and only 33% of its quotes are real. With the prompt held equal, 1.7B QLoRA ties the 4B model (0.703 vs. 0.700), so the format pays off only once a model is trained on it.
- **Project 2's 4B system is still the most accurate overall,** mainly on contradictions. Recognising that an on-topic abstract *disagrees* with a claim remains the hardest part for small models.

**The most important lesson: dev overestimated every model.**
- GRPO dropped from 0.770 on dev to 0.640 on test, and its gain over SFT on test is not significant (p = 0.71).
- With 100 dev claims the uncertainty is about ±0.09, and picking the best of several checkpoints selects the one with the luckiest noise (the "winner's curse").
- That's exactly why a test set is held out and touched once. Without it, this project would have reported 0.770.

**Why not report the dev numbers?** They were used to *choose* models, so they're biased upward. Only numbers from data never used for any decision are honest estimates.

## Step 8: Demo

**What.** `app.py` combines Project 2's retrieval (BM25 + bge-base hybrid, top 3) with the 1.7B QLoRA model. The answer streams in; the quoted evidence sentence is **highlighted inside the abstract it came from**, so a reader can verify the verdict in one glance.

**Why the 1.7B model?** It's the best fine-tuned model on test. Choosing a demo model after the test run is fine, because no reported number depends on that choice.

---

## What to remember

1. **Start from what failed before.** Project 2 showed the errors were in *reasoning* (conclusions), not retrieval or invented facts. That is what fine-tuning can fix.
2. **Write it from scratch, then match the library exactly** (PEFT logits, TRL log-probs). That's how you know you understand it, and how the end-of-turn and TRL-reference details were found.
3. **SFT teaches format and the easy classes; preference and RL methods target specific mistakes.** But DPO only fixes what its pairs contain, while GRPO, with a checkable reward, keeps correcting the current model.
4. **Memory is the constraint on 6 GB:** LoRA (1.7% of parameters), answer-only logits (half the memory), QLoRA (4-bit base), and on Windows, an explicit memory cap.
5. **A small dev set lies a little; a winner picked on it lies more.** Hold out a test set and use it once.
