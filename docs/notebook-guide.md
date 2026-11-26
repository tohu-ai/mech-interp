# Notebook Guide — Understanding what you're running

This is the companion manual for `notebooks/01-gpt2-sandbox.ipynb`. The notebook itself is the playground; this document explains **what each section is doing, what to look for in the output, and what knobs are worth turning**. Read it in three passes:

1. **Before you start** — the *Prerequisites* and *Mental model* sections (15 min).
2. **Alongside the notebook** — the *Section-by-section walkthrough* (1–2 hours, with the notebook open).
3. **After you've run it once** — the *Experiments to try* section, then the references.

If something is confusing, the *Glossary* and *Troubleshooting* sections at the bottom are skimmable.

---

## Table of contents

- [Prerequisites](#prerequisites)
- [Suggested reading order](#suggested-reading-order)
- [Mental model — the five concepts the notebook traffics in](#mental-model)
- [Section-by-section walkthrough](#section-by-section-walkthrough)
  - [1. Setup](#1-setup)
  - [2. Model loading](#2-model-loading)
  - [3. Tokenization playground](#3-tokenization-playground)
  - [4. Forward pass with caching](#4-forward-pass-with-caching)
  - [5. Attention visualisation](#5-attention-visualisation)
  - [6. Activation inspection](#6-activation-inspection)
  - [7. Ablation scaffold](#7-ablation-scaffold)
  - [8. Induction heads](#8-induction-heads)
- [Experiments to try](#experiments-to-try)
- [Glossary](#glossary)
- [Troubleshooting](#troubleshooting)
- [References](#references)

---

## Prerequisites

You don't need to be a transformer expert, but the notebook will land much harder if these ideas are already familiar. If any feel shaky, see the *Suggested reading* below.

| Concept | What you should know |
|---|---|
| **Transformer architecture** | A stack of *blocks*; each block has *multi-head self-attention* followed by an *MLP*; both write into a shared *residual stream* via skip connections. |
| **Attention** | For each destination token, queries (Q) compare against keys (K) of all earlier tokens (causal mask), producing a probability distribution — the **attention pattern**. The output is a weighted sum of value (V) vectors. |
| **Tokenization (BPE)** | Text is split into sub-word tokens by byte-pair encoding. Leading whitespace is part of the token; rare words split into pieces. |
| **PyTorch tensors** | Indexing, slicing, `.shape`, `.cpu()`, `.detach()`. No autograd needed — the notebook only does inference. |
| **Jupyter** | Run cells with `Shift+Enter`. Variables persist across cells in execution order. |

You do **not** need to know:

- Backpropagation or training loops (we never train anything).
- CUDA or distributed compute (single CPU is the default and is fine).
- The math of softmax/layernorm beyond "they're standard".

---

## Suggested reading order

Pick at least one item from each tier before going deep on the notebook.

**Tier 0 — transformer basics (skip if comfortable):**
- 3Blue1Brown — *Attention in transformers, visually explained* (~25 min YouTube). The clearest visual intro.
- Jay Alammar — *The Illustrated Transformer*. The canonical non-mathy explainer.

**Tier 1 — mech interp orientation (read at least one):**
- Neel Nanda — [*A Comprehensive Mechanistic Interpretability Explainer & Glossary*](https://www.neelnanda.io/mechanistic-interpretability/glossary). Skim the glossary; bookmark it.
- Neel Nanda — [*Concrete Steps to Get Started in Mechanistic Interpretability*](https://www.neelnanda.io/mechanistic-interpretability/getting-started). Tells you what to read in what order.

**Tier 2 — the foundational papers (read after the notebook makes sense):**
- Elhage et al. (2021) — [*A Mathematical Framework for Transformer Circuits*](https://transformer-circuits.pub/2021/framework/index.html). The QK/OV decomposition, virtual attention heads. **Read this once you've completed section 5.**
- Olsson et al. (2022) — [*In-context Learning and Induction Heads*](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html). Background for section 8 — read it after running the induction-head detection.
- Wang et al. (2022) — [*Interpretability in the Wild: a Circuit for Indirect Object Identification*](https://arxiv.org/abs/2211.00593). Where section 7's prompt and its name-mover heads come from. The full IOI circuit is an optional follow-up, not part of this path; the next notebook is `02-qwen3-reading.ipynb` (see `docs/roadmap.md`).

**Tier 3 — tooling docs (skim once, then keep open):**
- [TransformerLens documentation](https://transformerlensorg.github.io/TransformerLens/) — especially the `HookedTransformer` and `ActivationCache` API pages.
- [TransformerLens demo notebook](https://github.com/TransformerLensOrg/TransformerLens/blob/main/demos/Main_Demo.ipynb) — broader feature tour than this sandbox.

---

## Mental model

Five concepts cover ~90% of what you'll see. Hold these in your head:

### 1. The residual stream is a highway

Every block reads from a shared per-position vector (the residual stream, dimension `d_model = 768` for GPT-2 small) and writes back to it via *additive* skip connections. Heads and MLPs don't replace the stream — they *add* their output to it.

Implication: the residual stream at layer L is the *sum of contributions* from every component at every earlier layer (plus the embedding). You can decompose it.

### 2. Components communicate by writing/reading the residual stream

An attention head in layer 5 may write a feature into the residual stream that an MLP in layer 6 reads. A **circuit** is a chain of components whose write/read interactions implement an interpretable algorithm.

### 3. The attention pattern is *what* a head looked at; the OV is *what* it copied

For each head, two things happen:
- **QK circuit** — produces the attention pattern `[dst_pos, src_pos]`. Tells you *where* the head attends.
- **OV circuit** — moves information from source to destination via the value vector and output projection. Tells you *what* it copies.

This notebook focuses on QK (attention patterns); OV decomposition is the natural next step.

### 4. The cache is your microscope

`model.run_with_cache(tokens)` runs a forward pass and stores every named intermediate activation in an `ActivationCache` dict. You index it like `cache["pattern", 5]` (attention pattern at layer 5) or `cache["resid_post", 11]` (residual stream after layer 11). **Everything in this notebook downstream of section 4 is just creative slicing of the cache.**

### 5. Causal interventions confirm what correlation suggests

Visualising attention patterns gives you *hypotheses* ("this head looks like a previous-token head"). You confirm them with *interventions*: zero out the head and check whether the model's prediction degrades on a task that you think requires that head. The standard metric is **logit difference** — `logit[answer] - logit[distractor]` at the relevant position.

---

## Section-by-section walkthrough

### 1. Setup

**What it does:** imports, sets RNG seeds, picks a device, loads `.env` for HuggingFace tokens.

**What to look at:** the printed device. On Apple Silicon you should see `Using device: cpu`. MPS is intentionally disabled by the `USE_MPS = False` flag because PyTorch 2.x's MPS backend has known silent numerical bugs ([TransformerLens #1178](https://github.com/TransformerLensOrg/TransformerLens/issues/1178)) that corrupt the small differences in attention/logits we measure. CPU is fast enough for GPT-2 small.

**Knobs:**
- `SEED` — change to get different random tokens in section 8.
- `USE_MPS = True` — opt in to MPS only if you've sanity-checked your specific operations.
- `.env` file with `HF_TOKEN=hf_xxx` — only needed if you swap to a gated model.

---

### 2. Model loading

**What it does:** downloads GPT-2 small (~500MB, cached after first run), wraps it in `HookedTransformer` so every component is individually addressable, prints the config.

**What to look at — and *internalise these numbers*:**

| Field | GPT-2 small | What it means |
|---|---|---|
| `n_layers` | 12 | Number of transformer blocks |
| `n_heads` | 12 | Attention heads per layer (so 144 heads total) |
| `d_model` | 768 | Width of the residual stream |
| `d_head` | 64 | Per-head Q/K/V dimension (`d_model = n_heads * d_head`) |
| `d_mlp` | 3072 | Width of the MLP hidden layer (4× d_model — standard) |
| `d_vocab` | 50257 | Number of distinct tokens the model knows |
| `n_ctx` | 1024 | Maximum sequence length |

When indexing the cache later, the shapes will reference these — so a quick mental conversion of "what's `d_head` again?" saves time.

**Knob:** `MODEL_NAME` is the *only* place you select a model. Try `"gpt2-medium"`, `"gpt2-large"`, `"pythia-160m"`, or any other [TransformerLens-supported model](https://transformerlensorg.github.io/TransformerLens/generated/model_properties_table.html). The rest of the notebook reads `model.cfg` so it auto-adapts.

---

### 3. Tokenization playground

**What it does:** runs a sample sentence through the BPE tokenizer; prints token IDs alongside their string form.

**What to look at:**
- The leading-space convention: `" the"` and `"the"` are *different tokens* (`262` vs `1169` in GPT-2; capitalised `"The"` is a third, `464`). This trips people up constantly — when you compute logit diffs in section 7, the answer string almost always needs a leading space.
- A "BOS" (`<|endoftext|>`, id 50256) is prepended automatically. Position 0 is BOS, not the first content word.
- Rare or compound words split: `"interpretability"` becomes multiple sub-tokens.

**Try this:** swap `sample_text` to a sentence with a typo, an emoji, or a number — see how the tokenizer handles each. Tokenization is the foundation; you'll regret skipping the intuition.

---

### 4. Forward pass with caching

**What it does:** `logits, cache = model.run_with_cache(tokens, return_type="logits")`. Runs the model once; records every named activation; returns a dict-like cache.

**What to look at:** the printed list of cache keys. You'll see roughly 200+ entries. The ones you'll touch most:

```python
cache["resid_pre",  L]  # residual stream BEFORE layer L  -> [batch, pos, d_model]
cache["resid_mid",  L]  # after attention, before MLP     -> [batch, pos, d_model]
cache["resid_post", L]  # after layer L (= resid_pre L+1) -> [batch, pos, d_model]
cache["pattern",    L]  # attention pattern               -> [batch, head, dst, src]
cache["z",          L]  # per-head attention output       -> [batch, pos, head, d_head]
cache["q",          L]  # queries                         -> [batch, pos, head, d_head]
cache["k",          L]  # keys                            -> [batch, pos, head, d_head]
cache["v",          L]  # values                          -> [batch, pos, head, d_head]
cache["mlp_out",    L]  # MLP output                      -> [batch, pos, d_model]
cache["pre",        L]  # MLP pre-activation neurons      -> [batch, pos, d_mlp]
cache["post",       L]  # MLP post-activation neurons     -> [batch, pos, d_mlp]
```

The string-tuple syntax `cache["pattern", 5]` is shorthand for `cache["blocks.5.attn.hook_pattern"]` — both work.

**Mental check:** can you predict, without running it, the shape of `cache["pattern", 0]` for our 13-token input on a fresh forward pass? *(Answer: `[1, 12, 13, 13]` — batch, heads, dst, src.)*

---

### 5. Attention visualisation

**What it does:** renders all 12 heads of one layer as an interactive grid using `circuitsvis`. Click a head to see its full attention pattern.

**What to look for — three classic head archetypes you can spot by eye:**

1. **Previous-token heads** — almost all attention mass on the immediately preceding token (a thin diagonal one step below the main diagonal). These are the building blocks of the induction circuit. In GPT-2 small the clearest one is **L4H11** (previous-token score 1.00); no layer-0 head is one. The notebook computes this score for every head, next to the picture.
2. **BOS heads** — most attention mass goes to position 0 (the BOS token). These are typically *no-op* heads doing very little — attending to BOS is a way to stay quiet.
3. **Current-token heads** — attention concentrated on the diagonal (each position attends to itself). Often correspond to copy or refinement operations.

**Knob:** `LAYER_TO_VIEW`. Compare layer 0 (several current-token heads, such as L0H1, and some broad ones) with layer 5 (much of the attention parked on BOS, plus the first induction heads) and layer 11. Watching how patterns sharpen with depth is one of the most informative things you'll see.

---

### 6. Activation inspection

**What it does:** picks a layer and position; prints norms of the residual stream before/after the block, the MLP output, and the top-5 firing MLP neurons. Then plots the histogram of all `d_mlp = 3072` neuron activations.

**What to look for:**
- **Residual stream norm grows with depth.** Each block adds its output to the stream. Adding a vector *can* shrink a norm, so this is an empirical fact, not a rule: in practice the contributions mostly don't cancel, and by layer 11 the `resid_post` norm is much larger than at layer 0.
- **MLP activations are sparse.** Most of the 3072 neurons are zero or near-zero at any position; a small handful spike. This sparsity is what makes individual neurons sometimes interpretable (neuron N "fires on French past-tense verbs", etc.).

**Knobs:** `LAYER` and `POS`. Try the same `POS` across all 12 layers and watch the residual norm climb.

---

### 7. Ablation scaffold

**What it does:** the canonical mech interp move — *causal intervention*.

1. Run the model on a prompt where the next token is obvious from context (the "Mary/John" prompt is borrowed from the IOI paper), in **both name orders** (`When Mary and John … John gave a drink to` → ` Mary`, and the swapped version → ` John`).
2. Compute the *clean* logit difference, `logit[answer] - logit[distractor]` at the final position, averaged over the two orders. Averaging cancels any preference the model has for one name over the other. It should be strongly positive.
3. Re-run the model with one specific attention head's output zeroed out (a forward hook on `get_act_name("z", L)`, i.e. `blocks.{L}.attn.hook_z`). Compute the new logit diff.
4. The *change* in logit diff tells you how causally important that head was for this prediction.

**What to look for:**
- Most heads, if you ablate them individually, barely move the logit diff. The model is redundant.
- Even heads that *are* known to matter may not, one at a time. The notebook ablates L9H9, one of the IOI paper's *name mover* heads (with L9H6 and L10H0), and the logit diff goes **up** slightly (+0.08), an ordinary-sized change on this prompt (rank 92 of 144). One explanation the IOI paper offers is *self-repair*: other heads, the *backup name movers*, take over when a name mover is removed (Wang et al. 2022; McGrath et al. 2023, [*The Hydra Effect*](https://arxiv.org/abs/2307.15771)). The notebook doesn't test that; experiment 1 starts to. Lesson: a small effect from a single ablation does not mean a component is unimportant.

**The control: every head.** A single Δ can't be judged alone. The notebook then ablates all 144 heads one at a time and plots the Δ of each as a heatmap, then prints the median |Δ| and the largest drops, and where L9H9 ranks. That's the first control of the path: the same intervention on components you have no hypothesis about. From notebook 02 on, every result comes with one.

**Knobs:**
- `prompt`, `answer`, `distractor` — try your own.
- `ABLATE_LAYER`, `ABLATE_HEAD` — the head reported first; the sweep covers the rest.
- The hook function — for **mean ablation**, replace the head's output with its average over a *reference set* of similar prompts, rather than with zero. Averaging over the current batch does nothing here: the batch is one prompt, so its mean is itself. Build a reference set (e.g. the same template with different names), take `ref_cache["z", L][:, :, head_idx, :].mean(dim=(0, 1))` from it, and write that into `z[:, :, head_idx, :]` in the hook. Mean ablation keeps the activation on-distribution, which zero ablation does not.

**Why logit diff and not just logit?** The model's overall confidence is noisy. The *difference* between two specific tokens (answer vs distractor) is the cleanest signal of "does the model know X is the answer here". This is the standard mech interp metric — you'll see it everywhere.

---

### 8. Induction heads

This section is the centrepiece. **Read [*In-context Learning and Induction Heads*](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html) if you want the full story** — the short version is below.

**The phenomenon.** When a transformer sees the pattern `... A B ... A`, an *induction head* attends from the second `A` back to the position right after the first `A` (i.e. `B`'s position) and copies `B` forward. The model then predicts `B` again. This is the simplest form of in-context learning, and it emerges abruptly during training in a "phase transition".

**The detection trick.** We construct an artificial worst-case input: a sequence of 50 random tokens, then the same 50 tokens repeated. In the second half, the only way to predict each token is via induction (random tokens have no other statistical structure). So the attention pattern of any induction head will show a **diagonal stripe** offset by `-(N-1)` from the main diagonal — every position `N + 1 + i` attending back to position `1 + i + 1`.

**The induction score.** The mean attention weight along that stripe, per head:

```python
stripe = pattern.diagonal(offset=1 - SEQ_LEN, dim1=-2, dim2=-1)[..., -SEQ_LEN:]  # the stripe, repeated half only
score = stripe.mean(dim=(0, -1))                                                 # mean over batch and positions
```

The diagonal at that offset also has two entries in the first half (one on the BOS token), which aren't induction positions; `[..., -SEQ_LEN:]` drops them. The notebook wraps this in one function, `induction_score(cache)`, and runs the same function on the result and on the control.

The strongest heads score about 0.8–0.9; a second group sits around 0.3–0.5; most heads are near 0.

**What to look for in the heatmap:**
- The strongest cells are in **layers 5–7** of GPT-2 small: L5H5, L5H1, L6H9, L7H10 and L7H2 all score around 0.8–0.9. (Scores shift slightly with `SEED`/`BATCH`.)
- A second, weaker group (about 0.3–0.5): L5H0 and heads in **layers 8–11**, including L9H6, L9H9 and L10H0, the IOI name movers from section 7. Heads that copy earlier tokens score on this test too, so a score above the threshold says "attends like an induction head here", not "is an induction head".
- Most of the 144 heads are dark. A head is listed when its score beats its control score by more than `THRESHOLD = 0.3`: 15 heads, with 5 more within 0.05 of the cut, so the exact count depends on the threshold.

**The control: a sequence with nothing to copy.** The notebook computes the same score on `2 * SEQ_LEN` random tokens with **no repeat**, and plots the two score matrices side by side on one colour scale. With nothing to copy, an induction head has no reason to attend along the stripe, so a head that scores high on both is attending by distance, not doing induction. The candidate list uses the control directly (score minus control score) and prints both. No head scores above about 0.01 on the control.

**What to look for in the attention viz of the top layer:**
- The diagonal stripe should be visually unmistakable in the candidate heads.
- Other heads in the same layer don't show it — this is per-head, not per-layer.

**Knobs:**
- `SEQ_LEN` — larger means a more demanding test but slower.
- `BATCH` — average over more sequences for a smoother score.
- `THRESHOLD` — tune if you get zero candidates or way too many.

**Where this goes.** This section only *looks*: a high score says a head attends like an induction head. Notebook 04 (`notebooks/04-qwen3-in-context.ipynb`) tests the paper's claim that these heads *cause* in-context learning: it watches them form during training, knocks them out against random heads, and checks whether they also do an abstract task.

---

## Experiments to try

Pick one or two; each takes ~20 minutes.

1. **Ablate the name movers together.** Section 7's sweep ablates heads one at a time, and the known name movers (L9H6, L9H9, L10H0) don't stand out on their own. If self-repair is the reason, removing them together should hurt far more than the sum of their single effects. Pass all three hooks to one `run_with_hooks` call and compare the logit diff with the single-head sweep. Then add the strongest drops from the sweep. How many heads do you have to remove before the model prefers `" John"`?

2. **Mean ablation vs zero ablation.** Compare the two: zero ablation says "what if this head produced *nothing*"; mean ablation says "what if this head produced its *average* output". Mean ablation tends to be the more interpretable metric. Implement both, plot side-by-side.

3. **Real text vs random tokens.** Run section 5's attention viz on (a) the random-token sequence from section 8, then (b) a normal English sentence. Pick a known induction head — does it still show the off-diagonal stripe on real text? Why or why not?

4. **Different prompt for the IOI scaffold.** Try `"After Sarah handed Tom the keys, Sarah said goodbye to"` with `answer=" Tom"`, `distractor=" Sarah"`. Does the same head matter?

5. **Swap the model.** Set `MODEL_NAME = "gpt2-medium"` (24 layers, 16 heads) or `"pythia-160m"`. Re-run the induction-head detection. Where do induction heads live in the larger / different model? How clean is the stripe?

6. **Watch the residual stream grow.** Loop over all 12 layers; record `cache["resid_post", L][0, -1].norm()` (norm at the final position); plot the trajectory. The shape tells you a story about how information accumulates.

7. **Project residuals to vocab (mini-logit-lens).** Compute `model.unembed(model.ln_final(cache["resid_post", L]))` for each layer — this is the model's "best guess at the next token if I stopped at layer L". Print the top-5 tokens at each layer for the IOI prompt. Watch the answer climb the rankings.

---

## Glossary

| Term | Definition |
|---|---|
| **Activation** | Any intermediate tensor produced during a forward pass. Captured by `ActivationCache`. |
| **Activation patching** | A causal intervention: take an activation from one forward pass and *paste* it into a different forward pass. Isolates which activation causes a behavior change. |
| **Ablation** | Disable a component (zero, mean, or resample its output) and observe the effect. |
| **Attention head** | One of `n_heads` parallel sub-units inside a transformer's attention block. Each has its own Q, K, V, O matrices. |
| **Attention pattern** | The post-softmax `[dst_pos, src_pos]` matrix; rows sum to 1. *Where* a head looked. |
| **BOS** | Beginning-of-sequence token. GPT-2 reuses `<|endoftext|>` (id 50256) as BOS. Always at position 0 by default in TransformerLens. |
| **Causal mask** | Constraint that token at position `t` can only attend to positions `0..t`. Standard for autoregressive LMs. |
| **Circuit** | A small subgraph of components (heads + MLPs) that jointly implement an interpretable algorithm. |
| **d_model** | Width of the residual stream. 768 for GPT-2 small. |
| **d_head** | Per-head Q/K/V dimension. `d_model / n_heads = 64` for GPT-2 small. |
| **d_mlp** | MLP hidden-layer width. Usually `4 * d_model`. |
| **Hook** | A callback attached to a named activation. TransformerLens lets you read or *modify* activations during the forward pass via `model.run_with_hooks`. |
| **HookedTransformer** | TransformerLens's wrapper around standard transformer architectures; exposes hooks at every named site. |
| **Induction head** | A head implementing the `... A B ... A → B` copy pattern. The "hello world" of mech interp. |
| **Logit difference** | `logit[answer] - logit[distractor]` at a chosen position. The standard scalar metric for "does the model know the answer here". |
| **Logit lens** | Project an intermediate residual stream through the unembedding to see "what the model would predict if it stopped at this layer". |
| **MLP** | The feed-forward sub-block. `Linear → GeLU → Linear`. Operates per-position; mixes residual-stream features. |
| **Neuron** | A single dimension of the MLP's hidden layer (so `d_mlp` neurons per layer). Sometimes individually interpretable. |
| **OV circuit** | The `O @ V` part of an attention head — *what* gets moved from source to dest, conditional on attention. |
| **Path patching** | More surgical than activation patching — patches the contribution along *one specific edge* between two components. |
| **Previous-token head** | A head whose attention is concentrated on the immediately preceding token. Building block of induction. |
| **QK circuit** | The `Q @ K^T` part of an attention head — produces the attention pattern. *Where* a head looks. |
| **Residual stream** | The per-position vector (dimension `d_model`) that every component reads from and writes to additively. |
| **Run with cache** | `model.run_with_cache(tokens)` — forward pass that records every named activation. |
| **Run with hooks** | `model.run_with_hooks(tokens, fwd_hooks=[...])` — forward pass with intervention callbacks. |
| **z** | Per-head attention output post-softmax, pre-O-projection. Shape `[batch, pos, head, d_head]`. The cleanest place to ablate a single head. |

---

## Troubleshooting

**`MPS backend may produce silently incorrect results` warning.**
Expected on Apple Silicon. The Setup cell guards against this with `USE_MPS = False` — you should be on CPU. If you see the warning, you flipped the flag; flip it back.

**`IProgress not found` (tqdm warning) on first import.**
Install `ipywidgets`: `uv add ipywidgets`. Restart kernel. (Already added; only happens if you regenerated the env.)

**`TypeError: attention_patterns() got an unexpected keyword argument 'attention_head_names'`.**
You're on circuitsvis ≥1.43, which deprecated `attention_patterns` in favour of `attention_heads`. The notebook uses `attention_heads` already; if you see this, you're running an old cell — restart the kernel and re-run from the top, or `File → Revert Notebook to Saved` in JupyterLab.

**Notebook shows old cells after I edited it on disk.**
JupyterLab keeps an in-memory copy that wins when it saves. To pick up disk changes: **File → Revert Notebook to Saved**, or close the tab and reopen. To avoid races, close the tab before editing the `.ipynb` file from outside Lab.

**Visualisation cell renders blank.**
Almost always because the tensor is on a non-CPU device. Add `.cpu()` after the cache slice. The notebook does this defensively, but if you write a new viz cell, remember.

**Server log spam: `404 GET /api/contents/.venv/...`.**
Cosmetic noise from JupyterLab trying to make `.venv` paths in tracebacks clickable, then 404-ing because Lab refuses to serve hidden files. Ignore. Goes away once your tracebacks no longer mention `.venv` paths (i.e. once errors and warnings stop firing).

**Model download slow / fails.**
First run downloads ~500MB of weights to `~/.cache/huggingface/`. Subsequent loads are instant. If a corporate proxy blocks HuggingFace, set `HF_ENDPOINT` or use an `HF_HUB_OFFLINE=1` cached install.

**Out of memory (only on larger models).**
GPT-2 small is fine on any machine. If you swap `MODEL_NAME` to `gpt2-large` or bigger and OOM, lower `BATCH` in section 8, or cache only what you need: `model.run_with_cache(tokens, names_filter=lambda name: name.endswith("hook_pattern"))` keeps the attention patterns and skips the other ~200 activations.

---

## References

**Tooling docs**
- [TransformerLens documentation](https://transformerlensorg.github.io/TransformerLens/)
- [TransformerLens main demo notebook](https://github.com/TransformerLensOrg/TransformerLens/blob/main/demos/Main_Demo.ipynb)
- [`circuitsvis` API](https://github.com/TransformerLensOrg/CircuitsVis) — attention visualisation widgets
- [`uv` documentation](https://docs.astral.sh/uv/) — the package manager this project uses

**Foundational explainers**
- Neel Nanda — [*Mech interp glossary*](https://www.neelnanda.io/mechanistic-interpretability/glossary)
- Neel Nanda — [*Concrete steps to get started*](https://www.neelnanda.io/mechanistic-interpretability/getting-started)
- Neel Nanda — [*200 concrete open problems in mechanistic interpretability*](https://www.alignmentforum.org/s/yivyHaCAmMJ3CqSyj)
- Jay Alammar — [*The Illustrated Transformer*](https://jalammar.github.io/illustrated-transformer/)
- 3Blue1Brown — [*Attention in transformers, visually explained*](https://www.youtube.com/watch?v=eMlx5fFNoYc)

**Foundational papers**
- Elhage et al. (2021) — [*A Mathematical Framework for Transformer Circuits*](https://transformer-circuits.pub/2021/framework/index.html)
- Olsson et al. (2022) — [*In-context Learning and Induction Heads*](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html)
- Wang et al. (2022) — [*Interpretability in the Wild: a Circuit for Indirect Object Identification*](https://arxiv.org/abs/2211.00593)
- Conmy et al. (2023) — [*Towards Automated Circuit Discovery for Mechanistic Interpretability*](https://arxiv.org/abs/2304.14997)
- nostalgebraist (2020) — [*Interpreting GPT: the Logit Lens*](https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens)

**Communities**
- [Open Source Mechanistic Interpretability Slack](https://join.slack.com/t/opensourcemechanistic/shared_invite/zt-1qosyh8g3-9bF3gamhLNJiqCL_QqLFrA)
- [LessWrong — Mechanistic Interpretability tag](https://www.lesswrong.com/tag/mechanistic-interpretability)
- [Alignment Forum — Interpretability tag](https://www.alignmentforum.org/tag/interpretability)
