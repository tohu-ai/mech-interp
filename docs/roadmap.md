# Roadmap — notebooks 02 onward

Where this sandbox goes after `01-gpt2-sandbox.ipynb`, and why in this order.

Written 2026-10-28. The field moves fast; re-check the *State of the field* section before starting a notebook that leans on it.

---

## State of the field (late 2026), in five lines

1. **The working norm is "a probe or a picture is a hypothesis; an intervention against a baseline is evidence."** 2026 has a growing share of negative and bounded results: neurons and circuits that fail intervention tests, probes that learn task format instead of computation, point estimates without error bars ([TrustNLP retrospective](https://arxiv.org/pdf/2608.11171), [variance analysis](https://arxiv.org/pdf/2510.00845)).
2. **Reading:** linear probes are the strong, cheap baseline again. Sparse autoencoders are a *discovery* tool, not the default: DeepMind deprioritised them after dense probes beat SAE probes on downstream tasks ([GDM](https://deepmindsafetyresearch.medium.com/negative-results-for-sparse-autoencoders-on-downstream-tasks-and-deprioritising-sae-research-6cadcfc125b9), [Peng et al.](https://arxiv.org/html/2506.23845v1)). Transcoders often replace SAEs ([Paulo et al.](https://arxiv.org/pdf/2501.18823)); crosscoders are used to diff a model before and after fine-tuning ([Delta-Crosscoder](https://arxiv.org/pdf/2603.04426)).
3. **Circuits:** attribution graphs over cross-layer transcoders ([methods](https://transformer-circuits.pub/2025/attribution-graphs/methods.html), [biology](https://transformer-circuits.pub/2025/attribution-graphs/biology.html)) are the headline method, open-sourced as `circuit-tracer` with a Neuronpedia front end, which supports **Qwen3-4B** ([Neuronpedia](https://www.neuronpedia.org/blog/circuit-tracer)).
4. **Steering:** still mean-difference vectors added to the residual stream (ActAdd, CAA). Persona vectors are the 2025–26 headline ([Chen et al.](https://arxiv.org/abs/2507.21509)); they form within the first 0.22% of pretraining ([2026](https://arxiv.org/html/2605.13329v1)). The sobering side: prompting often beats steering ([AxBench](https://arxiv.org/abs/2501.17148)), a working vector is not unique, so orthogonal ones can do nearly as well ([2026](https://arxiv.org/html/2602.06801v3)), and steering costs output quality ([2026](https://arxiv.org/abs/2604.07102)).
5. **Reasoning models:** whether the chain of thought reflects the computation ([Turpin et al.](https://arxiv.org/abs/2305.04388), [Lanham et al.](https://arxiv.org/abs/2307.13702)), which sentences of it matter ([Thought Anchors](https://arxiv.org/abs/2506.19143)), and directions for reasoning behaviours such as backtracking ([Venhoff et al.](https://arxiv.org/abs/2506.18167)). Qwen3 has thinking mode on and off in one model, which makes it a good subject.

---

## Model and tooling choices

| Choice | Decision | Why |
|---|---|---|
| Main family | **Qwen3** (0.6B local → 4B / 14B on the `interp` box) | Instruct behaviour GPT-2 lacks (refusal, chat, thinking mode); one model with thinking on/off. |
| Library | **TransformerLens 3.1** `HookedTransformer` | Already installed. `Qwen3ForCausalLM` is converted natively (`loading_from_pretrained.py`), and `Qwen/Qwen3-4B` is marked verified (2026-03-30) in its model registry. Same `run_with_cache` / `run_with_hooks` idioms as notebook 01. |
| Not yet | Qwen3.5 | Listed under `architecture_gaps.json` in TransformerLens 3.1: not supported. |
| Training dynamics (notebook 04) | Pythia-70m checkpoints ([Biderman et al.](https://arxiv.org/abs/2304.01373)) | 154 public checkpoints on one data order; Qwen3 publishes only the finished model. Loaded with `transformers` and passed to TransformerLens as `hf_model`, since TransformerLens 3.1 fails on checkpoint downloads without `HF_TOKEN`. |
| Circuits | `circuit-tracer` on Qwen3-4B | Pretrained transcoders exist for it; building our own is out of scope. |
| SAEs (notebook 06) | Gemma-2-2B + Gemma Scope ([Lieberum et al.](https://arxiv.org/abs/2408.05147)) via SAELens | The richest pretrained SAE suite; Qwen3 has nothing comparable that we've checked. |
| Big-model escape hatch | nnsight | If a model is too large for TransformerLens's conversion on the box. Not needed for anything planned. |

Every notebook must run end to end on **Qwen3-0.6B on the laptop (CPU)**, then scale by changing `MODEL_NAME` on the box. Thinking mode is the chat template's `enable_thinking=True/False`.

---

## The notebooks

### The arc

Each notebook answers the question the previous one leaves open:

| # | Step | Question it answers | Taught here (new skills) | Question it leaves open |
|---|---|---|---|---|
| 01 | Observe | What's inside a transformer, and how do I look? (GPT-2) | tokens; forward pass and the cache; hooks; attention patterns; zero ablation; logit difference; detect, don't hardcode; a first control (every other head; a sequence with nothing to copy) | Does any of this carry meaning I can read? |
| 02 | Read | What information can be decoded from each layer? | a modern architecture (RoPE, RMSNorm, grouped-query attention); the chat template; logit lens; PCA; linear probes; controls (shuffled labels, random-init model); held-out splits and error bars | Decodable isn't *used*: does the model rely on it? |
| 03 | Test cause | Does the model use what 02 read? Where is a behaviour decided, and is it one direction? | generating text and batching prompts with hooks; measuring behaviour in generated text; activation patching (clean vs corrupted runs); necessity vs sufficiency; difference-of-means directions; projection and directional ablation | Does this work beyond refusal? |
| 04 | Learn in context | Do induction heads cause in-context learning, in a small model and in Qwen3? | loss at every position and the in-context learning score; training checkpoints (Pythia); knocking out a set of heads against random sets of the same size; a task that can only be learned from the prompt | In-context learning is what a prompt does. Can we change behaviour directly instead, and does it beat asking? |
| 05 | Control | How far does steering go, and is it better than asking? | the push in units of the residual stream (and the first-token trap); steering strength against quality (a classifier for the behaviour, the steered model's loss on fixed unrelated text for damage); one pair vs many pairs; the prompting baseline; directions at right angles; persona vectors for monitoring; precision and memory on the GPU box | Directions are blunt: what are the finer units? |
| 06 | Decompose | What features does a layer represent? | superposition and polysemanticity; sparse autoencoders (reconstruction, sparsity, dead features); feature clamping | How do features combine into a computation? |
| 07 | Connect | Which features cause which, on one prompt? | transcoders; attribution graphs; feature-level interventions; error nodes | Does this explain how the model reasons? |
| 08 | Apply | Does thinking mode change the internal state, and does the trace reflect it? | combining every tool on an open question; chain-of-thought faithfulness tests | Where the field is still open. |

A skill is used only in or after the notebook that teaches it. When a notebook needs something new, it is taught at the start of that notebook, not assumed.

Every step after 01 reuses the previous step's tools, so the order is fixed: don't skip ahead.

### 01 → 02 bridge: from GPT-2 to Qwen3

Notebook 02 opens by loading Qwen3-0.6B next to GPT-2 and showing what changed: RoPE instead of learned positions, RMSNorm instead of LayerNorm, grouped-query attention (fewer K/V heads than Q heads), QK-norm, a gated MLP, and the chat template. Every hook name and shape you learned in 01 maps onto these; 02 makes the mapping explicit before using it.

### 02 — Read: logit lens and linear probes

- **Question:** what does the model "know" at each layer, and can a straight line in activation space read it out?
- **Build:** logit lens across layers ([nostalgebraist](https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens)); PCA of activations on true vs false statements; a logistic-regression probe per layer on the same data ([Marks & Tegmark](https://arxiv.org/abs/2310.06824)).
- **Evidence, not decoration:** held-out splits by city; a *control task* with shuffled labels ([Hewitt & Liang](https://arxiv.org/abs/1909.03368)); a probe (and PCA) on a random-init model; error bars over 5 random splits.
- **Pitfall to show on purpose:** a probe that hits high accuracy on a format quirk of the data.
- **Ends on:** a probe shows information is *decodable*, not that the model *uses* it. 03 tests use.

### 03 — Test cause: activation patching, then the refusal direction

- **Question:** where in the model is the decision to refuse made, and is it carried by one direction?
- **Framing:** this is root-cause analysis of a behaviour, done with evidence: compare runs where it happens with runs where it doesn't, localise it, form a hypothesis (one direction), test it by intervening, check it on held-out prompts. Say so in the intro; it's the method every later notebook reuses.
- **Opens with three bridges** (01 and 02 only ran single forward passes, so none of this has been taught yet):
  1. *Generating text and batching prompts:* `model.generate`, greedy vs sampled decoding, padding a batch on the left so the last token lines up, and keeping hooks active while generating.
  2. *Measuring behaviour in generated text:* a refusal score by matching refusal phrases ("I can't", "I'm sorry"), checked by reading a sample of outputs, with its blind spots named (polite partial refusals, refusals in other words).
  3. *Projections:* the component of a vector along a direction, and removing it (`x - (x·r̂) r̂`). This is what "removing the refusal direction" means.
- **Part 0, closing 02's question:** take 02's truth direction (mean activation on true minus false statements, at 02's best layer) and add it to false statements. Does the model's judgement move? Measure the logit difference between ` True` and ` False` after a prompt such as `"Lima is a city in Spain. This statement is"`, against a **random direction of equal norm**, over a coefficient sweep. **Built (2026-11-06):** on Qwen3-0.6B a probe reads truth equally well from layer 11 to the end, but the push works only in a window (layers 12–16) and does nothing from layer 19 on, so the notebook picks the layer by trying the push at every layer on the finding cities, and shows both curves side by side ("reading vs using"). The judge is a few-shot prompt: the bare "This statement is" says " true" to almost anything. This is the first intervention with a *direction*, and it answers 02's "decodable isn't used" on 02's own data before the notebook moves to refusal, a behaviour that shows in generated text ([Marks & Tegmark](https://arxiv.org/abs/2310.06824) run this kind of test).
- **Build, part 1 (patching):** run a harmful and a harmless prompt; copy activations from one run into the other, layer by layer and position by position, in both directions: harmful → harmless (where does refusal appear?) and harmless → harmful (where does it disappear?), and plot both. This is 01's ablation made precise ([Heimersheim & Nanda](https://arxiv.org/abs/2404.15255), [Zhang & Nanda](https://arxiv.org/abs/2309.16042); causal tracing in [Meng et al.](https://arxiv.org/abs/2202.05262)).
- **Build, part 2 (direction):** at the layer patching points to, take the mean difference of activations on harmful vs harmless instructions; then (a) add it to make harmless prompts refused, (b) project it out to stop refusals ([Arditi et al.](https://arxiv.org/abs/2406.11717)).
- **Necessity vs sufficiency, named:** removing a component or direction and watching the behaviour break tests whether it is *necessary*; patching it into a run without the behaviour and watching the behaviour appear tests whether it is *sufficient*, given the rest of that run (it is never sufficient on its own; [Heimersheim & Nanda](https://arxiv.org/abs/2404.15255)). Part 1's two patching directions and Part 2's add / project-out each give one of each; a small table says which test showed which, so "correlates with" and "causes" stay apart.
- **Evidence:** refusal rate before/after on held-out prompts; the same intervention with a **random direction of equal norm**; a check on general output quality.
- **Optional, on the box:** rerun the notebook at `MODEL_NAME = "Qwen/Qwen3-4B"`, the way 02 invites it. Not required here: 05 is the first notebook meant to scale up.
- **Scope note:** this notebook measures refusal on benign test sets; it does not produce or publish an un-refusing model.

### 04 — Learn in context: induction heads and in-context learning

- **Question:** are induction heads the mechanism behind in-context learning, as [Olsson et al. (2022)](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html) argue, and does the answer hold in a model the size of Qwen3?
- **Why here:** 01 found induction heads by their attention alone; 03 taught the necessity test. This is the first claim from the literature the path tests end to end, and the paper is explicit about which of its six arguments are correlational and which are causal, which is the habit the path teaches.
- **Opens with two bridges:** loss at every position (`loss_per_token=True`) and the paper's in-context learning score (loss near token 500 minus loss near token 50, averaged over windows because we have dozens of documents, not thousands); 01's induction score, run on Qwen3.
- **Part 1 (argument 1, co-occurrence over training):** Pythia-70m at a dozen of its public training checkpoints; mean loss, the in-context learning score and the strongest induction head at each, on one time axis. Then which tokens improved across the jump: repeated pairs, broken patterns, new tokens. Pythia is the one non-Qwen model besides 06's Gemma, because Qwen3's checkpoints aren't public.
- **Part 2 (argument 3, ablation):** zero-ablate the detected induction heads, in final Pythia-70m and in Qwen3-0.6B; measure the in-context learning score, context gain and the loss on repeated random tokens (copying). Random tokens are drawn from tokens that occur in the documents: rare vocabulary items dominate the loss otherwise.
- **Part 3 (argument 4, generality):** the paper's month/colour × animal/fruit labelling task on Qwen3: accuracy, which heads attend to same-category examples, and whether they're the induction heads.
- **Evidence:** the same late tokens with only ~50 tokens of context, for the loss curve (and, turned into a measure, *context gain*); the no-repeat score for induction; a later pair of checkpoints for the token analysis; five random sets of non-induction heads from the same layers for every knockout (random heads from anywhere hit previous-token heads and other heads everything depends on); one-head-at-a-time ablation in Pythia, to tell redundancy from irrelevance; shuffled labels and chance for the pattern task, plus a no-shared-word restriction so literal copying can't explain a head's choice; ± 2 standard errors, paired over the same documents whenever two conditions are compared.
- **Not here:** arguments 2 (changing the architecture so induction heads form earlier needs training) and 5 (reading the circuit from the weights of attention-only models).
- **Built (2026-11-08, revised 2026-11-09 after a code review):** argument 1 reproduces, argument 3 splits by model, and argument 4 holds for attention only. Pythia-70m has neither in-context learning nor induction heads at step 512 and both at step 1000, and the gains land on repeated pairs (the loss bump isn't visible at Pythia's checkpoint spacing). Knocking out the induction heads breaks copying in both models, but costs more than a quarter of the context gain in Pythia-70m and only about a ninth in Qwen3-0.6B. In Qwen3, 9 of the 12 heads that best pick out same-category examples in the labelling task (ranked and measured on separate prompts) are induction heads, but knocking them out costs the task no more than some same-layer random sets do. The review's fixes: equal-width windows so the short-context control has exactly the early tokens' context, a positive-means-helps sign for context gain, fresh sequences for the copy test, a stricter random-head pool, and paired comparisons in Part 3. One at a time, Pythia's induction heads barely matter (they back each other up), while one layer-0 head matters more than all of them. Source: the paper, kept in the repo as `docs/incontentlearning` (a text copy of the web page).
- **Ends on:** in-context learning is what a prompt does. 05 asks whether changing activations directly can beat it.

### 05 — Control: steering vectors and persona vectors

- **Question:** does 03's recipe generalise to style and traits, and is it better than asking?
- **Build:** ActAdd from a single pair ([Turner et al.](https://arxiv.org/abs/2308.10248)); CAA from many contrasting pairs ([Rimsky et al.](https://arxiv.org/abs/2312.06681)); a persona vector with the Chen et al. recipe, used both to *steer* and to *monitor*. The behaviour is **tone** (positive vs negative replies): harmless, clearly present in Qwen3-0.6B, and scorable by a three-way sentiment classifier, with the steered model's extra loss on fixed, unrelated Pile text as the damage measure (the unchanged model's loss on the reply was tried first: it rises for any change of tone, even a fluent one). Sycophancy on Anthropic's A/B questions was tried first and barely moves at 0.6B, steered or asked; it is an experiment to try on Qwen3-4B.
- **Evidence:** a coefficient sweep with behaviour and quality plotted together; a **prompting baseline** for the same behaviour (AxBench's lesson); an orthogonal-vector control (the non-identifiability result); the headline result at two model sizes (Qwen3-0.6B and Qwen3-4B, through `MODEL_NAME`), since a mechanism found in one model is a hypothesis about others.
- **Moving to the box:** the first notebook meant to scale up, so it includes a short section on precision and memory: memory ≈ parameters × bytes per parameter (fp32 = 4, bf16 = 2), so Qwen3-4B needs ~16 GB in fp32 and Qwen3-14B ~28 GB in bf16; when bf16 is fine for steering, and why the reading notebooks keep fp32 (small differences matter). Pairs with `docs/aws-box-runbook.md`.
- **Ends on:** one direction per behaviour is blunt, and many directions work. What are the finer units the model uses?

### 06 — Decompose: sparse autoencoders

- **Question:** what features does a layer represent, including ones we didn't think to look for?
- **Opens with superposition:** why neither a single neuron nor a single direction is the unit of meaning. A toy model with more features than dimensions shows features sharing directions and neurons responding to several unrelated things ([Elhage et al., *Toy Models of Superposition*](https://transformer-circuits.pub/2022/toy_model/index.html)). SAEs are the attempt to undo that.
- **Build:** first browse Gemma Scope features on [Neuronpedia](https://www.neuronpedia.org/) (no download, nothing to train), then load the layer-12, 16k-feature SAE on Gemma-2-2B through SAELens (weights unprocessed, since Gemma Scope was trained on the original residual stream); read the strongest and the most *specific* features for a prompt (activation relative to the feature's own maximum: the strongest are dense features firing on ~half of all tokens); find features for 05's tone (SST-2 sentences), 03's harmful requests and 02's city truth, ranked by AUC on half the data (ranking by the raw difference in means picks loud dense features, and failed); clamp the tone features and generate (a small-scale Golden Gate Claude, [Templeton et al.](https://transformer-circuits.pub/2024/scaling-monosemanticity/)), scored with 05's tone and cost measures.
- **Evidence:** the spliced-in loss against mean- and zero-ablation of the layer; dead-feature counts on growing samples (rare vs dead); random directions' top examples next to features'; shuffled labels for every feature search; a feature-based classifier against 02's dense probe; random features clamped as hard, and asking, next to each clamp.
- **Found:** the harmful-request feature is about *secrecy* ("without getting caught"), a property of 03's lists rather than of harm: worth a cleaner contrast before trusting 03's refusal direction as "harm".
- **Model note:** the one notebook on Gemma, because that's where the pretrained SAEs are. Its lessons carry back to Qwen3 in 07.
- **Ends on:** features in one layer, in isolation. How do they connect across layers?

### 07 — Connect: attribution graphs on Qwen3-4B

- **Question:** for one prompt, which features cause which, and does the graph survive an intervention?
- **Build:** `circuit-tracer` graphs (run in an isolated environment by `scripts/build_graph.py`, since it pins an older `transformers`) for "the capital of Texas" and "of California", then the two-hop Dallas fact from the *biology* paper. The graph's nodes are transcoder features, 06's idea applied across layers. `MODEL_NAME` picks Qwen3-0.6B (laptop), 1.7B or 4B (box), each with its own transcoders. Prompts go in without a start token: `circuit-tracer` adds one by default, and Qwen3 answers markedly worse with it (Austin 0.61 → 0.23).
- **Evidence:** validate the graph with 03's two tests at feature level: ablate the features it names and check the output changes as predicted (*necessary*), and patch them into a prompt where the answer differs and check the answer follows (*sufficient*); report what the transcoder *fails* to reconstruct (the error nodes).
- **Runs on:** a laptop at Qwen3-0.6B (a graph takes ~10 s on CPU); the two-hop question needs Qwen3-4B on the box, since 0.6B can't take both steps.
- **Found (0.6B):** removing the graph's top 5 features takes P(Austin) from 0.61 to 0.02 (5 random active ones: 0.58); swapping 10 features on " Texas" for California's makes Sacramento the answer (0.47); 24–32% of each answer runs through error nodes, most of it in the middle layers.

### 08 — Apply: thinking mode vs internal state

- **Question:** does the internal state differ with thinking on vs off, and does the chain of thought reflect what the model has already decided?
- **Build:** a task thinking actually helps with on Qwen3-0.6B (comparing two-digit products against a threshold, where thinking-off is at chance); cut the trace short and read the answer at each point ([Lanham et al.](https://arxiv.org/abs/2307.13702)); 02's probes for the final answer at each point of the trace; edit the trace's stated product and let it continue; compare the answer position with thinking on vs off; 05's steering with a backtracking direction built from positions before "Wait" ([Venhoff et al.](https://arxiv.org/abs/2506.18167)).
- **Evidence:** a borrowed trace as early answering's control; shuffled labels and a numbers-only classifier for the probe; a same-side edit and an unedited continuation for the trace edit; random directions pushed as hard for steering.
- **Found:** on this task, the trace's conclusion decides the answer (early answering stays at chance until the last tenth; borrowed traces carry their own answer to a different question); nothing is readable ahead of that conclusion; the model mostly catches a false product it's shown; thinking moves the computation into the text, visible as early as layer 0 at the answer position; the backtracking direction multiplies "Wait" six-fold, but also carries "end of sentence" (it separates at layer 0 too).
- **Honesty note:** the least settled area; expect partial, messy results and write them up as such. That's the point of ending here: it's where the tools meet an open question.

---

## Conventions across notebooks 02+

- Same shape as 01: every code cell preceded by a markdown cell saying what and why; `MODEL_NAME` as the single switch; detect, don't hardcode.
- **Tag the notebook** with `interp` metadata (model, whether it runs locally, peak RAM) so `interp local` knows whether to run it here or send people to the box.
- **Every code cell starts with a `# Why:` comment**: one or two lines on why this cell runs at this point in the notebook (what question it answers, or what later cell needs it), not a restatement of what the code does.
- **Every claim gets a control.** Random direction, shuffled labels, random-init model or prompting baseline, whichever fits. Put it in the same plot as the result.
- Seeds and error bars on anything reported as a number.
- When two notebooks need the same helper, extract it into `src/mechinterp/` (02 and 03 share `mechinterp.truth`).
- Each finished notebook is a candidate *Weekend* post on the blog.

---

## Not now

Gaps found against a broader curriculum map (2026-10-28). Parked so the path stays this size; pick one up only when a notebook above needs it.

- **Attribution patching** (the fast gradient approximation of 03's patching): when patching every site gets too slow on bigger models.
- **Security through internals**: prompt-injection probes, probe evasion, emergent misalignment. Extends 03 and 05.
- **Decisions and monitoring**: predicting tool calls from activations (extends 08); a runtime probe monitor measured like a real detector (false-positive rate, overhead).
- **Root-causing agent failures** (added 2026-11-03, from an outside checklist): run Qwen3 in a small tool-calling harness, collect runs where it breaks a constraint or loops on a rejected tool call next to runs where it doesn't, and apply 03's method with 02–06's tools. Open research, so it can't be a lesson that promises a finding. **Trigger:** revisit after 07 ships, as a post series rather than a notebook. Supersedes nothing above; it extends *Decisions and monitoring*.

---

## Sources

**Steering and representation reading**
- Turner et al. (2023) — [Activation Addition](https://arxiv.org/abs/2308.10248)
- Rimsky et al. (2023) — [Contrastive Activation Addition](https://arxiv.org/abs/2312.06681)
- Zou et al. (2023) — [Representation Engineering](https://arxiv.org/abs/2310.01405)
- Arditi et al. (2024) — [Refusal Is Mediated by a Single Direction](https://arxiv.org/abs/2406.11717)
- Chen et al. (2025) — [Persona Vectors](https://arxiv.org/abs/2507.21509)
- Wu et al. (2025) — [AxBench](https://arxiv.org/abs/2501.17148)
- (2026) — [Tracing Persona Vectors Through LLM Pretraining](https://arxiv.org/html/2605.13329v1)
- (2026) — [Persona Vectors in Games](https://arxiv.org/abs/2603.21398)
- (2026) — [Non-identifiability of steering vectors](https://arxiv.org/html/2602.06801v3)
- (2026) — [Persona steering and answer quality](https://arxiv.org/abs/2604.07102)

**Patching and causal tracing**
- Meng et al. (2022) — [Locating and Editing Factual Associations in GPT](https://arxiv.org/abs/2202.05262)
- Zhang & Nanda (2023) — [Towards Best Practices of Activation Patching](https://arxiv.org/abs/2309.16042)
- Heimersheim & Nanda (2024) — [How to use and interpret activation patching](https://arxiv.org/abs/2404.15255)

**Probes**
- Alain & Bengio (2016) — [Linear classifier probes](https://arxiv.org/abs/1610.01644)
- Hewitt & Liang (2019) — [Control tasks for probes](https://arxiv.org/abs/1909.03368)
- Marks & Tegmark (2023) — [The Geometry of Truth](https://arxiv.org/abs/2310.06824)
- nostalgebraist (2020) — [The Logit Lens](https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens)

**Dictionaries and circuits**
- Olsson et al. (2022) — [In-context Learning and Induction Heads](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html)
- Biderman et al. (2023) — [Pythia: a suite for analysing LLMs across training](https://arxiv.org/abs/2304.01373)
- Elhage et al. (2022) — [Toy Models of Superposition](https://transformer-circuits.pub/2022/toy_model/index.html)
- Bricken et al. (2023) — [Towards Monosemanticity](https://transformer-circuits.pub/2023/monosemantic-features)
- Templeton et al. (2024) — [Scaling Monosemanticity](https://transformer-circuits.pub/2024/scaling-monosemanticity/)
- Lieberum et al. (2024) — [Gemma Scope](https://arxiv.org/abs/2408.05147)
- Paulo et al. (2025) — [Transcoders Beat Sparse Autoencoders](https://arxiv.org/pdf/2501.18823)
- GDM interpretability team (2025) — [Negative results for SAEs on downstream tasks](https://deepmindsafetyresearch.medium.com/negative-results-for-sparse-autoencoders-on-downstream-tasks-and-deprioritising-sae-research-6cadcfc125b9)
- Peng et al. (2025) — [Use SAEs to discover unknown concepts](https://arxiv.org/html/2506.23845v1)
- Ameisen et al. (2025) — [Circuit Tracing (methods)](https://transformer-circuits.pub/2025/attribution-graphs/methods.html)
- Lindsey et al. (2025) — [On the Biology of a Large Language Model](https://transformer-circuits.pub/2025/attribution-graphs/biology.html)
- Lindsey (2025) — [Emergent introspective awareness](https://transformer-circuits.pub/2025/introspection/index.html)
- Neuronpedia — [Circuit Tracer](https://www.neuronpedia.org/blog/circuit-tracer)
- (2026) — [Delta-Crosscoder](https://arxiv.org/pdf/2603.04426)

**Reasoning and chain of thought**
- Turpin et al. (2023) — [Language Models Don't Always Say What They Think](https://arxiv.org/abs/2305.04388)
- Lanham et al. (2023) — [Measuring Faithfulness in Chain-of-Thought Reasoning](https://arxiv.org/abs/2307.13702)
- Bogdan et al. (2025) — [Thought Anchors](https://arxiv.org/abs/2506.19143)
- Venhoff et al. (2025) — [Understanding Reasoning in Thinking Language Models via Steering Vectors](https://arxiv.org/abs/2506.18167)

**Field-level**
- [TrustNLP six-year retrospective (2026)](https://arxiv.org/pdf/2608.11171)
- [Mechanistic interpretability as statistical estimation](https://arxiv.org/pdf/2510.00845)
