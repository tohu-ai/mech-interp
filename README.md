# Mechanistic Interpretability — a learning path

A `uv`-managed set of Jupyter notebooks for learning mechanistic interpretability by doing it: looking inside language models, testing what their internals cause, and steering them. It starts on GPT-2 small and moves to **Qwen3**, using [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens).

The notebooks favour **inspection, causal tests and honest controls** over training. Every notebook runs on a laptop CPU with the smallest model; bigger models run on an optional AWS GPU box.

## The path

Each notebook answers the question the previous one leaves open. The full plan, with sources, is in [`docs/roadmap.md`](docs/roadmap.md).

| # | Step | Notebook | Status |
|---|---|---|---|
| 01 | Observe | GPT-2 sandbox: cache, attention, ablation, induction heads | done |
| 02 | Read | Qwen3: logit lens, PCA, linear probes, with controls | done |
| 03 | Test cause | Qwen3: the truth direction tested, activation patching, the refusal direction | first draft |
| 04 | Learn in context | Pythia over training, then Qwen3: do induction heads cause in-context learning? | first draft |
| 05 | Control | Steering and persona vectors, against a prompting baseline | first draft |
| 06 | Decompose | Superposition, then sparse autoencoder features on Gemma-2-2B (Gemma Scope) | first draft |
| 07 | Connect | Attribution graphs with circuit-tracer: Qwen3-0.6B on a laptop, Qwen3-4B on the box | first draft |
| 08 | Apply | Qwen3 thinking mode: early answering, probes and edits along the trace, a backtracking direction | first draft |

## Setup

Every block below can be pasted into a terminal as it is (they hold no comments, which zsh would try to run). Steps 1 and 2 are all you need to start; the rest are optional. After step 1, the `interp` command works from any folder.

### Before you start

To run the lessons on your own computer (steps 1 and 2) you need:

- **macOS or Linux.** On Windows, use [WSL](https://learn.microsoft.com/windows/wsl/install) and run everything inside it: the scripts are bash.
- **A terminal, and `git`** (`git --version` prints a version). On macOS, `xcode-select --install` installs it.
- **A web browser:** Chrome, Firefox, Safari or Edge.
- **8 GB of free RAM** for notebooks 02–05 and 08 (4 GB for 01), **16 GB** for 06. No GPU needed.
- **About 5 GB of free disk:** ~1–2 GB for the environment and ~2 GB for the models (more on Linux, where PyTorch comes with CUDA). Notebook 06 needs about 11 GB more, for Gemma-2-2B.
- **An internet connection for the first run**, to download the libraries and model weights. After that, the lessons run offline.

You **don't** need to install Python, Jupyter, Node or any ML library yourself: step 1 does it, inside this folder only. Nothing is installed system-wide except `uv`, in `~/.local/bin`.

Optional, only for the steps that use them: an AWS account and the AWS CLI (step 3), an editor such as VS Code or Cursor, and a Claude subscription or Anthropic API key (step 4).

### Which should I use?

**Where the code runs.** Start on your own computer. Move to the GPU box (a GPU computer you rent from AWS, in your own account, that `interp` creates and stops for you) only when you want a bigger model than your computer holds.

| | Your computer | The GPU box (your AWS account) |
|---|---|---|
| **Models** | GPT-2 small and Qwen3-0.6B, every notebook's default | Qwen3-4B and Qwen3-14B, by changing `MODEL_NAME` |
| **Needs** | About 8 GB of free RAM for notebook 02 (4 GB for 01); no GPU. `interp local` checks your machine | An AWS account with a GPU quota, and the AWS CLI signed in. `interp check` checks it |
| **Setup time** | A few minutes (step 1), plus the first model download | Allow a day for the GPU quota request; then several minutes for the first `interp up` |
| **Cost** | Free | About $1 to $4 an hour while running, by size; about $16 a month for its 200 GB disk while stopped; nothing after `interp destroy` |
| **When** | Every notebook, from 01 | Optional; useful from notebook 05, needed for Qwen3-4B in 07 |

**How you read it.** Either way, you choose how to open a lesson:

- **As a lesson page** (`interp local lesson`, `interp lesson`): the lesson in your browser, laid out for reading, with definitions on hover and a Run button on each code cell. Every notebook, 01 to 08, has one.
- **In JupyterLab** (`interp local lab`, `interp lab`), or VS Code: the notebook itself, for every notebook, where you can also edit and save.

Each person provisions their own: models download to your computer (or to the box's disk), and the box is created in your own AWS account. Nothing is hosted for you. The AI helper in step 4 uses your own Claude subscription or API key.

### 1. Install (once)

Get the code into a folder of your choice (here, your home folder) and go into it:

```bash
cd ~ && git clone https://github.com/tohu-ai/mech-interp.git mechinterp && cd mechinterp
```


Then install. This block installs [`uv`](https://docs.astral.sh/uv/) if it's missing (uv installs Python 3.11 itself), then the environment, the `mech-interp` Jupyter kernel and the `interp` command:

```bash
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv sync
uv run ipython kernel install --user --name=mech-interp
scripts/interp install
```

If `scripts/interp install` says a folder isn't on your PATH, add the line it prints to your shell profile and open a new terminal.

### 2. Run a lesson on your computer

```bash
interp local lesson 01
```

This starts a Python kernel on your computer and prints a link that starts with `http://localhost`. Then:

1. **Open the link** in your browser. It holds a one-time key, so use the link this command just printed, not a bookmark.
2. **Press Connect** at the top of the lesson. The badge next to it turns to *kernel idle*.
3. **Run the cells in order:** ▶ Run on each one, or **Run all**. The outputs already on the page are from an earlier run; yours replace them as you go.
4. **Keep the terminal open** while you work. When you're done, press Ctrl-C in it: that stops the kernel and the page.

The first run downloads the model (about 0.5 GB for GPT-2), so the loading cell takes a minute.

For a notebook without a lesson page, or to edit and save, open it in JupyterLab. Pick the `mech-interp` kernel; in VS Code or Cursor, open the `.ipynb` file and choose that same kernel. Notebook 01 has a companion manual, [`docs/notebook-guide.md`](docs/notebook-guide.md).

```bash
interp local lab
```

To see which notebooks your computer can run, and which need the GPU box:

```bash
interp local
```

### 3. Run a lesson on the GPU box (optional, from notebook 05)

Set up your AWS account first: [`docs/aws-box-runbook.md`](docs/aws-box-runbook.md), *Set up your AWS account*. Then check it, which only looks and costs nothing:

```bash
interp check
```

**From here the box costs money until you stop it** (about $1 to $4 an hour). It also stops itself after 60 idle minutes or 12 hours. Start it:

```bash
interp up
```

The first time, this creates and sets up the box, which takes several minutes. After that it starts the box and copies your latest work up. Then open a lesson with its cells running on the box:

```bash
interp lesson 01
```

It prints a link, just like step 2: open it, press **Connect**, and run the cells. The page is still on your computer; only the code runs on the box. To use a bigger model, set `MODEL_NAME = "Qwen/Qwen3-4B"` (or 14B) in the model-loading cell.

For a notebook without a lesson page, use JupyterLab on the box (it prints a link to open the same way), or VS Code / Cursor connected to the box:

```bash
interp lab
```

```bash
interp notebook run
```

When you're done, press Ctrl-C in the terminal, then bring your saved work home and stop the box. **Stopping is what ends the billing:**

```bash
interp pull && interp down
```

### Switching between your computer and the GPU box

The lesson page runs its cells wherever the **last link you opened** points. To switch:

1. Press Ctrl-C in the terminal that printed the current link.
2. Run the other command: `interp local lesson 01` for your computer, or `interp lesson 01` for the box (after `interp up`).
3. Open the new link it prints and press **Connect**.

The new kernel starts empty, so press **Run all** (or run the cells from the top) before continuing. When you leave the box, finish with `interp pull && interp down`.

### 4. Ask an AI about the notebooks (optional)

[Claude Code](https://docs.claude.com/en/docs/claude-code/overview) is a coding agent that runs on your computer and calls Claude's API. Started in this folder, it can read the notebooks, the docs and the saved outputs, explain a cell or a result, and run or change cells when you ask. It signs in with a Claude subscription or an Anthropic API key. Install it once:

```bash
curl -fsSL https://claude.ai/install.sh | bash
```

Then ask it from a terminal in this folder:

```bash
claude
```

Or keep it next to the notebook in VS Code or Cursor, with the extension:

```bash
code --install-extension anthropic.claude-code
```

The lesson page's **Ask Assistant** panel isn't connected to a model in this copy; use Claude Code for questions. On the GPU box (step 3), the extension also works in the Remote-SSH window, where it sees the box's copy and kernel. For a chat inside JupyterLab itself, the [Jupyter AI](https://jupyter-ai.readthedocs.io/) extension can use Claude with an Anthropic API key; it isn't installed here.

### If something's off

- **The lesson page says it couldn't reach the kernel server:** check that the terminal that printed the link is still running, and that you opened the newest link it printed. If in doubt, press Ctrl-C there, run the command again and open its new link.
- **The link opens a different website, or nothing:** another program is using the address the lesson pages need. Stop it, or pick another address: `LESSON_SITE=http://localhost:4390 interp local lesson 01`.
- **"Lesson 02 has no web page yet":** open that notebook in JupyterLab instead (`interp local lab`, or `interp lab` on the box).
- **A cell fails with an import error:** run `uv sync` in this folder, then press ↻ Restart on the page.
- **JupyterLab or VS Code doesn't list `mech-interp`:** run `uv run ipython kernel install --user --name=mech-interp` again.
- **`interp lab` says port 8888 is in use:** prefix it with `INTERP_LAB_PORT=8889`, and use that port in the link.
- **`interp lab` or `interp notebook run` can't connect:** run `interp state`. If your network changed, run `interp start` to re-pin the box to your address.
- **The box has old notebooks:** run `interp push` (or `interp up`, which also updates its environment).

### Notes

**Hardware.** GPT-2 small (~125M parameters) and Qwen3-0.6B both run on CPU. The notebooks pick CUDA if present, otherwise CPU. Apple's MPS backend is off by default because it has known silent numerical bugs that corrupt exactly the small differences these notebooks measure. Weights download on first use (~0.5 GB for GPT-2, ~1.5 GB for Qwen3-0.6B) and are cached after that.

**Gemma (notebook 06).** Notebook 06 uses Gemma-2-2B, because that's where the pretrained sparse autoencoders are, and Google makes you accept its licence before downloading it. Once: sign in to Hugging Face, accept the licence on the [model page](https://huggingface.co/google/gemma-2-2b), create a read token under *Settings → Access Tokens*, and put it in a file named `.env` in this folder as `HF_TOKEN=hf_...`. The notebooks load `.env` themselves; it's gitignored.

**Bigger models (optional, from notebook 05).** `scripts/interp` runs a GPU instance in **your own AWS account** for Qwen3-4B and 14B, in three sizes from ~$1 to ~$4 an hour. `interp check` tells you whether your account is ready (new accounts need a GPU quota increase, which can take a day), `interp up` creates or starts the box, `interp push` / `interp pull` sync the repo, and `interp down` stops it; it also stops itself after 60 idle minutes or 12 hours. Connect VS Code or Cursor with Remote-SSH to host `interp`. Set it up once with `scripts/interp install` (from this folder); after that `interp` works from anywhere, and with no arguments it lists every command. Account setup, sizes and costs: [`docs/aws-box-runbook.md`](docs/aws-box-runbook.md).

## A one-paragraph orientation to mech interp

Mechanistic interpretability tries to reverse-engineer a trained model into the algorithms it has actually learned: not "this neuron correlates with cats," but "these heads implement a copy operation that, with the previous-token heads, produces in-context induction." The standard tools are (a) caching every intermediate activation during a forward pass, (b) reading those activations with visualisations and probes to form hypotheses, and (c) **causal interventions**, ablating, patching or steering components, to test which ones a behaviour actually depends on. A finding counts when the intervention beats a control: a random direction, shuffled labels, or simply prompting the model.

## Further reading

- [Neel Nanda — Concrete Steps to Get Started in Mechanistic Interpretability](https://www.neelnanda.io/mechanistic-interpretability/getting-started)
- [Neel Nanda — A Comprehensive Mechanistic Interpretability Explainer & Glossary](https://www.neelnanda.io/mechanistic-interpretability/glossary)
- [ARENA — interpretability chapters](https://github.com/callummcdougall/ARENA_3.0) — a deeper, exercise-based course on the transformer basics notebook 01 touches
- [TransformerLens documentation](https://transformerlensorg.github.io/TransformerLens/)
- [Anthropic — A Mathematical Framework for Transformer Circuits](https://transformer-circuits.pub/2021/framework/index.html)
- [`docs/roadmap.md`](docs/roadmap.md) — sources for every later notebook

## Licence and credit

Copyright 2026 Harelix (Harel Gal). The notebooks, code and text are under the [Apache License 2.0](LICENSE). You may use, change and share them, including in your own courses and talks. The licence requires that copies and adaptations keep the [`LICENSE`](LICENSE), the [`NOTICE`](NOTICE) file and the copyright notices, and say which files were changed. If you teach from them or build on them, please credit **Harelix (Harel Gal)** where your audience will see it. To cite this work, use [`CITATION.cff`](CITATION.cff) (GitHub shows it as *Cite this repository*).

Model weights and datasets the notebooks download are not part of this work and keep their own licences: Gemma-2 needs you to accept Google's terms (see *Gemma* under Notes above).
