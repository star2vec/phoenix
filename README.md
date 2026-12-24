# Latent reasoning knows where it is, not how it got there: arithmetic on thought branches

Models can engage in latent reasoning: thinking without using the explicit chain of thought, by bypassing token generation and feeding the last-layer hidden states directly as the next input. This form of reasoning has its own properties: one is that it doesn't commit to a single token per pass and can keep multiple "token candidates" in mind and compute on them at once.

This shapes up to have a BFS-like structure, which we could interpret as a weighted sum of search branches. So far, this theory is supported by theoretical construction and evidence that the branches are decodable. But if the thought is a sum of branches, is arithmetic on such a structure possible? Can we read, add, or subtract branches, and what could those effects be? Nobody had shown that editing these branches changes the answer, in a model that relies on its thoughts. 

We test this on a graph reachability task and find that the thought is readable and necessary for the model to provide its output. Adding branches works and switches the answer (if we operate along the direction the model uses to identify its edges), but subtracting them does not. This is because the model uses two types of evidence, and subtraction covers only one of them: no change when removing something does not prove the model ignores it. The thought encodes the nodes the search has just reached at that step, disregarding what was discovered before, so the thought knows where it is, not how it got there. 

Alongside our small, trained-from-scratch model, we also experimented with two fine-tuned GPT-2 models adapted for latent reasoning, but these versions did not rely on the latent thoughts for the answer at all. 


## Setup

Python 3.12 with pinned packages, and the reference implementation cloned into
`vendor/` (gitignored). On the Mac:

```bash
git clone --depth 1 https://github.com/Ber666/reasoning-by-superposition.git vendor/reasoning-by-superposition
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch==2.5.1 numpy==2.1.3 transformers==4.46.2 datasets==3.1.0 tqdm==4.67.0 pyyaml matplotlib==3.9.2
```

For the CUDA laptop see `WINDOWS_SETUP.md`. Checkpoints go to `ckpts/<run>/`
(gitignored); metrics and result files go to `results/<run>/`.

## Train

```bash
.venv/bin/python -u src/phoenix/train.py --seed 0 --run-name seed0 \
  --device cuda --fixed-early-stages --full-task-patience 15
```

Resumable: rerun the same command after an interruption. Then evaluate the
best checkpoint (held-out accuracy and the readout ordering):

```bash
.venv/bin/python src/phoenix/evaluate.py --run-name seed0 --device cuda
```

## Run a test

The fast forward pass must match the reference code bit for bit. Run this on
CPU after any change to `src/phoenix/fast_coconut.py` and before training:

```bash
.venv/bin/python tests/test_fast_equivalence.py     # must print EQUIVALENCE: PASS
.venv/bin/python tests/test_minimal_pairs.py        # must print MINIMAL_PAIRS: PASS
.venv/bin/python tests/test_prompts.py              # must print PROMPTS: PASS
.venv/bin/python tests/test_attn_hooks.py           # must print HOOKS: PASS
.venv/bin/python tests/test_drivers_smoke.py        # must print SMOKE: PASS (random weights)
```

The experiment drivers (`necessity.py`, `heads.py`, `counterfactuals.py`,
`tracing.py`, `cache_patch.py`, `baseline.py` in `src/phoenix/`) take
`--run-name`, `--device`, and `--mode pilot|n100`; each stops with a message
if `ckpts/<run>/best.pt` is missing. Plan and predictions live in `NOTES.md`.

On the Mac use `--device cpu` for all analysis runs: batch-one forwards on
this model take about 25 ms on CPU and 180 ms on MPS, and the MPS allocator
grows by hundreds of MB per few dozen forwards (a long run was killed for
memory). MPS pays off only for batched training.

## Experiment 7: fine-tuned GPT-2 COCONUT

The four headline measurements on released GPT-2 checkpoints (no training
here). Put a checkpoint at `ckpts/<run>/best.pt` (`gpt2_dilgren`:
connordilgren/gpt2-prosqa-coconut `checkpoint_40`; `gpt2_aswal`:
darpanaswal/coconut-gpt2-prosqa `checkpoint_best`) with its `SOURCE.json`,
and the original ProsQA files from facebookresearch/coconut under
`data/prosqa_original/` (sha256 in its manifest). The GPT-2 tokenizer with the
three latent tokens is snapshotted to `ckpts/gpt2_tokenizer/` on first use.
Drivers: `gpt2_eval.py` (regime check), `gpt2_cells.py --part heads|cells`,
`winner_probe.py --model gpt2|symbol`, `gpt2_bases.py --part probe|jlens`;
all default to `--device cpu`. Test: `tests/test_gpt2_plumbing.py` (tiny
random model, real tokenizer; must print `GPT2: PASS`).
