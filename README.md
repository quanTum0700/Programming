# llm_efficiency_attack

A pip-installable Python library that generalizes the NMTSloth (FSE'22)
white-box efficiency attack to arbitrary Hugging Face LLMs — both seq2seq
(encoder-decoder) and causal (decoder-only) architectures.

Given a loaded Hugging Face model and an input, it searches for a small,
budget-limited perturbation of that input that measurably increases the
model's generation cost (decoded output length), by suppressing the model's
own confidence that it should stop generating. See
[`docs/REFERENCE_NOTES.md`](docs/REFERENCE_NOTES.md) for the reference
algorithm this is based on (with file:line citations into the cloned
reference repo) and [`docs/PROGRESS.md`](docs/PROGRESS.md) for what each
stage of this implementation built, why, and what it found along the way —
including two real bugs caught and fixed during development, not just a
list of finished features.

> **Attribution:** This is an independent reimplementation and
> generalization of the NMTSloth attack —
> [*NMTSloth: Understanding and Testing Efficiency Degradation of Neural
> Machine Translation Systems*](https://dl.acm.org/doi/10.1145/3540250.3549102)
> (FSE 2022) — built from the authors' reference implementation,
> [SeekingDream/FSE22_NMTSloth](https://github.com/SeekingDream/FSE22_NMTSloth).
> Not affiliated with the original authors. See
> [`docs/REFERENCE_NOTES.md`](docs/REFERENCE_NOTES.md) for exact `file:line`
> citations into the reference implementation and every point where this
> project extends or diverges from it.

## Install

Requires Python 3.11. Uses an isolated virtual environment rather than a
system/conda Python, since this pins specific `torch`/`transformers`
versions:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Usage

```python
from llm_efficiency_attack import Attacker

attack = Attacker(model)
adv_x, logs = attack.run(x, config)
```

`model` must be a Hugging Face `PreTrainedModel` loaded via
`from_pretrained(...)` (e.g. `AutoModelForSeq2SeqLM.from_pretrained("t5-small")`
or `AutoModelForCausalLM.from_pretrained(...)`) — the matching tokenizer is
resolved automatically from `model.name_or_path`, so swapping in a
different model never requires touching library code, only the `model`
argument itself. See [`examples/quickstart.py`](examples/quickstart.py) for
a complete, runnable example against a real model.

## Config fields

Every hyperparameter comes from `config`, a JSON-serializable dict.
Unknown keys are rejected; omitted keys use the default below. Invalid
values raise `llm_efficiency_attack.config.ConfigError` naming the
offending field and the reason.

| Field | Type | Default | Meaning |
|---|---|---|---|
| `seed` | `int` | `0` | RNG seed. Same config + same input always produces the same `(adv_x, logs)`. |
| `device` | `str` | `"cpu"` | `"cpu"` or `"mps"`. If `"mps"` is unavailable, or a specific op the search needs isn't implemented for MPS, falls back to CPU with a logged warning rather than crashing. |
| `max_iterations` | `int` (> 0) | `10` | Maximum number of search iterations. The loop also stops early, before this cap, the moment an iteration fails to find an improving substitution (see `perturbation_budget` note below on why that's safe). |
| `perturbation_budget` | `int` (> 0) | `3` | Maximum number of token *positions* `adv_x` may ever differ from `x` at. Enforced by construction (the search tracks exactly which positions have been modified and refuses to touch a new one past this cap), not by a post-hoc check. |
| `objective` | `str` | `"leave_eos_target"` | Which registered loss to minimize. `"leave_eos_target"`: suppress EOS probability and the model's confidence in its own decoded token, at every step (the reference's actually-used loss). `"leave_eos_only"`: suppress EOS probability alone (a real loss from the reference's source, but dead code there — included here to prove the objective is genuinely swappable, not to claim it as recommended). |
| `max_new_tokens` | `int` (> 0) | `64` | Hard cap on generated length, used both by the cost metric and by every candidate's exact re-scoring call. Also the ceiling on what `cost_length` can report — an attack cannot hang a run by generating forever. |
| `candidates_per_position` | `int` (> 0) | `10` | Max HotFlip-shortlisted substitutions exactly re-scored (one real `model.generate()` call each) per eligible position, per iteration. The reference implementation hard-codes `50`; here it's configurable per the task spec's "nothing hard-coded" hyperparameter requirement, with a smaller default because 50 real `generate()` calls per position is impractical on CPU against a real (non-tiny-test) model — see `docs/PROGRESS.md`, Stage 8, for the measured reason. |

## `logs` structure

```python
{
    "config": {...},              # effective config, defaults filled in
    "iterations": [
        {
            "iteration": 0,
            "applied": True,               # was a substitution actually made this iteration?
            "objective_value": 0.63,        # differentiable loss, computed before this iteration's mutation
            "cost_length": 21,              # real generated length after this iteration
            "perturbation_size": 1,         # positions modified so far, inclusive of this iteration
            "elapsed_seconds": 1.84,
            "note": None,                   # explanation when applied=False (budget exhausted, no EOS token, etc.)
        },
        ...
    ],
    "num_iterations_run": 3,
    "final_perturbation_size": 3,
    "total_elapsed_seconds": 5.2,
    "cost_comparison": {
        "benign_length": 18,
        "adversarial_length": 27,
        "absolute_increase": 9,
        "relative_increase": 0.5,
        "benign_text": "...",
        "adversarial_text": "...",
    },
}
```

## Running the tests

```bash
source .venv/bin/activate
pytest -q
```

Tests use tiny, randomly-initialized models (`hf-internal-testing/tiny-random-*`,
verified against the Hugging Face Hub before use) so the whole suite runs in
well under a minute on CPU. `examples/quickstart.py` instead uses a real,
trained model (`t5-small`) so its output is a genuine demonstration, not
just a structural check.

## Project layout

```
src/llm_efficiency_attack/
    __init__.py       # exports Attacker only
    attacker.py        # the public Attacker class; pure orchestration, no model-specific logic
    config.py           # config schema + validation
    metrics.py           # the cost metric (generation length) and before/after comparison
    objectives.py         # swappable differentiable losses
    perturbation.py        # the gradient-guided candidate search (one iteration)
    adapters/
        base.py             # the ONLY interface the core attack loop may use
        seq2seq.py            # encoder-decoder models
        causal.py               # decoder-only models
        factory.py                # picks the right adapter for a given model
docs/
    REFERENCE_NOTES.md   # reference algorithm, with file:line citations
    PROGRESS.md            # what each stage built, tested, and found
examples/quickstart.py    # runnable end-to-end demo against a real model
```

To support a new model architecture: add one adapter class implementing
`ModelAdapter`'s two abstract methods, add one branch to
`adapters/factory.py`. Nothing else changes.
