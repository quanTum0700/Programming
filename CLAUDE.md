# llm_efficiency_attack

A pip-installable Python library that generalizes the NMTSloth (FSE'22) white-box
efficiency attack to arbitrary Hugging Face LLMs.

**Context that matters:** this is a job-application deliverable. It will be reviewed
by the paper's author, who will ask why the code is structured this way, what each
function does, where model-specific logic lives, and what the failure modes are.
Code I cannot explain is worse than no code. Favor clarity over cleverness.

## Required public API — this signature is fixed, do not change it

```python
from llm_efficiency_attack import Attacker
attack = Attacker(model)
adv_x, logs = attack.run(x, config)
```

`__init__.py` exports `Attacker` and nothing else.

## Hard constraints (from the task spec)

- Support **both** seq2seq (encoder-decoder) and causal LM architectures.
- Model-agnostic: swapping in a different HF model must require changing only the
  `model` argument, never library code. Isolate model/tokenizer assumptions behind
  an adapter layer.
- The attack objective must be swappable.
- All hyperparameters come from `config`, a JSON-serializable dict. Nothing hard-coded.
  Validate it and fail with errors that name the offending field and the reason.
- Honor `config["seed"]`: same config + same input produces the same result.
- Enforce the perturbation budget strictly — `adv_x` must never exceed it.
- `logs` must let a reviewer reconstruct the run: per-iteration objective value,
  cost metric, perturbation size, timing, and the effective config.

## Hardware

MacBook Air M2. No CUDA — never suggest it.

- Default `device="cpu"`. Support `"mps"` as an option, but always fall back to CPU
  with a warning when an op is unsupported (gradient ops are the usual offenders).
- Small models only, t5-small class or smaller. Tests must run on CPU in seconds.
- Verify any Hugging Face model ID against the Hub before using it. Do not rely on
  recall for model names.

## Working agreement

- **Never invent NMTSloth's algorithm.** Base implementations on the reference repo
  and cite the specific `file:line` in a comment. Where the reference code and the
  paper diverge, flag the discrepancy instead of silently reconciling it.
- State uncertainty explicitly rather than guessing.
- Stay in scope. Do not start work belonging to a later stage.
- After each stage: run the tests, show real terminal output, and explain in plain
  language what was built, why it is structured that way, and how it fails.
- If something does not work, report and diagnose it. Do not paper over a negative
  result — a failed attack honestly reported is more useful than a fabricated success.

## Style

Type hints and docstrings on every public function. Logging, not `print`. pytest.
