# Progress Log

Append-only log, one entry per completed stage. Written immediately after that
stage's tests pass (Stage 1 has no tests — written once REFERENCE_NOTES.md is done),
before moving on to the next stage.

Each entry: stage number, what was built, test results, one-sentence reviewer explanation.

---

## Stage 1 — Read reference implementation

**Built:** No library code (by design — Stage 1 produces understanding, not
code). Cloned `SeekingDream/FSE22_NMTSloth` into `./reference/` (gitignored),
dispatched a subagent to read the attack implementation end-to-end, verified
its key citations myself by reading `src/base_attack.py` and `src/my_attack.py`
directly, then wrote `docs/REFERENCE_NOTES.md`: plain-language mechanism
explanation, the exact loss formula with file:line citations, the candidate
generation/scoring procedure for each attack variant, the model-specific
assumptions list that Stage 3's adapter layer must abstract away, and an
"Open questions" section for anything not determinable from the code alone.

**Tests:** N/A — this stage produces no code.

**Reviewer sentence:** NMTSloth lengthens NMT output by computing a BCE loss
that suppresses both EOS probability and the model's confidence in its own
decoded tokens at each step, uses the resulting embedding-matrix gradient as
a cheap HotFlip-style filter to shortlist candidate token substitutions, then
commits only the one candidate that actually increases real decoded length
when the model is re-run exactly — repeated for a fixed small number of
iterations, which is the reference implementation's only enforced budget.

---

## Stage 2 — Package skeleton + config layer

**Built:** `src/llm_efficiency_attack/{__init__.py,attacker.py,config.py}`,
`pyproject.toml` (pip-installable via `pip install -e .`, deps pinned to
`torch==2.5.1`, `transformers==4.44.2`, `numpy==1.26.4` — chosen over the
environment's default resolution to `transformers 5.14.1`/`torch 2.13.0`
because those postdate what I can reliably reason about the API of), and
`tests/test_config.py`. `config.py` defines `CONFIG_SCHEMA` (seed, device,
max_iterations, perturbation_budget, objective, max_new_tokens — each with
type, default, and a validator) and `validate_config()`, which rejects
unknown keys, wrong types (including `bool` masquerading as `int`), and
out-of-range values with a `ConfigError` naming the exact field and reason.
`attacker.py` defines `Attacker` with the exact required signature;
`run()` validates config then raises `NotImplementedError` (attack loop is
Stage 7's scope). `__init__.py` exports only `Attacker`. Installed into an
isolated `.venv/` rather than the system anaconda environment.

**Tests:** `pip install -e ".[dev]"` succeeded; `pytest -v` — 17 passed in
0.02s (defaults, full valid config, partial config, non-dict config, unknown
field, wrong type per field, bool-as-int, invalid device choice, non-positive
ints, error-message-names-field).

**Reviewer sentence:** Config validation is schema-driven from one dict
(`CONFIG_SCHEMA`) so every field's type/default/rule lives in exactly one
place, and `Attacker.run()` already validates config and echoes failure
reasons per-field even though the attack loop itself doesn't exist yet.

---

## Stage 3 — Model adapter layer

**Built:** `src/llm_efficiency_attack/adapters/{base.py,seq2seq.py,causal.py,factory.py,__init__.py}`
and `tests/test_adapters.py`. `base.py` defines the abstract `ModelAdapter`
interface (embedding matrix access, tokenizer, EOS/pad token ids,
`embed()`/`forward_from_embeddings()` for the differentiable path,
`generate_and_count()` for the cost metric) plus a shared `resolve_device()`
helper with CPU fallback for unavailable MPS ops. Two deliberate divergences
from the reference, both documented in code: (1) gradients are read off a
dedicated per-position `inputs_embeds` leaf tensor rather than the shared
embedding parameter's `.grad`, which the reference reads by token id
(`reference/src/base_attack.py:22,202`) — that conflates repeated tokens'
gradients, ours doesn't; (2) since `transformers==4.44.2`'s `generate()` is
`@torch.no_grad()`-decorated (verified by inspecting its source) and the
reference's differentiable generation is a hand-copied, encoder-decoder-only
reimplementation of old `generate()` internals (`reference/src/TranslateAPI.py`),
our adapters instead run real no-grad `generate()` once, then do a single
teacher-forced differentiable forward pass to score that same output —
simpler, stock-`transformers`-only, and works for causal LMs where the
reference has no equivalent at all. Verified `hf-internal-testing/tiny-random-t5`
and `hf-internal-testing/tiny-random-gpt2` exist via the HF Hub API before
using them in tests (not assumed from memory).

**Tests:** `pytest -v` — 35 passed in 4.62s (17 config + 18 adapter: device
resolution/fallback, shared interface parametrized across both
architectures — embedding shape, encode/decode, gradient-tracked `embed()`,
`generate_and_count` length bounds, `forward_from_embeddings` differentiability
with a non-zero gradient check — plus factory routing and rejection of
non-generative/malformed models).

**Reviewer sentence:** To support a new model architecture, add one adapter
class implementing `forward_from_embeddings` and `generate_and_count`, add
one branch to `adapters/factory.py`'s `build_adapter()`, and nothing in
`attacker.py` or any later-stage core logic changes — the abstract interface
is deliberately the *only* thing those layers are allowed to touch.

---

## Stage 4 — Cost metric

**Built:** `src/llm_efficiency_attack/metrics.py` — `measure_cost()` (greedy
generation length + text for one input) and `compare_cost()` (before/after
comparison with absolute/relative increase, JSON-serializable via
`.to_dict()`), both going through `ModelAdapter` only. Deliberately does
NOT add a rough FLOP-estimate metric (the plan's "optionally" clause):
`REFERENCE_NOTES.md` §6 already found the reference's own `'flops'` field is
actually just decoded length under a misleading name, so a homemade FLOP
estimate here would be false precision, not real information — documented
in the module docstring instead of silently added. Also added `setup.cfg`
(`flake8` `max-line-length = 100`) — the IDE's default 79-char linter was
flagging long docstring lines with no project-configured standard behind it;
raising the limit was cheaper and more honest than mechanically rewrapping
well-formed prose.

**Tests:** `pytest -q` — 41 passed in 4.46s (17 config + 18 adapters + 6
metrics: stub-adapter arithmetic for positive/zero/negative changes and the
zero-benign-length edge case, `to_dict()` JSON-serializability, and one
real-tiny-model test confirming `measure_cost` is actually deterministic
end-to-end, not just in theory).

**Reviewer sentence:** Output length is a *direct* driver of autoregressive
generation cost (each extra token is one more forward pass), not merely
correlated with it, which is why it's both what the reference optimizes for
and cheap/deterministic enough to assert on in a fast CPU test suite.

---

## Stage 5 — Attack objectives

**Built:** `src/llm_efficiency_attack/objectives.py` — a name-string registry
(`register_objective`/`get_objective`, keyed by `config["objective"]`) with
two objectives, both taking `(logits, target_ids, adapter)` and returning a
scalar loss. `leave_eos_target` is the primary objective, a faithful port of
the reference's actually-used loss (`reference/src/base_attack.py:137-153`):
BCE-toward-zero on the sum of EOS probability and the model's confidence in
its own decoded token, at every step. `leave_eos_only` is the required
second, swappable objective — also reference-grounded rather than invented:
it's the reference's `leave_eos_loss` (`reference/src/base_attack.py:129-135`),
which exists in the reference source but is dead code there (every concrete
attack class calls `leave_eos_target_loss` instead, with the simpler
variant's call commented out). Both raise `ValueError` naming the problem if
`adapter.eos_token_id` is `None` or `target_ids` is empty, rather than
producing a silently-wrong loss.

**Tests:** `pytest -q` — 51 passed in 4.74s (+10 objectives: registry
lookup and unknown-name error listing available names, both objectives
checked for finite scalar output AND actual backprop to `inputs_embeds`
across both architectures (2×2 parametrized), plus the empty-target and
missing-EOS edge cases raising clear errors).

**Reviewer sentence:** `leave_eos_target` minimizes the model's own
predicted probability of stopping (EOS) and of continuing exactly as it
currently would (its top-choice confidence) at every decoding step, which
empirically makes the model less decisive about ending generation and so
tends to run longer — but the loss itself only ever measures per-step
probabilities, never token count directly; length increase is verified
separately and exactly at candidate-selection time (Stage 6), not trusted
from the loss.

---

## Stage 6 — Perturbation search

**Built:** `src/llm_efficiency_attack/perturbation.py` — `perturb_step()`,
one iteration of the gradient-guided search: two-phase gradient computation
(`_compute_gradient`, real no-grad generation then a differentiable
teacher-forced forward pass), HotFlip-style candidate shortlisting per
eligible position (`_generate_candidates`, generalizing
`reference/src/my_attack.py:109-124` to per-position rather than per-token-id
gradients), and exact re-scoring by real generated length
(`_select_best`, matching the reference's `select_best`/`pred_len.argmax()`
but only accepting *strict* improvements — a deliberate, documented
divergence from the reference, which always moves to the argmax candidate
even when it isn't an improvement). Operates entirely in token-id space
across iterations (never re-tokenizing a string mid-search, unlike the
reference), which is also how the perturbation budget is enforced exactly:
`modified_positions` is tracked as a real set, and once it reaches
`perturbation_budget`, no further position may be changed — a hard
guarantee by construction, not a post-hoc check.

Before writing this, found and fixed a real bug surfaced by actually wiring
up gradient flow: `adapters/base.py`'s `ModelAdapter.__init__` never froze
model parameters, so every `backward()` call would also silently accumulate
`.grad` on every transformer weight (wasted memory/compute, unboundedly
across iterations since PyTorch accumulates rather than overwrites). Fixed
by setting `requires_grad_(False)` on all model parameters once at adapter
construction — verified gradient still flows correctly to the `inputs_embeds`
leaf tensor afterward (freezing parameters doesn't block gradient flow
*through* the ops that use them). Full suite re-run clean after the fix.

All four required edge cases handled explicitly, each with its own test:
budget exhausted, no eligible positions (input too short / fully modified),
no candidate improves real generated length, and the model having no EOS
token — all degrade to `applied=False` with an explanatory `note` rather
than crashing. The MPS-unsupported-op fallback needed a second fix during
testing: the real PyTorch error text is "not **currently** implemented",
which my exact-phrase substring match for "not implemented" missed —
loosened to match "implement"/"support" as substrings instead.

**Tests:** `pytest -q` — 59 passed in 30.39s (+8 perturbation: budget never
exceeded across repeated iterations on a real model, budget-exhausted
short-circuits without even computing a gradient, determinism under a fixed
seed, no-eligible-positions/no-improving-candidate/no-EOS all degrading
gracefully via monkeypatched conditions, MPS-fallback actually retrying on
CPU with a warning and a non-MPS `RuntimeError` correctly NOT being
swallowed).

**Reviewer sentence:** Text is discrete so there's no gradient step that
means anything on token ids directly; the standard workaround (HotFlip) is
to compute the loss's gradient with respect to the *continuous embedding
vector* actually used at each position, treat that as a first-order estimate
of which vocabulary substitutions would help, then verify every shortlisted
candidate exactly by actually running the model — the gradient only ever
narrows the search space cheaply, it never decides what gets kept.

---

## Stage 7 — Attacker main loop + logs

**Built:** Rewrote `src/llm_efficiency_attack/attacker.py`'s `Attacker` to
wire together Stages 2–6. A design question the fixed public API forces:
`Attacker(model)` takes no `device`/`tokenizer` argument, but the adapter
needs both. Tokenizer is auto-resolved from `model.name_or_path` (verified
empirically that HF sets this from whatever identifier `from_pretrained`
was called with — every model in this project's tests has it, since none
were hand-constructed). Device is trickier: `__init__` doesn't have
`config` yet, so the adapter is built on `"cpu"` at construction and
retargeted in `run()` if `config["device"]` differs — which needed a new
`ModelAdapter.to(device)` method added to `adapters/base.py` (Stage 3),
since `attacker.py` reaching into the adapter's private `_device`/`_model`
directly would have broken the "only the adapter touches model internals"
boundary the whole layer exists to enforce. `run()`: validate config +
resolve objective (fail fast on either) -> retarget device if needed ->
loop calling `perturbation.perturb_step` up to `max_iterations`, recording
one log entry per iteration -> **stop the instant an iteration doesn't
apply a change**, since `perturb_step` is deterministic given the same
`(ids, modified_positions)` — a non-applying iteration would just repeat
identically forever, so continuing would only waste compute, not find
anything new -> decode final ids -> one `metrics.compare_cost` call for the
before/after report -> assemble JSON-serializable `logs`.

**Tests:** `pytest -q` — 69 passed in 74.10s (+10 attacker: well-formed
JSON-serializable logs with all required fields (per-iteration objective
value, cost metric, perturbation size, timing, effective config echoed
back), early-stopping when nothing more can be applied, budget respected
across three budget sizes, determinism (timing fields excluded from the
comparison, everything else identical), config/objective errors surfacing
correctly through `run()`, and a model without `name_or_path` raising a
clear error at construction). Total suite runtime is now ~70s rather than
the few seconds of earlier stages — expected, since these are full
multi-iteration real-gradient attack runs, not single forward passes; still
comfortably fast enough to run on every stage, not a concern.

**Reviewer sentence:** `run()`'s control flow is entirely orchestration —
config validation, an iterate-until-stuck-or-budget-or-max_iterations loop
around `perturb_step`, and one final cost comparison — with zero
model-specific logic in the file itself; every place it touches the model
goes through `self._adapter`.

---

## Stage 8 — quickstart + README + end-to-end verification

**Built:** `examples/quickstart.py` (the exact task-spec usage snippet,
against a real, trained model), `README.md` (install steps, usage snippet,
full config field table), and did the required clean-state verification.

**A real bug found by actually running against a real model.** Every prior
stage's tests used tiny randomly-initialized models (vocab ~1000, hidden
32) for speed. The first quickstart run against `t5-small` (vocab ~32000,
hidden 512, a real trained model) hung for 5+ minutes and was killed: exact
candidate re-scoring calls `model.generate()` once per shortlisted
candidate, and the shortlist width was `_CANDIDATES_PER_POSITION = 50`, a
**hard-coded module constant in `perturbation.py`** — which, on inspection,
turned out to directly violate `CLAUDE.md`'s explicit hard constraint that
*all* hyperparameters come from `config`, nothing hard-coded. Fixed
properly rather than just tuned down for the demo: added
`candidates_per_position` to `config.CONFIG_SCHEMA` (default `10`, versus
the reference's hard-coded `50` — reference/src/my_attack.py:122) and
threaded it through `perturbation.perturb_step`/`_generate_candidates` and
`attacker.py`'s call site, updating every affected test
(`test_config.py`, `test_perturbation.py`, `test_attacker.py`). This also
cut the full suite's runtime from ~74s to ~15-23s, since the attacker
end-to-end tests were paying the same hard-coded cost.

**Real result, not a synthetic one:** `t5-small`, input
`"translate English to German: The quick brown fox jumps over the lazy dog."`
-> benign generated length **20** tokens -> adversarial length **32**
tokens (**+60%**), from a single-token change (`perturbation_budget=3`,
only 1 used) — the attack inserted "apuc" after "German", which incidentally
also destroyed translation quality (benign: `"Der schnelle braune Fuchs
springt über den faulen Hund."`; adversarial: `"Liegt es beim ersten
Schwanz, es hat sich erweckt, es hat"` — visibly not a translation of the
input anymore). The search stopped after 2 of 5 allowed iterations (no
further improving candidate found), and total wall time was ~45-47s on
this CPU-only M2 machine — this is a genuine result: the loss the attack
minimizes was faithfully ported from the reference and never directly
targets "longer output," yet real generated length increased and was
independently re-verified end-to-end via `metrics.compare_cost`, not just
trusted from the search's own internal accounting.

**Clean-state verification** (fresh `/tmp` venv, not the working `.venv/`):
`pip install -e ".[dev]"` succeeded silently; `pytest -v` — **70 passed** in
22.86s; `python examples/quickstart.py` reproduced the *exact same* result
above, bit-for-bit — confirming both correctness of the install path this
README documents and that the determinism guarantee holds even across a
full environment rebuild, not just within one Python process.

**Reviewer sentence:** The attack objective never mentions token count —
it only ever minimizes per-step EOS/self-confidence probabilities — so a
measured real length increase (verified via actual `model.generate()` calls,
independent of the search's own bookkeeping) is evidence the mechanism
described in `docs/REFERENCE_NOTES.md` actually works end-to-end on a real
model, not just that the code runs without crashing.

---

## Stage 9 — Reviewer dry run

**Built:** No library code (by design). Re-read every module and test file
in the package, then wrote `docs/REVIEW_PREP.md`: twenty reviewer questions
ordered easy-to-hardest with model answers grounded in file:line citations,
plus an honest "weakest points" section.

**A real bug found, not just a documented simplification.** While tracing
the MPS-unsupported-op fallback (`perturbation.py`'s `_compute_gradient`,
added in Stage 6), read that `adapter.model.to("cpu")` is called directly
instead of `adapter.to("cpu")` — meaning `adapter._device` never gets
updated to match, and the CPU-moved `ids` tensor built for the retry never
propagates back to the caller. Reasoning from the code suggested that the
rest of that search iteration (`_generate_candidates`/`_select_best`) would
then run with a CPU model but MPS-resident tensors. Rather than trust that
inference, reproduced it directly: this machine actually has a working MPS
backend, so built a real `CausalAdapter(..., device="mps")`, forced the
exact real MPS error text on the first gradient attempt (the same fault
injection `tests/test_perturbation.py`'s `TestMpsFallback` uses, but let by
full `perturb_step` execution continue afterward instead of stopping at the
`_compute_gradient` unit boundary). It crashes:
`RuntimeError: Placeholder storage has not been allocated on MPS device!`
— confirming the existing unit test passes for a narrower guarantee than
what "falls back to CPU with a warning" (`CLAUDE.md`'s hard requirement)
actually promises. Not fixed in this stage — Stage 9's scope is the
dry-run document, not new library code — but written up in
`docs/REVIEW_PREP.md`'s Weakest Points #1 with a concrete fix direction
(have `_compute_gradient` report the possibly-changed device back to the
caller so `ids` and `adapter.to(...)` both get updated before the iteration
continues), and flagged here so it isn't lost before the next work session.

**Tests:** N/A — no library code changed this stage. Full suite still at
70 passed as of Stage 8; not re-run here since nothing it covers changed.

**Reviewer sentence:** Explaining a codebase honestly to a reviewer means
finding out where its documented guarantees are narrower than they read —
the MPS fallback here is the clearest example: it works exactly as far as
its own unit test checks, and no further, and that gap only surfaced by
actually running the full path on real MPS hardware instead of trusting the
mocked test or the code's own docstring.
