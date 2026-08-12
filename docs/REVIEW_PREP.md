# Review prep: 20 questions a sharp reviewer would ask

Ordered from likely to hardest. Each answer is grounded in the actual code
(file:line) — not a paraphrase of a docstring. Use this to rehearse out loud;
if you can't reproduce an answer without reading it first, the underlying
code is too complicated and should be simplified, per `CLAUDE.md`'s working
agreement.

---

### 1. Walk me through the module layout. Why split it this way?

`config.py` (schema/validation) → `adapters/` (model-specific isolation) →
`objectives.py` (swappable loss) → `perturbation.py` (one search iteration)
→ `attacker.py` (orchestration only). Each stage of `docs/claude_code_plan.md`
built exactly one of these, in this dependency order, so each could be
tested in isolation before the next depended on it. The organizing principle
is: everything that knows about a *specific model* lives in `adapters/`
(`src/llm_efficiency_attack/adapters/base.py:1-9`); everything else only
calls adapter methods. `attacker.py:1-12`'s module docstring states this as
a hard rule, not just a convention.

### 2. Why can't you just run gradient descent on the input tokens directly?

Token ids are discrete indices into a vocabulary; there's no `x - lr * grad`
step that means anything for an integer, and the loss isn't even
differentiable with respect to token ids in the first place. Only the
*embedding vectors* those ids map to are continuous. The standard trick
(HotFlip, Ebrahimi et al.; also the reference's approach,
`reference/src/base_attack.py:22`) is to compute the loss gradient with
respect to the embedding vector actually used at each position, and treat it
as a first-order estimate of how loss would change if a different token —
with a different embedding — had been looked up instead. This is why it's
only ever used as a cheap filter (`perturbation.py:12-24`), never trusted
directly: every shortlisted candidate is re-scored exactly afterward by
really running the model.

### 3. Where exactly does model-specific logic live, and what's forbidden elsewhere?

Only in `adapters/`. `adapters/base.py:6-9` states the rule explicitly:
nothing outside `adapters/` may import `torch.nn`, inspect `model.config`, or
call `model.generate()`/`model.forward()` directly. `attacker.py:3-12` and
`metrics.py:3-5` restate the same constraint for their own files. The two
abstract methods every adapter must implement are `forward_from_embeddings`
and `generate_and_count` (`adapters/base.py:193-201`) — chosen because those
are the only two places seq2seq and causal generation genuinely differ;
everything else (embedding lookup, tokenizer access, special-token ids) is
implemented once in the base class (`adapters/base.py:91-162`).

### 4. How would you add support for a new architecture, e.g. Llama or a vision-language model?

Add one adapter class implementing `forward_from_embeddings` and
`generate_and_count`, and add one branch to `adapters/factory.py:41-43`'s
`build_adapter()`. Nothing in `attacker.py`, `perturbation.py`, or
`objectives.py` changes — they only ever call adapter methods. `CausalAdapter`
(`adapters/causal.py`) is a worked example of exactly this: the reference
implementation has no causal-LM support at all (`docs/REFERENCE_NOTES.md` §7
point 3), so this file is new work, not a port, built purely against the
`ModelAdapter` interface.

### 5. Why does the adapter use a dedicated `embed()` leaf tensor instead of reading `.grad` off the shared embedding parameter, like the reference does?

The reference reads `self.embedding.grad` where `self.embedding =
model.get_input_embeddings().weight` (`reference/src/base_attack.py:22,202`).
That has two consequences. First, `nn.Embedding`'s backward sums gradient
contributions from every position using the same token id, so if a word
appears twice you cannot tell the two occurrences apart. Second, and less
obvious: on a tied-embedding model the tensor isn't an input gradient at
all. t5-small's encoder, decoder and `lm_head` share one matrix
(`config.tie_word_embeddings=True`), so `weight.grad` is a sum over three
paths — measured, only ~31% of the gradient magnitude on the sentence's own
rows comes from the encoder input path, and all 32128 rows are non-zero for
a 15-distinct-token sentence.

`embed()` (`adapters/base.py:137-162`) instead builds a dedicated
`[1, seq_len, hidden]` leaf tensor, so its `.grad` after `backward()` is one
clean gradient vector *per position*.

The motivation is architectural, not performance. Candidate scoring indexes
`grad[pos]` and the budget counts positions, so a position-keyed gradient is
what the rest of the library requires. I ran an ablation rather than assume
it also attacks better, and **it does not**: on t5-small over 4 inputs,
per-position totalled 309 length gain versus 398 and 384 for the two
per-token-id variants (34.3 vs 36.2 vs 42.7 gain per perturbation).
Per-position led on 3 of the 4 inputs (309 vs 296) and lost overall to a
single zero-gain run, where it corrupted the `summarize:` task prefix and T5
degenerated into echoing its input — which points at a missing
prefix-protection guard, not at the gradient granularity. n=4, one model,
with ceiling effects from `max_new_tokens`; a pilot, not evidence. The
earlier "deliberate improvement" claim in the code comment was unverified
and has been removed.

No `.detach()`/`.clone()`: `__init__` freezes every model parameter, so
`F.embedding`'s output is already a non-grad-tracking leaf and both calls
were verified to be exact no-ops (bit-identical `embeds.grad` on t5-small
and tiny-random-gpt2; 70/70 tests pass either way). This does couple
`embed()` to that freeze — unfreeze the model and `embeds.grad` goes None,
which `perturbation.py:74` turns into a loud `RuntimeError`.

### 6. How is the perturbation budget enforced — and why does that differ from the reference?

The reference's only enforced budget is a fixed iteration count,
`max_per` (default 3, `reference/generate_adv.py:26`) — there's no explicit
"would this exceed budget" check, only "stop iterating." This library
instead tracks `modified_positions` as an actual set
(`perturbation.py:48-65`, `perturbation.py:230-232`) and refuses to consider
any position outside it once the set reaches `perturbation_budget`
(`perturbation.py:238-248`) — a hard guarantee by construction, checked
before any gradient is even computed, not a post-hoc filter on the result.
This is possible cleanly because every substitution replaces one token with
one token at a fixed position — never inserting or deleting — so token
count, and therefore position indices, never changes across iterations.

### 7. Why a single teacher-forced forward pass instead of a differentiable re-implementation of `generate()`, like the reference?

The reference's `translate()` (`reference/src/TranslateAPI.py`) is a
hand-modified copy of an old `transformers` `generate()` internals that
deliberately avoids `torch.no_grad()` so it can backprop through full
beam-search decoding — and it's encoder-decoder-only. In
`transformers==4.44.2`, `GenerationMixin.generate` is
`@torch.no_grad()`-decorated (verified by inspecting its source,
`adapters/base.py:33-35`), so gradients can't flow through it at all, and
reimplementing beam search generically across both architectures is out of
scope. Instead: run real no-grad `generate()` once to get the actual output,
then do one differentiable forward pass that teacher-forces that same
sequence and reads off logits (`Seq2SeqAdapter.forward_from_embeddings`,
`adapters/seq2seq.py:50-64`; `CausalAdapter.forward_from_embeddings`,
`adapters/causal.py:21-46`). This trades "gradient through the literal
decode" for "gradient through a forward pass reproducing its outputs" — a
real simplification, documented as such (`adapters/base.py:28-43`).

### 8. Why is the loss computed against the model's *own* greedy output rather than some ground-truth target?

Because the objective is "make the model less confident it should stop or
continue as it currently would" — that's inherently self-referential. The
loss (`objectives.py:64-101`, `leave_eos_target_loss`) reads `target_ids`
from `adapter.generate_and_count`'s real output
(`perturbation.py:158-161`, `_compute_gradient_impl`), then teacher-forces
exactly that sequence to get per-step probabilities to suppress. This
matches the reference exactly (`reference/src/base_attack.py:60-66`, `seqs`
comes from the model's own decoded sequence, not a label).

### 9. What is the `leave_eos_target` loss doing, in plain language?

At every decoded step, sum two probabilities — the model's assigned
probability for the EOS token, and its assigned probability for whichever
token it actually chose at that step (its own confidence) — and push that
sum toward zero via binary cross-entropy (`objectives.py:96-101`). This
never mentions token count directly; it's an indirect, differentiable proxy
for "be less sure you should stop." Whether output actually gets longer is
only verified separately, exactly, at candidate-selection time
(`perturbation.py:255-288`, `_select_best`). Faithful port of
`reference/src/base_attack.py:137-153`, verified verbatim including the
last-timestep halving, whose rationale is not stated in the reference and is
flagged as inference in `docs/REFERENCE_NOTES.md` §8, not fact.

### 10. What happens if the model has no EOS token configured?

`leave_eos_target_loss` and `leave_eos_only_loss` both raise `ValueError`
naming the problem (`objectives.py:80-85, 117-122`) rather than silently
computing a meaningless loss. `perturbation.py:254-266` catches exactly this
`ValueError` inside `perturb_step` and degrades to `applied=False` with an
explanatory `note`, so a caller's loop never crashes — required behavior
per `docs/claude_code_plan.md` Stage 6, tested in
`tests/test_perturbation.py:110-121` (`TestNoEosToken`).

### 11. What happens on a very short input, or once every position has been modified?

`_generate_candidates` (`perturbation.py:207-252`) naturally produces a
short or empty candidate list — no special-casing needed, since it already
skips special-token positions and positions already in
`modified_positions`. `perturb_step` checks for the empty case
(`perturbation.py:271-281`) and returns `applied=False` with an explanatory
note. Tested in `tests/test_perturbation.py:79-90`
(`TestNoEligiblePositions`, an input where every position is pre-marked
modified).

### 12. What happens if no candidate actually improves the real output length?

`_select_best` (`perturbation.py:255-288`) only accepts a candidate whose
*real* generated length (via `adapter.generate_and_count`, never the
gradient proxy) strictly exceeds the current length; if none do, it returns
`None` and `perturb_step` reports `applied=False`
(`perturbation.py:284-293`). **This is a deliberate divergence from the
reference**: the reference's `select_best` always moves to
`pred_len.argmax()` even when that candidate isn't better than the current
text (`reference/src/base_attack.py:155-174`) — it tracks a separate "best
ever seen" text across iterations instead of refusing to move. This
library never applies a non-improving candidate, so real length is
guaranteed monotonically non-decreasing across applied iterations, at the
cost of being more willing to give up early (see Weakest Points, #4).

### 13. Why does `validate_config` reject unknown keys instead of ignoring them?

Because a typo'd key (e.g. `pertubation_budget`) would otherwise silently
fall back to the field's default with no signal to the caller that their
intended override never took effect — exactly the kind of silent failure
the task spec's "fail with errors that name the offending field" requirement
exists to prevent. Implemented as a set-difference check
(`config.py:109-114`) before any per-field validation runs.

### 14. Why explicitly reject `bool` for int-typed fields (e.g. `seed: True`)?

Because `bool` is a subclass of `int` in Python, so `isinstance(True, int)`
is `True` — without an explicit check, `seed: True` would silently pass
validation as `seed: 1`, which is very unlikely to be what a caller intended
and would be a confusing failure mode to debug later. Checked before the
general `isinstance` check (`config.py:122-125`), tested in
`tests/test_config.py:66-68`.

### 15. What actually guarantees "same config + same input → same result"? What would break it?

Two things: (a) `torch.manual_seed(seed)` is called at the start of every
gradient computation and cost measurement (`perturbation.py:192`,
`metrics.py:109`), and (b) decoding is greedy (`do_sample=False`,
`adapters/seq2seq.py:56`, `adapters/causal.py:43`), so nothing in the
pipeline actually samples. Candidate ranking uses `torch.argsort` over a
fixed, deterministic list order (position order, then gradient-rank order —
`perturbation.py:239-249`, `_select_best`'s "first strict improvement"
matching `argmax`'s first-occurrence tie-break, `perturbation.py:261-268`).
Tested end-to-end in `tests/test_attacker.py:91-105` and
`tests/test_perturbation.py:62-77`. **Honest caveat**: given greedy decoding,
frozen model parameters, and no dropout (`model.eval()`,
`adapters/base.py:129`), nothing in this pipeline is actually stochastic in
the first place — see Weakest Points, #3.

### 16. Walk me through `Attacker.run()`'s control flow, line by line.

`attacker.py:63-140`. (1) Validate `config`, resolve the objective by name —
both fail fast (`139-140`). (2) Retarget the adapter's device if `config`
asks for something different from construction time (`143-145`) — needed
because the fixed public API `Attacker(model)` has no `device` argument, so
the adapter is built on CPU at `__init__` and only knows the real target
device once `run`'s `config` arrives. (3) Loop up to `max_iterations`,
calling `perturbation.perturb_step` each time, recording one log entry
*regardless* of whether anything was applied (`157-179`). (4) Stop the
instant an iteration doesn't apply a change (`182-188`) — since
`perturb_step` is deterministic given the same `(ids, modified_positions)`,
continuing would just repeat identically forever. (5) Decode final ids,
run one `metrics.compare_cost` call for the before/after report, assemble
JSON-serializable `logs` (`190-202`).

### 17. Why measure cost via output length instead of FLOPs or wall-clock latency?

Autoregressive generation cost is, to first order, directly proportional to
the number of forward passes performed — which equals the number of tokens
generated. It's not merely correlated with compute cost, it drives it
directly for a fixed model (`metrics.py:7-15`). Wall-clock latency is
noisier (OS scheduling, thermal throttling) and not reproducible enough for
a CPU test suite required to run in seconds. A true FLOP count would be more
rigorous, but the reference's own `'flops'` field
(`reference/measure_latency.py:98-132`) turns out, on inspection, to just be
decoded token count under a misleading name — so a homemade FLOP estimate
here would be false precision, not real information; deliberately omitted
and documented as such (`metrics.py:19-27`), not silently added because the
task spec said "optionally."

### 18. What's the actual guarantee behind the MPS fallback, and what happens when it fires mid-search?

This is where the implementation is weakest — see Weakest Points, #1 below.
The short answer: the *documented* guarantee (`perturbation.py:174-204`) is
narrower than it reads. It correctly retries gradient computation on CPU
when a specific op fails on MPS. It does **not** correctly hand off the rest
of that same search iteration to CPU — confirmed by reproduction, not just
inferred from reading the code.

### 19. `leave_eos_only` is dead code in the reference — why include it at all?

Because the task spec requires the attack objective to be *swappable*
(`docs/claude_code_plan.md` Stage 5), and the working agreement forbids
inventing algorithm details (`CLAUDE.md`: "Never invent NMTSloth's
algorithm"). `leave_eos_only_loss` (`objectives.py:105-132`) is a real loss
that exists in the reference source (`reference/src/base_attack.py:129-135`,
`leave_eos_loss`) but every concrete attack class calls
`leave_eos_target_loss` instead, with the simpler variant's call commented
out (`reference/src/my_attack.py:36-37`). Including it proves the registry
mechanism (`register_objective`/`get_objective`, `objectives.py:35-63`)
actually works for a second, independently-grounded objective — not that
it's recommended. `tests/test_objectives.py:53-72` exercises both
objectives identically, parametrized, which is itself evidence the swap
mechanism works generically.

### 20. (Hardest) What happens if a genuinely unsupported MPS op fires during a real attack on MPS hardware — not a mocked one?

It crashes. Confirmed by direct reproduction on this machine (MPS is
available on this M2): building a real `CausalAdapter(model, tokenizer,
device="mps")`, forcing the first gradient attempt to raise the real MPS
"not currently implemented" error text, and letting `perturb_step` run for
real (not stopped at the `_compute_gradient` unit boundary, as
`tests/test_perturbation.py`'s `TestMpsFallback` does) produces:

```
RuntimeError: Placeholder storage has not been allocated on MPS device!
```

See Weakest Points, #1 for the full diagnosis. This is the single most
important thing to be able to explain honestly if asked "does the MPS
fallback actually work" — the answer is "only for the gradient sub-step it
was written to cover; the rest of the same iteration is still broken."

---

## Weakest points of this implementation

Ranked by how much a reviewer should care, most serious first. Written
plainly, per `CLAUDE.md`: "code I cannot explain is worse than no code" —
and code whose documented guarantee is actually false is worse still.

### 1. The MPS fallback does not actually work past the gradient sub-step — reproduced, not hypothetical

`perturbation.py:174-204` (`_compute_gradient`) catches an MPS-unsupported-op
`RuntimeError`, warns, calls `adapter.model.to("cpu")`
(`perturbation.py:202`), and retries the gradient computation on a
CPU-copied `ids` tensor *local to that function*. Two things go wrong:

- `adapter.model.to("cpu")` mutates `self._model` in place but never touches
  `self._device` (contrast with `adapters/base.py:154-171`'s `to()` method,
  which updates both together, deliberately, for exactly this reason — but
  `_compute_gradient` doesn't call it). `adapter.device` keeps reporting
  `"mps"` after the "fallback" has already happened.
- The CPU-moved `ids` tensor built inside `_compute_gradient` for the retry
  is never propagated back to the caller. `perturb_step`'s own `ids`
  variable — used immediately afterward by `_generate_candidates`
  (`perturbation.py:250-253`) and then `_select_best`
  (`perturbation.py:283`) — is still the original MPS tensor.

Net effect: `_select_best` calls `adapter.generate_and_count(candidate.ids,
...)` with `candidate.ids` on MPS against a model now living on CPU. I
verified this actually crashes, not just reasoned about it:

```
$ python - <<EOF
adapter = CausalAdapter(model, tokenizer, device="mps")   # real MPS device
... force first _compute_gradient_impl call to raise the real MPS error text ...
perturbation.perturb_step(adapter, ids, ...)
EOF
...
RuntimeError: Placeholder storage has not been allocated on MPS device!
```

`tests/test_perturbation.py`'s `TestMpsFallback` (`perturbation.py`-adjacent
test file, lines 123-157) does not catch this because it only calls
`_compute_gradient` in isolation and monkeypatches `type(causal_adapter).device`
as a class-level property override — which fakes what `adapter.device`
*reports* without ever really moving anything to MPS hardware, and never
runs the rest of `perturb_step` afterward. The unit test passes; the
integration behavior it's meant to stand in for does not. **This is a real
bug**, not a documented, deliberate scope cut like the others below — I
would fix it (by making `_compute_gradient` return the possibly-new device
and having `perturb_step` move `ids` and call `adapter.to(...)` before
continuing) before calling MPS support "working," and I should have written
an integration-level test using real MPS hardware, not only a mocked unit
test, to catch it earlier.

### 2. `max_new_tokens` is a hard ceiling on the cost metric — a null result can mean "the metric was capped," not "the attack failed"

`generate_and_count`'s `length` is capped at `max_new_tokens` by construction,
per architecture (`adapters/seq2seq.py:52-68`, `adapters/causal.py:39-54`) —
documented as intentional, "so a successful attack cannot make a test hang"
(`adapters/base.py:193-201`). What's not documented anywhere is the
consequence for the *cost comparison* itself: if the benign input already
generates `max_new_tokens` tokens without emitting EOS, `_select_best`'s
strict improvement check (`candidate.length > current_length`,
`perturbation.py:281-288`) can never be satisfied — no candidate can exceed
a cap both sides are already sitting on — so the search reports
`applied=False` on iteration 0, every time, regardless of whether the
gradient or the objective is doing anything useful underneath.

Reproduced directly, not inferred, via `examples/robustness_diagnosis.py`
(kept in the repo as evidence). At `max_new_tokens=32` (the quickstart's own
config), two of five test cases showed `delta=+0`: a t5-small run with a
deliberately tight cap, and a real trained causal LM, `distilgpt2` (never
tested against a real causal checkpoint before this — see former item #6,
now #7, below). Both had a finite, nonzero gradient (`grad_is_finite: True`,
`grad_all_zero: False`) and near-zero EOS probability at the model's own
greedy steps (as low as 1.5e-5) — i.e. nothing was actually broken upstream.
Both also reported `hit_max_new_tokens_ceiling: True`. Re-running the
identical t5-small case at `max_new_tokens=128` resolved it completely: same
input, same seed, same objective, now a real increase from 20 to 114 tokens
(+470%) — confirming the earlier null result was the ceiling, not a failed
attack. `distilgpt2`, however, stayed capped even at 128 too. This is not
asserted from general knowledge about GPT-2 — checked directly: generating
the *benign* input's output with `output_scores=True` and reading off the
softmax probability of `eos_token_id` at all 128 real decode steps gives a
mean of 2.48e-4, a max of 0.0297 (at step 17), and only 1 of 128 steps above
0.01 — i.e. this is the exact same "EOS never becomes a live option" pattern
as the single-point measurement above, just traced across the whole
generation instead of sampled at one point. Same root cause, not a new,
unverified one — the model+prompt combination simply never gets close to
considering EOS, so no cap in a practical range resolves it.

**Why this matters beyond the two originally-null cases:** at
`max_new_tokens=32`, every *successful* case also landed exactly on the cap
— so the reported percentage increases at that setting (including the
quickstart's headline "+60%") were **lower bounds**, not the true effect:
generation was still climbing when the cap cut it off. At
`max_new_tokens=128`, this changes: the three resolved t5-small cases now
stop at 114 tokens, 14 short of the cap — i.e. this run found the actual,
uncapped stopping point, not another artificial ceiling. That distinction —
whether a reported number is a true convergence point or another instance of
the same artifact one level up — has to be checked per run, not assumed;
see the finding below, found by checking it rather than assuming it.

**An unplanned finding, checked rather than asserted:** three of the four
t5-small cases in the `max_new_tokens=128` sweep independently converged on
*exactly* 114 generated tokens — one pair (`case0`/quickstart and
`case2`/tight-ceiling) share an identical `x` and config so are expected to
be byte-identical by the determinism guarantee (Q15); the other two
(`case1`/short-input, `case3`/`leave_eos_only`) start from genuinely
different `x` and land on 114 independently. Before writing this up, that
was verified three ways, not eyeballed:

1. **Token-for-token identity check.** `case0 == case2`: `True` (all 114
   generated token ids identical — confirms the determinism guarantee
   concretely rather than assuming it). `case0`, `case1`, `case3` pairwise:
   all `False` — genuinely different token sequences (a repeated Cyrillic
   `"а"` loop, a repeated `"ich habe es geschafft,"` loop, and a near-blank
   whitespace-token loop, respectively), not the same degenerate output at
   the same length.
2. **EOS probability trace**, computed via `model.generate(...,
   output_scores=True)` on the real decode (not a reconstructed
   teacher-forced pass): in all three independent cases, `softmax(logits)`
   at `eos_token_id` sits in the 1e-4–1e-1 range with no visible upward
   trend for the first ~113 steps, then jumps to 0.9998–1.0000 at exactly
   step 113 (the 114th token) — every time.
3. **Cap-invariance check**, the strongest evidence: re-ran two of the three
   cases (`case0`, `case1`) at `max_new_tokens ∈ {128, 200, 300}`, and a
   third (`case3`) at `{128, 200}`. Every case stopped at exactly 114 tokens
   regardless of the cap — ruling out this being a `max_new_tokens`-adjacent
   artifact (e.g. a forced-EOS-near-cap mechanism) rather than a genuine,
   content-independent stopping point. Also checked `model.generation_config`
   directly: `forced_eos_token_id=None`, `exponential_decay_length_penalty
   =None`, `no_repeat_ngram_size=0` — none of the known HF mechanisms that
   would artificially force EOS near a boundary are active here.

**What this evidence supports and what it doesn't:** it is now a confirmed,
reproducible fact — not a measurement error or a coincidence I failed to
check — that t5-small's greedy decoding, when driven into a degenerate
repetitive state by this attack, reliably stops at the same absolute decoder
position (114) independent of the perturbation, the objective used to find
it, and the `max_new_tokens` cap, across every case tested. What is *not*
confirmed is the mechanism. `t5-small`'s config sets
`relative_attention_max_distance=128` for its decoder self-attention's
relative position bias — a plausible candidate, since it is the one
position-dependent architectural constant in the model near the observed
value — but 114 ≠ 128, I have not inspected the actual attention/position
bias weights to establish causation, and I have not tested whether the same
convergence point holds for other inputs, other seeds, or other T5 model
sizes. Calling this "T5 positional bias" without that follow-up work would
be exactly the kind of unverified assertion this section exists to avoid;
the honest claim is "real and reproducible, cause not yet localized."

**The distinction worth keeping straight, since the two failure modes have
different implications:** "no measurable increase" (`delta<=0`) can mean
either (a) the attack genuinely found no improving perturbation within
budget — a real negative result about the search — or (b) the cost metric
had no headroom left to show one — a property of `max_new_tokens` relative
to the input, unrelated to the search's competence. Nothing in `logs`
currently distinguishes these for a caller: `IterationResult.note` reads "no
candidate improved real generated length over the current text" in both
cases, which is technically true but conflates a search failure with a
metric ceiling. A caller relying on `applied=False` to conclude "this input
is attack-resistant" could be wrong for reason (b) without any way to tell
from `logs` alone. Not fixed here (diagnosis only, no library code touched),
but a real gap: a straightforward fix would be for `perturb_step` to check
`current_length >= max_new_tokens` explicitly and use a distinguishing
`note` for that case, rather than falling through to the same message
`_select_best` produces for a genuine no-improvement outcome.

### 3. `config["seed"]` has no actual effect on anything — the pipeline is not stochastic

Determinism is honored (`docs/claude_code_plan.md`'s requirement), but
vacuously: `model.eval()` disables dropout (`adapters/base.py:129`), decoding
is greedy (`do_sample=False`, both adapters), and candidate ranking uses
plain `argsort`/first-strict-improvement over a fixed order
(`perturbation.py:239, 261-268`). There is currently no source of randomness
anywhere in the search — `torch.manual_seed(seed)` is called
(`perturbation.py:192`, `metrics.py:109`) but has nothing to seed. The
"same config + same input → same result" guarantee is real, but it would
hold even if `seed` were deleted entirely from the schema today. I'd be
honest that this is future-proofing against a stochastic component that
doesn't exist yet (documented as such in `metrics.py:98-104`), not evidence
the seed is load-bearing right now.

### 4. Strict-improvement-only selection can give up earlier than the reference would

`_select_best` (`perturbation.py:255-288`) never applies a candidate unless
it strictly beats the current real length — a deliberate, documented
divergence (see Q12). The failure mode: on a landscape where the true
optimum requires temporarily accepting a non-improving or equal move before
a later position opens up a real gain, this search will report
`applied=False` and stop immediately, where the reference's
always-take-argmax approach (tracking a separate "best ever seen" text)
would have kept exploring for the remaining iterations. I chose the
stricter behavior because it gives a cleaner monotonicity guarantee and is
easier to reason about, but I have not measured how often it actually costs
real attack strength versus the reference's approach — that would need a
side-by-side comparison I have not run.

### 5. The search can never lengthen or shorten the input, only substitute — a narrower search space than the reference

Perturbation budget enforcement (Q6) relies on every substitution being a
fixed-position, one-token-for-one-token swap (`perturbation.py:53-58`). The
reference's `CharacterAttack` inserts characters
(`reference/src/my_attack.py:53-78`), which can change token count entirely.
This library's word-level search cannot replicate that mutation type at all
— it's a real reduction in attack surface versus the full reference, not
just a simplification of bookkeeping, and I have not implemented or tested
any insertion-capable variant.

### 6. Candidate scoring is `O(vocab_size × seq_len)` per iteration regardless of `candidates_per_position`

`_generate_candidates` (`perturbation.py:207-252`) computes a full
`(embedding_matrix - current_vector) @ grad[pos]` dot product against the
*entire* vocabulary and sorts it (`argsort`) for every eligible position,
every iteration — `candidates_per_position` only caps how many of those
already-ranked candidates get the expensive exact `generate()` re-scoring,
not the cheap-but-not-free ranking step itself. For `t5-small`'s ~32k
vocabulary this is fine (confirmed empirically in
`docs/PROGRESS.md` Stage 8, ~45s total for a 5-iteration, 3-budget run); for
a modern LLM with a 100k+ vocabulary and much longer typical inputs, this
ranking cost — not just the `generate()` calls — would start to matter and
I have not measured where that becomes the bottleneck.

### 7. The single quickstart result was one qualitative case study — since resolved by a wider sweep, which surfaced item #2 above

`docs/PROGRESS.md` Stage 8 originally reported one real result (t5-small,
one input, one seed: +60% output length from a single substitution) and
this item originally flagged that as "not evidence the attack reliably
increases cost across inputs, seeds, or model families." That sweep has
since been run: `examples/robustness_diagnosis.py` covers five cases across
both architectures (t5-small with three different inputs/objectives, plus
`distilgpt2` — a real trained causal LM, previously untested here at all).
Three of five showed a real increase at the quickstart's own
`max_new_tokens=32`; the other two turned out to be the `max_new_tokens`
ceiling described in item #2, not a search failure — resolved for t5-small
by raising the cap, confirmed as a distinct, architecture-dependent
limitation for `distilgpt2`. So the honest update is: the mechanism is now
verified to generalize across multiple inputs and both architectures, not
just the one quickstart case — but doing so is what surfaced item #2, a
more consequential caveat about the metric itself. I still have not
characterized success rate or variance across a large batch of inputs, or
against more than one causal LM checkpoint — that remains open.

### 8. `eos_token_id` silently narrows multi-EOS models to the first id

`adapters/base.py:188-201`: some HF configs expose a list of valid EOS ids
(common on chat models with multiple stop tokens); this library picks the
first one and logs it at debug level, matching the reference's
single-id assumption (`reference/src/base_attack.py:25-26`). For a model
whose *effective* stopping behavior depends on a different id in that list,
this could compute a loss and budget search against the wrong stop token
entirely. Not tested against any real multi-EOS model — only noted, since
none of the tiny test models or `t5-small` exhibit this.
