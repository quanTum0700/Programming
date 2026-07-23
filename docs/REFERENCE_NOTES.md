# Reference notes: NMTSloth (FSE'22)

Source: `SeekingDream/FSE22_NMTSloth`, cloned into `./reference/` (gitignored).
All file:line citations below refer to that clone as of this writing. All
citations were spot-checked directly against the source files, not taken on
trust from the exploration subagent.

## 1. Plain-language explanation of the attack

NMTSloth is a white-box attack on neural machine translation models. The
attacker does not want to change *what* the translation means (that's a
correctness/robustness attack) — they want to make the model spend more
compute producing it. It does this by nudging the input sentence, one small
edit at a time, so that at every decoding step the model becomes *less
confident that it should stop*.

Autoregressive generation (translation, summarization, any seq2seq or causal
LM) decodes token-by-token and stops when it emits an end-of-sequence (EOS)
token, or hits a hard length cap. If you can suppress the model's EOS
probability at each step — without pushing it toward complete nonsense — it
keeps generating for longer, and "longer" here is a direct, measurable proxy
for latency and energy cost. The attack is entirely at the level of choosing
which characters/words to substitute in the *input*; the victim model itself
is untouched (its weights are frozen — `.backward()` is called only to get a
gradient *into* the embedding matrix, never to update it).

The mechanism has three moving parts, repeated for a fixed small number of
iterations (`max_per`, default 3 — reference/generate_adv.py:26):

1. **Score the current input.** Run the real model on the current (possibly
   already-perturbed) sentence and get its per-step output distribution.
2. **Compute a differentiable "keep going" loss** from those distributions —
   a proxy for "how likely is the model to stop soon" — and backpropagate it
   to the *input embedding matrix* (not the model weights) to get a gradient
   telling you, for every vocabulary token, roughly how loss would change if
   that token were substituted into the sentence.
3. **Generate substitution candidates using that gradient as a cheap filter**
   (there are three different candidate-generation strategies, one per
   attack variant — character edits, whole-word swaps, or BERT-guided
   POS-preserving word swaps), then **exactly re-score every candidate** by
   actually running the model on it and measuring real output length. Keep
   only the single best-performing candidate, discard the rest, and repeat.

Step 2 is a *cheap, approximate* signal (a linear/first-order estimate of
loss change) used only to cut the candidate search space down from
"every possible substitution" to "a shortlist worth actually trying." Step 3
is the *expensive, exact* signal that actually decides what gets kept — it
is what guarantees the attack never accepts a change that doesn't really
increase output length, because it measures real generated length, not the
proxy loss.

## 2. The objective, exactly as implemented

Defined in `reference/src/base_attack.py:137-153`, method `leave_eos_target_loss`,
shared by all three NMTSloth variants (`CharacterAttack`, `WordAttack`,
`StructureAttack` in `reference/src/my_attack.py`, each calling it from their
own `compute_loss`, e.g. `reference/src/my_attack.py:34-38`):

```python
def leave_eos_target_loss(self, scores, seqs, pred_len):
    loss = []
    for i, s in enumerate(scores):
        s[:, self.pad_token_id] = 1e-12
        softmax_v = self.softmax(s)
        eos_p = softmax_v[:pred_len[i], self.eos_token_id]
        target_p = torch.stack([softmax_v[iii, s] for iii, s in enumerate(seqs[i][1:])])
        target_p = target_p[:pred_len[i]]
        pred = eos_p + target_p
        pred[-1] = pred[-1] / 2
        loss.append(self.bce_loss(pred, torch.zeros_like(pred)))
    return loss
```
(`reference/src/base_attack.py:137-153`, verified verbatim)

At every decoded timestep `t` up to the current predicted length, this takes
two probabilities out of the model's softmax distribution over the
vocabulary:

- `eos_p[t]` — the probability the model assigned to the EOS token at step `t`.
- `target_p[t]` — the probability the model assigned to *the token it
  actually decoded* at step `t` (i.e., re-reading off the probability of its
  own greedy/beam choice from the distribution).

These two are summed (`pred = eos_p + target_p`) and pushed toward zero via
binary cross-entropy against an all-zeros target
(`self.bce_loss(pred, torch.zeros_like(pred))`). The very last timestep's
value is halved (`pred[-1] = pred[-1] / 2`) — plausibly because at the final
position the decoded token *is* EOS, so `eos_p` and `target_p` refer to the
same probability and would otherwise be double-counted; the code has no
comment confirming this, so treat it as inference, not a cited fact.

Interpretation: minimizing this loss simultaneously (a) suppresses EOS
probability directly, and (b) suppresses the model's confidence in its own
current decoding path generally, which in practice also tends to suppress
EOS since EOS is one of the top candidates near the natural end of a
sentence. The loss is **not** literally "maximize token count" — it's an
indirect, differentiable proxy. Actual length-maximization only happens at
candidate-selection time (§3 below), where real generated length is
measured exactly.

There is a second loss, `leave_eos_loss` (`reference/src/base_attack.py:129-135`),
which uses only `eos_p` without the `target_p` term. It exists in the class
but every `compute_loss` override calls `leave_eos_target_loss` and comments
out the `leave_eos_loss` call (e.g. `reference/src/my_attack.py:36-37`) — so
`leave_eos_loss` is dead code on the executed path, kept for reference /
ablation.

**No similarity or imperceptibility term is combined into this loss.** The
NMTSloth variants optimize purely for the EOS-suppression objective above;
`SITAttack`/`TransRepairAttack` are separate, non-gradient attack classes in
the same repo that optimize for something else entirely (semantic/structural
divergence, not efficiency) — see §5.

## 3. Gradient computation

Framework: PyTorch (`reference/src/base_attack.py:1`), models loaded via
`transformers.AutoModelForSeq2SeqLM` (`reference/utils.py:2-3, 42-43`).

The tensor differentiated is the **entire input embedding weight matrix**,
grabbed once at attack construction:

```python
self.embedding = self.model.get_input_embeddings().weight
```
(`reference/src/base_attack.py:22`)

In the main loop (`reference/src/base_attack.py:196-202`):

```python
loss = self.compute_loss([current_adv_text])
loss = sum(loss)
self.model.zero_grad()
loss.backward()
grad = self.embedding.grad
```

Because `self.embedding` is an `nn.Embedding`'s weight and only the rows
actually looked up during the forward pass participate in the loss, only
those rows get a non-zero `.grad` — but the *entire* matrix is exposed as
`self.embedding`, and candidate scoring (§4) indexes into the full matrix by
row, e.g. `self.embedding[tgt_t]`, meaning the same gradient tensor is used
both to identify which of the sentence's *own* tokens matter most (via
`grad[t]` for token id `t` present in the sentence) and to score *replacement*
candidates drawn from anywhere in the vocabulary.

This is the standard reason discrete text can't be attacked with plain
gradient descent: token ids are not continuous, so there is no meaningful
`x - lr * grad` step on them. The trick (shared with HotFlip, Ebrahimi et
al.) is to treat the *embedding lookup* as the differentiable surface —
compute the gradient of the loss with respect to the continuous embedding
vector that a token id maps to, then use that gradient as a first-order
estimate of how loss would change *if a different discrete token, with a
different embedding vector, had been looked up instead*. It is an
approximation (a linearization around the current embedding), which is
exactly why the code re-scores every candidate exactly afterward rather than
trusting the gradient estimate alone.

The forward pass producing the differentiated scores goes through
`compute_score` → `get_prediction` → `translate()`
(`reference/src/TranslateAPI.py`, a modified copy of an older
`transformers.generation_utils.GenerationMixin.generate` internals, called
with `output_scores=True`-equivalent behavior returning per-step logits).

## 4. Candidate generation & scoring — step by step

**Selection (shared, exact, no gradient involved)** —
`MyAttack.select_best` (`reference/src/base_attack.py:155-174`), decorated
`@torch.no_grad()`: takes a list of full candidate sentence strings, runs the
*actual* model generation on all of them (batched), computes each one's real
decoded length via `compute_seq_len`, and returns the single candidate with
`pred_len.argmax()`. This is what actually decides what gets kept — it is
ground truth, not a proxy.

**Candidate shortlisting (per variant, this session's focus is `WordAttack`
and `CharacterAttack` since they're the general-purpose ones; `StructureAttack`
depends on an auxiliary `bert-large-uncased` model and English POS tagging,
noted for completeness but flagged as English/NLTK-specific):**

- `WordAttack.token_replace_mutation` (`reference/src/my_attack.py:95-124`) —
  the HotFlip-style path, most directly generalizable:
  ```python
  for pos, t in enumerate(current_tensor):
      if t not in self.specical_id:
          cnt, grad_t = 0, grad[t]
          score = (self.embedding - self.embedding[t]).mm(grad_t.reshape([-1, 1])).reshape([-1])
          index = score.argsort()
          for tgt_t in index:
              if tgt_t not in self.specical_token:
                  new_base_tensor = base_tensor.clone()
                  new_base_tensor[pos] = tgt_t
                  candidate_s = self.tokenizer.decode(new_base_tensor)
                  new_strings.append(candidate_s)
                  cnt += 1
                  if cnt >= 50:
                      break
  ```
  (`reference/src/my_attack.py:109-124`)

  For every non-special token position `pos` in the sentence, and for its
  current token id `t`: compute, for *every* vocabulary row `e_v`, the
  first-order dot product `(e_v - e_t) · grad[t]` — the linear estimate of
  how loss changes if token `t` at this position were replaced by vocabulary
  token `v`. Sort ascending (most negative = most loss-*reducing*, i.e. most
  promising since we're minimizing) and take the first 50 non-special
  candidates. Each becomes one full candidate sentence (one substitution
  applied). Every position in the sentence contributes up to 50 candidates,
  all pooled into one list and handed to `select_best`.

  **Note on a dead branch**: an earlier loop in the same function
  (`reference/src/my_attack.py:99-107`, `for pos in modify_pos:`) is intended
  to pre-apply substitutions at already-modified positions, but `modify_pos`
  is initialized as `[]` in `run_attack`
  (`reference/src/base_attack.py:192`) and is never appended to anywhere in
  the codebase (checked via repo-wide grep) — so this loop body never
  executes. In practice every call considers all positions fresh each
  iteration, not a restricted/growing edit set. This is a fact about the
  reference implementation, not a discrepancy I am silently fixing — noting
  it because our generalized version should decide deliberately whether to
  replicate this dead-code behavior or add a real restriction, rather than
  inherit it by accident.

- `CharacterAttack.character_replace_mutation`
  (`reference/src/my_attack.py:53-78`) — ranks *token ids* (not
  position/candidate pairs) by summed gradient magnitude
  (`important_tensor = (-grad.sum(1)).argsort()`), walks that global ranking
  until it finds a token id that is actually present in the current
  sentence and longer than one character, then generates every possible
  single-character insertion (from
  `string.punctuation + string.digits + string.ascii_letters`) and every
  single-character case flip of that one token's surface form as candidate
  strings — stopping after the *first* token id that yields any candidates.
  This is character/subword-level noise, not really "gradient-guided" in the
  same HotFlip sense as `WordAttack` (the gradient is only used to pick
  *which token* to perturb, not which replacement).

Both funnel their candidate list into the same `select_best` for exact
re-scoring, so the shortlisting strategy is swappable independent of the
selection/scoring step.

## 5. Perturbation budget (epsilon) enforcement

The reference implementation's only enforced budget is a fixed **iteration
count**, `config['max_per']` (default 3, `reference/generate_adv.py:26`),
used directly as the loop bound:

```python
pbar = tqdm(range(self.max_per))
```
(`reference/src/base_attack.py:194`)

Each iteration commits exactly one accepted substitution (whatever
`select_best` returns), so after `max_per` iterations at most `max_per`
edits have been applied relative to the original sentence — but there is no
explicit "would this exceed budget, so reject" check; the budget is enforced
purely by not iterating further. If an iteration produces zero candidates,
or the forward/backward pass raises, `run_attack` returns early with
`False` (`reference/src/base_attack.py:213-216`). There is no separate cap
on *how much* a single substitution can change the text (e.g. no
character-edit-distance or token-count-changed cap within one iteration) —
budget is purely "number of accepted iterations."

## 6. Efficiency cost measurement

The metric the attack itself optimizes for and records during search is
**decoded output length**: `compute_seq_len`
(`reference/src/base_attack.py:45-49`) counts non-pad tokens in the
generated sequence; `adv_his` tuples of `(text, length, elapsed_time)` are
accumulated through `run_attack` (`reference/src/base_attack.py:191, 212`).

Separately, post-hoc scripts measure real-world cost on saved adversarial
examples:
- `reference/measure_latency.py` — wall-clock latency (`time.time()` around
  repeated `model.generate()` calls) and energy (`pyRAPL` on CPU,
  `pynvml` power sampling on GPU). Its `'flops'` field
  (`reference/measure_latency.py:98-132`) is actually just decoded output
  length, not a real FLOP count — a naming choice worth knowing so we don't
  assume the reference does true FLOP accounting anywhere; it doesn't.
- `reference/measure_loops.py` — relative increase ratios between original
  and perturbed inputs' recorded cost fields.
- `reference/overhead.py` — wall-clock cost of running the *attack search
  itself* (not the victim model), from the third element of each `adv_his`
  tuple.

For our library, output length is the metric that is both what the
reference attack directly optimizes and validates against, and the only one
that is cheap and deterministic enough to assert on in fast CPU tests — this
is the basis for Stage 4's cost metric design.

## 7. Model-specific assumptions to abstract into the adapter layer

These are the concrete places the reference code assumes properties of a
specific model/tokenizer, and therefore the list our adapter interface
(Stage 3) needs to cover:

1. **`model.get_input_embeddings().weight`** as the single source of
   embedding vectors for both reading (which rows are "in the sentence") and
   writing (candidate token vectors) — `reference/src/base_attack.py:22`.
2. **`model.config.eos_token_id`, `model.config.pad_token_id`** read
   directly off the HF config object — `reference/src/base_attack.py:25-26`.
3. **Encoder-decoder-only generation internals.** `reference/src/TranslateAPI.py`
   repeatedly branches on `module.config.is_encoder_decoder` and calls
   encoder-decoder-only HF helpers (`_prepare_decoder_input_ids_for_generation`,
   `_prepare_encoder_decoder_kwargs_for_generation`) that do not exist for
   decoder-only/causal models. This is the single biggest generalization gap
   for our task, since we must support causal LMs too — the reference simply
   does not attempt this.
4. **`tokenizer.all_special_tokens` / `all_special_ids`** assumed to exist
   in the standard HF `PreTrainedTokenizer` shape —
   `reference/src/base_attack.py:23-24`.
5. **Beam-search-shaped generation config**: `config['num_beams']`,
   `config['num_beam_groups']` passed straight into HF beam search
   (`reference/src/base_attack.py:29-30`) — our generalized cost metric
   needs to work under greedy decoding too, since beam search is not
   guaranteed comparable/deterministic across arbitrary architectures in the
   same way.
6. **Per-tokenizer-family hard-coded subword marker** (`space_token`):
   `'▁'` for SentencePiece models, `'</w>'` for BPE models
   (`reference/utils.py:8` and the per-model branch in `load_model`), used
   to strip subword markers before character-level mutation
   (`reference/src/my_attack.py:61-64`). Not auto-detected from the
   tokenizer — a per-model constant maintained by hand.
7. **A hard-coded model registry** (`reference/utils.py:11-19`,
   `MODEL_NAME_LIST`) with an if/elif chain in `load_model`/`load_dataset`
   mapping five specific HF repo IDs to loading logic and local dataset
   paths — adding a model means editing this chain. Our library must not
   require this: swapping `model` must require no library-code change.
8. **`StructureAttack`/`SITAttack`** additionally hard-code a *second*
   auxiliary model (`bert-large-uncased` via `BertForMaskedLM`) plus
   `nltk.pos_tag`, which assumes English source text — this is a
   variant-specific dependency, not a core adapter requirement, and I am
   treating it as out of scope for the general adapter interface (it belongs
   to one candidate-generation strategy, not the attack core).
9. **Language-specific tokenization for non-attack purposes**:
   `SEAttack.split_token` special-cases Chinese via `jieba.cut`
   (`reference/src/base_attack.py:114-119`) — irrelevant to
   `MyAttack`/NMTSloth proper (only used by `SITAttack`/`TransRepairAttack`),
   noted for completeness.

Also worth recording: `reference/src/seq2seq.py` (a hand-written GRU
seq2seq module) is **never imported anywhere else in the repo** (verified by
grep across `src/__init__.py`, `utils.py`, `generate_adv.py`, `find_adv.py`)
— it is dead code on the executed path. I'm not treating it as evidence of
anything about custom-architecture support.

## 8. Open questions

- **Why is the last loss timestep halved** (`pred[-1] = pred[-1] / 2`,
  `reference/src/base_attack.py:147`)? My reading (§2) is a plausible
  double-counting explanation, but there is no comment or docstring
  confirming this, and I have not found it stated in the (unread, out of
  scope) paper text. Flagging as inference, not fact.
- **Provenance of `SITAttack`/`TransRepairAttack`.** These do not appear to
  originate from the NMTSloth paper itself (they optimize for
  semantic/structural divergence, not efficiency, and share no code path
  with `MyAttack`) — the README only credits `my_attack.py` to NMTSloth and
  `baseline_attack.py` to Seq2Sick/NoisyError, without crediting SIT/TransRepair
  explicitly. I could not determine their exact source paper from the code
  or README alone.
- **Whether `reference/src/seq2seq.py` (custom GRU model) was ever used in
  any reported experiment.** It's dead code in the current repo snapshot; I
  cannot tell from the code whether it was used in an earlier version or a
  result not reproduced by this release.
- **`reference/online_demo.py`, `transfer.py`, `retrain.py`,
  `train_detector.py`, `spider.py`, `study_length.py`** were not read in
  detail — out of scope for the 8 points above (entry point, loss, gradient,
  candidates, budget, cost metric, architecture assumptions, divergences).
  If any later stage needs them (e.g. transferability claims), they should
  be read then, not assumed from filenames now.
- **Exact semantics of the `'flops'` field name** in
  `reference/measure_latency.py` — confirmed by reading the code that it is
  actually decoded token count, not a FLOP count from a profiler; flagging
  in case the paper text describes it differently.

## Why this generalizes, and what won't carry over unchanged

The loss (§2), the embedding-gradient mechanism (§3), and the
shortlist-then-exact-rescore candidate pattern (§4) are all expressed in
terms of quantities that exist for *both* seq2seq and causal LMs: an
embedding matrix, per-step output logits, an EOS token id, and a `generate()`
call. Nothing in those three sections is inherently seq2seq-specific.

What does not generalize as-is is `reference/src/TranslateAPI.py`'s
encoder-decoder-only generation internals (§7, point 3) — our adapter layer
must replace this with calls to each architecture's own supported
`generate()` path (HF's public `generate()` API works for both seq2seq and
causal models today, so we do not need to reimplement generation
internals the way the 2022-era reference code did), and the hard-coded model
registry (§7, point 7), which must become "adapter auto-detects architecture
from any HF model" instead of "programmer edits an if/elif chain."
