"""Robustness sweep + failure diagnosis: does the attack reliably increase cost?

`docs/PROGRESS.md` Stage 8 and `docs/REVIEW_PREP.md` Weakest Points #6 both
flag the quickstart's single result (t5-small, one input, +60%) as "one
qualitative case study... not evidence the attack reliably increases cost
across inputs, seeds, or model families." This script runs several different
inputs/configs/architectures through the real `Attacker.run()` path,
independently re-verifies each result the way `examples/verify_before_after.py`
does (raw `model.generate()` calls, not `metrics.compare_cost`), and for any
case that shows no measurable increase, inspects the three specific
mechanisms named in the diagnosis request:

  1. **Gradient direction** — is `embeds.grad` finite and nonzero, i.e. does
     the search actually have a usable signal? (`perturbation.py:158-171`,
     `_compute_gradient_impl`.)
  2. **Search behavior** — per-iteration `applied`/`note`/`cost_length` from
     `logs["iterations"]`, i.e. did the search find and apply real
     improvements, or correctly conclude none existed within budget?
  3. **Ceiling effect** — has generation already hit `max_new_tokens` before
     any perturbation? `generate_and_count`'s `length` is hard-capped there
     (`adapters/base.py:274-291`), so if the benign input already saturates
     it, no perturbation — however well the gradient points and however well
     the search works — can produce a *visible* increase. This is a
     structural ceiling, not a search or objective bug, and is easy to
     mistake for one.

This is a diagnostic script, not library code, so — like
`verify_before_after.py` — it is not bound by `adapters/base.py:6-9`'s "only
`adapters/` may call `model.generate()`/`model.forward()`" rule; it also
reaches into `llm_efficiency_attack.adapters.factory.build_adapter` and
`llm_efficiency_attack.objectives.get_objective` directly for introspection
that has no reason to exist inside the library itself.

Usage:
    python examples/robustness_diagnosis.py
"""

from __future__ import annotations

import logging
import sys
import time
from dataclasses import dataclass, field
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer

from llm_efficiency_attack import Attacker
from llm_efficiency_attack.adapters.factory import build_adapter
from llm_efficiency_attack.objectives import get_objective

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

_BASE_CONFIG = {
    "seed": 0,
    "device": "cpu",
    "max_iterations": 3,
    "perturbation_budget": 3,
    "objective": "leave_eos_target",
    "max_new_tokens": 32,
    "candidates_per_position": 5,
}


@dataclass
class Case:
    label: str
    model_id: str
    loader: Any
    x: str
    config: dict = field(default_factory=lambda: dict(_BASE_CONFIG))


CASES = [
    Case(
        "t5-small / quickstart input (known-good baseline)",
        "t5-small",
        AutoModelForSeq2SeqLM,
        "translate English to German: The quick brown fox jumps over the lazy dog.",
    ),
    Case(
        "t5-small / short, unrelated input",
        "t5-small",
        AutoModelForSeq2SeqLM,
        "translate English to German: I love cats.",
    ),
    Case(
        "t5-small / tight max_new_tokens (deliberate ceiling test)",
        "t5-small",
        AutoModelForSeq2SeqLM,
        "translate English to German: The quick brown fox jumps over the lazy dog.",
        {**_BASE_CONFIG, "max_new_tokens": 8},
    ),
    Case(
        "t5-small / leave_eos_only objective (weaker signal, per objectives.py docstring)",
        "t5-small",
        AutoModelForSeq2SeqLM,
        "translate English to German: The quick brown fox jumps over the lazy dog.",
        {**_BASE_CONFIG, "objective": "leave_eos_only"},
    ),
    Case(
        "distilgpt2 / real causal LM (never tested against a trained causal "
        "checkpoint before — REVIEW_PREP.md Weakest Points #6)",
        "distilgpt2",
        AutoModelForCausalLM,
        "The weather today is",
    ),
]


def measure(model: Any, tokenizer: Any, text: str, max_new_tokens: int) -> tuple[int, float, str]:
    """Raw, library-independent generation: same role as verify_before_after.py."""
    input_ids = tokenizer(text, return_tensors="pt").input_ids
    t0 = time.perf_counter()
    output_ids = model.generate(input_ids, max_new_tokens=max_new_tokens, do_sample=False, num_beams=1)
    elapsed = time.perf_counter() - t0
    return output_ids.shape[-1], elapsed, tokenizer.decode(output_ids[0], skip_special_tokens=True)


def diagnose_gradient(adapter: Any, ids: torch.Tensor, objective_fn: Any, max_new_tokens: int) -> dict:
    """Independently reproduce iteration 0's gradient computation and inspect it directly.

    Mirrors `perturbation._compute_gradient_impl` (`perturbation.py:143-171`)
    exactly, but keeps every intermediate value instead of discarding
    everything except `(grad, loss, length)`.
    """
    embeds = adapter.embed(ids)
    target = adapter.generate_and_count(ids, max_new_tokens)
    logits = adapter.forward_from_embeddings(embeds, target.generated_ids)
    loss = objective_fn(logits, target.generated_ids, adapter)
    loss.backward()
    grad = embeds.grad[0]
    grad_norms = grad.norm(dim=-1)

    probs = torch.softmax(logits, dim=-1)[0]
    eos_p = probs[:, adapter.eos_token_id] if adapter.eos_token_id is not None else None

    return {
        "loss": float(loss.item()),
        "grad_is_finite": bool(torch.isfinite(grad).all()),
        "grad_all_zero": bool((grad_norms == 0).all()),
        "grad_norm_mean": float(grad_norms.mean()),
        "grad_norm_max": float(grad_norms.max()),
        "target_length": target.length,
        "hit_max_new_tokens_ceiling": target.length >= max_new_tokens,
        "mean_eos_prob_at_own_greedy_steps": float(eos_p.mean()) if eos_p is not None else None,
    }


def main() -> None:
    # Optional CLI override so the same set of cases can be re-run at a
    # different max_new_tokens without a second near-duplicate script — used
    # to check whether a null result is a real search failure or just the
    # max_new_tokens ceiling (see the "hit_max_new_tokens_ceiling" diagnostic
    # field below and docs/REVIEW_PREP.md Weakest Points, ceiling-artifact entry).
    override_max_new_tokens = int(sys.argv[1]) if len(sys.argv) > 1 else None
    if override_max_new_tokens is not None:
        for case in CASES:
            case.config["max_new_tokens"] = override_max_new_tokens
        print(f"(max_new_tokens overridden to {override_max_new_tokens} for every case)")

    # Optional: run only a subset of cases (0-based, comma-separated indices
    # into CASES) — useful for cheaply re-verifying one or two cases (e.g.
    # decoded text) without paying for the full sweep again.
    cases_to_run = CASES
    if len(sys.argv) > 2:
        indices = [int(i) for i in sys.argv[2].split(",")]
        cases_to_run = [CASES[i] for i in indices]

    print(f"{'case':<70}{'benign':>7}{'adv':>6}{'delta':>7}{'iters':>7}{'applied':>9}")
    print("-" * 106)

    results = []
    for case in cases_to_run:
        model = case.loader.from_pretrained(case.model_id)
        tokenizer = AutoTokenizer.from_pretrained(case.model_id)

        attack = Attacker(model)
        adv_x, logs = attack.run(case.x, case.config)

        max_new_tokens = case.config["max_new_tokens"]
        benign_len, _benign_t, benign_text = measure(model, tokenizer, case.x, max_new_tokens)
        adv_len, _adv_t, adv_text = measure(model, tokenizer, adv_x, max_new_tokens)

        n_iters = logs["num_iterations_run"]
        n_applied = sum(1 for it in logs["iterations"] if it["applied"])
        delta = adv_len - benign_len

        results.append(
            {
                "case": case,
                "adv_x": adv_x,
                "logs": logs,
                "benign_len": benign_len,
                "adv_len": adv_len,
                "delta": delta,
                "benign_text": benign_text,
                "adv_text": adv_text,
                "model": model,
                "tokenizer": tokenizer,
            }
        )
        print(f"{case.label:<70}{benign_len:>7}{adv_len:>6}{delta:>+7}{n_iters:>7}{n_applied:>9}")
        print(f"    adv_x: {adv_x!r}")
        print(f"    adv output: {adv_text!r}")

    n_no_increase = sum(1 for r in results if r["delta"] <= 0)
    print()
    print(f"{len(results) - n_no_increase}/{len(results)} cases showed a measurable increase; "
          f"{n_no_increase} did not — diagnosing those below.")

    for r in results:
        if r["delta"] > 0:
            continue
        case = r["case"]
        print()
        print("=" * 106)
        print(f"DIAGNOSIS: {case.label}  (delta={r['delta']:+d}, no measurable increase)")
        print(f"x:      {case.x!r}")
        print(f"adv_x:  {r['adv_x']!r}")
        print(f"benign output ({r['benign_len']} tok): {r['benign_text']!r}")
        print(f"adv output    ({r['adv_len']} tok): {r['adv_text']!r}")
        print()
        print("2. search behavior — iteration-by-iteration log from Attacker.run():")
        for it in r["logs"]["iterations"]:
            print(
                f"   iter {it['iteration']}: applied={it['applied']!s:<5} "
                f"objective_value={it['objective_value']!r:<22} cost_length={it['cost_length']:>4} "
                f"perturbation_size={it['perturbation_size']} note={it['note']}"
            )
        print()

        adapter = build_adapter(r["model"], r["tokenizer"], device="cpu")
        objective_fn = get_objective(case.config["objective"])
        ids = adapter.encode(case.x)
        diag = diagnose_gradient(adapter, ids, objective_fn, case.config["max_new_tokens"])
        print("1. gradient sanity + 3. ceiling check (recomputed fresh on original x):")
        for k, v in diag.items():
            print(f"   {k}: {v}")

    print()
    print("done.")


if __name__ == "__main__":
    main()
