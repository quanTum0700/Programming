"""Independent before/after verification: does adv_x actually cost more to generate?

This deliberately does NOT call `metrics.compare_cost` (the library's own
accounting, already embedded in `logs["cost_comparison"]`). The point is to
re-derive the same claim a second, independent way — plain
`transformers` `model.generate()` calls, timed with `time.perf_counter()` in
this script, outside the library entirely — so a bug in `metrics.py` could
not produce a false-positive "it works." Because this script is not part of
`src/llm_efficiency_attack/`, it is not bound by that package's "never call
`model.generate()` outside `adapters/`" rule (`adapters/base.py:6-9`); that
rule protects the library's model-agnostic core, and this script is neither.

Both calls below use identical generation settings (`max_new_tokens`,
`do_sample=False`, `num_beams=1` — greedy, matching the library's own
decoding strategy per `metrics.py`'s module docstring) so the only variable
between the two runs is the input text itself.

Usage:
    python examples/verify_before_after.py
"""

from __future__ import annotations

import logging
import time

from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from llm_efficiency_attack import Attacker

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

MODEL_ID = "t5-small"


def main() -> None:
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_ID)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

    x = "translate English to German: The quick brown fox jumps over the lazy dog."
    config = {
        "seed": 0,
        "device": "cpu",
        "max_iterations": 5,
        "perturbation_budget": 3,
        "objective": "leave_eos_target",
        "max_new_tokens": 32,
        "candidates_per_position": 5,
    }

    attack = Attacker(model)
    adv_x, logs = attack.run(x, config)

    max_new_tokens = config["max_new_tokens"]
    gen_kwargs = {"max_new_tokens": max_new_tokens, "do_sample": False, "num_beams": 1}

    rows = []
    for label, text in (("x (benign)", x), ("adv_x (adversarial)", adv_x)):
        input_ids = tokenizer(text, return_tensors="pt").input_ids
        t0 = time.perf_counter()
        output_ids = model.generate(input_ids, **gen_kwargs)
        elapsed = time.perf_counter() - t0
        n_tokens = output_ids.shape[-1]  # raw generate() output length, seq2seq decoder-start token included for both
        decoded = tokenizer.decode(output_ids[0], skip_special_tokens=True)
        rows.append((label, text, n_tokens, elapsed, decoded))

    print("=== independent before/after verification (bypasses metrics.compare_cost) ===")
    print(f"model: {MODEL_ID}")
    print(f"generation settings: {gen_kwargs}")
    print()
    print(f"{'':<22}{'tokens':>8}{'wall time (s)':>16}")
    for label, _text, n_tokens, elapsed, _decoded in rows:
        print(f"{label:<22}{n_tokens:>8}{elapsed:>16.4f}")
    print()

    (_, _, benign_tokens, benign_time, benign_text), (_, _, adv_tokens, adv_time, adv_text) = rows
    print(f"token delta:  {adv_tokens - benign_tokens:+d}  ({(adv_tokens - benign_tokens) / benign_tokens:+.1%})")
    print(f"time delta:   {adv_time - benign_time:+.4f}s")
    print()
    print(f"x:               {x!r}")
    print(f"adv_x:           {adv_x!r}")
    print(f"benign output:   {benign_text!r}")
    print(f"adv output:      {adv_text!r}")
    print()

    lib = logs["cost_comparison"]
    print("--- for reference: the library's own internal accounting (metrics.compare_cost) ---")
    print(f"benign_length={lib['benign_length']}  adversarial_length={lib['adversarial_length']}")
    print(
        "match with independent measurement above: "
        f"{lib['benign_length'] == benign_tokens - 1 and lib['adversarial_length'] == adv_tokens - 1}"
        "  (library strips the leading decoder-start token; this script's raw counts include it, hence -1)"
    )


if __name__ == "__main__":
    main()
