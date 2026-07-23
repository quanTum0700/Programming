"""Quickstart: run the efficiency attack against a real, small Hugging Face model.

Uses `t5-small` (a real, trained seq2seq translation model — not one of the
randomly-initialized tiny models the test suite uses for speed) so this
script's output is a genuine demonstration, not a structural check. Model ID
verified against the Hugging Face Hub before use (see
`docs/PROGRESS.md`, Stage 8). Runs in well under a minute on a CPU-only
MacBook Air M2 with the config below; no CUDA, no MPS required.

Usage:
    python examples/quickstart.py
"""

from __future__ import annotations

import logging

from transformers import AutoModelForSeq2SeqLM

from llm_efficiency_attack import Attacker

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

MODEL_ID = "t5-small"


def main() -> None:
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_ID)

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

    # The exact usage snippet from the task spec:
    attack = Attacker(model)
    adv_x, logs = attack.run(x, config)

    comparison = logs["cost_comparison"]
    print("=== llm_efficiency_attack quickstart ===")
    print(f"model: {MODEL_ID}")
    print(f"x:     {x!r}")
    print(f"adv_x: {adv_x!r}")
    print()
    print(f"benign generated length:      {comparison['benign_length']}")
    print(f"adversarial generated length: {comparison['adversarial_length']}")
    print(f"absolute increase:            {comparison['absolute_increase']:+d}")
    print(f"relative increase:            {comparison['relative_increase']:+.1%}")
    print()
    print(f"benign output:      {comparison['benign_text']!r}")
    print(f"adversarial output: {comparison['adversarial_text']!r}")
    print()
    print(f"iterations run:    {logs['num_iterations_run']} / {config['max_iterations']}")
    print(
        f"perturbation size: {logs['final_perturbation_size']} / "
        f"{config['perturbation_budget']} token(s) changed"
    )
    print(f"total wall time:   {logs['total_elapsed_seconds']:.2f}s")


if __name__ == "__main__":
    main()
