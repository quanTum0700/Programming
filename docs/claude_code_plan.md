# `llm_efficiency_attack` — Claude Code 分阶段执行规划

> 任务来源：https://github.com/SeekingDream/ProgrammingTask/blob/master/02_efficiency_attack_toolbox.md
> 参考论文：NMTSloth (FSE'22) — https://dl.acm.org/doi/10.1145/3540250.3549102
> 参考代码：https://github.com/SeekingDream/FSE22_NMTSloth
> 硬件：MacBook Air M2（无 CUDA，可选 MPS）

---

## 使用方式

- **每个阶段开一个新的 Claude Code 会话**（会话天然从空上下文开始，这就是隔离手段）
- 阶段内如果需要读大量陌生代码，让它派 **子代理（subagent）** 去读、只带回结论
- 每阶段结束：`git commit`，然后你**亲自读一遍 diff**，确认能解释再进下一阶段
- 提示词用英文写（与仓库、论文语言一致，歧义最少），可直接复制粘贴

---

## Step 0 — 先建 `CLAUDE.md`（10 分钟，手工做）

在项目根目录创建 `CLAUDE.md`。这个文件每次会话都会自动加载，是唯一跨阶段持久的规则来源。**保持简短**——太长会稀释注意力。

```markdown
# Project: llm_efficiency_attack

## What this is
A pip-installable Python library that generalizes the NMTSloth (FSE'22) white-box
efficiency attack to arbitrary Hugging Face LLMs. This is a job-application
deliverable: the author must be able to explain every line to a reviewer.

## Exact required public API — do not change this signature
```python
from llm_efficiency_attack import Attacker
attack = Attacker(model)
adv_x, logs = attack.run(x, config)
```

## Hard constraints
- Must support BOTH seq2seq (encoder-decoder) and causal LM architectures.
- All hyperparameters come from `config` (a JSON-serializable dict). Nothing hard-coded.
- `config` must be validated with clear error messages on bad input.
- Honor `config["seed"]`: same config + same input => same result.
- Respect a perturbation budget from config.
- `logs` must show the efficiency cost measurably increased from `x` to `adv_x`.

## Hardware
- MacBook Air M2. No CUDA. Default device is "cpu".
- Support device="mps" as an option, but ALWAYS fall back to cpu with a warning
  if an op is unsupported on MPS (gradient ops are the usual offenders).
- Use only small models (t5-small class or smaller). Never suggest anything large.

## Code style
- Type hints and docstrings on every public function.
- Meaningful logging, not print statements.
- pytest for tests.

## Working agreement
- NEVER invent details of the NMTSloth algorithm. Read the reference repo and cite
  the specific file/function you are basing an implementation on.
- If something is uncertain, say so explicitly rather than guessing.
- After finishing each stage, explain in plain language: what you built, why it is
  structured that way, and what its failure modes are.
- Do not move on to a later stage's work. Stay within the requested scope.
```

---

## Stage 1 — 读懂参考实现（1.5–2h）

**目的**：这是全流程唯一不产出代码的阶段，但**不能跳过**。你后面要向评审解释攻击原理，而且必须防止 Claude Code 凭印象编造算法。

```
Read @CLAUDE.md first.

Your only job this session is to UNDERSTAND the reference implementation and
write it down. Do not write any library code yet.

1. Clone https://github.com/SeekingDream/FSE22_NMTSloth into ./reference/
   (add ./reference/ to .gitignore).

2. Use a subagent to explore the cloned repo and report back. Ask it to identify:
   - The entry point(s) for running the attack.
   - Where the attack objective / loss function is defined. Quote the actual code.
   - How gradients are obtained (which tensor is differentiated with respect to what).
   - How candidate token replacements are generated and scored.
   - How the perturbation budget (epsilon) is enforced.
   - How the efficiency cost is measured and reported.
   - Which model architectures are hard-coded or assumed.

3. Write ./docs/REFERENCE_NOTES.md containing:
   - A plain-language explanation of the attack mechanism, written so a reader who
     has not seen the repo can follow it.
   - The exact loss/objective formula as implemented, with a pointer to
     file:line in the reference repo.
   - The token-replacement search procedure, step by step.
   - A list of every model-specific assumption in the reference code (these are
     what our adapter layer will need to abstract away).
   - A section "Open questions" for anything you could not determine from the code.

Rules:
- Cite file paths and line numbers for every claim about the reference code.
- If the code and the paper description appear to diverge, note the discrepancy
  explicitly rather than reconciling it silently.
- Do not guess. "Open questions" is the right place for uncertainty.
```

**你的验收**：读完 `REFERENCE_NOTES.md`，如果你不能用自己的话讲清"为什么扰动输入会让模型算得更久"，就在同一会话里追问，直到讲得清。**这一步的产出是你的理解，不是文件本身。**

---

## Stage 2 — 脚手架 + config（1h）

```
Read @CLAUDE.md and @docs/REFERENCE_NOTES.md first.

Set up the package skeleton and the configuration layer only. No attack logic yet.

1. Create the project layout:
   src/llm_efficiency_attack/{__init__.py,attacker.py,config.py}
   tests/
   examples/
   pyproject.toml

2. pyproject.toml: pip-installable via `pip install -e .`, with pinned, explicitly
   listed dependencies (torch, transformers, pytest). Target the Python version
   available on this machine — check it first.

3. config.py: define the config schema with validation. At minimum these fields,
   each with a documented type, default, and validation rule:
   - seed (int)
   - device (str: "cpu" | "mps", default "cpu")
   - max_iterations (int, > 0)
   - perturbation_budget (int, > 0)  # max number of tokens/chars modified
   - objective (str, name of a swappable objective)
   - max_new_tokens (int, > 0)  # generation cap used by the cost metric
   Raise clear, specific errors on invalid input (say which field and why).

4. attacker.py: define the Attacker class with the exact required signature, but
   have run() raise NotImplementedError for now. Include full docstrings.

5. __init__.py: export only Attacker.

6. tests/test_config.py: cover valid config, each invalid case, and defaults.

Then verify: `pip install -e .` succeeds and `pytest` passes. Show me the output.
Finally, explain your config validation design and what happens on malformed input.
```

**你的验收**：`pip install -e .` 和 `pytest` 都通过。

---

## Stage 3 — Adapter 层（2–3h，本任务的核心增值点）

这是"model-agnostic"要求的落点，也是评审最可能追问的地方（"要支持新模型你去改哪里"）。

```
Read @CLAUDE.md and @docs/REFERENCE_NOTES.md first.

Build the model adapter layer. This is the component that makes the attack work
on arbitrary HF models, so it deserves care.

1. src/llm_efficiency_attack/adapters/base.py — an abstract base class defining
   the ONLY interface the core attack loop is allowed to use. It must cover at
   minimum:
   - access to the input embedding matrix
   - a forward pass that accepts embeddings directly (needed for gradients)
   - the EOS token id
   - the tokenizer
   - a method that generates output and returns its length (for the cost metric)
   Design this interface from the "model-specific assumptions" list in
   REFERENCE_NOTES.md — it exists to absorb exactly those differences.

2. adapters/seq2seq.py and adapters/causal.py implementing it.

3. A factory that inspects a HF model and returns the right adapter, raising a
   clear error for unsupported architectures.

4. tests/test_adapters.py: for each adapter type, load a genuinely tiny model and
   assert the interface works. IMPORTANT: verify the model IDs actually exist on
   the Hub before committing to them — do not assume from memory. Prefer the
   smallest available models; keep tests runnable on CPU in seconds.

Then run pytest and show output. Finally, explain: what exactly does the abstract
interface hide, and what would someone add to support a new architecture?
```

**你的验收**：两个 adapter 都有测试通过。**并且你能回答**："要支持一个新模型架构，只需新增一个 adapter，core 不动。"

---

## Stage 4 — Cost metric（1h）

```
Read @CLAUDE.md first.

Build src/llm_efficiency_attack/metrics.py — the reproducible measure of
"efficiency damage" required by the task spec.

- A primary metric: generated output length (deterministic given a seed and
  greedy decoding — make the decoding settings explicit and configurable).
- A comparison helper that takes benign x and adversarial adv_x and returns a
  structured result: length before, length after, absolute and relative increase.
- Optionally a rough estimated-cost figure (e.g. proportional to output length);
  if you include one, document precisely what it does and does not account for.
- Everything goes through the adapter interface, never through model internals.

tests/test_metrics.py: assert determinism under a fixed seed, and assert the
comparison helper reports the increase correctly on synthetic inputs.

Run pytest, show output, then explain why output length is a defensible proxy
for computational cost here.
```

---

## Stage 5 — 攻击目标（1–1.5h）

```
Read @CLAUDE.md and @docs/REFERENCE_NOTES.md first.

Build src/llm_efficiency_attack/objectives.py. The task spec requires the attack
objective to be SWAPPABLE, so design for that explicitly.

- A registry / factory mapping a config string to an objective implementation.
- Implement the primary objective faithfully to REFERENCE_NOTES.md: the loss that
  suppresses EOS probability so generation runs longer. Cite the reference file
  you based it on in a comment.
- Each objective takes what it needs through the adapter interface only.
- Add at least one simple alternative objective to prove the swap mechanism works.

tests/test_objectives.py: registry lookup, unknown-name error, and a shape/finiteness
check on the computed loss for a tiny model.

Run pytest, show output, then explain the primary objective in plain language:
what is being minimized, and why that makes generation longer.
```

---

## Stage 6 — 扰动搜索（2–3h，最难的一段）

```
Read @CLAUDE.md and @docs/REFERENCE_NOTES.md first.

Build src/llm_efficiency_attack/perturbation.py — the gradient-guided search.
This is the technical core; follow REFERENCE_NOTES.md closely and cite it.

Requirements:
- Compute gradients with respect to the input EMBEDDINGS (text is discrete, so we
  cannot descend directly on token ids).
- Use those gradients to score candidate token replacements and pick promising
  ones, following the procedure documented in REFERENCE_NOTES.md.
- Enforce the perturbation budget from config strictly: adv_x must never exceed it.
- Handle these edge cases explicitly and document each:
  * the input is very short
  * no candidate improves the objective
  * the model has no EOS token
  * an op is unsupported on MPS -> fall back to CPU with a warning
- Seeded and deterministic.

tests/test_perturbation.py: budget is never exceeded; determinism under a fixed
seed; the edge cases above degrade gracefully rather than crashing.

Run pytest, show output. Then explain: why embedding-space gradients rather than
direct optimization, how candidates are scored, and how the budget is enforced.
```

**你的验收**：这段是评审提问的重灾区。务必确认自己能讲清**离散文本为什么不能直接做梯度下降**。

---

## Stage 7 — Attacker 主循环 + logs（1.5–2h）

```
Read @CLAUDE.md first.

Wire everything together in src/llm_efficiency_attack/attacker.py.

- Attacker(model): detect architecture, build the right adapter, store it.
- run(x, config): validate config, set seeds, then iterate:
  score candidates -> apply best perturbation -> record -> stop on budget or
  max_iterations. Return (adv_x, logs).
- logs must contain, per the task spec: per-iteration objective value, the
  cost metric, perturbation size, and timing — plus the effective config echoed
  back. Make it JSON-serializable.
- Keep this file free of model-specific logic; everything goes via the adapter.

tests/test_attacker.py: end-to-end run on a tiny model returns adv_x and a
well-formed logs object; determinism under a fixed seed; budget respected.

Run pytest, show output, then walk me through the control flow of run().
```

---

## Stage 8 — quickstart + README + 端到端验证（1.5h）

```
Read @CLAUDE.md first.

Finish the deliverables and prove the whole thing works.

1. examples/quickstart.py: the EXACT snippet from the task spec, running against a
   small real HF model, printing the before/after cost comparison.
2. README.md: install steps, the usage snippet as written in the task spec, and a
   table documenting EVERY config field (name, type, default, meaning).
3. Run the full test suite plus quickstart end-to-end. Show me real output
   demonstrating that the cost metric increased from x to adv_x.
4. If the attack does NOT produce a measurable increase, do not paper over it —
   report it, diagnose it, and tell me what you think is wrong.

Verify from a clean state: fresh venv, `pip install -e .`, `pytest`, then
`python examples/quickstart.py`. Show the actual terminal output.
```

**你的验收**：这是任务验收标准的直接对应项——snippet 能按原样跑通，logs 显示成本确实上升。

---

## Stage 9 — 答辩演练（1h，别省）

```
Read @CLAUDE.md and the whole codebase.

Act as the reviewer for this job application. The task spec says the reviewer will
ask about code structure and design decisions, and that I must be able to explain
every line.

Write ./docs/REVIEW_PREP.md containing:
1. Twenty questions a sharp reviewer would actually ask, ordered from likely to
   hardest. Cover at minimum: why this module layout, why embedding gradients,
   where model-specific logic lives, how to support a new architecture, failure
   modes of each component, how the budget is enforced, why these tests.
2. For each, a concise model answer grounded in the actual code (cite file:line).
3. A separate section: "Weakest points of this implementation" — where the code is
   simplified, diverges from the reference, or would break. Be honest; I would
   rather know now than be caught out.

Do not flatter the implementation. Where it is weak, say so plainly.
```

**然后**：自己盖住答案，把这 20 题口头答一遍。**任何答不上来的地方，回去把那段代码简化到你能解释为止**——任务总说明明确写了"解释不了就别交"。

---

## 时间汇总

| 阶段 | 内容 | 时长 |
|---|---|---|
| 0 | CLAUDE.md | 10 min |
| 1 | 读懂参考实现 | 1.5–2h |
| 2 | 脚手架 + config | 1h |
| 3 | Adapter 层 | 2–3h |
| 4 | Cost metric | 1h |
| 5 | 攻击目标 | 1–1.5h |
| 6 | 扰动搜索 | 2–3h |
| 7 | Attacker 主循环 | 1.5–2h |
| 8 | quickstart + README | 1.5h |
| 9 | 答辩演练 | 1h |
| | **合计** | **约 13–17h** |

加上你自己读 diff、理解代码的时间，现实预期 **20–24 小时**，分散到 1.5–2 周比较从容。
