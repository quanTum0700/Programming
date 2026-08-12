# Reference notes: NMTSloth (FSE'22)

Source: `SeekingDream/FSE22_NMTSloth`, cloned into `./reference/` (gitignored).
All file:line citations below refer to that clone as of this writing. All
citations were spot-checked directly against the source files, not taken on
trust from the exploration subagent.

> **来源：** `SeekingDream/FSE22_NMTSloth`，克隆到 `./reference/`（已在 gitignore 中忽略）。
> 下文所有 `file:line` 引用都指向这份克隆的当前版本。所有引用都直接对照源文件逐一核对过，
> 而不是轻信探索子代理（exploration subagent）给出的结果。

## 1. Plain-language explanation of the attack

NMTSloth is a white-box attack on neural machine translation models. The
attacker does not want to change *what* the translation means (that's a
correctness/robustness attack) — they want to make the model spend more
compute producing it. It does this by nudging the input sentence, one small
edit at a time, so that at every decoding step the model becomes *less
confident that it should stop*.

> NMTSloth 是针对神经机器翻译模型的**白盒攻击**。攻击者并不想改变翻译的**含义**
> （那是正确性 / 鲁棒性攻击）——他们想让模型在产出翻译时**消耗更多算力**。做法是
> 对输入句子做微调，每次改动一点点，使得模型在**每一个解码步**上都**更不确定自己是否应该停下来**。

Autoregressive generation (translation, summarization, any seq2seq or causal
LM) decodes token-by-token and stops when it emits an end-of-sequence (EOS)
token, or hits a hard length cap. If you can suppress the model's EOS
probability at each step — without pushing it toward complete nonsense — it
keeps generating for longer, and "longer" here is a direct, measurable proxy
for latency and energy cost. The attack is entirely at the level of choosing
which characters/words to substitute in the *input*; the victim model itself
is untouched (its weights are frozen — `.backward()` is called only to get a
gradient *into* the embedding matrix, never to update it).

> 自回归生成（翻译、摘要，以及任何 seq2seq 或 causal LM）是**逐 token 解码**的，
> 直到模型输出一个句末标记（EOS）或撞到硬性长度上限才停止。如果你能在每一步都
> **压低模型输出 EOS 的概率**——同时又不把它推向彻底的乱码——它就会持续生成更久，
> 而这里的"更久"是**延迟和能耗成本的一个直接、可测量的代理指标**。整个攻击只发生在
> "选择替换**输入**中哪些字符 / 词"这个层面上；受害模型本身完全不动（权重是冻结的——
> 调用 `.backward()` 只是为了把梯度**回传到 embedding 矩阵**，绝不会用它去更新权重）。

The mechanism has three moving parts, repeated for a fixed small number of
iterations (`max_per`, default 3 — reference/generate_adv.py:26):

> 这套机制由三个环节组成，重复执行固定的一小段迭代次数
> （`max_per`，默认 3 —— reference/generate_adv.py:26）：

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

> 1. **给当前输入打分。** 用真实模型跑当前（可能已经被扰动过的）句子，拿到它每一步的输出分布。
> 2. **从这些分布算出一个可微的"别停下来"损失**——一个"模型有多可能很快停下"的代理量——
>    再把它**反向传播到输入 embedding 矩阵**（不是模型权重），得到一个梯度，它告诉你：对词表里
>    每一个 token，如果把它替换进句子里，损失大致会怎么变。
> 3. **用这个梯度当作廉价的过滤器来生成替换候选**（一共有三种候选生成策略，对应三个攻击变体——
>    字符级编辑、整词替换、或 BERT 引导的保留词性的整词替换），然后**对每个候选做精确重新打分**——
>    真的把模型跑一遍、测出真实的输出长度。只保留表现最好的那**一个**候选，其余全部丢弃，然后重复。

Step 2 is a *cheap, approximate* signal (a linear/first-order estimate of
loss change) used only to cut the candidate search space down from
"every possible substitution" to "a shortlist worth actually trying." Step 3
is the *expensive, exact* signal that actually decides what gets kept — it
is what guarantees the attack never accepts a change that doesn't really
increase output length, because it measures real generated length, not the
proxy loss.

> 第 2 步是一个**廉价、近似**的信号（对损失变化的线性 / 一阶估计），它的唯一作用是把候选搜索空间
> 从"所有可能的替换"缩减到"一份值得真正一试的短名单"。第 3 步才是**昂贵、精确**的信号，真正决定
> 哪个候选被保留——它保证了攻击**绝不会接受一个并没有真正增加输出长度的改动**，因为它测的是
> 真实生成长度，而不是那个代理损失。

## 2. The objective, exactly as implemented

Defined in `reference/src/base_attack.py:137-153`, method `leave_eos_target_loss`,
shared by all three NMTSloth variants (`CharacterAttack`, `WordAttack`,
`StructureAttack` in `reference/src/my_attack.py`, each calling it from their
own `compute_loss`, e.g. `reference/src/my_attack.py:34-38`):

> 定义在 `reference/src/base_attack.py:137-153`，方法名 `leave_eos_target_loss`，
> 三个 NMTSloth 变体共用（`reference/src/my_attack.py` 里的 `CharacterAttack`、`WordAttack`、
> `StructureAttack`，各自从自己的 `compute_loss` 里调用它，例如 `reference/src/my_attack.py:34-38`）：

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

> （`reference/src/base_attack.py:137-153`，已逐字核对无误）

At every decoded timestep `t` up to the current predicted length, this takes
two probabilities out of the model's softmax distribution over the
vocabulary:

> 在从头到当前预测长度的每一个解码时间步 `t` 上，这段代码从模型对词表的 softmax 分布里
> 取出两个概率：

- `eos_p[t]` — the probability the model assigned to the EOS token at step `t`.
- `target_p[t]` — the probability the model assigned to *the token it
  actually decoded* at step `t` (i.e., re-reading off the probability of its
  own greedy/beam choice from the distribution).

> - `eos_p[t]` —— 模型在第 `t` 步赋给 EOS token 的概率。
> - `target_p[t]` —— 模型在第 `t` 步赋给**它自己实际解码出的那个 token** 的概率
>   （也就是从分布里回读它自己 greedy/beam 选择的那个 token 的概率）。

These two are summed (`pred = eos_p + target_p`) and pushed toward zero via
binary cross-entropy against an all-zeros target
(`self.bce_loss(pred, torch.zeros_like(pred))`). The very last timestep's
value is halved (`pred[-1] = pred[-1] / 2`) — plausibly because at the final
position the decoded token *is* EOS, so `eos_p` and `target_p` refer to the
same probability and would otherwise be double-counted; the code has no
comment confirming this, so treat it as inference, not a cited fact.

> 这两个概率相加（`pred = eos_p + target_p`），再通过对一个全零目标做二元交叉熵
> （`self.bce_loss(pred, torch.zeros_like(pred))`）把它们**往零方向压**。最后一个时间步的值
> 被减半（`pred[-1] = pred[-1] / 2`）——一个合理的解释是：在最后一个位置上，解码出的 token
> **本身就是** EOS，所以 `eos_p` 和 `target_p` 指的是同一个概率，否则会被重复计算；但代码里
> 没有注释确认这一点，所以把它当作**推断**，而非有据可查的事实。

Interpretation: minimizing this loss simultaneously (a) suppresses EOS
probability directly, and (b) suppresses the model's confidence in its own
current decoding path generally, which in practice also tends to suppress
EOS since EOS is one of the top candidates near the natural end of a
sentence. The loss is **not** literally "maximize token count" — it's an
indirect, differentiable proxy. Actual length-maximization only happens at
candidate-selection time (§3 below), where real generated length is
measured exactly.

> 解读：最小化这个损失会同时做到两件事：(a) 直接压低 EOS 概率；(b) 整体上压低模型对
> 自己当前解码路径的置信度——实践中这也倾向于压低 EOS，因为在句子自然结尾附近，EOS 本就是
> 概率最高的候选之一。这个损失**并不是**字面意义上的"最大化 token 数量"——它是一个间接的、
> 可微的代理量。真正的长度最大化只发生在候选选择阶段（见下文 §3），那里会精确测量真实生成长度。

There is a second loss, `leave_eos_loss` (`reference/src/base_attack.py:129-135`),
which uses only `eos_p` without the `target_p` term. It exists in the class
but every `compute_loss` override calls `leave_eos_target_loss` and comments
out the `leave_eos_loss` call (e.g. `reference/src/my_attack.py:36-37`) — so
`leave_eos_loss` is dead code on the executed path, kept for reference /
ablation.

> 还有第二个损失 `leave_eos_loss`（`reference/src/base_attack.py:129-135`），它只用 `eos_p`、
> 不含 `target_p` 项。它在类里定义了，但每个 `compute_loss` 重写都调用 `leave_eos_target_loss`、
> 并把 `leave_eos_loss` 的调用注释掉（例如 `reference/src/my_attack.py:36-37`）——所以在实际
> 执行路径上 `leave_eos_loss` 是**死代码**，保留下来用于参考 / 消融实验。

**No similarity or imperceptibility term is combined into this loss.** The
NMTSloth variants optimize purely for the EOS-suppression objective above;
`SITAttack`/`TransRepairAttack` are separate, non-gradient attack classes in
the same repo that optimize for something else entirely (semantic/structural
divergence, not efficiency) — see §5.

> **这个损失里没有掺入任何相似度或不可察觉性（imperceptibility）项。** NMTSloth 各变体纯粹
> 优化上面那个 EOS 压制目标；`SITAttack`/`TransRepairAttack` 是同一仓库里另外两个**非梯度**的
> 攻击类，它们优化的是完全不同的东西（语义 / 结构上的偏离，而非效率）——见 §5。

## 3. Gradient computation

Framework: PyTorch (`reference/src/base_attack.py:1`), models loaded via
`transformers.AutoModelForSeq2SeqLM` (`reference/utils.py:2-3, 42-43`).

> 框架：PyTorch（`reference/src/base_attack.py:1`），模型通过
> `transformers.AutoModelForSeq2SeqLM` 加载（`reference/utils.py:2-3, 42-43`）。

The tensor differentiated is the **entire input embedding weight matrix**,
grabbed once at attack construction:

> 被求导的张量是**整个输入 embedding 权重矩阵**，在攻击对象构造时抓取一次：

```python
self.embedding = self.model.get_input_embeddings().weight
```
(`reference/src/base_attack.py:22`)

In the main loop (`reference/src/base_attack.py:196-202`):

> 在主循环里（`reference/src/base_attack.py:196-202`）：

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

> 因为 `self.embedding` 是一个 `nn.Embedding` 的权重，而只有前向传播中**真正被查表用到的那些行**
> 才参与了损失计算，所以只有这些行会得到非零的 `.grad`——但**整个**矩阵都以 `self.embedding`
> 暴露出来，候选打分（§4）会按行索引整个矩阵，例如 `self.embedding[tgt_t]`。这意味着同一个梯度张量
> 被同时用于两件事：一是识别句子**自身**的哪些 token 最关键（通过句中出现的 token id `t` 对应的
> `grad[t]`），二是给从词表任意位置抽出的**替换**候选打分。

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

> 这正是离散文本无法用普通梯度下降攻击的经典原因：token id 不是连续的，所以对它们做
> `x - lr * grad` 这种步进没有意义。诀窍（和 HotFlip、Ebrahimi 等人的做法一致）是把
> **embedding 查表**当作可微的那一层——计算损失对"某个 token id 映射到的那个连续 embedding
> 向量"的梯度，然后用这个梯度作为一阶估计，去近似"**如果换成另一个离散 token、查到另一个 embedding
> 向量**，损失会怎么变"。这是一个近似（在当前 embedding 附近的线性化），而这恰恰是为什么代码
> 事后要对每个候选做精确重新打分，而不是单纯信任这个梯度估计。

The forward pass producing the differentiated scores goes through
`compute_score` → `get_prediction` → `translate()`
(`reference/src/TranslateAPI.py`, a modified copy of an older
`transformers.generation_utils.GenerationMixin.generate` internals, called
with `output_scores=True`-equivalent behavior returning per-step logits).

> 产出被求导 scores 的前向传播路径是 `compute_score` → `get_prediction` → `translate()`
> （`reference/src/TranslateAPI.py`，它是旧版 `transformers.generation_utils.GenerationMixin.generate`
> 内部实现的一份改造副本，以等价于 `output_scores=True` 的行为被调用，返回每一步的 logits）。

## 4. Candidate generation & scoring — step by step

**Selection (shared, exact, no gradient involved)** —
`MyAttack.select_best` (`reference/src/base_attack.py:155-174`), decorated
`@torch.no_grad()`: takes a list of full candidate sentence strings, runs the
*actual* model generation on all of them (batched), computes each one's real
decoded length via `compute_seq_len`, and returns the single candidate with
`pred_len.argmax()`. This is what actually decides what gets kept — it is
ground truth, not a proxy.

> **选择环节（共用、精确、不涉及梯度）** —— `MyAttack.select_best`
> （`reference/src/base_attack.py:155-174`），带 `@torch.no_grad()` 装饰器：它接收一列完整的
> 候选句子字符串，对它们全部跑**真实**的模型生成（批处理），用 `compute_seq_len` 算出每一个的
> 真实解码长度，返回 `pred_len.argmax()` 对应的那**一个**候选。这才是真正决定保留谁的环节——
> 它是 ground truth（真值），不是代理量。

**Candidate shortlisting (per variant, this session's focus is `WordAttack`
and `CharacterAttack` since they're the general-purpose ones; `StructureAttack`
depends on an auxiliary `bert-large-uncased` model and English POS tagging,
noted for completeness but flagged as English/NLTK-specific):**

> **候选短名单生成（各变体不同；本次重点是 `WordAttack` 和 `CharacterAttack`，因为它们是
> 通用的；`StructureAttack` 依赖一个辅助的 `bert-large-uncased` 模型和英文词性标注，为完整性
> 记录在此，但标注为英文 / NLTK 专用）：**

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

> - `WordAttack.token_replace_mutation`（`reference/src/my_attack.py:95-124`）——
>   HotFlip 风格的路径，最能直接泛化。

  For every non-special token position `pos` in the sentence, and for its
  current token id `t`: compute, for *every* vocabulary row `e_v`, the
  first-order dot product `(e_v - e_t) · grad[t]` — the linear estimate of
  how loss changes if token `t` at this position were replaced by vocabulary
  token `v`. Sort ascending (most negative = most loss-*reducing*, i.e. most
  promising since we're minimizing) and take the first 50 non-special
  candidates. Each becomes one full candidate sentence (one substitution
  applied). Every position in the sentence contributes up to 50 candidates,
  all pooled into one list and handed to `select_best`.

> 对句子里每一个非特殊 token 的位置 `pos` 及其当前 token id `t`：对词表里**每一行** `e_v`，
> 计算一阶点积 `(e_v - e_t) · grad[t]`——这是"如果把该位置的 token `t` 替换成词表 token `v`，
> 损失会怎么变"的线性估计。升序排序（最负 = 最能**降低**损失，也就是最有希望的，因为我们在做最小化），
> 取前 50 个非特殊候选。每个候选变成一整句候选句子（应用了一处替换）。句子的每个位置最多贡献 50 个
> 候选，全部汇入一个列表，交给 `select_best`。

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

> **关于一处死分支的说明**：同一函数里有个更早的循环
> （`reference/src/my_attack.py:99-107`，`for pos in modify_pos:`）本意是要在已经改过的位置上
> 预先应用替换，但 `modify_pos` 在 `run_attack` 里被初始化为 `[]`
> （`reference/src/base_attack.py:192`），且在整个代码库里从未被 append 过（用全仓库 grep 确认）——
> 所以这段循环体**从不执行**。实际上每次调用每轮都是把所有位置重新考虑一遍，而不是一个受限的 /
> 逐渐增长的编辑集合。这是关于参考实现的一个**事实陈述**，不是我在偷偷修的差异——之所以记下来，是因为
> 我们的泛化版本应当**有意识地决定**是复刻这个死代码行为、还是加上一个真正的限制，而不是稀里糊涂地继承它。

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

> - `CharacterAttack.character_replace_mutation`（`reference/src/my_attack.py:53-78`）——
>   它按梯度幅度之和对**token id**（而非"位置 / 候选"对）排序
>   （`important_tensor = (-grad.sum(1)).argsort()`），沿这个全局排名往下走，直到找到一个
>   **确实出现在当前句子里、且长度大于一个字符**的 token id，然后对这一个 token 的表层形式，
>   生成所有可能的单字符插入（字符来自 `string.punctuation + string.digits + string.ascii_letters`）
>   以及所有单字符大小写翻转，作为候选字符串——在**第一个**能产出候选的 token id 之后就停下。
>   这是字符 / 子词级别的噪声，并不像 `WordAttack` 那样是同一 HotFlip 意义上的"梯度引导"
>   （这里梯度只用来挑**扰动哪个 token**，而不是挑用什么来替换）。

Both funnel their candidate list into the same `select_best` for exact
re-scoring, so the shortlisting strategy is swappable independent of the
selection/scoring step.

> 两者都把各自的候选列表汇入同一个 `select_best` 做精确重新打分，所以短名单策略是**可替换的**，
> 与选择 / 打分环节相互独立。

## 5. Perturbation budget (epsilon) enforcement

The reference implementation's only enforced budget is a fixed **iteration
count**, `config['max_per']` (default 3, `reference/generate_adv.py:26`),
used directly as the loop bound:

> 参考实现里唯一被强制执行的预算是一个固定的**迭代次数** `config['max_per']`
> （默认 3，`reference/generate_adv.py:26`），直接用作循环上界：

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

> 每一轮恰好提交一处被接受的替换（也就是 `select_best` 返回的那个），所以 `max_per` 轮之后，
> 相对于原句最多应用了 `max_per` 处编辑——但**没有**显式的"这会不会超预算、所以拒绝"检查；
> 预算纯粹靠"不再往下迭代"来强制。如果某一轮产出零个候选，或者前向 / 反向传播抛异常，
> `run_attack` 会提前返回 `False`（`reference/src/base_attack.py:213-216`）。对**单次替换能把文本
> 改多大**没有单独的上限（例如一轮之内没有字符编辑距离上限、也没有 token 数变化上限）——
> 预算纯粹就是"被接受的迭代次数"。

## 6. Efficiency cost measurement

The metric the attack itself optimizes for and records during search is
**decoded output length**: `compute_seq_len`
(`reference/src/base_attack.py:45-49`) counts non-pad tokens in the
generated sequence; `adv_his` tuples of `(text, length, elapsed_time)` are
accumulated through `run_attack` (`reference/src/base_attack.py:191, 212`).

> 攻击本身在搜索过程中优化并记录的指标是**解码输出长度**：`compute_seq_len`
> （`reference/src/base_attack.py:45-49`）统计生成序列里的非 pad token 数量；`(text, length,
> elapsed_time)` 形式的 `adv_his` 元组在 `run_attack` 里逐轮累积
> （`reference/src/base_attack.py:191, 212`）。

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

> 另外，还有一些事后脚本在保存下来的对抗样本上测量真实世界成本：
> - `reference/measure_latency.py` —— 墙钟延迟（在重复的 `model.generate()` 调用外包 `time.time()`）
>   和能耗（CPU 上用 `pyRAPL`，GPU 上用 `pynvml` 功率采样）。它的 `'flops'` 字段
>   （`reference/measure_latency.py:98-132`）其实**只是解码输出长度，并不是真正的 FLOP 计数**——
>   这个命名值得知道，免得我们误以为参考实现在哪里做了真正的 FLOP 核算；它没有。
> - `reference/measure_loops.py` —— 原始输入与扰动后输入各成本字段之间的相对增幅比。
> - `reference/overhead.py` —— 运行**攻击搜索本身**（而非受害模型）的墙钟成本，取自每个 `adv_his`
>   元组的第三个元素。

For our library, output length is the metric that is both what the
reference attack directly optimizes and validates against, and the only one
that is cheap and deterministic enough to assert on in fast CPU tests — this
is the basis for Stage 4's cost metric design.

> 对我们的库而言，输出长度既是参考攻击直接优化并据以验证的指标，也是唯一足够廉价、足够确定性、
> 可以在快速 CPU 测试里拿来断言（assert）的指标——这正是第 4 阶段成本指标设计的依据。

## 7. Model-specific assumptions to abstract into the adapter layer

These are the concrete places the reference code assumes properties of a
specific model/tokenizer, and therefore the list our adapter interface
(Stage 3) needs to cover:

> 以下是参考代码里**假设了某个具体模型 / 分词器性质**的一处处具体位置，也因此构成了我们的
> adapter 接口（第 3 阶段）需要覆盖的清单：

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

> 1. **`model.get_input_embeddings().weight`** 作为 embedding 向量的唯一来源，既用于读取
>    （哪些行"在句子里"）也用于写入（候选 token 向量）—— `reference/src/base_attack.py:22`。
> 2. **`model.config.eos_token_id`、`model.config.pad_token_id`** 直接从 HF config 对象上读取
>    —— `reference/src/base_attack.py:25-26`。
> 3. **仅编码器-解码器（encoder-decoder）的生成内部实现。** `reference/src/TranslateAPI.py`
>    反复根据 `module.config.is_encoder_decoder` 分支，并调用仅 encoder-decoder 才有的 HF 辅助函数
>    （`_prepare_decoder_input_ids_for_generation`、`_prepare_encoder_decoder_kwargs_for_generation`），
>    这些函数对 decoder-only / causal 模型并不存在。这是我们任务里**最大的泛化缺口**，因为我们还必须
>    支持 causal LM——而参考实现根本没尝试这件事。
> 4. **`tokenizer.all_special_tokens` / `all_special_ids`** 被假定按标准 HF `PreTrainedTokenizer`
>    的形态存在 —— `reference/src/base_attack.py:23-24`。
> 5. **beam-search 形态的生成配置**：`config['num_beams']`、`config['num_beam_groups']`
>    直接塞进 HF beam search（`reference/src/base_attack.py:29-30`）——我们泛化后的成本指标
>    还需要能在 greedy 解码下工作，因为 beam search 在任意架构之间不保证以同样方式可比 / 可复现。
> 6. **按分词器家族硬编码的子词标记**（`space_token`）：SentencePiece 模型用 `'▁'`，BPE 模型用
>    `'</w>'`（`reference/utils.py:8` 以及 `load_model` 里的按模型分支），用于在字符级变异前
>    剥掉子词标记（`reference/src/my_attack.py:61-64`）。它**不是**从分词器自动检测的——而是一个
>    手工维护的按模型常量。
> 7. **一份硬编码的模型注册表**（`reference/utils.py:11-19`，`MODEL_NAME_LIST`），在
>    `load_model`/`load_dataset` 里用 if/elif 链把五个特定 HF 仓库 ID 映射到加载逻辑和本地数据集
>    路径——加一个模型就得改这条链。我们的库**绝不能**需要这样：换 `model` 必须不改任何库代码。
> 8. **`StructureAttack`/`SITAttack`** 还额外硬编码了**第二个**辅助模型（通过 `BertForMaskedLM`
>    的 `bert-large-uncased`）加上 `nltk.pos_tag`，后者假定源文本是英文——这是变体专用依赖，
>    不是核心 adapter 需求，我把它当作通用 adapter 接口的范围之外（它属于某一种候选生成策略，
>    而非攻击核心）。
> 9. **用于非攻击目的的语言特定分词**：`SEAttack.split_token` 通过 `jieba.cut` 对中文做特判
>    （`reference/src/base_attack.py:114-119`）——与 `MyAttack`/NMTSloth 本体无关
>    （只被 `SITAttack`/`TransRepairAttack` 使用），为完整性记录。

Also worth recording: `reference/src/seq2seq.py` (a hand-written GRU
seq2seq module) is **never imported anywhere else in the repo** (verified by
grep across `src/__init__.py`, `utils.py`, `generate_adv.py`, `find_adv.py`)
— it is dead code on the executed path. I'm not treating it as evidence of
anything about custom-architecture support.

> 另外值得记下：`reference/src/seq2seq.py`（一个手写的 GRU seq2seq 模块）**在整个仓库里从未被
> 任何地方 import**（通过对 `src/__init__.py`、`utils.py`、`generate_adv.py`、`find_adv.py` 的 grep
> 确认）——它在执行路径上是死代码。我不把它当作任何"支持自定义架构"的证据。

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

> ## 8. 待解问题
>
> - **为什么损失的最后一个时间步要减半**（`pred[-1] = pred[-1] / 2`，
>   `reference/src/base_attack.py:147`）？我的解读（§2）是一个合理的"重复计算"解释，但没有注释或
>   docstring 确认，而且我也没在（未读、超出范围的）论文正文里找到这个说法。标注为**推断**，非事实。
> - **`SITAttack`/`TransRepairAttack` 的出处。** 它们看起来并非源自 NMTSloth 论文本身（它们优化的是
>   语义 / 结构偏离而非效率，且与 `MyAttack` 不共享任何代码路径）——README 只把 `my_attack.py`
>   归功于 NMTSloth、把 `baseline_attack.py` 归功于 Seq2Sick/NoisyError，并未明确归功 SIT/TransRepair。
>   仅凭代码或 README 我无法确定它们确切的来源论文。
> - **`reference/src/seq2seq.py`（自定义 GRU 模型）是否在任何已报告的实验里用过。** 在当前仓库快照里
>   它是死代码；仅凭代码我无法判断它是否在更早的版本中用过、或对应某个本次发布未复现的结果。
> - **`reference/online_demo.py`、`transfer.py`、`retrain.py`、`train_detector.py`、`spider.py`、
>   `study_length.py`** 没有细读——超出上面 8 点（入口、损失、梯度、候选、预算、成本指标、架构假设、
>   分歧）的范围。如果后续某个阶段需要它们（例如可迁移性主张），到时候再读，而不是现在凭文件名臆测。
> - **`reference/measure_latency.py` 里 `'flops'` 字段名的确切语义**——通过读代码确认它实际上是
>   解码 token 数，而非来自 profiler 的 FLOP 计数；标注在此，以防论文正文对它的描述不同。

## Why this generalizes, and what won't carry over unchanged

The loss (§2), the embedding-gradient mechanism (§3), and the
shortlist-then-exact-rescore candidate pattern (§4) are all expressed in
terms of quantities that exist for *both* seq2seq and causal LMs: an
embedding matrix, per-step output logits, an EOS token id, and a `generate()`
call. Nothing in those three sections is inherently seq2seq-specific.

> ## 为什么这套方法能泛化，以及哪些东西无法原样沿用
>
> 损失（§2）、embedding 梯度机制（§3）、以及"先短名单再精确重打分"的候选模式（§4），都是用
> **seq2seq 和 causal LM 双方都存在**的量来表达的：一个 embedding 矩阵、每一步的输出 logits、
> 一个 EOS token id，以及一个 `generate()` 调用。这三节里没有任何东西是天生 seq2seq 专属的。

What does not generalize as-is is `reference/src/TranslateAPI.py`'s
encoder-decoder-only generation internals (§7, point 3) — our adapter layer
must replace this with calls to each architecture's own supported
`generate()` path (HF's public `generate()` API works for both seq2seq and
causal models today, so we do not need to reimplement generation
internals the way the 2022-era reference code did), and the hard-coded model
registry (§7, point 7), which must become "adapter auto-detects architecture
from any HF model" instead of "programmer edits an if/elif chain."

> 无法原样沿用的是 `reference/src/TranslateAPI.py` 里仅 encoder-decoder 的生成内部实现
> （§7 第 3 点）——我们的 adapter 层必须把它替换成对各自架构自身受支持的 `generate()` 路径的调用
> （如今 HF 公开的 `generate()` API 对 seq2seq 和 causal 模型都适用，所以我们不需要像 2022 年那版
> 参考代码那样重新实现生成内部逻辑），以及那份硬编码的模型注册表（§7 第 7 点），它必须从
> "程序员改 if/elif 链"变成"adapter 从任意 HF 模型自动检测架构"。
