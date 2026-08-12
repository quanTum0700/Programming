# LEARNING_NOTES —— 一个人也能看懂的 `llm_efficiency_attack` 代码库讲解

> 这份文档是给**离线自学**用的：假设你没法中途问我，所以我尽量把每个可能卡住的地方都讲透，
> 宁可啰嗦。全程中文大白话，专业术语第一次出现先解释再用。目标是你在飞机上靠这一份文档，
> 就能把整个库弄懂，并且能在导师面试里逐段讲清楚。
>
> **怎么用这份文档**：先看第 0 章建立整体印象，然后按第 1→6 章一个模块一个模块看（这是"从
> 地基往上盖"的顺序，每章依赖的东西前面都讲过了）。每章末尾都有「导师可能这样问 & 我可以这样答」，
> 那是你的自测题。最后第 8 章反过来把主线从头到尾串一遍，看完那章你应该能对着空白纸复述整个流程。

---

## 目录

- [第 0 章：全局地图 + 入口流程](#第-0-章全局地图--入口流程)
- [第 1 章：config.py —— 规则手册](#第-1-章configpy--规则手册)
- [第 2 章：adapters/ —— 翻译层（全库地基）](#第-2-章adapters--翻译层全库地基)
- [第 3 章：objectives.py —— 攻击目标](#第-3-章objectivespy--攻击目标)
- [第 4 章：metrics.py —— 成本打分表](#第-4-章metricspy--成本打分表)
- [第 5 章：perturbation.py —— 技术核心（搜索一轮）](#第-5-章perturbationpy--技术核心搜索一轮)
- [第 6 章：attacker.py —— 总指挥](#第-6-章attackerpy--总指挥)
- [第 7 章：tests/ 和 examples/](#第-7-章tests-和-examples)
- [第 8 章：自顶向下把主线完整串一遍](#第-8-章自顶向下把主线完整串一遍)
- [附录：一页纸速查表](#附录一页纸速查表)

---

## 第 0 章：全局地图 + 入口流程

### 0.1 这个库到底在干嘛（一句话 + 类比）

它是一个**"效率攻击"工具**：给一段正常文本，悄悄改动其中**极少数几个词**，让大语言模型
（LLM）在处理这段文本时**被迫生成更长的输出、消耗更多算力**——用很小的改动，逼模型"多干活、
变慢、更耗电"。

> **类比**：你给餐厅服务员点一份菜，正常他一句"好的"就走了。现在你偷偷改动几个字的措辞，
> 让他每次都忍不住多问一堆"要加辣吗？要多少辣？要不要小料？"——菜没变，但他被你耗在你桌边
> 的时间和精力大大增加了。攻击的目标不是让翻译错，而是让模型"停不下来"。

这是在复现并推广一篇论文的白盒攻击方法：**NMTSloth（发表在 FSE'22）**。原论文只攻击机器翻译
模型（seq2seq），我们这个库把它推广到**任意 Hugging Face 模型**，既支持 seq2seq，也支持
causal（GPT 那类）。

先把几个高频术语一次讲清楚，后面就不再重复解释：

| 术语 | 一句话解释 | 类比 |
|---|---|---|
| **白盒攻击** | 攻击者能看到模型内部（尤其是梯度） | 能看到解题过程，不只是对错 |
| **梯度（gradient）** | 一个"往哪个方向改，目标变化最快"的指南针 | 站在山坡上，梯度告诉你哪边最陡 |
| **token** | 模型处理文本的最小单位，可能是一个词、半个词或一个字符 | 乐高积木的一块 |
| **token id** | 每个 token 在词表里的编号（一个整数） | 积木的货号 |
| **embedding（嵌入向量）** | 把一个 token id 变成一串数字（向量），模型才能计算 | 把"货号"翻成"这块积木的尺寸/颜色/重量"这种可计算的属性 |
| **EOS token** | "句子结束"这个特殊 token，模型输出它就停止生成 | 说话时的句号／"完毕" |
| **自回归生成** | 模型一个 token 一个 token 往外吐，吐一个看一眼再吐下一个，直到吐出 EOS 或到长度上限 | 接龙，每次只添一个字 |
| **seq2seq / encoder-decoder** | 一半读输入（编码器）、一半写输出（解码器）的模型，如 t5 | 翻译官：先听懂，再开口 |
| **causal / decoder-only** | 只有一条链，输入和输出连在一根序列上，如 GPT | 一个人自言自语，顺着往下接 |

### 0.2 仓库全景图（谁负责什么）

```
Programming/
├── src/llm_efficiency_attack/        ← 你的库本体（第 1-6 章要讲的重点）
│   ├── __init__.py                   门面：只对外暴露 Attacker 一个名字
│   ├── attacker.py                   【总指挥】入口类 Attacker，串起整个流程
│   ├── config.py                     【规则手册】所有超参数的校验和默认值
│   ├── adapters/                     【翻译层】把"各种不同的模型"抹平成统一接口
│   │   ├── base.py                     抽象接口 ModelAdapter + 设备处理（最厚最核心）
│   │   ├── factory.py                  工厂：看一眼模型，决定用哪个适配器
│   │   ├── seq2seq.py                  编码器-解码器模型的实现（如 t5）
│   │   └── causal.py                   因果模型的实现（如 GPT 类）
│   ├── objectives.py                 【攻击目标】可替换的"损失函数"，定义"怎样算攻击奏效"
│   ├── perturbation.py               【技术核心】搜索一轮：找到最狠的替换并应用
│   └── metrics.py                    【打分表】衡量攻击前后到底多花了多少算力
│
├── tests/                            每个源码模块对应一个测试文件（第 7 章）
├── examples/                         三个可运行的使用/验证示例（第 7 章）
├── docs/
│   ├── REFERENCE_NOTES.md            论文对照笔记（哪行代码对应论文哪一步，非常关键）
│   ├── PROGRESS.md                   开发日志：每个阶段做了什么、发现了什么 bug
│   ├── REVIEW_PREP.md                面试准备：这个库最薄弱的点在哪
│   └── LEARNING_NOTES.md             ← 你正在看的这份
├── reference/                        原论文 NMTSloth 的原始代码（对照用，不是你的库，已 gitignore）
├── pyproject.toml / setup.cfg        打包配置（pip install 靠它）
└── README.md                         对外说明书
```

**依赖方向（谁 import 谁）**，箭头表示"依赖/调用"：

```
attacker.py  ──►  config.py
     │       ──►  objectives.py  ──►  adapters/base.py
     │       ──►  perturbation.py ──►  adapters/base.py + objectives.py
     │       ──►  metrics.py      ──►  adapters/base.py
     └───────►  adapters/factory.py ──►  adapters/{seq2seq,causal}.py ──►  adapters/base.py
```

一句话记住依赖关系：**所有东西最终都依赖 `adapters/base.py`（翻译层的抽象接口），但
`adapters/` 里的东西不依赖任何上层**。这就是"地基"的含义——地基不知道楼上盖了什么，
楼上全部踩在地基上。这也是为什么第 2 章（adapters）是全书最重要、我讲得最细的一章。

### 0.3 从入口把整体流程走一遍

你作为使用者，只会写这三行（这是**任务书里钉死、不能改**的公开接口）：

```python
from llm_efficiency_attack import Attacker
attack = Attacker(model)
adv_x, logs = attack.run(x, config)
```

- `model`：一个已经用 `from_pretrained(...)` 加载好的 Hugging Face 模型。
- `x`：一段正常文本（字符串）。
- `config`：一个普通的字典，装所有超参数（种子、预算、目标名字等）。
- 返回 `adv_x`：改过的对抗文本；`logs`：一大本"这次攻击发生了什么"的账本。

内部这三行触发的流水线，大致是：

```
Attacker(model)                                   ← 构造阶段
   1. 自动从 model.name_or_path 加载配套的 tokenizer（分词器）
   2. factory 看一眼模型是 seq2seq 还是 causal → 造出对应的 adapter（翻译层）

.run(x, config)                                   ← 攻击阶段
   3. config.py     校验 config，填默认值（错了立刻报错，指名哪个字段错在哪）
   4. objectives    按名字取出"攻击目标"损失函数（错了立刻报错）
   5. adapter       把文本 x 编码成一串 token id
   6. 循环最多 max_iterations 轮：
        perturbation.perturb_step(...)            ← 每一轮做一次搜索
          a. 算梯度（模型内部指南针，指向"怎么改能让模型更停不下来"）
          b. 用梯度做"便宜初筛"，每个可改位置选出少数几个候选替换词（HotFlip）
          c. 对每个候选，真实跑一遍生成，量出真实输出长度
          d. 留下真实长度最长的那**一个**，替换掉；没有更好的就原样返回并说明原因
        记一条日志；如果这轮没应用任何改动，就提前停（再跑也是一样的结果）
   7. adapter       把最终 id 解码回文本 → adv_x
   8. metrics       对比 x 和 adv_x 各自逼模型生成多长 → cost_comparison
   9. 返回 (adv_x, logs)
```

**一句话总括**：Attacker 是总指挥，adapter 抹平不同模型的差异，config 管规则，objective 定义
"什么叫奏效"，perturbation 是真正干活的搜索核心（先用梯度便宜地缩小范围，再用真实生成精确
拍板），metrics 负责最后算账。

### 0.4 一个至关重要的两阶段思想（贯穿全库，先记住它）

整个攻击的灵魂是**"便宜的近似 + 昂贵的精确"两阶段**，这是论文的核心套路
（`docs/REFERENCE_NOTES.md` §1 讲得最清楚）：

1. **便宜、近似的一步（梯度）**：梯度只是个"一阶线性估计"，它猜"如果把这个词换成那个词，
   模型大概会更停不下来"。它可能猜错，但极快，能把"所有可能的替换"（成千上万种）缩到"少数
   几个值得一试的候选"。
2. **昂贵、精确的一步（真实生成）**：对每个候选，真的把模型跑一遍，量出真实生成了多长。
   这一步才**真正拍板**留哪个。因为它量的是真实长度，所以攻击**绝不会**接受一个"其实没让输出
   变长"的改动。

> **为什么要两阶段？** 因为精确那一步很贵（每个候选要跑一次真实生成），如果对词表里每个词、
> 每个位置都精确跑一遍，慢到没法用。梯度就是那个"先粗筛简历、再面试"的粗筛环节——粗筛不准
> 没关系，反正后面还有精确面试兜底。这个思想在第 5 章会反复出现，现在先记住。

---

## 第 1 章：config.py —— 规则手册

对应文件：[`src/llm_efficiency_attack/config.py`](../src/llm_efficiency_attack/config.py)（139 行）

### (1) 这个文件为什么存在，在整体里是什么角色？

任务书有一条硬性要求：**所有超参数都必须来自 `config` 这个字典，代码里不许硬编码任何一个魔法
数字**；而且传进来的 config 如果不合法，要**立刻报错，并且指名道姓说清楚是哪个字段、错在哪**。

> **术语：硬编码（hard-code）** = 把一个具体数值直接写死在代码里（比如 `max_iterations = 10`
> 直接写在逻辑中间）。硬编码的坏处是：想换个值就得改源码，而且散落各处、难以追踪。

`config.py` 就是**全库唯一知道"有哪些超参数、各自默认值多少、合法范围是什么"的地方**。它是
"单一事实来源"（single source of truth）——别的模块都不自己判断 config 对不对，只管拿一份
**已经校验过、已经填好默认值**的 config 来用。

这样做的好处，站在面试角度：
- 想知道这个库有哪些旋钮？看 `CONFIG_SCHEMA` 一个字典就全了。
- 校验逻辑只有一处，不会出现"这个字段在 A 模块校验了、在 B 模块忘了校验"的漏洞。
- `logs` 里回显的 `config` 是"生效版"（defaults 填满的），reviewer 能据此完整复现这次运行。

### (2) 关键代码逐段讲

**a. `CONFIG_SCHEMA`：所有字段的定义表（第 50-96 行）**

它是一个字典，key 是字段名，value 是一个 `_FieldSpec`（描述这个字段：类型、默认值、
额外校验规则、文档说明）。看两个代表性条目：

```python
"perturbation_budget": _FieldSpec(
    type_=int,
    default=3,
    validator=_positive_int("perturbation_budget"),
    doc="Maximum number of tokens that may be modified in adv_x.",
),
"objective": _FieldSpec(
    type_=str,
    default="leave_eos_target",
    doc="Name of the registered attack objective to optimize (see objectives.py).",
),
```

- `perturbation_budget`（扰动预算）：最多允许改动几个 token 位置。类型必须是 `int`，默认 3，
  额外规则是"必须 > 0"。
- `objective`（攻击目标名）：类型是 `str`，默认 `"leave_eos_target"`。**注意它没有 validator**——
  这里只检查"它是个字符串"，**不检查这个名字到底是不是一个真实存在的目标**。为什么？看第 47-49
  行的注释：真正的"名字查得到查不到"的检查放在 `objectives.py` 的注册表里做，**故意不放在这里，
  为了避免 config.py 和 objectives.py 互相 import 造成循环依赖**（两个文件互相 import，Python
  会报错）。这是个很值得在面试里主动讲的设计取舍。

全部 7 个字段：`seed`（随机种子）、`device`（设备 cpu/mps）、`max_iterations`（最多搜几轮）、
`perturbation_budget`（最多改几个位置）、`objective`（目标名）、`max_new_tokens`（生成长度上限）、
`candidates_per_position`（每个位置初筛保留几个候选）。

**b. 校验规则用"闭包工厂"复用（第 28-44 行）**

```python
def _positive_int(name: str) -> Callable[[Any], None]:
    def _check(value: Any) -> None:
        if value <= 0:
            raise ConfigError(f"config[{name!r}] must be > 0, got {value!r}")
    return _check
```

> **术语：闭包（closure）** = 一个函数"记住"了它被创建时周围的变量。这里 `_positive_int("max_iterations")`
> 返回的那个 `_check` 函数，永远记得自己是给 `"max_iterations"` 用的，报错时能说出正确的字段名。

为什么这么写？因为有好几个字段（`max_iterations`、`perturbation_budget`、`max_new_tokens`、
`candidates_per_position`）都要"必须是正整数"这条规则。用工厂函数生成校验器，就能复用同一段逻辑，
而且每个校验器**报错时都能带上自己的字段名**（`must be > 0` 前面会写清是哪个 config 键）。
`_one_of`（第 37 行）同理，用于 `device` 只能是 `"cpu"` 或 `"mps"`。

**c. `validate_config`：真正干活的校验函数（第 99-138 行）**

它按顺序做四件事：

1. **先确认传进来的是个 dict**（第 106-107 行）。不是 dict 直接报错。
2. **拒绝未知字段**（第 109-114 行）：

```python
unknown_keys = set(config) - set(CONFIG_SCHEMA)
if unknown_keys:
    raise ConfigError(f"config contains unknown field(s) {sorted(unknown_keys)!r}; ...")
```

   为什么这条很重要？想象你把 `max_iteration`（漏了个 s）当字段名传进来。如果不拒绝未知字段，
   程序会**默默忽略你的拼写错误、用默认值 10**，你还以为自己设成别的值了——这是最坑人的
   静默 bug。这里选择"宁可报错也不静默"。

3. **逐字段校验类型 + 额外规则，同时填默认值**（第 116-136 行）。这里有一个**非常值得讲的
   边界处理**（第 122-125 行）：

```python
# bool is a subclass of int in Python; reject it explicitly so
# `seed: True` doesn't silently pass an int check.
if spec.type_ is int and isinstance(value, bool):
    raise ConfigError(f"config[{name!r}] must be {spec.type_.__name__}, got bool")
```

   > **坑点：在 Python 里 `True` 其实"是"整数 1，`isinstance(True, int)` 返回 `True`！**
   > 也就是说如果不特判，`{"seed": True}` 会被当成合法的整数种子偷偷通过。这段代码专门拦住它，
   > 让 `seed: True` 明确报错。这是个能体现"你真的懂 Python 语言细节"的加分点。

4. **返回一份全新的、字段填满的字典**（叫"effective config / 生效配置"）。注意它返回的是新
   dict，没有改动调用者传进来的原始 config——这叫"无副作用"，是好习惯。

### (3) 要支持一个新超参数/新校验规则，会动到这里哪部分？

- **加一个新超参数**：只需在 `CONFIG_SCHEMA` 里加一个条目（类型、默认、可选校验器、文档），
  别的什么都不用动。这就是"集中定义"的威力。
- **加一种新校验规则**（比如"必须在某个区间内"）：仿照 `_positive_int` 写一个新的闭包工厂
  函数，然后在对应字段的 `validator=` 里用它。

### (4) 有哪些失败情况和边界情况？

| 情况 | 会发生什么 |
|---|---|
| config 不是字典（传了个 list） | `ConfigError: config must be a dict` |
| 传了不存在的字段名（拼写错误） | `ConfigError: unknown field(s) [...]`，并列出所有合法字段 |
| 字段类型错（`seed` 传字符串 `"0"`） | `ConfigError: config['seed'] must be int, got str` |
| `bool` 冒充 `int`（`seed: True`） | 专门拦截，`must be int, got bool` |
| 正整数字段传了 0 或负数 | `ConfigError: config['...'] must be > 0` |
| `device` 传了 `"cuda"` / `"tpu"` | `ConfigError: must be one of ('cpu', 'mps')` |
| `objective` 传了不存在的名字 | **config.py 不管**，放行；到 objectives.py 才报 `ObjectiveError` |
| 字段省略不传 | 用默认值填上，并 `logger.debug` 记一笔 |

### (5) 这部分怎么测、为什么这么测？

对应测试：[`tests/test_config.py`](../tests/test_config.py)（90 行，纯逻辑测试，不加载任何模型，
毫秒级）。测试策略是**把上面每一种失败/边界情况都写成一个 test**：

- `test_defaults_used_when_config_empty`：传空字典 `{}`，断言 7 个字段全被填成正确默认值。
- `test_unknown_field_rejected`：传拼错的字段名，断言抛 `ConfigError` 且信息含 "unknown field"。
- `test_wrong_type_rejected`：用 `@pytest.mark.parametrize`（参数化，一个测试函数跑多组输入）
  把"每个字段传错类型"一次性覆盖。
- `test_bool_rejected_for_int_field`：专门测那个 `seed: True` 的坑。
- `test_error_message_names_offending_field`：断言报错信息里**真的出现了字段名**——因为任务书
  要求"报错要指名道姓"，所以这一点必须有测试守着。

**为什么这么测**：config 校验是纯函数（输入一个 dict，输出一个 dict 或抛异常），没有任何外部
依赖，所以最适合用大量小而快的单元测试穷举各种边界，把"报错信息友好"这条软要求也钉成硬测试。

### 导师可能这样问 & 我可以这样答

**Q1：为什么 `objective` 字段在 config.py 里不校验名字有没有注册？**
> 因为真正的目标注册表在 `objectives.py`。如果让 `config.py` 去查那个注册表，两个文件就得互相
> import，造成循环依赖、Python 会直接报错。所以我在 config.py 只做"它是不是非空字符串"的浅校验，
> 把"这个名字查不查得到"的深校验推迟到 `objectives.get_objective` 里做——那里会抛 `ObjectiveError`
> 并列出所有可用名字。这是一个为了避免循环依赖而**故意分层**的取舍。

**Q2：为什么要特意拒绝 `bool` 当 `int`？**
> Python 里 `bool` 是 `int` 的子类，`isinstance(True, int)` 是 `True`，`True == 1`。如果不特判，
> `{"seed": True}` 会被当成种子 1 静默通过，用户完全不会察觉自己传错了。我在类型检查前面加了一句
> `if spec.type_ is int and isinstance(value, bool)` 明确拦截，让它报错。这属于"防御静默错误"的设计。

**Q3：为什么拒绝未知字段，而不是宽容地忽略它们？**
> 因为最常见的用户错误是**字段名拼写错误**（比如 `max_iteration` 漏了 s）。如果宽容忽略，程序会
> 默默用默认值，用户以为自己改了参数其实没改——这是最难排查的一类 bug。宁可"传错就报错"，也不要
> "传错但假装成功"。这和整个库"fail fast、错误信息指名道姓"的哲学一致。

---

## 第 2 章：adapters/ —— 翻译层（全库地基）

对应目录：[`src/llm_efficiency_attack/adapters/`](../src/llm_efficiency_attack/adapters/)
（base.py 192 行 + factory.py 60 行 + seq2seq.py 68 行 + causal.py 54 行）

这是全书**最重要**的一章，讲得最细，务必看透。看懂这一章，后面全都顺了。

### 2.0 先搞懂：为什么需要"适配器（adapter）"这层东西？

任务书有一条铁律：**换一个模型，只能改 `Attacker(model)` 里那个 `model` 参数，绝不能改库代码。**

问题是，不同模型的"脾气"差别很大。举几个具体例子（这些都来自 `docs/REFERENCE_NOTES.md` §7
逐条列出的"模型相关假设"）：

- **seq2seq（如 t5）**：有独立的编码器和解码器。生成时，`model.generate()` 输出的开头是一个
  "解码起始 token"，然后才是真正内容。
- **causal（如 GPT）**：只有一条链。生成时，`model.generate()` 输出的开头是**你的输入原文**
  （prompt 回显），后面接新生成的内容。
- EOS token 的编号、PAD token 的编号，每个模型都不一样，甚至有的模型 EOS 是一个列表。

如果让攻击核心逻辑直接去碰这些差异，代码里就会到处是 `if 是t5: ... elif 是gpt: ...` 的丑陋分支，
换个新模型就得回来加分支——正好违反铁律。

> **术语：适配器模式（Adapter Pattern）** = 一个设计套路。定义一个**统一的插座（接口）**，
> 让上层代码只认这个插座；每种"电器"（模型）各配一个"转换头"（具体适配器），把自己特有的插头
> 转成统一插座的形状。上层永远只对着插座说话，根本不知道背后插的是什么电器。

> **类比**：你的笔记本电源适配器。你的电脑只认"圆口 20V"这一种输入（统一接口）；世界各国插座
> 五花八门（英标、欧标、美标——各种模型），你只要换一个"转换头"（适配器），电脑本身一个字都不用改。
> adapters/ 就是这些转换头，`ModelAdapter` 就是那个"圆口 20V"标准。

`adapters/base.py` 开头的模块 docstring（第 1-9 行）把这条铁律写死了：

> "Nothing outside adapters/ may import torch.nn, inspect model.config, or call
> model.generate()/forward() directly — a new capability goes on this interface,
> implemented per architecture."
>
> （adapters/ 以外的任何地方，都不许 import torch.nn、不许读 model.config、不许直接调
> model.generate()/forward()。需要模型的新能力，就往这个接口上加一个方法，按架构分别实现。）

**记住这句话，它是整个库"模型无关"能成立的宪法。**

---

### 2.1 `adapters/base.py` —— 抽象接口 `ModelAdapter`

#### (1) 这个文件为什么存在，什么角色？

它定义**所有模型都必须长成的统一样子**：一个叫 `ModelAdapter` 的抽象基类（ABC）。所有模型特有
的假设，全被"吸收"进这个文件和它的子类里。上层（objectives / metrics / perturbation / attacker）
**只准通过这个接口跟模型打交道**。

> **术语：抽象基类（ABC, Abstract Base Class）** = 一个"只定义有哪些方法、但不一定实现"的模板类。
> 它规定"凡是我的子类，都必须有 A 方法和 B 方法"，但具体怎么实现留给子类。你没法直接 new 一个
> 抽象基类，只能 new 它的子类。类比"岗位职责说明书"：说明书规定这个岗位必须会做 A 和 B，但具体
> 谁来做、怎么做，由具体员工（子类）决定。

#### (2) 关键成员逐个讲

`ModelAdapter` 里的方法分两类：**大部分是所有模型通用的（写在基类里，子类直接继承）**，
**只有两个是真正因架构而异的（定义成抽象方法，强制子类实现）**。这个划分本身就是设计精华——
docstring 第 51-55 行明说了："只有 `forward_from_embeddings` 和 `generate_and_count` 是真正
架构相关的，所以只有这两个是抽象方法。"

**通用部分（基类直接实现，seq2seq 和 causal 共用）：**

- **`__init__`（第 57-79 行）**：三件关键事。
  1. `self._model.eval()`（第 60 行）：把模型切到"评估模式"，关掉 dropout 之类的随机行为。
     > **为什么？** dropout（训练时随机丢弃一部分神经元）会引入随机性；关掉它，同样的输入才能
     > 产生同样的输出——这是任务书"同 config 同输入必得同结果"这条**可复现性**要求的一部分。
  2. 抓取 embedding 矩阵（第 63-69 行）：`self._model.get_input_embeddings()`。如果这个模型没有
     embedding 矩阵，直接报错——因为整个攻击的"梯度指南针"就架在这块矩阵上，没有它攻击无从谈起。
  3. **冻结所有模型参数**（第 78-79 行）：`param.requires_grad_(False)`。这是个非常重要、
     值得主动讲的细节：

```python
for param in self._model.parameters():
    param.requires_grad_(False)
```

     > **为什么冻结？** 我们的攻击**从不训练/更新模型**，只是想借用模型的梯度当指南针。如果不冻结，
     > 每次调 `.backward()`（反向传播求梯度），PyTorch 会顺手在**模型每一个权重**上都累积梯度——
     > 白白浪费内存，而且 PyTorch 是"累加"不是"覆盖"，梯度会无限涨大。冻结一次，就永久解决这个问题，
     > 不用每轮都手动 `zero_grad()`。这对应 `docs/REFERENCE_NOTES.md` §1 那句"权重是冻结的，
     > `.backward()` 只是为了把梯度回传到 embedding 矩阵，绝不用它更新权重"。

- **`eos_token_id` / `pad_token_id`（第 104-116 行）**：从 `model.config` 读出这俩特殊 token 的
  编号。EOS 那个有个边界处理（第 109-111 行）：有些模型的 config 把 eos 存成一个**列表**，这里
  取第一个，并 `logger.debug` 记一笔（因为这是一个"悄悄地窄化"的动作，要留痕）。

- **`special_token_ids`（第 118-121 行）**：返回所有特殊 token 的编号集合（BOS/EOS/PAD 等）。
  攻击时**绝不能**把一个正常词替换成这些特殊 token（会破坏句子结构），后面 perturbation 会用到。

- **`embedding_matrix`（第 123-125 行）**：返回那块 `[词表大小, 隐藏维度]` 的大矩阵。每一行是
  一个 token 的 embedding 向量。

- **`encode` / `decode`（第 127-135 行）**：文本 ↔ token id 的互转。`encode` 把文本变成
  `[1, 序列长度]` 的 id 张量；`decode` 把 id 转回文本（并丢掉特殊 token）。

- **`embed`（第 137-152 行）**：**这是全文件最需要讲透的方法之一**。

```python
def embed(self, input_ids: torch.Tensor) -> torch.Tensor:
    weight = self.embedding_matrix()
    embeds = torch.nn.functional.embedding(input_ids, weight)
    embeds.requires_grad_(True)
    return embeds
```

  它做的事：给一串 token id，查出它们各自的 embedding 向量，打包成 `[1, 序列长度, 隐藏维度]`，
  **而且这个结果是一个"全新的、可以求梯度的叶子张量"**。

  > **术语：叶子张量（leaf tensor）** = 计算图里最底层、你可以直接读到它 `.grad` 的那个张量。
  > 你可以把它理解成"梯度的收集终点"。我们要的是"损失对每个输入位置的 embedding 的梯度"，
  > 所以要专门造一个这样的叶子。

  **这里有一处相对论文原实现的刻意差异，是重量级面试考点（注释第 138-171 行讲得很细）：**

  原论文的做法是：直接在那块**共享的 embedding 权重矩阵**上读 `.grad`。这带来两个后果。

  **后果一：梯度按 token id 汇总。** `nn.Embedding` 的反向传播会把"同一个 token 在句子里出现的
  所有位置"的梯度**加在一起**。如果一个词在句子里出现了两次，你没法区分这两次各自的梯度。

  **后果二（更隐蔽）：在 tied-embedding 模型上，读到的根本不是"输入梯度"。** t5-small 的编码器、
  解码器、`lm_head` **共用同一块权重矩阵**（`config.tie_word_embeddings=True`，三者
  `weight is shared` 均为 True）。所以 `weight.grad` 是三条路径的叠加——实测在句子对应的那些行上，
  **编码器输入路径只贡献了约 31% 的梯度范数**，而且全部 32128 行都非零（句子里只有 15 个不同 token）。

  我们的做法：造一个专门的叶子张量，梯度形状是 `[序列长度, 隐藏维度]`，**每个位置一个独立的、
  只来自编码器输入路径的梯度向量**。

  > **为什么必须这样，而不是"因为更准所以更好"**：`perturbation.py` 的候选打分写的是 `grad[pos]`
  > （按位置索引），预算 `modified_positions` 数的也是位置。作业硬约束要求"严格执行扰动预算"，
  > 而位置是唯一能自洽计数的单位。所以逐位置梯度是**架构要求**，不是性能优化。

  > **诚实的补充（面试主动说这个会加分）**：我做过一次小规模 ablation（t5-small，4 条输入，
  > 对比逐位置 / 逐 token id 汇总 / 逐 token id + tied 污染 三个变体）。结果是**逐位置并没有明显更好**：
  > 总增益 309 vs 398 vs 384，单位扰动增益 34.3 vs 36.2 vs 42.7，逐位置反而垫底。拆开看，
  > 4 条里有 3 条逐位置略微领先（309 vs 296），它输在其中一条上归零——那条输入里它把任务前缀
  > `summarize:` 给改坏了，T5 失去前缀后退化成复读输入，长度锁死。所以真正的发现是
  > **"缺少任务前缀保护"这个缺陷**，而不是逐位置本身不好。n=4、单模型、有天花板效应，这只是 pilot，
  > 不是结论级证据。我因此把注释里原来那句没有实验支撑的 "deliberate improvement" 删掉了。

  **为什么这里没有 `.detach().clone()`**：构造函数已经把所有模型参数 `requires_grad_(False)` 冻结了，
  所以 `F.embedding` 的输出本来就是一个不追踪梯度的叶子张量，这两个调用是**精确的 no-op**——实测
  在 t5-small 和 tiny-random-gpt2 上，加与不加的 `embeds.grad` **逐位相同**（`torch.equal` 为 True），
  测试套件 70 passed 不变。代价是 `embed()` 因此**耦合到了构造函数的冻结**：如果有人解冻模型，
  这里会退化成非叶子张量、`.grad` 变成 None——不过那会在 `perturbation.py:74` 变成一个响亮的
  `RuntimeError`，不是静默的错误答案。

- **`to`（第 81-89 行）**：把模型搬到另一个设备（cpu ↔ mps）。为什么需要它？因为 `Attacker(model)`
  构造时没有 device 参数（只有 `run(x, config)` 才知道设备），所以先在 cpu 上建好 adapter，
  等 run 时如果 config 要 mps，就用这个方法就地搬过去。

- **`resolve_device`（第 22-32 行，模块级函数）**：把 `"mps"` 这个字符串解析成真正的 torch 设备。
  **如果机器根本没有 MPS，就自动退回 CPU 并发一个警告**——这对应任务书"MPS 不支持就退回 CPU、
  别崩"的硬件要求。注意这个 fallback（"机器压根没 MPS"）和第 5 章会讲的另一个 fallback（"MPS 在，
  但某个具体算子不支持"）是两回事，别搞混。

**抽象部分（两个方法，强制子类各自实现）：**

- **`forward_from_embeddings(inputs_embeds, target_ids)`（第 154-180 行，抽象）**：
  **一次可微分的前向传播**。给一段"可扰动的输入 embedding"和"要打分的目标序列"，返回每一步的
  logits（模型对下一个 token 的原始打分，`[1, 目标长度, 词表大小]`），并且**梯度能从 logits
  一路回传到 `inputs_embeds`**。这是全库**唯一**能让梯度流回输入的地方。

  > **术语：logits** = 模型在每一步对词表里每个 token 打的"原始分数"（还没归一化成概率）。
  > 过一下 softmax 就变成概率分布了。
  >
  > **术语：teacher forcing（教师强制）** = 让模型逐步预测时，不管它上一步预测对没对，
  > 都强行喂给它"标准答案序列"的上一个 token。类比：教小孩背课文，不管他上一句背错没错，
  > 你都按原文提示下一句。这样能一次性、并行地拿到每一步的预测分布。

  这里 docstring 第 168-179 行讲了一个**重量级的简化取舍**（面试必考）：原论文为了让梯度能穿过
  **整个 beam-search 解码过程**，手写魔改了一份 `generate()` 的内部实现（`TranslateAPI.py`）。
  但在我们锁定的 `transformers==4.44.2` 里，官方 `generate()` 被 `@torch.no_grad()` 装饰了——
  梯度根本穿不过去，而且给两种架构通用地重写 beam search 超出了这个求职作业的范围。所以我们的
  做法是：**先用真实的（无梯度的）`generate()` 跑一遍拿到模型的实际输出序列，再做一次可微分的
  前向传播、用 teacher forcing 把那个序列喂回去、读出每一步的 logits。** 这是拿"穿过真实解码
  过程的梯度"换成了"穿过一次能复现该输出的前向传播的梯度"——一个真实的简化，而且明确写在文档里，
  没有藏着掖着。

- **`generate_and_count(input_ids, max_new_tokens)`（第 182-192 行，抽象）**：
  **一次真实的、无梯度的生成**，返回一个 `GenerationResult`（第 35-49 行的数据类），里面有
  `length`（生成了多少个新 token——这就是成本指标的原子）。关键约定：**返回的 `generated_ids`
  已经把"prompt 回显"（causal）或"解码起始 token"（seq2seq）剥掉了**，所以不管什么架构，
  `length` 都统一表示"模型真正新产出了多少内容"。这个"统一约定"正是适配器的价值所在。

#### (3) 要支持一个新模型/架构，会动到这里哪部分？

- 如果新模型属于已有的两大类（seq2seq 或 causal），**这里一行都不用动**，直接能用。
- 如果是一个全新架构族（比如某种既不是标准 encoder-decoder 也不是标准 decoder-only 的怪模型），
  就**新写一个 `ModelAdapter` 的子类，实现那两个抽象方法**，再去 factory 加一个分支（见 2.2）。
- 如果攻击核心需要模型的一个**新能力**（比如需要读某种新的内部状态），**就往 `ModelAdapter`
  接口上加一个方法**，然后每个子类各自实现——而不是在上层代码里写 `if 模型类型`。

#### (4) 失败情况和边界情况

| 情况 | 处理 |
|---|---|
| 模型没有 embedding 矩阵 | `__init__` 里直接 `ValueError`，说明"这个攻击需要 embedding 当梯度面" |
| 模型 config 把 eos 存成列表 | 取第一个，`logger.debug` 记一笔（silent narrowing 留痕） |
| 请求 mps 但机器没有 mps | `resolve_device` 退回 cpu + 警告 |
| eos/pad 为 None | 属性直接返回 None，交给上层（objectives）决定怎么处理 |

#### (5) 怎么测、为什么这么测

对应测试：[`tests/test_adapters.py`](../tests/test_adapters.py)（141 行）。测试策略有两个亮点：

1. **用"随机初始化的迷你模型"**（`hf-internal-testing/tiny-random-t5` 和 `tiny-random-gpt2`）。
   > 这些模型的权重是随机的，翻译/生成出来的是垃圾，**但结构是真的**。测试要验证的是"适配器接口
   > 通不通"（形状对不对、梯度能不能回传），**不是**"翻译好不好"，所以用垃圾但结构正确的迷你模型
   > 最合适——下载几百 KB、CPU 上秒级跑完，符合任务书"测试要在 CPU 上秒级完成"的要求。

2. **同一批断言，用 `@pytest.mark.parametrize` 对两种架构各跑一遍**（第 56-57 行的
   `TestSharedAdapterInterface`）。docstring 明说："这里每一条断言都必须对**两种架构都成立**——
   这正是接口存在的意义。"比如 `test_forward_from_embeddings_is_differentiable`（第 95-109 行）
   验证：调完 `forward_from_embeddings` 再 `.backward()`，`embeds.grad` 不为 None、形状对、
   而且**不全是零**（全零意味着梯度没真正流回来，等于指南针坏了）。

   工厂类 `TestFactory` 还专门测了两个"该拒绝就拒绝"的用例：给一个没有 `.config` 的普通对象、
   给一个 `can_generate()` 返回 False 的假模型，都要抛 `UnsupportedModelError`。

---

### 2.2 `adapters/factory.py` —— 工厂：给模型配对适配器

对应文件：[`src/llm_efficiency_attack/adapters/factory.py`](../src/llm_efficiency_attack/adapters/factory.py)（60 行）

#### (1) 为什么存在，什么角色？

它是**让整个库"模型无关"真正落地的那一个函数**。`Attacker.__init__` 只调它一个，就完成了从
"一个模型对象" → "攻击核心能用的东西"的转换。它对应并**替换掉**了原论文那份"硬编码的模型注册表"
（`docs/REFERENCE_NOTES.md` §7 第 7 点：原论文用一个 `if/elif` 链把 5 个特定模型 ID 映射到加载
逻辑，加个模型就得改那条链——这正是任务书禁止的）。

#### (2) 关键代码

```python
def build_adapter(model, tokenizer, device) -> ModelAdapter:
    config = getattr(model, "config", None)
    if config is None:
        raise UnsupportedModelError("expected a Hugging Face PreTrainedModel with a `.config` ...")

    can_generate = getattr(model, "can_generate", None)
    if can_generate is None or not callable(can_generate) or not can_generate():
        raise UnsupportedModelError("model ... is not generation-capable ...")

    if getattr(config, "is_encoder_decoder", False):
        return Seq2SeqAdapter(model, tokenizer, device)
    return CausalAdapter(model, tokenizer, device)
```

逐步看它的判断顺序（**顺序有讲究，都是"先排除不合格的，再分流"**）：

1. **没有 `.config`？** → 报错。连 config 都没有，根本不是 HF 模型。
2. **不能生成（`can_generate()` 为 False）？** → 报错。比如 BERT 那种"只编码、不生成"的分类模型，
   我们这个攻击是攻击"自回归生成"的，攻不了它，所以明确拒绝。
3. **是 encoder-decoder？** → 造 `Seq2SeqAdapter`。
4. **否则** → 造 `CausalAdapter`。

**只靠模型自己报告的 `config.is_encoder_decoder` 这个标准属性来分流，不靠任何硬编码的模型名单**——
这就是"换模型不改代码"的关键：t5、marian、bart 都会说自己 `is_encoder_decoder=True`，
gpt2、llama、pythia 都会说 `False`，工厂据此自动分流。

#### (3) 要支持新架构族，动哪里？

在这个函数里**加一个分支**（比如 `if 某个新标志: return NewAdapter(...)`），并写好那个新 adapter
类。README 结尾那句话总结得很准："加一个新架构 = 加一个 adapter 类 + 加一个分支，别的都不变。"

#### (4)(5) 失败情况 & 测试

失败情况就是上面那两个 `raise`。测试在 `test_adapters.py` 的 `TestFactory`（第 112-141 行）：
两个"正确分流"用例 + 两个"正确拒绝"用例（无 config、不能生成）。

---

### 2.3 `adapters/seq2seq.py` —— 编码器-解码器模型的实现

对应文件：[`src/llm_efficiency_attack/adapters/seq2seq.py`](../src/llm_efficiency_attack/adapters/seq2seq.py)（68 行）

#### (1) 为什么存在，什么角色？

它是 `ModelAdapter` 针对 **seq2seq（如 t5、MarianMT、BART）** 的具体实现，只需实现那两个抽象方法。
它把原论文的 `translate()/get_prediction()` 那套逻辑（`TranslateAPI.py`）**用官方稳定 API 重写了**，
不再依赖论文那份魔改的 `generate()` 内部实现。

#### (2) 关键代码

**a. `_shift_right`（第 19-38 行）：造"解码器输入"**

seq2seq 做 teacher forcing 时，喂给解码器的序列要"整体右移一位"，开头放一个"解码起始 token"。

```python
def _shift_right(self, target_ids):
    decoder_start_token_id = self._model.config.decoder_start_token_id
    if decoder_start_token_id is None:
        decoder_start_token_id = self._model.config.pad_token_id
    if decoder_start_token_id is None:
        raise ValueError("... cannot construct decoder input ids ...")
    shifted = target_ids.new_zeros(target_ids.shape)
    shifted[..., 1:] = target_ids[..., :-1].clone()   # 原序列往右挪一格
    shifted[..., 0] = decoder_start_token_id          # 开头塞入起始 token
    return shifted
```

  > **为什么右移？** 解码器工作方式是"看着到目前为止的答案，预测下一个"。所以喂给它第 i 个位置的
  > 输入，应该是"标准答案的第 i-1 个 token"，它据此预测第 i 个。第 0 个位置没有"上一个"，就用一个
  > 约定的"起始 token"占位。
  >
  > 注意这里**没有直接用 t5 私有的 `_shift_right` 方法**，而是用公开的 `config.decoder_start_token_id`
  > 自己实现——因为不是每个 seq2seq 模型类都有那个私有方法，用公开配置才通用。如果起始 token 和
  > pad token 都没有，就**明确报错**（第 30 行），而不是瞎猜一个（猜错会悄悄产出错误的前向传播）。

**b. `forward_from_embeddings`（第 40-49 行）**

```python
decoder_input_ids = self._shift_right(target_ids)
outputs = self._model(inputs_embeds=inputs_embeds, decoder_input_ids=decoder_input_ids)
return outputs.logits
```

  编码器吃"可扰动的源 embedding"（我们要攻击的就是它），解码器吃"右移后的目标序列"。
  返回的 `logits[:, i, :]` 就是模型对 `target_ids[:, i]` 的预测分布。梯度从 logits 一路穿过
  编码器回到 `inputs_embeds`——这正是攻击要的。

**c. `generate_and_count`（第 51-68 行）**，带 `@torch.no_grad()`（生成不需要梯度）：

```python
sequence_ids = self._model.generate(input_ids, max_new_tokens=..., do_sample=False, num_beams=1)
generated_ids = sequence_ids[:, 1:]   # 剥掉开头那个解码起始 token
```

  - `do_sample=False, num_beams=1`：贪心解码（每步都选概率最高的那个 token），**确定性**——
    这对可复现性至关重要（第 4 章会再讲）。
  - `sequence_ids[:, 1:]`：seq2seq 的 `generate()` 输出开头是解码起始 token，剥掉它，
    `length` 才只数真实产出的内容（对应论文 `compute_seq_len`）。

---

### 2.4 `adapters/causal.py` —— 因果（decoder-only）模型的实现

对应文件：[`src/llm_efficiency_attack/adapters/causal.py`](../src/llm_efficiency_attack/adapters/causal.py)（54 行）

#### (1) 为什么存在，什么角色？

`ModelAdapter` 针对 **causal（GPT-2、Llama、Pythia 等）** 的实现。**重点：原论文根本不支持这一族**
（`TranslateAPI.py` 通篇硬编码 encoder-decoder 的生成内部逻辑，见 `REFERENCE_NOTES.md` §7 第 3 点，
那是"最大的泛化缺口"）。所以这个文件是**全新的工作，不是照抄论文**——这是本库相对原论文最大的
扩展之一，面试值得主动强调。

#### (2) 关键代码

causal 模型没有独立编码器，**prompt（输入）和 continuation（续写）住在同一根序列里**，
这跟 seq2seq 的处理完全不同：

**a. `forward_from_embeddings`（第 18-36 行）**

```python
prompt_len = inputs_embeds.shape[1]
target_len = target_ids.shape[1]
with torch.no_grad():
    target_embeds = torch.nn.functional.embedding(target_ids, self.embedding_matrix())
full_embeds = torch.cat([inputs_embeds, target_embeds], dim=1)   # 把 prompt 和续写拼成一整条
outputs = self._model(inputs_embeds=full_embeds)
return outputs.logits[:, prompt_len - 1 : prompt_len - 1 + target_len, :]
```

  逐句理解：
  - prompt 的 embedding（`inputs_embeds`）是**可扰动、要求梯度的**（我们攻击的对象）；
    续写部分（`target_ids`）的 embedding 在 `torch.no_grad()` 里查出来，**不求梯度**（我们不攻击
    模型自己的续写，只攻击 prompt）。
  - 把两段 embedding 拼成一整条 `full_embeds`，一次性喂进模型。
  - **切片 `[prompt_len - 1 : ...]` 是精髓**：causal 模型是"标准的错位一格"——第 i 个位置的 logits
    预测的是第 i+1 个 token。所以"prompt 最后一个位置"（下标 `prompt_len - 1`）预测的正好是续写的
    第 0 个 token。从这里往后切 `target_len` 个，就对齐了 `target_ids`。
    > **这个 `-1` 错位是 causal LM 最容易搞错的地方，务必理解**：不是从 `prompt_len` 开始切，
    > 而是从 `prompt_len - 1` 开始，因为"预测第一个续写 token"这件事发生在"prompt 的最后一个位置"上。

**b. `generate_and_count`（第 38-54 行）**

```python
sequence_ids = self._model.generate(input_ids, max_new_tokens=..., do_sample=False)
generated_ids = sequence_ids[:, input_ids.shape[1]:]   # 剥掉开头的 prompt 回显
```

  - causal 的 `generate()` 输出**开头是完整的 prompt 原文**，后面才是新 token。所以剥掉的是
    "前 `输入长度` 个"（不是像 seq2seq 那样剥 1 个）。
  - 剥完之后，`length` 的含义和 seq2seq 完全一致（"真正新产出多少"）——**尽管两种架构 `generate()`
    的原始输出结构完全不同，剥离约定让上层拿到的东西是统一的。** 这就是适配器"抹平差异"的体现。

#### (3)(4)(5) 扩展 / 失败 / 测试

- **扩展**：见 2.1(3) 和 2.2(3)。
- **失败/边界**：seq2seq 的"起始 token 都没有 → 报错"；两种架构的剥离约定要各自正确（剥错会让
  长度算错，成本指标就废了）。
- **测试**：`test_adapters.py` 的 `TestSharedAdapterInterface` 对两种架构都跑同一批断言
  （见 2.1(5)），专门确保"抹平差异"这件事真的成立。

### 导师可能这样问 & 我可以这样答（adapters 整章）

**Q1：为什么只有 `forward_from_embeddings` 和 `generate_and_count` 是抽象方法，别的都在基类？**
> 因为我逐条分析了原论文的"模型相关假设"（`REFERENCE_NOTES.md` §7），发现绝大多数操作
> （encode、decode、查 embedding、读 EOS/PAD、冻结参数）对两种架构写法完全一样，只有"可微分前向
> 怎么做"和"真实生成怎么剥离输出"这两件事因架构而异。所以我把通用的沉到基类里避免重复，只把真正
> 分叉的两处定成抽象方法强制子类实现。这样加新架构时要写的代码量最小、最不容易漏。

**Q2：你的库和原论文相比，adapter 层最大的两个扩展/差异是什么？**
> 第一，**支持了 causal LM**——原论文完全不支持 decoder-only 模型，它的生成逻辑通篇硬编码
> encoder-decoder 内部函数。`causal.py` 是全新写的。第二，**梯度改成逐位置而非逐 token 汇总**
> （`embed()` 用专门的叶子张量）。第二点我要说清楚它的**动机是架构而非性能**：候选打分写的是
> `grad[pos]`、预算数的是位置，所以必须有逐位置的梯度。我做过 ablation，逐位置在攻击效果上
> **并不明显更好**（4 条输入总增益 309 vs 汇总法的 398/384），所以我没有把它宣称成改进。
> 顺带发现原论文在 tied-embedding 模型上读到的 `weight.grad` 其实混了解码器和 `lm_head` 的梯度，
> 编码器输入只占约 31%。这些差异我都在代码注释里明确 flag 了，符合"发现分歧就标注、不偷偷改"的工作约定。

**Q3：为什么不像原论文那样让梯度穿过整个 `generate()`？**
> 因为原论文那样做需要魔改一份 `generate()` 的内部实现来绕开 `no_grad`，而在我锁定的
> transformers 4.44.2 里，官方 `generate()` 被 `@torch.no_grad()` 装饰，梯度穿不过去；给两种架构
> 通用地重写 beam search 也超出这个作业的范围。所以我用"先无梯度真实生成拿到输出序列，再做一次
> 可微分的 teacher-forcing 前向传播读 logits"来替代。这是一个真实的简化——拿"穿过真实解码的梯度"
> 换成"穿过复现该输出的前向传播的梯度"——我在 base.py 的 docstring 里写清楚了，没有假装等价。

---

## 第 3 章：objectives.py —— 攻击目标

对应文件：[`src/llm_efficiency_attack/objectives.py`](../src/llm_efficiency_attack/objectives.py)（133 行）

### (1) 这个文件为什么存在，什么角色？

任务书要求"**攻击目标必须可替换**"。这个文件就是**所有攻击目标（损失函数）的集散地**。每个目标都
长成同一个样子——签名统一为 `(logits, target_ids, adapter) -> 一个标量损失`——并且**通过名字**
从 `config["objective"]` 里查出来用。

> **术语：损失函数（loss）** = 一个"衡量当前离目标有多远"的数值，越小越好。攻击时我们要**最小化**
> 这个损失。对这个库来说，损失小 ≈ "模型越不想停下来"。
>
> **术语：目标可替换（swappable objective）** = 你在 config 里换个名字，就能换一套"什么叫奏效"的
> 定义，不用改任何核心代码。

### (2) 关键代码

**a. 注册表机制（第 24-47 行）**：这是"可替换"落地的方式。

```python
_REGISTRY: dict[str, ObjectiveFn] = {}

def register_objective(name):        # 装饰器
    def _register(fn):
        _REGISTRY[name] = fn
        return fn
    return _register

def get_objective(name):
    if name not in _REGISTRY:
        raise ObjectiveError(f"unknown objective {name!r}; registered objectives are {sorted(_REGISTRY)!r}")
    return _REGISTRY[name]
```

  > **术语：装饰器（decorator）** = 写在函数上面一行的 `@某某`，它能给函数"挂个标签"或"包一层
  > 额外行为"。这里 `@register_objective("leave_eos_target")` 的作用就是：定义这个损失函数的同时，
  > **自动把它登记到 `_REGISTRY` 字典里**，key 是那个名字。

  这样一来，加一个新目标只需要"写个函数 + 在上面挂个 `@register_objective("新名字")`"，
  `get_objective` 就能按名字找到它。找不到就抛 `ObjectiveError` 并**列出所有可用名字**（友好报错，
  对应第 1 章说的"config.py 故意不校验 objective 名字，把深校验留到这里"）。

**b. 主目标 `leave_eos_target_loss`（第 63-101 行）—— 论文核心公式，逐行对照**

这是原论文三个攻击变体**实际都在用**的那个损失（`REFERENCE_NOTES.md` §2，忠实移植自
`reference/src/base_attack.py:137-153`）。先讲思想，再对公式。

**思想**：在模型解码出的**每一步**，取出两个概率并把它们**往零压**：
- **EOS 概率**（模型在这一步想"就此打住"的概率）——压低它，模型就不想停。
- **模型对"它自己这一步实际选的那个 token"的概率**（它对自己当前路径的"自信度"）——压低它，
  模型对自己整条续写路线的把握就动摇，实践中也顺带压低了 EOS（因为句子自然结尾附近 EOS 本就是
  高概率候选之一）。

逐行对照代码和论文步骤：

```python
if adapter.eos_token_id is None:          # 没有 EOS token 这目标没法算，报错
    raise ValueError("... requires adapter.eos_token_id ...")
if target_ids.numel() == 0:               # 目标序列空的也没法算
    raise ValueError("... requires a non-empty target_ids sequence.")

logits = _neutralize_pad_logit(logits, adapter.pad_token_id)   # ← 对应论文 s[:, pad_token_id] = 1e-12
probs = F.softmax(logits, dim=-1)[0]      # 每一步的概率分布 [目标长度, 词表大小]

eos_p = probs[:, adapter.eos_token_id]    # ← 论文的 eos_p：每步的 EOS 概率 [目标长度]
target_p = probs.gather(1, target_ids[0].unsqueeze(1)).squeeze(1)   # ← 论文的 target_p：每步"自己选的那个token"的概率

pred = eos_p + target_p                    # ← 论文 pred = eos_p + target_p
pred = pred.clone()
pred[-1] = pred[-1] / 2                     # ← 论文 pred[-1] = pred[-1] / 2（最后一步减半，见下）

return F.binary_cross_entropy(pred, torch.zeros_like(pred))   # ← 论文 bce_loss(pred, zeros)：把 pred 往 0 压
```

  **对照论文公式的几个关键点：**

  - `_neutralize_pad_logit`（第 50-60 行）：把 PAD token 那一列的 logit 设成一个很小的正数
    `1e-12`，对应论文 `reference/src/base_attack.py:141` 的 `s[:, self.pad_token_id] = 1e-12`。
    注意注释强调：论文用的是一个**很小的正数**，不是 `-inf`（用 -inf 可能和别的极端 logit 撞出
    NaN）。这里**照原样忠实复刻，没有自作主张"改进"**——符合"绝不臆造论文算法细节"的工作约定。

  - `eos_p`（第 91 行）：对应论文的 EOS 概率项。**这就是 NMTSloth 论文里"压低 EOS 概率"这一步在
    代码里的落点。**

  - `target_p`（第 95 行）：用 `gather` 从每一步的分布里，精确取出"该步 target token 对应的那个
    概率"。注释（第 92-94 行）特别指出一个**和论文的差异**：论文代码里有个 `seqs[i][1:]` 的错位
    索引，而我们的 `target_ids` 和 `logits` 在 `forward_from_embeddings` 的约定里**已经是 1:1
    对齐的**（位置 i 的 logits 就预测 target_ids[i]），所以**不需要那个错位**。这是因为对齐方式
    不同导致的写法差异，不是算法差异。

  - `pred[-1] = pred[-1] / 2`（第 99 行）：最后一步的值减半。**论文里也这么做，但没写注释解释为什么。**
    我们照做，并在 `REFERENCE_NOTES.md` §8 里如实标注："一个合理猜测是——最后一步解码出的 token
    本身就是 EOS，所以 eos_p 和 target_p 指的是同一个概率，否则会被重复计算；但论文没确认，
    所以这是**推断，不是有据可查的事实**。" 这种"不确定就明说"的态度是面试大加分项。

  - **已知局限（第 74-78 行注释）**：`binary_cross_entropy` 在概率非常接近 0 或 1 时可能数值爆炸。
    论文的 `nn.BCELoss` 有同样毛病。我们**没有加 clamp（截断）去"修"它**——因为那会变成一个
    "没在论文里、也没写进文档"的偏离。**继承的局限，如实标注，不偷偷修**。

**c. 备用目标 `leave_eos_only_loss`（第 104-132 行）**

只压 EOS 概率，**不含** target_p 那一项。它移植自论文 `reference/src/base_attack.py:129-135` 的
`leave_eos_loss`——**注意：这段在论文里是"死代码"**（论文每个攻击类实际都调 `leave_eos_target`，
把 `leave_eos_loss` 注释掉了）。我们把它收进来，是为了满足任务书"目标必须可替换"这条要求——
**用一个有论文出处、而非我们凭空发明的第二目标来证明可替换性**，预期它比主目标弱。这个动机在
docstring 第 108-115 行写得很清楚，面试可以直接引用。

### (3) 要支持一个新攻击目标，动哪里？

**只动这个文件**：写一个签名为 `(logits, target_ids, adapter) -> torch.Tensor` 的函数，上面挂
`@register_objective("你的新名字")`。然后 config 里 `"objective": "你的新名字"` 就能用了。
核心代码（perturbation、attacker）**一行都不用改**。

### (4) 失败情况和边界情况

| 情况 | 处理 |
|---|---|
| config 里 objective 名字没注册 | `get_objective` 抛 `ObjectiveError` 并列出可用名字 |
| 模型没有 EOS token | 目标函数抛 `ValueError`（这两个目标都依赖 EOS） |
| 目标序列为空（模型一个 token 都没生成） | 抛 `ValueError("... non-empty ...")` |
| 概率极端接近 0/1 | BCE 可能数值不稳——已知的、继承自论文的局限，如实标注未修 |

注意：这些 `ValueError` 不会让整个攻击崩溃。第 5 章会看到，perturbation 会**捕获**它们，把这一轮
标记为"没应用改动"并在 note 里写清原因，优雅降级。

### (5) 怎么测、为什么这么测

对应测试：[`tests/test_objectives.py`](../tests/test_objectives.py)（94 行）：
- `TestRegistry`：注册表按名字取得对、取不到时报错且列出可用名字。
- `TestObjectiveShapeAndFiniteness`：对 **两种架构 × 两个目标**（2×2 参数化）都验证——损失是个
  **标量**（`dim()==0`）、是**有限值**（`torch.isfinite`，不是 NaN/inf）、而且 `.backward()` 后
  梯度也全是有限值。为什么盯着"有限"？因为 BCE 数值爆炸会产出 NaN 梯度，让整个搜索失效，
  所以要有测试守着"正常输入下不爆"。
- `TestEdgeCases`：专门测"空目标序列报错"和"没有 EOS token 报错"——用 monkeypatch（临时把
  `eos_token_id` 改成返回 None）来**确定性地**制造这些边界，而不是碰运气等某个模型恰好触发。

### 导师可能这样问 & 我可以这样答

**Q1：这个损失是不是直接"最大化输出 token 数"？**
> 不是。这个损失是一个**间接的、可微的代理量**——它压低 EOS 概率和模型对自己续写的自信度。
> 真正的"最大化长度"发生在候选选择阶段（perturbation 里的精确重打分），那里量的是真实生成长度。
> 之所以要这个代理，是因为"token 数量"对输入是不可微的、没法直接求梯度；而这个概率损失可微，
> 能提供梯度指南针，帮我们**便宜地**缩小候选范围。精确的长度判断留给后面那步兜底。

**Q2：`leave_eos_only` 你既然预期它更弱，为什么还留着？**
> 为了**证明"目标可替换"这条要求是真的成立**，而不是嘴上说说。而且我特意选了一个**有论文出处**的
> 第二目标（它是论文 `leave_eos_loss` 的移植，虽然在论文里是死代码），而不是自己拍脑袋编一个——
> 符合"绝不臆造论文算法"的约定。我在 docstring 里也写明了它只是用来展示可替换性，不是推荐用它。

**Q3：`pred[-1] = pred[-1] / 2` 是干嘛的，为什么你不确定？**
> 它把损失最后一个时间步的值减半。论文代码里也这么做，但**没有任何注释解释原因**。我的合理推断是：
> 最后一步模型解码出的就是 EOS token，此时 eos_p 和 target_p 其实是同一个概率，不减半就会被重复
> 计算。但论文没确认，我在 REFERENCE_NOTES §8 明确把它标为"推断而非事实"。我选择**忠实照搬 + 诚实
> 标注不确定**，而不是假装我懂或者擅自改掉它。

---

## 第 4 章：metrics.py —— 成本打分表

对应文件：[`src/llm_efficiency_attack/metrics.py`](../src/llm_efficiency_attack/metrics.py)（114 行）

### (1) 这个文件为什么存在，什么角色？

它回答一个问题：**"adv_x 到底比 x 多逼模型花了多少算力？"** 也就是给攻击效果打分。它同样只通过
`ModelAdapter` 跟模型打交道，不碰任何模型内部。

### (2) 关键代码 + 一个核心设计决策

**核心决策：用"输出长度"当成本指标，不用 FLOPs、不用墙钟时间**（docstring 第 7-27 行，是面试考点）：

- **为什么是输出长度？** 自回归生成的成本，一阶近似下就正比于"生成了多少个 token"——每多生成一个
  token，就多一次前向传播。所以输出长度不只是和成本**相关**，它**直接就是**成本的驱动量（固定模型、
  固定每 token 成本下）。原论文也是直接优化和上报它（`compute_seq_len`）。
- **为什么不用墙钟时间（wall-clock）？** 时间受操作系统调度、散热降频、其他进程干扰，噪声大、
  不可复现——而任务书要求测试要在 CPU 上秒级、确定性地跑，时间没法拿来做断言。
- **为什么不用 FLOPs？** 真正的 FLOP 计数最严谨，但**连原论文都没真做**——论文里那个叫 `'flops'`
  的字段（`reference/measure_latency.py:98-132`）经查其实**只是 token 数换了个误导性的名字**，
  根本没调用任何 FLOP profiler。既然连论文都没做真 FLOP，我们自己糊一个粗估只会制造"假精确"、
  提供虚假信息。所以**故意不做**——诚实地把输出长度报成"一个直接而诚实的代理"，不给它戴一顶
  更精确的帽子。这种"知道什么该做、也知道什么故意不做并说明理由"的克制，是很强的面试信号。

**贪心解码（第 29-37 行 docstring）**：`measure_cost` 里生成用的是贪心（`do_sample=False`），
因为它**确定性**（不采样，`seed` 不用去补偿解码本身的随机性）且每个 adapter 都支持。论文用的
beam search 也确定，但没暴露成 config 旋钮——这是**明确记录在案的范围缩减**，不是疏漏。

**`measure_cost`（第 50-77 行）**：编码文本 → `generate_and_count` 真实生成 → 返回长度 + 生成文本。

```python
torch.manual_seed(seed)   # 贪心其实不需要随机，但仍设种子，履行全库"认种子"的契约（防御未来某步引入随机）
input_ids = adapter.encode(text)
generation = adapter.generate_and_count(input_ids, max_new_tokens)
generated_text = adapter.decode(generation.generated_ids)
return CostResult(length=generation.length, generated_text=generated_text)
```

  > 注意第 73 行那个 `torch.manual_seed(seed)`：贪心解码不用随机数，设不设种子今天没区别。
  > 但代码仍然设了，并在注释里说明"这是为了万一将来某步解码依赖随机，也能守住全库的种子契约"。
  > 这是一种防御性的、面向未来的一致性。

**`compare_cost`（第 80-113 行）**：对 x 和 adv_x 各跑一次 `measure_cost`，算绝对增量和相对增量。
有一个**边界处理**（第 92-98 行）值得讲：

```python
if benign.length == 0:
    # 良性输入本身就长度 0（比如模型立刻吐 EOS），避免除零错误
    relative_increase = float("inf") if absolute_increase > 0 else 0.0
else:
    relative_increase = absolute_increase / benign.length
```

  > 如果原始输入本身就让模型立刻停（长度 0），算"相对增幅"会**除以零**崩溃。这里特判：
  > 若对抗版有增长就报 `inf`，否则报 `0.0`，而不是让每个调用者自己去处理这个退化情况。

结果打包成 `CostComparison`，它有个 `to_dict()`（第 38-47 行）转成可 JSON 序列化的字典——
因为它要被塞进 `logs["cost_comparison"]`，而 logs 整体必须能 JSON 化。

### (3) 要支持一个新成本指标，动哪里？

在这个文件里加新的度量逻辑。不过注意：目前"输出长度"是刻意的唯一选择（理由见上），如果真要加
（比如某天要接真实 FLOP profiler），也是集中在这个文件改，不影响别处。

### (4) 失败情况和边界情况

| 情况 | 处理 |
|---|---|
| 良性输入生成长度为 0 | 特判，避免除零，报 inf 或 0.0 |
| 对抗版比良性版还短（负增长） | 正常算负数，如实上报（不假装成功） |
| max_new_tokens 天花板效应 | 见下（robustness_diagnosis 专门诊断） |

  > **天花板效应（ceiling effect）**：`length` 被 `max_new_tokens` 死死封顶。如果良性输入**本来就
  > 已经顶到上限**了，那不管扰动多成功，你也**看不到**长度增加——不是攻击失败，是"尺子不够长"。
  > 这是个结构性天花板，极易被误认成攻击 bug。第 7 章的 robustness_diagnosis 会专门查这个。

### (5) 怎么测、为什么这么测

对应测试：[`tests/test_metrics.py`](../tests/test_metrics.py)（105 行），**两层策略**：

1. **纯算术层（用 `_KeyedStubAdapter` 假适配器，不加载任何模型）**：这个假适配器按"输入文本"
   直接返回**预设好的长度**，完全绕过分词和真实模型。这样测的**只是 metrics.py 自己的算术**
   （绝对增量、相对增量、除零特判、负增长、JSON 可序列化）——快、可控、不受模型随机性干扰。
   > 这是个很值得学的测试技巧：**要测的是 A 的逻辑，就把 A 依赖的 B 换成一个"输出完全可控的假货"**，
   > 这样测试结果只反映 A 对不对。这叫"打桩/stub"。

2. **集成层（用真实迷你模型跑一次）**：`test_measure_cost_is_deterministic_on_a_real_model`——
   同一个输入跑两次，断言长度和文本**完全一致**。这是在守护"确定性/可复现"这条端到端的契约。

### 导师可能这样问 & 我可以这样答

**Q1：为什么用输出长度当成本，而不是延迟或 FLOPs？**
> 输出长度是自回归生成成本的**直接驱动量**——每多一个 token 就多一次前向传播，一阶下成本正比于
> token 数，不只是相关。墙钟延迟噪声大、不可复现，没法在秒级 CPU 测试里做断言。FLOPs 最严谨，
> 但连原论文都没真做——它那个 `'flops'` 字段经我查证其实只是 token 数换了个误导的名字。既然连
> 参考实现都没做真 FLOP，我自己糊一个粗估只是假精确，所以我**故意不做**，诚实地把长度报成一个
> 直接的代理。

**Q2：`compare_cost` 里那个除零特判在防什么？**
> 防良性输入本身生成长度就是 0 的退化情况（比如模型对某输入立刻吐 EOS）。算相对增幅要除以良性
> 长度，这时会除零崩溃。我特判：有正增长就报 inf，否则报 0.0，把这个边界在一处解决掉，而不是让
> 每个调用方各自去 try/except。

**Q3：你的 stub 测试和集成测试分别在验证什么，为什么要分开？**
> stub 测试用一个输出完全可控的假适配器，只验证 metrics.py 的**算术逻辑**——快、不受模型随机性
> 影响、能精确构造各种边界（含除零、负增长）。集成测试用真实迷你模型，验证的是**端到端的确定性
> 契约**真的成立。两层分开，是因为它们守护的是两种不同的东西，混在一起会让"算术错了"和"模型不
> 确定"这两类失败难以区分。

---

## 第 5 章：perturbation.py —— 技术核心（搜索一轮）

对应文件：[`src/llm_efficiency_attack/perturbation.py`](../src/llm_efficiency_attack/perturbation.py)（305 行）

这是**整个攻击真正干活的地方**，也是面试问得最深的地方。请慢慢看。

### (1) 这个文件为什么存在，什么角色？

它实现**攻击搜索的"一轮"**：给定"当前文本"和"还剩多少个位置可以改"，找出**这一轮最狠的那一个
替换**并应用；如果没有更好的，就原样返回并解释为什么。

**注意分工**：它只管"一轮怎么做"，**不管"跑几轮、何时停"**——那是 attacker.py（第 6 章）的事。
这个"一轮 vs 外层循环"的切分（docstring 第 5-10 行）让这个文件能被单独测试和推理，也对应论文
自己的"每轮结构"（`reference/src/base_attack.py:188-217`）。

### (2) 关键代码 + 论文对照

先看两个数据结构（第 23-51 行）：
- `_Candidate`：一个候选替换 = "在哪个位置（position）、换成哪个 token（token_id）、换完的完整
  id 序列（ids）"。
- `IterationResult`：一轮的产出 = "新的 ids、这轮有没有真的应用改动（applied）、损失值、成本长度、
  考察了多少候选、目前累计改过哪些位置、以及没应用时的原因说明（note）"。

整个文件围绕这个思想（模块 docstring 第 12-65 行讲得极细，强烈建议对着读）：

**核心思想再强调一遍（第 0.4 节那个两阶段）：**
- **为什么在 embedding 空间求梯度、不直接对 token id 优化？**（docstring 第 12-24 行）token id 是
  离散整数，没有"`x - 学习率 × 梯度`"这种连续步进的意义，损失对它们根本不可微。只有 token id 映射
  到的那个 embedding 向量是连续可微的。所以标准套路（HotFlip, Ebrahimi 等人）是：对**当前每个位置
  实际用的那个 embedding 向量**求损失的梯度，再用这个梯度当"一阶线性估计"，去猜"如果换成另一个
  token（另一个 embedding 向量）损失会怎么变"。**这是近似（局部线性化），所以后面每个候选都要
  精确重打分兜底**，不会盲信梯度。

现在按调用顺序看四个关键函数：

**a. `_compute_gradient_impl`（第 62-82 行）：算出梯度指南针**

```python
embeds = adapter.embed(ids)                                   # 造可求梯度的输入 embedding
target = adapter.generate_and_count(ids, max_new_tokens)      # 无梯度真实生成，拿到模型实际输出序列
logits = adapter.forward_from_embeddings(embeds, target.generated_ids)  # 可微前向，teacher-force 那个输出
loss = objective_fn(logits, target.generated_ids, adapter)   # 算损失（第 3 章的目标）
loss.backward()                                              # 反向传播，梯度流回 embeds
if embeds.grad is None:
    raise RuntimeError("gradient did not reach inputs_embeds; ...")   # 万一没流回来，明确报错
return embeds.grad[0].clone(), float(loss.item()), target.length
```

  这正是第 2 章说的"先真实生成拿输出序列，再一次可微前向读 logits"的落地。返回三样：
  逐位置梯度（`[序列长度, 隐藏维度]`）、损失值、当前真实生成长度。

**b. `_compute_gradient`（第 85-111 行）：给上面那个套一层 MPS 降级保护**

这是任务书明确要求的边界处理（"MPS 某算子不支持要退回 CPU"）：

```python
torch.manual_seed(seed)
try:
    return _compute_gradient_impl(...)
except RuntimeError as err:
    if adapter.device.type == "mps" and _is_mps_unsupported_op_error(err):
        warnings.warn("MPS op unsupported ...; falling back to CPU ...")
        adapter.model.to("cpu")
        return _compute_gradient_impl(adapter, ids.to("cpu"), ...)   # 搬到 CPU 重试一次
    raise   # 其它 RuntimeError 不吞，照常抛出
```

  > **注意这个 fallback 和第 2 章 `resolve_device` 的 fallback 不一样**（docstring 第 92-97 行专门
  > 澄清）：那个是"机器压根没 MPS"；这个是"MPS 在用，但梯度路径里某个具体算子在 MPS 上没实现"
  > （梯度算子是常见的重灾区）。这里只对"MPS 且确实是不支持算子"的错误退回 CPU 重试一次，
  > **其它任何 RuntimeError 都原样抛出、绝不吞掉**——不能把无关的 bug 也一并静默了。
  >
  > `_is_mps_unsupported_op_error`（第 53-59 行）靠**匹配错误信息文本**来判断，因为 PyTorch 把
  > 这类错误抛成普通 RuntimeError、没有专门的异常类型，只能看消息里有没有 "mps" + "implement/support"。

**c. `_generate_candidates`（第 114-176 行）：便宜初筛（HotFlip 短名单）—— 对应论文 §4**

对每个"可改位置"，用梯度算出"最有希望的几个替换"。这对应论文的
`reference/src/my_attack.py:109-124`（`WordAttack.token_replace_mutation`），并**推广到任意架构**。

```python
special_ids = adapter.special_token_ids
embedding_matrix = adapter.embedding_matrix()
...
for pos in range(seq_len):
    if pos in modified_positions:      # ← 预算强制：改过的位置永久跳过（下面详解）
        continue
    token_id = int(ids_flat[pos])
    if token_id in special_ids:        # ← 特殊 token（BOS/EOS/PAD…）不碰，碰了会破坏句子
        continue

    current_vector = embedding_matrix[token_id]
    scores = (embedding_matrix - current_vector) @ grad[pos]   # ★ 论文的"token 替换增量"，见下
    ranked = torch.argsort(scores).tolist()                    # 升序：最负 = 最能降损失 = 最有希望

    added = 0
    for candidate_id in ranked:
        if added >= candidates_per_position:   # 每个位置最多留 K 个
            break
        if candidate_id == token_id or candidate_id in special_ids:
            continue
        new_ids = ids.clone()
        new_ids[0, pos] = candidate_id
        candidates.append(_Candidate(position=pos, token_id=candidate_id, ids=new_ids))
        added += 1
```

  **★ 第 162 行 `(embedding_matrix - current_vector) @ grad[pos]` 是论文的核心公式落点，务必讲清：**

  这是**"token 替换增量"的一阶估计**（对应论文 `reference/src/my_attack.py:122` 那行
  `(self.embedding - self.embedding[t]).mm(grad_t...)`）。含义是：对词表里**每一个**候选 token `v`，
  算 `(v的embedding − 当前token的embedding) · 该位置的梯度`。这是一个点积，物理意义是"如果把这个
  位置的词换成 `v`，损失大约会变化多少"的线性估计。**升序排**（`argsort`）——最负的排最前，因为损失
  越负表示"越能降低损失"（我们在做最小化），也就最有希望。取前 `candidates_per_position` 个。

  > **和论文的一处刻意差异**：论文这个上限**硬编码成 50**（`my_attack.py:122`）。我们**从 config
  > 读**（`candidates_per_position`），默认降到 **10**——因为每个候选后面都要跑一次真实 `generate()`
  > 精确打分，50/位置在 CPU 上打真实模型太慢（`docs/PROGRESS.md` Stage 8 有实测）。这对应任务书
  > "不许硬编码超参数"的要求。

  > **"输入太短"这个边界是天然处理的**（docstring 第 132-133 行）：如果句子里几乎没有可改位置，
  > 候选列表自然就短或为空，`perturb_step` 会通过 note 上报，不会崩。

  > **关键 token 定位在哪？** NMTSloth 论文的"关键 token 定位"概念，在 `WordAttack` 这条路径里
  > 体现为"**对所有非特殊、未改过的位置都生成候选**"，由后面的精确重打分来筛出真正关键的那个位置。
  > （论文另一条 `CharacterAttack` 路径才是用 `(-grad.sum(1)).argsort()` 显式给 token 排重要性——
  > 但那是字符级扰动，我们这个库泛化的是 `WordAttack` 这条 HotFlip 路径，见下方"三种扰动"说明。）

**d. `_select_best`（第 179-207 行）：昂贵精确重打分 —— 对应论文 §4 `select_best`**

```python
best = None
best_length = current_length
for candidate in candidates:
    result = adapter.generate_and_count(candidate.ids, max_new_tokens)   # 真实生成，量真实长度
    if result.length > best_length:      # 严格大于才算改进
        best_length = result.length
        best = (candidate, result.length)
return best
```

  这一步**才真正拍板**。对每个短名单候选，真实跑一遍生成，留下**真实生成长度最长**的那一个。
  对应论文的 `select_best` / `pred_len.argmax()`（`reference/src/base_attack.py:155-174`）。

  **两个刻意的设计（面试点）：**
  - **保留"第一个"严格改进**（第 190-193 行注释）：并列时取先出现的，和 `numpy.argmax` 的
    tie-break 一致，也和论文一致。候选生成顺序固定，所以在固定 seed 下结果确定。
  - **比论文更严格**（第 195-198 行注释）：论文**即使 argmax 候选并不比当前更好也照样切过去**
    （它另外维护一个"历史最佳"文本）；我们这里**不改进就不应用**（返回 None），所以已应用迭代的
    真实长度**绝不会下降**。这是个刻意的、更干净的改动，主动 flag 了。

**e. 全程只在 token-id 空间工作（第 210-219 行注释，重要设计优势）**

这个模块**从头到尾只操作 token id，中途绝不 decode 成文本再 re-tokenize**。为什么这很关键？
- 因为每次替换都是"一个 token 换一个 token、位置固定"，所以**序列长度和位置下标永不改变**——
  这才使得"用一组整数下标 `modified_positions` 跨迭代追踪改过哪些位置"这件事**成立**。
- 论文的做法是**每轮把字符串 decode 出来再重新 tokenize**（`reference/src/base_attack.py:179`），
  这会踩到"子词分词器 decode→encode 不是完美可逆"的坑（换了个词可能导致整句重新切分、位置全乱）。
  我们**待在 id 空间就彻底避开了这个失败模式**——又一个主动 flag 的、相对论文的改进。文本只在
  整个攻击的最末尾（attacker.run）decode 一次。

**f. `perturb_step`（第 222-305 行）：把上面串成"一轮"，并处理所有边界**

这是本文件的**总装函数**，逻辑是一条清晰的"早退链"，每个失败都**优雅降级**（返回 applied=False +
note 说明），而不是抛异常崩掉：

```python
1. if 预算已用满(len(modified_positions) >= perturbation_budget):
       → 不算梯度，直接返回 applied=False, note="budget exhausted"   # 短路，省算力

2. try: 算梯度
   except ValueError as err:      # 比如目标要 EOS 但模型没有
       → 返回 applied=False, note=f"objective computation failed: {err}"   # 优雅跳过这轮

3. candidates = 生成候选短名单
   if 没有候选:                    # 输入太短 / 可改位置都用完了
       → 返回 applied=False, note="no eligible substitution positions ..."

4. best = 精确重打分
   if best is None:               # 没有任何候选能让真实长度变长
       → 返回 applied=False, note="no candidate improved ..."

5. 否则 → 返回 applied=True, ids=赢家的ids,
          modified_positions = 旧集合 | {赢家位置}   # 把这个位置永久登记进"改过"集合
```

  **预算是"构造性保证"，不是"事后检查"**（docstring 第 48-65 行 + 第 126-130 行注释）：
  第 1 步在预算满时直接短路，第 3 步生成候选时**跳过所有 `modified_positions` 里的位置**，
  第 5 步应用后把新位置并进集合。这三点合起来保证：**adv_x 与原文不同的位置数，永远 ≤
  perturbation_budget——是"设计上不可能超"，而不是"跑完再查一遍有没有超"**。这直接满足任务书
  "严格执行扰动预算，adv_x 绝不能超"的硬约束。

**三种扰动（论文概念）对照说明**：NMTSloth 论文有三种候选生成策略——**字符级编辑（CharacterAttack）、
整词替换（WordAttack）、BERT 引导保留词性的整词替换（StructureAttack）**。我们这个库泛化实现的是
**WordAttack 这条 HotFlip 路径**（`_generate_candidates`）。另两种没实现，原因写在 `REFERENCE_NOTES.md`
§4/§7：CharacterAttack 依赖按分词器家族硬编码的子词标记（`▁`/`</w>`），StructureAttack 额外依赖一个
`bert-large-uncased` 辅助模型 + 英文词性标注（`nltk.pos_tag`，假定英文），都是**变体专用、语言/
模型特定的依赖**，不属于通用攻击核心，所以刻意排除在范围外。这是个诚实的范围界定，面试可以直接讲。

### (3) 要支持一个新候选生成策略（新"扰动"），动哪里？

主要动这个文件的 `_generate_candidates`（换一种产候选的方式），`_select_best` 那套精确重打分是
通用的、可以复用。论文本身就是这样设计的（不同变体产候选，但都汇入同一个 `select_best`）。

### (4) 失败情况和边界情况（全在 `perturb_step` 里优雅降级）

| 边界 | note 说明 | 会崩吗 |
|---|---|---|
| 预算已用满 | "budget exhausted" | 不崩，短路 |
| 目标需要 EOS 但模型没有 | "objective computation failed: ..." | 不崩，跳过这轮 |
| 输入太短 / 位置都改完了 | "no eligible substitution positions" | 不崩 |
| 没有候选能让长度变长 | "no candidate improved ..." | 不崩 |
| MPS 某算子不支持 | 退回 CPU 重试一次（`_compute_gradient`） | 不崩 |
| 梯度没流回 embeds | `RuntimeError`（明确报错，不装作有信号） | **崩**（故意：这是真异常） |
| 其它 RuntimeError | 原样抛出，不吞 | **崩**（故意） |

### (5) 怎么测、为什么这么测

对应测试：[`tests/test_perturbation.py`](../tests/test_perturbation.py)（158 行），策略很讲究
（docstring 第 2-8 行说明）：

- **预算和确定性 → 用真实迷你模型端到端测**（`TestBudgetEnforcement`、`TestDeterminism`）：
  因为真正要保证的是"**整条管线**遵守契约"。`test_modified_positions_never_exceeds_budget` 故意
  跑比预算更多的轮数，每轮都断言 `len(modified_positions) <= budget`。
  `test_budget_exhausted_short_circuits_without_computing_gradient` 用 monkeypatch 把 `_compute_gradient`
  换成"一调就报错"，证明预算满时**根本没去算梯度**（短路真的生效）。

- **各种边界 → 用 monkeypatch 确定性地制造**（`TestNoEligiblePositions`、`TestNoImprovingCandidate`、
  `TestNoEosToken`、`TestMpsFallback`）：因为**不能指望一个随机初始化的迷你模型恰好触发**这些边界。
  比如 `TestNoImprovingCandidate` 把 `generate_and_count` 换成"永远返回同样长度"，制造"没有候选更好"
  的情形；`TestMpsFallback` 让 `_compute_gradient_impl` **第一次抛 MPS 错、第二次正常**，断言它
  确实退回 CPU 重试了（`call_count == 2`）并发了警告，还专门有一个测试
  （`test_non_mps_runtime_error_is_not_swallowed`）证明**无关的 RuntimeError 不会被吞**。

  > **monkeypatch** = 测试里临时把某个函数/属性替换成你控制的假货，测完自动还原。它是"确定性地
  > 制造边界情况"的利器——你想测"没有 EOS 会怎样"，就临时把 `eos_token_id` 改成返回 None，
  > 而不用去满世界找一个真没有 EOS 的模型。

### 导师可能这样问 & 我可以这样答

**Q1：扰动预算你是怎么"严格保证不超"的？是跑完检查吗？**
> 不是事后检查，是**构造性保证**。我用一个整数集合 `modified_positions` 追踪已经改过哪些位置。
> 生成候选时**跳过**这个集合里的所有位置，应用一个替换后就把它的位置并进集合，而且预算满时
> `perturb_step` 第一步就短路。因为每次替换都是"一个 token 换一个 token、位置不变"，序列长度和
> 位置下标永不改变，所以这个集合的大小**在设计上就不可能**超过预算。这比"跑完再断言没超"更强——
> 是从机制上排除了超预算的可能。

**Q2：梯度那一步和精确打分那一步，各自的角色是什么？为什么要两步？**
> 梯度那步是**便宜、近似**的：它是一阶线性估计，用点积 `(候选embedding − 当前embedding)·梯度`
> 猜每个替换大概能不能降损失，作用是把"词表所有词 × 所有位置"的巨大搜索空间，砍成"每个位置几个
> 值得一试的候选"。精确那步是**昂贵、精确**的：对每个候选真实跑一遍生成、量真实长度，**这才拍板**
> 留哪个。两步分工是因为精确那步很贵，不可能对全词表跑；而梯度只是近似、可能猜错，所以必须由
> 精确那步兜底——我绝不盲信梯度，梯度只负责"缩小范围"。

**Q3：你这个实现和原论文在搜索这块，最大的几处差异是什么？**
> 三处，我都主动标注了：(1) 预算含义不同——论文的"预算"其实是迭代次数上限，我的是"最多改几个
> **位置**"，并做成构造性保证。(2) 全程待在 token-id 空间，绝不中途 decode→re-tokenize，避开了
> 子词分词器不可逆的坑；论文每轮都重新 tokenize 字符串。(3) 我"不改进就不应用"，比论文更严格
> （论文即使没变好也切到 argmax 候选、另存历史最佳），所以我已应用迭代的真实长度绝不下降。
> 另外候选上限我从 config 读（默认 10）而非硬编码 50。这些差异都写在代码注释和 REFERENCE_NOTES 里。

---

## 第 6 章：attacker.py —— 总指挥

对应文件：[`src/llm_efficiency_attack/attacker.py`](../src/llm_efficiency_attack/attacker.py)（202 行）

### (1) 这个文件为什么存在，什么角色？

它是**唯一的公开入口**（`__init__.py` 只导出 `Attacker` 这一个名字）。它的角色是**纯编排
（orchestration）**：把前面所有模块按正确顺序串起来，自己**不含任何模型特定逻辑**。

  > docstring 第 1-12 行把这条纪律写死了：这个文件**故意不** import `torch.nn`、不看 `model.config`、
  > 不直接调生成/前向。它唯一沾"模型"的地方，就是给模型配个 tokenizer、以及通过 factory 造 adapter。
  > 其它全走 adapter 接口和第 3/5 章的目标/扰动模块。**保持这个文件的"模型无关"是任务书的硬要求**——
  > 换模型绝不能改库代码，而 attacker 是最容易不小心塞进模型特判的地方，所以刻意守得最严。

### (2) 关键代码

**a. `__init__`（第 49-75 行）：构造**

```python
tokenizer = self._resolve_tokenizer(model)              # 自动找配套 tokenizer
self._adapter = build_adapter(model, tokenizer, device="cpu")   # 先在 CPU 上造 adapter
```

  - 公开接口钉死是 `Attacker(model)`——**只有 model，没有单独的 tokenizer 参数**。所以 tokenizer 必须
    **自动解析**：`_resolve_tokenizer`（第 77-87 行）从 `model.name_or_path`（模型当初 `from_pretrained`
    用的那个标识符，每个 HF 模型都会记着）用 `AutoTokenizer.from_pretrained` 加载。如果这个属性
    缺失/为空（说明模型不是通过 `from_pretrained` 加载的），**明确报错**告诉用户为什么。
  - **为什么先在 CPU 上造 adapter？** 因为构造时还没有 config（device 在 config 里，要等 `run`）。
    架构检测不依赖设备，所以先在 CPU 建好；等 `run` 时如果 config 要别的设备，再就地搬（见下）。

**b. `run`（第 89-202 行）：攻击主流程**

严格按这个顺序（docstring 第 96-104 行有完整控制流描述）：

```python
effective_config = validate_config(config)              # ① 校验 config，错了立刻抛 ConfigError
objective_fn = get_objective(effective_config["objective"])   # ② 按名字取目标，错了抛 ObjectiveError

target_device = resolve_device(effective_config["device"])    # ③ 如果 config 要的设备和构造时不同，就地搬
if self._adapter.device != target_device:
    self._adapter.to(effective_config["device"])

seed = ...; max_new_tokens = ...; perturbation_budget = ...; candidates_per_position = ...  # 取出超参

ids = self._adapter.encode(x)                           # ④ 文本 → token id
modified_positions = frozenset()                        # 已改位置集合，初始为空
iteration_logs = []
run_start = time.monotonic()

for iteration in range(effective_config["max_iterations"]):   # ⑤ 外层循环
    iteration_start = time.monotonic()
    result = perturb_step(self._adapter, ids, objective_fn, modified_positions,
                          perturbation_budget, max_new_tokens, candidates_per_position, seed)
    iteration_logs.append({                             # 每轮都记一条，不管有没有应用改动
        "iteration": iteration, "applied": result.applied,
        "objective_value": result.objective_value, "cost_length": result.cost_length,
        "perturbation_size": len(result.modified_positions),
        "elapsed_seconds": time.monotonic() - iteration_start, "note": result.note,
    })
    ids = result.ids
    modified_positions = result.modified_positions
    if not result.applied:                              # ⑥ 这轮没应用改动 → 提前停
        logger.debug(...); break

adv_x = self._adapter.decode(ids)                        # ⑦ 最终 id → 文本（全流程唯一一次 decode）
total_elapsed = time.monotonic() - run_start
cost_comparison = compare_cost(self._adapter, x, adv_x, max_new_tokens, seed)  # ⑧ 算前后成本对比

logs = {                                                 # ⑨ 打包账本
    "config": effective_config, "iterations": iteration_logs,
    "num_iterations_run": len(iteration_logs),
    "final_perturbation_size": len(modified_positions),
    "total_elapsed_seconds": total_elapsed,
    "cost_comparison": cost_comparison.to_dict(),
}
return adv_x, logs
```

  **⑥ 为什么"这轮没应用改动就提前停"是安全的、甚至更好？**（docstring 第 98-103 行）
  因为 `perturb_step` 在给定 `(ids, modified_positions)` 时是**确定性**的。如果某一轮没应用任何
  改动（比如没有候选能让长度变长），那么下一轮 `(ids, modified_positions)` 一模一样，结果也会
  一模一样——**再跑下去只是把同一个"没改动"重复无数遍到 max_iterations**。所以一发现没应用就 break，
  是省算力，不是漏掉机会。

  **每轮都记日志（不管 applied 与否）**：这满足任务书"logs 要让 reviewer 重建整个运行"的要求——
  每轮的目标值、成本长度、扰动大小、耗时、有没有应用、以及没应用的原因，全都留痕。

### (3) 要支持新东西，动哪里？

**基本不用动这个文件**——这正是它设计的目的。新模型→动 factory/adapter；新目标→动 objectives；
新扰动→动 perturbation；新超参→动 config。attacker 只负责按固定顺序把它们串起来。如果哪天你发现
"为了支持新模型不得不改 attacker"，那说明有模型特定逻辑漏进了这个本该纯净的文件，是设计警报。

### (4) 失败情况和边界情况

| 情况 | 处理 |
|---|---|
| 模型不是 `from_pretrained` 加载的（无 name_or_path） | `__init__` 抛 `ValueError`，说明为什么 |
| 模型不能生成 / 无 config | factory 抛 `UnsupportedModelError` |
| config 非法 | `run` 第一步抛 `ConfigError` |
| objective 名字没注册 | `run` 第二步抛 `ObjectiveError` |
| config 要 mps 但不可用 | adapter 就地搬时退回 CPU + 警告 |
| 某轮没应用改动 | 提前 break（正常行为，不是错误） |

  注意：**config 和 objective 的校验在最前面（fail fast）**——在做任何昂贵的攻击计算之前就先把
  "配置错了"这类问题挡掉，不浪费算力。

### (5) 怎么测、为什么这么测

对应测试：[`tests/test_attacker.py`](../tests/test_attacker.py)（122 行），端到端跑真实迷你模型
（垃圾输出但结构真实，测的是**接线对不对**：config→objective→adapter→perturbation→metrics→logs
整条链）：

- `TestEndToEnd`：断言返回的 `adv_x` 是字符串、`logs` 结构完整（每个 iteration entry 的 key 精确
  匹配、cost_comparison 的 key 精确匹配）、`final_perturbation_size` 在预算内。
- `test_logs_are_json_serializable`：`json.dumps(logs)` 不报错——守护"logs 必须可 JSON 化"的要求。
- `test_stops_early_when_no_change_applied`：预算 1、max_iterations 设 50，断言**没真跑满 50 轮**
  （提前停生效）。
- `TestBudgetRespected`：预算 1/2/5 各跑一遍，断言 `final_perturbation_size <= budget`。
- `TestDeterminism`：同输入同 config 跑两次，断言 `adv_x` 一致、cost_comparison 一致、
  除了计时字段外每轮日志都一致（**计时字段本来就该每次不同，所以比较时特意剔除**）。
- `TestErrorHandling`：非法 config 抛 `ConfigError`、未知目标抛 `ObjectiveError`、无 name_or_path
  的假模型抛 `ValueError`。

### 导师可能这样问 & 我可以这样答

**Q1：为什么 `Attacker(model)` 不接收 tokenizer？没有 tokenizer 你怎么分词？**
> 因为任务书把公开接口钉死成 `Attacker(model)`。我从 `model.name_or_path`（模型 `from_pretrained`
> 时记下的标识符，每个 HF 模型都有）用 `AutoTokenizer.from_pretrained` 自动加载配套 tokenizer。
> 如果模型没有这个属性（说明不是 `from_pretrained` 加载的），我明确报 `ValueError` 解释原因，
> 而不是猜一个 tokenizer。这样既满足了钉死的接口，又保证了 tokenizer 和 model 一定匹配。

**Q2：为什么一发现某轮没应用改动就 break，而不是跑满 max_iterations？**
> 因为 `perturb_step` 对给定的 `(ids, modified_positions)` 是确定性的。某轮没应用改动，意味着
> 输入状态没变，下一轮会产出完全相同的"没改动"结果——继续跑只是把同一件事重复到上限，纯浪费算力。
> 所以提前停既不会漏掉任何机会，又省时间。这也是为什么 `test_stops_early` 用 max_iterations=50
> 却断言实际跑的轮数远小于 50。

**Q3：你怎么保证"同 config 同输入必得同结果"？**
> 几层合力：adapter 构造时 `model.eval()` 关掉 dropout；生成全用贪心（`do_sample=False`）本身确定；
> 每次算梯度前 `torch.manual_seed(seed)`；候选生成顺序固定、`_select_best` 取第一个严格改进；
> 而 attacker 把同一个 seed 一路透传下去。`TestDeterminism` 端到端验证了这一点——两次运行的 adv_x
> 和成本对比完全一致，只有计时字段（本就该不同）被排除在比较外。

---

## 第 7 章：tests/ 和 examples/

### 7.1 tests/ —— 测试怎么组织的

每个源码模块对应一个测试文件，共 6 个（705 行）。贯穿全部测试的几个**共同策略**，值得作为一个
整体理解（面试常问"你怎么测这种涉及大模型的库"）：

1. **能不加载模型就不加载**：纯逻辑（config、metrics 的算术）用普通单元测试或 stub 假适配器，
   毫秒级、无 I/O。
2. **要模型就用"随机初始化的迷你模型"**（`hf-internal-testing/tiny-random-t5` /
   `tiny-random-gpt2`）：结构真实、输出垃圾，但我们测的是**接口/接线/契约**，不是翻译质量，
   所以完全够用；下载几百 KB，CPU 秒级。**这些模型 ID 都事先在 HF Hub 上验证过存在**
   （对应 CLAUDE.md"模型 ID 必须核对，不许凭记忆"的要求）。
3. **边界情况用 monkeypatch 确定性制造**：不指望随机模型恰好触发"没 EOS/没改进/MPS 报错"，
   而是临时把相关函数/属性换成受控假货，稳定复现。
4. **契约类要求都有测试守着**：预算不超（多个文件）、确定性（多个文件）、logs 可 JSON 化、
   报错信息指名道姓——这些"软要求"全被钉成硬测试。
5. **两种架构都要过同一批断言**（`parametrize` seq2seq + causal）：这是"模型无关"这个卖点的
   直接证据。

| 测试文件 | 主要验证 |
|---|---|
| `test_config.py` | 校验/默认/各种非法输入报错（纯逻辑，无模型） |
| `test_adapters.py` | 两种架构的接口一致、梯度能回传、工厂正确分流/拒绝 |
| `test_objectives.py` | 注册表、损失是有限标量可微、空目标/无 EOS 报错 |
| `test_metrics.py` | stub 测算术 + 真实模型测确定性 |
| `test_perturbation.py` | 预算构造性保证、确定性、四类边界优雅降级、MPS 退回 |
| `test_attacker.py` | 端到端接线、logs 结构/可序列化、提前停、预算、确定性、报错 |

**怎么跑**：`source .venv/bin/activate && pytest -q`（README 第 106-111 行）。整套 CPU 上不到一分钟。

### 7.2 examples/ —— 三个示例分别在演示什么

三个脚本层层递进，从"能跑"到"独立验证"到"批量诊断"：

**a. `quickstart.py`（69 行）—— 最小可运行演示**
用**真实的 `t5-small`**（不是迷你模型）跑一遍任务书那三行接口，把 `logs["cost_comparison"]` 打印
成人能读的报告（良性 vs 对抗的生成长度、绝对/相对增幅、改了几个 token、总耗时）。这是"证明它对
真实模型真的有效"的门面，CPU 上不到一分钟。

**b. `verify_before_after.py`（97 行）—— 独立第三方验证**
**故意不调库自己的 `metrics.compare_cost`**，而是用最原始的 `transformers` `model.generate()` +
`time.perf_counter()`，在库**外面**独立重新量一遍 x 和 adv_x 的生成长度和时间。
> **为什么要这样？** 防"自证清白"的假阳性：万一 `metrics.py` 自己有 bug，它可能报告一个虚假的
> "成功"。用一条完全独立的路径重新验证同一个结论，就能排除这种可能。脚本末尾还对账：库内部
> 的 `benign_length` 应该正好等于独立测的 token 数 -1（因为库剥掉了 seq2seq 的解码起始 token，
> 独立脚本的原始计数含它）——这个 -1 对账本身就展示了作者非常清楚两种计数的差异来源。
> 脚本注释也说明：它不是库代码，所以不受"只有 adapters/ 能调 generate()"那条纪律约束。

**c. `robustness_diagnosis.py`（248 行）—— 批量扫 + 失败诊断**
这是最"科研范儿"的一个，直接回应 `REVIEW_PREP.md` 指出的最大弱点："quickstart 只有一个案例
（t5-small、单输入、+60%），不足以证明攻击对不同输入/种子/模型族都可靠地增加成本。"
它跑**多个案例**（t5-small 不同输入、故意的天花板测试、弱目标 leave_eos_only、以及一个**真实
causal LM** distilgpt2——因为 REVIEW_PREP 指出之前从没在训练过的 causal checkpoint 上测过），
每个都独立复核，**对任何"没测到增长"的案例，逐一排查三个具体机制**：
  1. **梯度方向**——`embeds.grad` 是否有限且非零（搜索有没有可用信号）？
  2. **搜索行为**——逐轮的 `applied`/`note`/`cost_length`（是找到并应用了改进，还是正确地断定
     预算内无改进）？
  3. **天花板效应**——良性输入是不是**本来就已经顶到 `max_new_tokens`**？如果是，那再好的扰动也
     **看不到**增长——这是结构性天花板，不是搜索或目标的 bug，极易被误判。

> 这个脚本体现的是一种**诚实的科学态度**：不掩盖负面结果，而是主动去区分"攻击真失败"和"尺子
> 不够长/信号本来就弱"。这正好呼应 CLAUDE.md 那句"一个如实报告的失败攻击，比一个编造的成功更有
> 价值"。面试时这个脚本是很强的加分项——它证明你不只是让代码跑通，还在批判性地检验它到底行不行。

### 导师可能这样问 & 我可以这样答（tests/examples）

**Q1：你用随机初始化的迷你模型测，怎么能说明攻击有效？**
> 迷你模型测的**不是攻击有效性**，而是**接口正确性/接线/契约**——形状对不对、梯度能不能回传、
> 预算超不超、结果确不确定、logs 结构全不全。这些用结构真实但输出垃圾的迷你模型足够验证，还能
> 秒级跑完。攻击**有效性**是另一回事，我用 `examples/quickstart.py`（真实 t5-small）和
> `robustness_diagnosis.py`（多案例 + 真实 distilgpt2）来演示和批判性检验。两类关注点我是分开测的。

**Q2：为什么要写一个绕开自己 metrics 的独立验证脚本？**
> 防假阳性。如果我只用库自己的 `metrics.compare_cost` 来证明"攻击有效"，那万一 metrics 本身有
> bug，它可能报告一个虚假的成功，形成自证循环。`verify_before_after.py` 用完全独立的、库外的
> 原始 `generate()` 调用重新量一遍——只有当两条独立路径给出一致结论时，我才敢说它真的有效。

**Q3：如果某个案例没测到成本增加，你怎么判断是不是攻击失败？**
> `robustness_diagnosis.py` 就是干这个的。我会查三件事：梯度是否有限非零（有没有信号）、逐轮
> 搜索日志（是没找到还是正确地断定无改进）、以及最关键的**天花板效应**——良性输入是不是本来就
> 顶到了 max_new_tokens。如果是天花板，那不是攻击 bug，是尺子被 max_new_tokens 封顶了，扰动再成功
> 也显示不出来。我会重跑更大的 max_new_tokens 来区分这两种情况，而不是笼统地说"攻击失败了"。

---

## 第 8 章：自顶向下把主线完整串一遍

前面 1-7 章是"从地基往上盖"。现在反过来，站在使用者视角，把 `Attacker(model).run(x, config)`
**从头到尾发生的每一件事**顺着讲一遍。看懂这一章，你应该能对着白纸复述整个流程。

假设我们这样调用（就是 quickstart 的场景）：

```python
model = AutoModelForSeq2SeqLM.from_pretrained("t5-small")
attack = Attacker(model)
adv_x, logs = attack.run(
    "translate English to German: The quick brown fox jumps over the lazy dog.",
    {"seed": 0, "device": "cpu", "max_iterations": 5, "perturbation_budget": 3,
     "objective": "leave_eos_target", "max_new_tokens": 32, "candidates_per_position": 5},
)
```

### 第一步：`Attacker(model)` 构造（第 6 章）

1. `_resolve_tokenizer` 读 `model.name_or_path`（这里是 `"t5-small"`），用 `AutoTokenizer.from_pretrained("t5-small")`
   自动加载配套分词器。
2. `build_adapter(model, tokenizer, device="cpu")`（第 2.2 节）看 `model.config.is_encoder_decoder`——
   t5 是 `True`，于是造一个 **`Seq2SeqAdapter`**。
3. 造 adapter 时（`ModelAdapter.__init__`，第 2.1 节）：搬到 CPU、`model.eval()` 关 dropout、
   抓 embedding 矩阵、**冻结所有模型参数**（我们只借梯度、绝不训练）。
4. 现在 `attack._adapter` 就绪，它把 t5 的一切特性都藏在了统一接口后面。

### 第二步：`run(x, config)` 开跑（第 6 章编排，调用第 1/3/5/4 章）

5. **`validate_config(config)`（第 1 章）**：检查 7 个字段类型/范围、填默认、拒绝未知字段。
   这里全合法，返回 effective_config。有错的话**此刻就抛 `ConfigError`**，后面昂贵计算一步都不做。
6. **`get_objective("leave_eos_target")`（第 3 章）**：从注册表取出主损失函数。名字错就抛
   `ObjectiveError` 并列可用名字。
7. **设备对齐**：config 要 cpu，adapter 构造时也在 cpu，一致，不用搬。
8. **`adapter.encode(x)`（第 2.1 节）**：把那句英文 → 一串 token id，形状 `[1, 序列长度]`。
   `modified_positions` 初始化为空集合。

### 第三步：外层循环，最多 5 轮（第 6 章循环，每轮调第 5 章）

每一轮调一次 **`perturb_step`（第 5 章）**，内部是那条"早退链"：

9. **预算检查**：`len(modified_positions) >= 3`？第 1 轮是 0，没满，继续。
10. **算梯度 `_compute_gradient`**：
    - `adapter.embed(ids)`：查出输入的 embedding，做成可求梯度的**逐位置**叶子张量。
    - `adapter.generate_and_count(ids, 32)`：**无梯度**真实生成，拿到 t5 对当前输入的实际德语输出
      序列，并数出长度（剥掉解码起始 token 后的真实长度）。
    - `adapter.forward_from_embeddings(embeds, 输出序列)`：**可微**前向，用 teacher forcing 把那个
      输出序列喂回去（解码器输入右移一位），读出每一步的 logits。
    - `leave_eos_target_loss(logits, 输出序列, adapter)`：算损失——把每一步的 **EOS 概率**（论文
      核心项）+ **模型对自己所选 token 的概率**加起来，用 BCE 往 0 压。
    - `loss.backward()`：梯度从 logits 一路穿过编码器回到 `embeds`。拿到**逐位置梯度**。
    - （如果在 mps 上某算子不支持，这里会退回 CPU 重试一次；cpu 上无此问题。）
11. **`_generate_candidates`：便宜初筛（HotFlip，第 5 章 c）**：对每个"非特殊、未改过"的位置，
    用 `(embedding矩阵 − 当前词embedding) · 该位置梯度`（**论文的 token 替换增量公式**）给全词表
    打分，升序取前 `candidates_per_position=5` 个最有希望的替换。所有位置的候选汇成一个列表。
12. **`_select_best`：昂贵精确重打分（第 5 章 d）**：对列表里每个候选，**真实跑一遍生成**、量
    真实长度，留下真实长度**严格最长**的那一个（论文的 `select_best`/`argmax`）。没有更长的就返回 None。
13. **拍板**：
    - 有赢家 → `perturb_step` 返回 `applied=True`、新 ids（那处替换后的）、`modified_positions`
      并入赢家位置。
    - 没赢家/没候选/目标算不出 → 返回 `applied=False` + note 说明原因。
14. **attacker 记一条日志**（这一轮的 objective_value、cost_length、perturbation_size、耗时、
    applied、note），更新 `ids` 和 `modified_positions`。
15. **提前停判断**：如果这轮 `applied=False`，`break`（因为确定性，再跑也一样）。否则进入下一轮，
    回到第 9 步——注意此时 `modified_positions` 已经多了一个位置，那个位置在后续轮次里**永远被跳过**，
    这就是预算的构造性保证：改过的位置数**永远 ≤ 3**。

  循环最多重复 5 轮（`max_iterations`），或在某轮没应用改动时提前停，或在预算 3 个位置用满后
  （下一轮预算检查短路）停。

### 第四步：收尾（第 6 章 + 第 4 章）

16. **`adapter.decode(ids)`（第 2.1 节）**：把最终的 token id 序列转回文本——**这是整个流程唯一
    一次 decode**（perturbation 全程待在 id 空间，避开子词分词器不可逆的坑）。得到 `adv_x`。
17. **`compare_cost(adapter, x, adv_x, 32, seed)`（第 4 章）**：对**原始 x** 和 **对抗 adv_x** 各
    真实生成一次，量各自长度，算绝对增量和相对增量（良性长度为 0 时特判防除零）。
18. **打包 `logs`**：effective_config、每轮 iteration 日志、跑了几轮、最终改了几个位置、总耗时、
    以及 cost_comparison（含双方生成长度、增量、双方生成文本）。整个 logs 保证可 JSON 序列化。
19. **返回 `(adv_x, logs)`**。使用者拿到"改过几个词的对抗文本"和"能完整复现这次运行的账本"。

### 把每一层的"为什么"再压缩成一句话

- **config**：所有旋钮集中一处、传错就指名报错——因为静默的配置错误最坑。
- **adapters**：把所有模型差异关进一个统一接口——因为"换模型不改代码"是铁律，而两种架构的
  生成/前向细节天差地别。
- **objectives**：可插拔的损失，用可微的"EOS+自信度"代理来提供梯度指南针——因为 token 数不可微，
  需要一个可微的近似目标。
- **perturbation**：便宜梯度初筛 + 昂贵真实精确拍板，全程 id 空间，预算构造性保证——因为精确太贵
  必须先粗筛，而梯度只是近似必须由精确兜底。
- **metrics**：用输出长度当成本，诚实不做假 FLOP——因为长度是自回归成本的直接驱动量，且可复现。
- **attacker**：纯编排、fail fast、每轮留痕、提前停——因为它必须保持模型无关，且要让 reviewer 能
  完整重建这次运行。

**如果只让你用一句话概括整个库**：*它借模型自己的梯度当便宜的指南针缩小搜索范围，再用真实生成
精确拍板，在严格的位置预算内、可复现地、对任意 HF 模型（seq2seq 或 causal）改动极少数几个 token，
逼它生成更长、更耗算力的输出——而且全程诚实地记录、验证、并标注每一处相对论文的简化与改进。*

---

## 附录：一页纸速查表

**公开接口（钉死不可改）**
```python
from llm_efficiency_attack import Attacker
attack = Attacker(model)          # 只传 model，tokenizer 自动解析
adv_x, logs = attack.run(x, config)
```

**7 个 config 字段**：`seed`(0) / `device`("cpu"|"mps") / `max_iterations`(10) /
`perturbation_budget`(3) / `objective`("leave_eos_target"|"leave_eos_only") /
`max_new_tokens`(64) / `candidates_per_position`(10)

**调用链**：`Attacker.__init__` → `_resolve_tokenizer` + `build_adapter` →
`run` → `validate_config` → `get_objective` → 循环 `perturb_step`(→`_compute_gradient`→
`_generate_candidates`→`_select_best`) → `decode` → `compare_cost` → `(adv_x, logs)`

**论文概念 ↔ 代码落点**
| 论文概念 | 代码位置 |
|---|---|
| EOS 概率压制 | `objectives.py:91` `eos_p = probs[:, adapter.eos_token_id]` |
| 主损失 leave_eos_target | `objectives.py:63-101`（移植自 `base_attack.py:137-153`） |
| token 替换增量（一阶估计） | `perturbation.py:162` `(embedding_matrix - current_vector) @ grad[pos]` |
| 精确重打分 select_best | `perturbation.py:179-207`（对应 `base_attack.py:155-174`） |
| 关键 token 定位 | 在 WordAttack 路径里 = 对所有非特殊位置生成候选，由精确重打分筛出 |
| 三种扰动 | 只实现 WordAttack(HotFlip) 这条；Character/Structure 因语言/模型特定依赖排除 |

**相对论文的 4 处主动改进/差异（都在注释里 flag 了）**
1. 支持 causal LM（论文完全不支持）——`adapters/causal.py`
2. 逐位置梯度（论文逐 token 汇总）——`adapters/base.py:embed`。**动机是架构（打分按 `grad[pos]`、
   预算按位置计数），不是性能**；ablation 显示攻击效果并不更好，见下
3. 预算 = 最多改几个位置 + 构造性保证（论文 = 迭代次数）——`perturbation.py`
4. 全程 id 空间，不改进不应用（论文每轮 re-tokenize、总切到 argmax）——`perturbation.py`

**6 个诚实标注的"不确定/局限/范围外"**
- `pred[-1]/2` 减半原因不明（推断非事实）
- BCE 数值可能爆炸（继承自论文，未修）
- 不做真 FLOP（论文也没做，避免假精确）
- 不实现 Character/Structure 扰动（语言/模型特定依赖）
- beam search 未做成 config 旋钮（明确的范围缩减）
- **逐位置梯度未被证明更强**：t5-small / 4 条输入的 ablation 里总增益 309，低于逐 token 汇总的
  398 和 384；单位扰动增益 34.3 vs 36.2 vs 42.7。4 条里 3 条逐位置略胜，输在一条上归零——那条里
  它改坏了任务前缀 `summarize:`，暴露的是**缺少前缀保护**这个真实缺陷。n=4、单模型、有天花板效应，
  属 pilot 而非结论
