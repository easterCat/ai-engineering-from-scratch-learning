# vLLM 服务内部：PagedAttention、连续批处理、分块预填充

> vLLM 在 2026 年的主导地位依赖于三个复合默认值，而非单一技巧。PagedAttention 始终开启。连续批处理在解码迭代之间向活动批次注入新请求。分块预填充切片长提示，使解码 token 永远不会饥饿。三者同时开启，在一个 H100 SXM5 上的 Llama 3.3 70B FP8 在 128 个并发下达到 2,200-2,400 tok/s — 大约比 vLLM 自己的默认值高 25%，比朴素 PyTorch 循环高 3-4 倍。本课程以可绘制图表的级别阅读调度器和注意力内核，最终以 `code/main.py` 中的玩具连续批处理器结束，它以 vLLM 的方式调度预填充和解码。

**类型：** 学习
**语言：** Python（stdlib，玩具连续批处理调度器）
**前置课程：** 阶段 17 · 01（模型服务），阶段 11（LLM 工程）
**时间：** 约 75 分钟

## 学习目标

- 解释 PagedAttention 作为 KV 缓存分配器：块、块表，以及为什么在生产负载下碎片保持在 4% 以下。
- 绘制迭代级连续批处理图：完成的序列如何离开批次，新的序列如何加入而不排空。
- 用一句话描述分块预填充，并说出它保护哪个延迟指标（提示：它是 TTFT 尾部，而非平均吞吐量）。
- 说出 2026 年 vLLM v0.18.0 中会咬团队的陷阱 — 启用所有优化。

## 问题

一个朴素的 PyTorch 服务循环一次运行一个请求：分词、预填充，直到 EOS，返回。一个用户时这可行。一百个用户时，这是一队耐心的人。明显的修复 — 静态批处理 — 将每个请求填充到窗口中最长的提示，将每个解码填充到最长的预期输出，并在最慢的序列上阻塞整个批次。你为从未使用的填充付费，快速请求等待慢速请求。

vLLM 同时解决三个问题。PagedAttention 防止 KV 缓存碎片像经典连续分配那样吃掉 60-80% 的 GPU 内存。连续批处理让请求在每次解码迭代之间加入和离开批次，所以批次总是充满真实工作。分块预填充将 32k token 的提示切成约 512 token 的切片，与解码交错，所以长提示不会冻结 GPU 上的每个解码 token。

2026 年的生产默认值是三个都开启。你需要理解每个做什么，因为失败模式都在调度器上，而非模型上。

## 概念

### PagedAttention 作为虚拟内存系统

KV 缓存是 `num_layers × 2 × num_heads × head_dim × seq_len × bytes_per_element` 每序列。对于 Llama 3.3 70B 在 8192 token 下，BF16 中每个序列约 1.25 GB。如果你为每个请求预分配 8192 个槽但平均请求只使用 1500 token，你浪费了约 82% 预留的 HBM。经典批处理支付这个浪费。

PagedAttention 借用了操作系统虚拟内存的想法。KV 缓存不是按序列连续的。它以固定大小的块（默认 16 token）分配。每个序列有一个块表，将其逻辑 token 位置映射到物理块 ID。当序列增长超过分配的块时，添加一个块。当它完成时，其块返回池。

碎片从 60-80%（经典）降到 4% 以下（PagedAttention）。你不是用标志启用 PagedAttention — 它是 vLLM 发布的唯一分配器。旋钮是 `--gpu-memory-utilization`（默认 0.9），它告诉 vLLM 在加载权重和激活后为 KV 块保留多少 HBM。

### 迭代级连续批处理

旧的"动态批处理"等待窗口（比如 10 毫秒）填充批次，然后运行预填充 + 解码 + 解码 + 解码直到每个序列完成。快速序列提前离开并空闲，而 GPU 完成慢速序列。

连续批处理在每个解码步骤之间操作。将运行中的序列集称为 `RUNNING` 列表。每次迭代：

1. `RUNNING` 中任何刚刚达到 EOS 或 max_tokens 的序列被移除。
2. 调度器查看等待队列。如果有空闲 KV 块，它接纳新序列（预填充或恢复的）。
3. 前向传播在 `RUNNING` 中的任何内容上运行，每个序列发出一个新 token。

批次大小从不填充到固定数量。处于输出中不同位置的序列共享一个融合前向。在 2026 vLLM 中，这被称为 `V1 调度器`。关键不变量：调度器每个解码迭代运行一次，而非每个请求一次。

### 分块预填充保护 TTFT 尾部

预填充是计算受限的。Llama 3.3 70B 上的 32k token 提示在单个 H100 上需要约 800 毫秒纯预填充。当预填充运行时，批次中每个其他序列的解码 token 都在等待。在服务循环中，一个长提示的首 token 延迟（TTFT）成为其他数十个用户的 token 间延迟（ITL）抖动。

分块预填充将预填充分成固定大小的块（默认 512 token），并将每个块作为一个单元调度。在块之间，调度器可以将解码序列推进一个 token。你用小的绝对预填充延迟损失（每个块几毫秒）换取更低的解码时间抖动。在发布基准中，混合负载下的 P99 ITL 从约 50 毫秒降到约 15 毫秒。

### 三个默认值相互作用

所有三个功能都相互假设。PagedAttention 给调度器一个细粒度的 KV 资源来交换。连续批处理需要那个细粒度资源，这样接纳新序列不会强制全局重组。分块预填充是调度器在同一个 `RUNNING` 列表上做出的决策 — 它是另一个调度器策略，而非独立系统。

你不需要知道每个标志。你需要知道调度器优化什么：在 KV 块预算下的 goodput，受分块预填充切片约束。

### 2026 年 v0.18.0 陷阱

在 vLLM v0.18.0 中，你不能将 `--enable-chunked-prefill` 与草稿模型推测解码（`--speculative-model`）组合。文档记录的例外是 V1 调度器中的 N-gram GPU 推测解码。那些不读发行说明就翻转每个标志的团队会在启动时得到运行时错误，而非软回归。如果你的推测收益值得启用分块预填充，重新考虑选择 — 2026 年的正确答案通常是 EAGLE-3 不带分块预填充，而非草稿模型加分块预填充无法编译。

### 你应该记住的数字

- Llama 3.3 70B FP8，H100 SXM5，128 并发，三个都开启：2,200-2,400 tok/s。
- 相同模型，默认 vLLM（无分块预填充）：约 1,800 tok/s。
- 相同模型，朴素 PyTorch 前向循环：约 600 tok/s。
- 生产负载下 PagedAttention 的 KV 碎片浪费：<4%。
- 混合负载下的 P99 ITL：使用分块预填充约 15 毫秒，不使用约 50 毫秒。

### 调度器的样子

```
while True:
    finished = [s for s in RUNNING if s.is_done()]
    for s in finished: release_blocks(s); RUNNING.remove(s)

    while WAITING and have_free_blocks_for(WAITING[0]):
        s = WAITING.pop(0)
        allocate_initial_blocks(s)
        RUNNING.append(s)

    # 在一个批次中调度预填充块 + 解码
    batch = []
    for s in RUNNING:
        if s.in_prefill:
            batch.append(next_prefill_chunk(s))   # 例如 512 token
        else:
            batch.append(decode_one_token(s))     # 1 token

    run_forward(batch)                            # 一个融合 GPU 调用
```

`code/main.py` 正是这个循环在 stdlib Python 中，使用假 token 计数和假前向延迟。运行它以查看分块预填充如何在长预填充期间保持解码序列活跃。

## 实践

`code/main.py` 模拟一个可切换功能的 vLLM 风格调度器。运行它以查看：

- `NAIVE` 模式：一次一个请求，无批处理。
- `STATIC` 模式：填充并等待，经典批处理。
- `CONTINUOUS` 模式：迭代级接纳和释放。
- `CONTINUOUS + CHUNKED` 模式：预填充切片与解码交错。

输出显示总吞吐量（每个虚拟秒的 token 数）、TTFT 平均值和 P99 ITL。`CONTINUOUS + CHUNKED` 行应在混合流量上占主导。

## 交付

本课程产出 `outputs/skill-vllm-scheduler-reader.md`。给定服务配置（批大小、KV 内存利用率、分块预填充大小、推测配置），它产生调度器诊断，指出三个默认值中哪个是瓶颈以及要调整什么。

## 练习

1. 运行 `code/main.py`。在具有混合短请求和长请求的工作负载上比较 `STATIC` 和 `CONTINUOUS`。吞吐量差距来自哪里 — 预填充效率、解码效率还是尾部延迟？
2. 修改玩具调度器以添加 `--max-num-batched-tokens`。对于运行 Llama 3.3 70B FP8 的 H100，正确的值是多少？（提示：它是 KV 块大小和空闲块数量的函数，而非原始 HBM。）
3. 重新阅读 vLLM v0.18.0 发行说明。哪些标志组合互斥？列出它们。
4. 计算 1,000 个请求的跟踪的 KV 缓存碎片浪费，平均 1,500 输出 token，标准差 600 token，在（a）8192 最大值的连续按请求分配下，（b）16 token 块的 PagedAttention 下。
5. 用一段话解释为什么分块预填充帮助 P99 ITL 但单独不帮助吞吐量。实践中吞吐量胜利来自哪里？

## 关键术语

| 术语 | 人们的说法 | 实际含义 |
|------|------------|----------|
| PagedAttention | "KV 技巧" | KV 缓存的固定大小块分配器；碎片 <4% |
| 块表 | "页表" | 按序列从逻辑 token 位置到物理 KV 块的映射 |
| 连续批处理 | "动态批处理，但正确" | 每次解码迭代进行的接纳/释放决策 |
| 分块预填充 | "预填充拆分" | 将长预填充切成 512 token 切片与解码交错 |
| TTFT | "首 token 时间" | 预填充 + 队列 + 网络；长提示时由预填充主导 |
| ITL | "token 间延迟" | 连续解码 token 之间的时间；由批大小主导 |
| Goodput | "满足 SLO 的吞吐量" | 每个请求仍达到 TTFT 和 ITL 目标的 tok/s |
| V1 调度器 | "新调度器" | vLLM 的 2026 调度器；N-gram 推测解码是分块预填充兼容路径 |
| `--gpu-memory-utilization` | "内存旋钮" | 权重和激活后为 KV 块保留的 HBM 比例 |

## 延伸阅读

- [vLLM 文档 — 推测解码](https://docs.vllm.ai/en/latest/features/spec_decode/) — 关于分块预填充和推测解码兼容性的官方来源。
- [vLLM 发行说明（NVIDIA）](https://docs.nvidia.com/deeplearning/frameworks/vllm-release-notes/index.html) — 2026 年发布节奏和版本特定行为。
- [vLLM 博客 — PagedAttention](https://blog.vllm.ai/2023/06/20/vllm.html) — 仍然定义如何思考分配器的原始文章。
- [PagedAttention 论文（arXiv:2309.06180）](https://arxiv.org/abs/2309.06180) — 碎片分析和调度器设计。
- [Aleksa Gordic — 深入 vLLM](https://www.aleksagordic.com/blog/vllm) — 详细的 V1 调度器演练带火焰图。
