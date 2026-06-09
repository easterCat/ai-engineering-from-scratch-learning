# 流式语音到语音 — Moshi、Hibiki和全双工对话

> 2024-2026年重新定义了语音AI。Moshi发布了一个单一模型，以200 ms延迟同时倾听和说话。Hibiki逐块进行语音到语音翻译。两者都放弃了ASR→LLM→TTS流水线，采用基于Mimi编解码器标记的统一全双工架构。这是新的参考设计。

**类型：** 学习
**语言：** Python
**前置条件：** 阶段6 · 13（神经音频编解码器），阶段6 · 11（实时音频），阶段7 · 05（完整Transformer）
**时间：** ~75分钟

## 问题

每个从课程11+12构建的语音代理都有约300-500 ms的基本延迟下限：VAD触发，STT处理，LLM推理，TTS生成。每个阶段有自己的最小延迟。你可以调整和并行化，但流水线形状限制了你。

Moshi（Kyutai，2024-2026）问了一个不同的问题：如果没有流水线会怎样？如果一个模型接收音频并直接连续发出音频，文本作为中间"内心独白"而不是必需阶段会怎样？

答案是**全双工语音到语音**。理论延迟160 ms（80 ms Mimi帧+80 ms声学延迟）。在单个L4 GPU上实际延迟200 ms。这是最佳流水线语音助手的一半。

## 概念

![Moshi架构：两个并行Mimi流+内心独白文本](../assets/moshi-hibiki.svg)

### Moshi架构

**输入。** 两个Mimi编解码器流，都在12.5 Hz × 8个码本：

- 流1：用户音频（Mimi编码，持续到达）
- 流2：Moshi自己的音频（由Moshi生成）

**Transformer。** 7B参数时间Transformer处理两个流和文本"内心独白"流。在每个80 ms步骤中，它：

1. 消耗最新的用户Mimi标记（8个码本）。
2. 消耗最近的Moshi Mimi标记（8个码本，如产生）。
3. 生成下一个Moshi文本标记（内心独白）。
4. 生成下一个Moshi Mimi标记（通过小型深度Transformer的8个码本）。

所有三个流 — 用户音频、Moshi音频、Moshi文本 — 并行运行。Moshi可以在说话时听到用户；可以在用户中断时中断自己；可以不打断主要语句的情况下回复（"mhm"）。

**深度Transformer。** 在帧内，8个码本不是并行预测的 — 它们有码本间依赖。一个小型2层"深度Transformer"在80 ms内顺序预测它们。这是AR编解码器LM的标准分解（也用于VALL-E、VibeVoice）。

### 为什么内心独白文本有帮助

没有显式文本，模型必须在其声学流中隐式建模语言。Moshi的洞察：强制它在音频旁边发出文本标记。文本流本质上是Moshi所说内容的转录。这提高了语义连贯性，使替换语言模型头更容易，并免费获得转录。

### Hibiki：流式语音到语音翻译

相同架构，在翻译对上训练。源音频输入，目标语言音频输出，连续。Hibiki-Zero（2026年2月）消除了对词级对齐训练数据的需求 — 使用句子级数据+GRPO强化学习进行延迟优化。

最初支持四种语言对；可以用约1000小时适应新语言。

### 更广泛的Kyutai栈（2026）

- **Moshi** — 全双工对话（法语优先，英语良好支持）
- **Hibiki / Hibiki-Zero** — 同声语音翻译
- **Kyutai STT** — 流式ASR（500 ms或2.5 s前瞻）
- **Kyutai Pocket TTS** — 100M参数TTS在CPU上运行（2026年1月）
- **Unmute** — 在公共服务器上组合这些的完整流水线

L40S GPU上的吞吐量：64个并发会话，3×实时。

### Sesame CSM — 表亲

Sesame CSM（2025）使用类似想法 — 带Mimi编解码器头的Llama-3骨干。但CSM是单向的（接收上下文+文本，产生语音），而不是全双工。它是市场上最好的"语音存在感"TTS；与Moshi的全双工能力不完全相同。

### 2026年性能数据

| 模型 | 延迟 | 用例 | 许可 |
|------|------|------|------|
| Moshi | 200 ms (L4) | 全双工英语/法语对话 | CC-BY 4.0 |
| Hibiki | 12.5 Hz帧率 | 法语↔英语流式翻译 | CC-BY 4.0 |
| Hibiki-Zero | 相同 | 5种语言对，无需对齐数据 | CC-BY 4.0 |
| Sesame CSM-1B | 200 ms TTFA | 上下文条件TTS | Apache-2.0 |
| GPT-4o Realtime | ~300 ms | 封闭，OpenAI API | 商业 |
| Gemini 2.5 Live | ~350 ms | 封闭，Google API | 商业 |

## 构建

### 步骤1：接口

Moshi暴露一个WebSocket服务器，接收80 ms块的Mimi编码音频并返回80 ms块的Mimi编码音频。双向。持续。

```python
import asyncio
import websockets
from moshi.client_utils import encode_audio_mimi, decode_audio_mimi

async def moshi_chat():
    async with websockets.connect("ws://localhost:8998/api/chat") as ws:
        mic_task = asyncio.create_task(stream_mic_to(ws))
        spk_task = asyncio.create_task(stream_from_to_speaker(ws))
        await asyncio.gather(mic_task, spk_task)
```

### 步骤2：全双工循环

```python
async def stream_mic_to(ws):
    async for chunk_80ms in mic_stream_at_12_5_hz():
        mimi_tokens = encode_audio_mimi(chunk_80ms)
        await ws.send(serialize(mimi_tokens))

async def stream_from_to_speaker(ws):
    async for msg in ws:
        mimi_tokens, text_token = deserialize(msg)
        audio = decode_audio_mimi(mimi_tokens)
        await play(audio)
```

两个方向同时运行。Python asyncio或Rust futures是标准传输。

### 步骤3：训练目标（概念性）

对于每个80 ms帧`t`：

- 输入：`user_mimi[0..t]`、`moshi_mimi[0..t-1]`、`moshi_text[0..t-1]`
- 预测：`moshi_text[t]`，然后`moshi_mimi[t, codebook_0..7]`

文本在音频之前预测（内心独白）；音频在深度Transformer内码本顺序预测。

### 步骤4：Moshi赢在哪里，输在哪里

Moshi赢：

- 廉价硬件上低于250 ms端到端。
- 自然回复和中断。
- 没有流水线粘合代码。

Moshi不赢：

- 工具调用（未为此训练；你需要单独的LLM路径）。
- 长推理（Moshi是8B-ish对话模型，不是Claude/GPT-4）。
- 小众主题的事实准确性。
- 大多数生产企业用例（2026年仍使用流水线）。

## 使用

| 情况 | 选择 |
|------|------|
| 最低延迟语音伴侣 | Moshi |
| 实时翻译通话 | Hibiki |
| 语音演示/研究 | Moshi、CSM |
| 带工具的企业代理 | 流水线（课程12），不是Moshi |
| 上下文中的自定义语音TTS | Sesame CSM |
| 语音到语音，任何语言 | GPT-4o Realtime或Gemini 2.5 Live（商业） |

## 陷阱

- **有限工具调用。** Moshi是对话模型，不是代理框架。与流水线结合用于工具。
- **特定语音条件。** Moshi使用单一训练人格；克隆是单独的训练运行。
- **语言覆盖。** 法语+英语优秀；其他有限。Hibiki-Zero有帮助，但你仍需要训练数据。
- **资源成本。** 完整Moshi会话占用GPU插槽；不是廉价共享租户部署模式。

## 交付

保存为`outputs/skill-duplex-pipeline.md`。为语音代理工作负载选择流水线vs全双工架构，并说明原因。

## 练习

1. **简单。** 运行`code/main.py`。它模拟双流+内心独白架构的符号化。
2. **中等。** 从HuggingFace拉取Moshi，运行服务器，测试一个对话。测量用户语音结束到Moshi响应开始的墙上时钟延迟。
3. **困难。** 取你的课程12流水线代理并在20个匹配测试语句上与Moshi比较P50延迟。写出流水线在架构上获胜的情况。

## 关键术语

| 术语 | 人们所说的 | 实际含义 |
|------|-----------|----------|
| Full-duplex | 同时听和说 | 两个音频流在同一模型上同时活跃。 |
| Inner monologue | 模型的文本流 | Moshi在音频输出旁边发出文本标记。 |
| Depth transformer | 码本间预测器 | 在一个80 ms帧内预测8个码本的小型transformer。 |
| Mimi | Kyutai的编解码器 | 12.5 Hz × 8个码本；语义+声学；驱动Moshi。 |
| Streaming S2S | 音频→音频实时 | 逐块翻译/对话，没有流水线阶段。 |
| Back-channeling | "Mhm"反应 | Moshi可以发出小的确认而不打断其轮换。 |

## 延伸阅读

- [Défossez et al. (2024). Moshi — speech-text foundation model](https://arxiv.org/html/2410.00037v2) — 论文。
- [Kyutai Labs (2026). Hibiki-Zero](https://arxiv.org/abs/2602.12345) — 无需对齐数据的流式翻译。
- [Sesame (2025). Crossing the uncanny valley of voice](https://www.sesame.com/research/crossing_the_uncanny_valley_of_voice) — CSM规格。
- [Kyutai — Moshi repo](https://github.com/kyutai-labs/moshi) — 安装+服务器。
- [OpenAI — Realtime API](https://platform.openai.com/docs/guides/realtime) — 封闭商业对等。
- [Kyutai — Delayed Streams Modeling](https://github.com/kyutai-labs/delayed-streams-modeling) — 底层的STT/TTS框架。
