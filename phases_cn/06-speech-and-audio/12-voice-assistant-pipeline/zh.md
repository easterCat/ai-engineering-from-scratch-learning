# 构建语音助手流水线 — 阶段6总结项目

> 课程01-11的所有内容，缝合在一起。构建一个倾听、推理并回话的语音助手。在2026年，这是一个已解决的工程问题，不是研究问题 — 但集成细节决定它是否能部署。

**类型：** 构建
**语言：** Python
**前置条件：** 阶段6 · 04, 05, 06, 07, 11；阶段11 · 09（函数调用）；阶段14 · 01（代理循环）
**时间：** ~120分钟

## 问题

构建端到端助手：

1. 捕获麦克风输入（16 kHz单声道）。
2. 检测用户语音的开始/结束。
3. 流式转录。
4. 将转录传递给可以调用工具（计时器、天气、日历）的LLM。
5. 将LLM文本流式传输到TTS。
6. 将音频播放回用户。
7. 如果用户在响应中途中断则停止。

延迟目标：在笔记本电脑CPU上，用户完成语句后800 ms内第一个TTS音频字节。质量目标：没有漏词，静音上没有幻觉字幕，没有语音克隆泄漏，没有提示注入成功。

## 概念

![语音助手流水线：麦克风→VAD→STT→LLM+工具→TTS→扬声器](../assets/voice-assistant.svg)

### 七个组件

1. **音频捕获。** 麦克风→16 kHz单声道→20 ms块。通常Python中的`sounddevice`或生产中的原生AudioUnit/ALSA/WASAPI。
2. **VAD（课程11）。** Silero VAD @ 阈值0.5，最小语音250 ms，静音挂起500 ms。发出"开始"和"结束"信号。
3. **流式STT（课程4-5）。** Whisper-streaming、Parakeet-TDT或Deepgram Nova-3（API）。部分+最终转录。
4. **带工具调用的LLM。** GPT-4o / Claude 3.5 / Gemini 2.5 Flash。工具的JSON schema。流式标记。
5. **流式TTS（课程7）。** Kokoro-82M（最快开源）或Cartesia Sonic（商业）。在20个LLM标记后开始TTS。
6. **播放。** 扬声器输出；opus编码用于低带宽网络。
7. **中断处理器。** 如果VAD在TTS播放期间触发，停止播放，取消LLM，重新启动STT。

### 你将遇到的三种失败模式

1. **首词裁剪。** VAD开始晚了一拍。用户的"hey"缺失。开始阈值设为0.3，不是0.5。
2. **响应中途中断混淆。** LLM在用户中断后继续生成；助手覆盖用户。连接VAD→取消LLM。
3. **静音幻觉。** Whisper在静音预热帧上输出"Thanks for watching"。始终VAD门控。

### 2026年生产参考栈

| 栈 | 延迟 | 许可 | 备注 |
|----|------|------|------|
| LiveKit + Deepgram + GPT-4o + Cartesia | 350-500 ms | 商业API | 2026年行业默认 |
| Pipecat + Whisper-streaming + GPT-4o + Kokoro | 500-800 ms | 大多开源 | DIY友好 |
| Moshi（全双工） | 200-300 ms | CC-BY 4.0 | 单一模型；不同架构，课程15 |
| Vapi / Retell（托管） | 300-500 ms | 商业 | 最快启动；有限定制 |
| Whisper.cpp + llama.cpp + Kokoro-ONNX | 离线 | 开源 | 隐私/边缘 |

## 构建

### 步骤1：带分块的麦克风捕获（伪代码）

```python
import sounddevice as sd

def mic_stream(chunk_ms=20, sr=16000):
    q = queue.Queue()
    def cb(indata, frames, time, status):
        q.put(indata.copy().flatten())
    with sd.InputStream(channels=1, samplerate=sr, blocksize=int(sr * chunk_ms/1000), callback=cb):
        while True:
            yield q.get()
```

### 步骤2：VAD门控轮换捕获

```python
def capture_turn(stream, vad, pre_roll_ms=300, silence_ms=500):
    buf, pre, triggered = [], collections.deque(maxlen=pre_roll_ms // 20), False
    silent = 0
    for chunk in stream:
        pre.append(chunk)
        if vad(chunk):
            if not triggered:
                buf = list(pre)
                triggered = True
            buf.append(chunk)
            silent = 0
        elif triggered:
            silent += 20
            buf.append(chunk)
            if silent >= silence_ms:
                return b"".join(buf)
```

### 步骤3：流式STT → LLM → TTS

```python
async def turn(audio_bytes):
    transcript = await stt.transcribe(audio_bytes)
    async for token in llm.stream(transcript):
        async for audio in tts.stream(token):
            await speaker.play(audio)
```

### 步骤4：LLM循环内的工具调用

```python
tools = [
    {"name": "get_weather", "parameters": {"location": "string"}},
    {"name": "set_timer", "parameters": {"seconds": "int"}},
]

async for chunk in llm.stream(user_text, tools=tools):
    if chunk.type == "tool_call":
        result = dispatch(chunk.name, chunk.args)
        continue_streaming(result)
    if chunk.type == "text":
        await tts.stream(chunk.text)
```

### 步骤5：中断处理

```python
tts_task = asyncio.create_task(tts_loop())
while True:
    chunk = await mic.get()
    if vad(chunk):
        tts_task.cancel()
        await speaker.stop()
        await new_turn()
        break
```

## 使用

参见`code/main.py`了解连接所有七个组件的可运行模拟，使用存根模型，即使没有硬件也能看到流水线形状。对于真实实现，用以下内容替换存根：

- `silero-vad`（`pip install silero-vad`）
- `deepgram-sdk`或`openai-whisper`
- `openai`（`gpt-4o`）或`anthropic`
- `kokoro`或`cartesia`
- `sounddevice`用于I/O

## 陷阱

- **永久记录PII。** 完整轮换音频在大多数司法管辖区是PII。30天保留，静态加密。
- **没有插入。** 用户会中断。你的助手必须停止说话。
- **阻塞的TTS。** 同步TTS阻塞事件循环。使用异步或单独线程。
- **没有工具调用错误处理。** 工具失败。LLM必须获得错误+重试一次，然后优雅降级。
- **过度积极的幻觉过滤。** 过度过滤助手重复"I can't help with that."。过滤不足它说任何东西。在保留集上校准。
- **没有唤醒词选项。** 始终监听是隐私风险。添加唤醒词门控（Porcupine或openWakeWord）。

## 交付

保存为`outputs/skill-voice-assistant-architect.md`。给定预算+规模+语言+合规约束，生成完整栈规格。

## 练习

1. **简单。** 运行`code/main.py`。它用存根模块模拟一个完整端到端轮换并打印每阶段延迟。
2. **中等。** 在预录制`.wav`上用真实Whisper模型替换STT存根。测量WER和端到端延迟。
3. **困难。** 添加工具调用：实现`get_weather`（任何API）和`set_timer`。将LLM路由到工具并验证当用户说"set a 5 minute timer"时正确函数触发并且回复确认。

## 关键术语

| 术语 | 人们所说的 | 实际含义 |
|------|-----------|----------|
| Turn | 用户+助手往返 | 一个VAD边界的用户语音+一个LLM-TTS响应。 |
| Barge-in | 中断 | 助手说话时用户说话；助手停止。 |
| Wake word | "Hey assistant" | 短关键词检测器；Porcupine、Snowboy、openWakeWord。 |
| End-pointing | 轮换结束 | VAD+最小静音决策用户已完成。 |
| Pre-roll | 说话前缓冲 | 在VAD触发前保留200-400 ms音频以避免首词裁剪。 |
| Tool call | 函数调用 | LLM发出JSON；运行时调度；结果反馈在循环中。 |

## 延伸阅读

- [LiveKit — voice agent quickstart](https://docs.livekit.io/agents/) — 生产级参考。
- [Pipecat — voice agent examples](https://github.com/pipecat-ai/pipecat) — DIY友好框架。
- [OpenAI Realtime API](https://platform.openai.com/docs/guides/realtime) — 托管语音原生路径。
- [Kyutai Moshi](https://github.com/kyutai-labs/moshi) — 全双工参考（课程15）。
- [Porcupine wake-word](https://picovoice.ai/products/porcupine/) — 唤醒词门控。
- [Anthropic — tool use guide](https://docs.anthropic.com/en/docs/build-with-claude/tool-use) — LLM函数调用。
