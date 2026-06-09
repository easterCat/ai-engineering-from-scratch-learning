# 机器翻译

> 翻译是为 NLP 研究付费三十年并持续付费的任务。

**类型：** 构建
**语言：** Python
**前置课程：** 阶段 5 · 10 (注意力机制), 阶段 5 · 04 (GloVe, FastText, Subword)
**时间：** ~75 分钟

## 问题描述

一个模型读取一种语言的句子并产生另一种语言的句子。长度各异。词序各异。一些源词映射到多个目标词，反之亦然。习语拒绝一对一映射。"I miss you"在法语中是"tu me manques"——字面意思是"你对我来说是缺少的"。没有词级对齐能经受住这个。

机器翻译是迫使 NLP 发明编码器-解码器、注意力、transformer 并最终发展出整个 LLM 范式的任务。每一步前进都是因为翻译质量可衡量，而人机差距顽固。

本课跳过历史课，教授 2026 年的工作管道：预训练多语言编码器-解码器（NLLB-200 或 mBART）、子词分词、束搜索、BLEU 和 chrF 评估，以及少数仍未被发现就投入生产的失败模式。

## 核心概念

![MT 管道：分词 → 编码 → 带注意力解码 → 反分词](../assets/mt-pipeline.svg)

现代 MT 是在平行文本上训练的 transformer 编码器-解码器。编码器以其语言的分词方式读取源序列。解码器通过交叉注意力（第 10 课）使用编码器的输出逐个子词生成目标。解码使用束搜索以避免贪心解码陷阱。输出被反分词、去除真实大小写，并与参考进行评分。

三个操作选择驱动真实的 MT 质量。

- **分词器。** 在混合语言语料库上训练的 SentencePiece BPE。跨语言共享词汇表使得 NLLB 中的零样本对成为可能。
- **模型大小。** NLLB-200 蒸馏 600M 适合笔记本电脑。NLLB-200 3.3B 是发布的生产默认。54.5B 是研究上限。
- **解码。** 通用内容使用束宽 4-5。长度惩罚以避免输出过短。需要术语一致性时使用约束解码。

## 动手实践

### 步骤 1：预训练 MT 调用

```python
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

model_id = "facebook/nllb-200-distilled-600M"
tok = AutoTokenizer.from_pretrained(model_id, src_lang="eng_Latn")
model = AutoModelForSeq2SeqLM.from_pretrained(model_id)

src = "The cats are running."
inputs = tok(src, return_tensors="pt")

out = model.generate(
    **inputs,
    forced_bos_token_id=tok.convert_tokens_to_ids("fra_Latn"),
    num_beams=5,
    length_penalty=1.0,
    max_new_tokens=64,
)
print(tok.batch_decode(out, skip_special_tokens=True)[0])
```

```text
Les chats courent.
```

这里有三件事很重要。`src_lang` 告诉分词器应用哪种文字和分词方式。`forced_bos_token_id` 告诉解码器生成哪种语言。两者都是 NLLB 特定的技巧；mBART 和 M2M-100 使用它们自己的约定，不可互换。

### 步骤 2：BLEU 和 chrF

BLEU 衡量输出和参考之间的 n-gram 重叠。四个参考 n-gram 大小（1-4），精度的几何平均值，过短输出的简洁性惩罚。分数在 [0, 100] 中。常用。解释令人沮丧：30 BLEU 是"可用"；40 是"良好"；50 是"卓越"；低于 1 BLEU 的差异是噪声。

chrF 衡量字符级 F-score。对形态丰富的语言更敏感，BLEU 在这些语言上低估匹配。通常与 BLEU 一起报告。

```python
import sacrebleu

hypotheses = ["Les chats courent."]
references = [["Les chats courent."]]

bleu = sacrebleu.corpus_bleu(hypotheses, references)
chrf = sacrebleu.corpus_chrf(hypotheses, references)
print(f"BLEU: {bleu.score:.1f}  chrF: {chrf.score:.1f}")
```

始终使用 `sacrebleu`。它标准化分词，使分数在论文间可比。自己编写 BLEU 计算是产生误导性基准的方式。

### 三层评估层次结构（2026）

现代 MT 评估使用三个互补的指标族。至少使用两个。

- **启发式**（BLEU、chrF）。快速、基于参考、可解释、对改写不敏感。用于遗留比较和回归检测。
- **学习型**（COMET、BLEURT、BERTScore）。在人类判断上训练的神经模型；比较翻译与源和参考的语义相似性。COMET 与 2023 年以来的 MT 研究关联最高，是 2026 年质量优先的生产默认。
- **LLM 作为评判**（无参考）。提示大模型根据流畅性、充分性、语气、文化适当性评分。GPT-4 作为评判在评分标准设计良好时与人类一致约 80%。用于没有参考的开放式内容。

2026 年的实用技术栈：`sacrebleu` 用于 BLEU 和 chrF，`unbabel-comet` 用于 COMET，以及提示的 LLM 作为最终面向人类的信号。在生产数据上信任每个指标之前，用 50-100 个人工标注示例校准。

无参考指标（COMET-QE、BLEURT-QE、LLM 作为评判）让你无需参考即可评估翻译，这对于参考翻译不存在的长尾语言对很重要。

### 步骤 3：生产中什么会出问题

上述工作管道 80% 的时间能流畅翻译，20% 的时间会静默失败。已知失败模式：

- **幻觉。** 模型发明源中没有的内容。在不熟悉领域词汇中常见。症状：输出流畅但声称源未陈述的事实。缓解：领域术语约束解码、受监管内容的人工审查、监控输出比输入长得多的情况。
- **偏离目标生成。** 模型翻译成错误的语言。NLLB 在稀有语言对上出奇地容易出现此问题。缓解：验证 `forced_bos_token_id`，始终对输出进行语言 ID 模型检查。
- **术语漂移。** "Sign up"在文档 1 中变成"s'inscrire"，在文档 2 中变成"créer un compte"。对于 UI 文本和面向用户的字符串，一致性比原始质量更重要。缓解：词典约束解码或后编辑词典。
- **正式性不匹配。** 法语"tu"与"vous"，日语敬语等级。模型选择训练中更常见的形式。对于面向客户的内容这通常是错误的。缓解：如果模型支持，使用带有正式性 token 的提示前缀，或在纯正式语料库上微调小模型。
- **短输入的长度爆炸。** 非常短的输入句子通常产生过长翻译，因为长度惩罚在约 5 个源 token 以下急剧下降。缓解：与源长度成比例的最大长度硬限制。

### 步骤 4：领域微调

预训练模型是通才。法律、医学或游戏对话翻译通过在领域平行数据上微调可获得显著收益。配方并不特殊：

```python
from transformers import Trainer, TrainingArguments
from datasets import Dataset

pairs = [
    {"src": "The defendant pleaded guilty.", "tgt": "L'accusé a plaidé coupable."},
]

ds = Dataset.from_list(pairs)


def preprocess(ex):
    return tok(
        ex["src"],
        text_target=ex["tgt"],
        truncation=True,
        max_length=128,
        padding="max_length",
    )


ds = ds.map(preprocess, remove_columns=["src", "tgt"])

args = TrainingArguments(output_dir="out", per_device_train_batch_size=4, num_train_epochs=3, learning_rate=3e-5)
Trainer(model=model, args=args, train_dataset=ds).train()
```

几千个高质量平行示例胜过几十万个嘈杂的网络抓取示例。训练数据质量是最大的生产杠杆。

## 实际应用

2026 年的 MT 生产技术栈：

| 用例 | 推荐起点 |
|------|----------|
| 任意到任意，200 种语言 | `facebook/nllb-200-distilled-600M`（笔记本电脑）或 `nllb-200-3.3B`（生产） |
| 以英语为中心，高质量，50 种语言 | `facebook/mbart-large-50-many-to-many-mmt` |
| 短运行，低成本推理，英语-法语/德语/西班牙语 | Helsinki-NLP / Marian 模型 |
| 延迟敏感的浏览器端 | ONNX 量化 Marian（约 50 MB） |
| 最高质量，愿意付费 | GPT-4 / Claude / Gemini 配合翻译提示 |

截至 2026 年，LLM 在多个语言对上现在优于专业 MT 模型，特别是在习语内容和长上下文上。权衡是每 token 成本和延迟。当上下文长度、风格一致性或通过提示进行领域适配比吞吐量更重要时，选择 LLM。

## 交付成果

保存为 `outputs/skill-mt-evaluator.md`：

```markdown
---
name: mt-evaluator
description: 评估机器翻译输出以进行发布。
version: 1.0.0
phase: 5
lesson: 11
tags: [nlp, translation, evaluation]
---

给定源文本和候选翻译，输出：

1. 自动分数估计。你会预期的 BLEU 和 chrF 范围。说明是否有参考。
2. 五点人工可验证检查清单：(a) 内容保留（无幻觉），(b) 正确语言，(c) 语域/正式性匹配，(d) 与词典的术语一致性（如果提供），(e) 无截断或长度爆炸。
3. 一个需要探查的特定领域问题。例如，法律：命名实体和法规引用。医学：药物名称和剂量。UI：占位符变量 `{name}`。
4. 置信度标志。"发布"/"发布并审查"/"不发布"。与步骤 2 中发现的问题严重性挂钩。

拒绝在没有对输出进行语言 ID 检查的情况下发布翻译。拒绝在没有参考的情况下评估，除非用户明确选择无参考评分（COMET-QE、BLEURT-QE）。标记任何超过 1000 token 的内容可能需要分块翻译。
```

## 练习

1. **简单。** 使用 `nllb-200-distilled-600M` 将 5 句英语段落翻译成法语再翻译回英语。测量往返与原文的接近程度。你应该看到语义保留但选词漂移。
2. **中等。** 使用 `fasttext lid.176` 或 `langdetect` 实现翻译输出的语言 ID 检查。集成到 MT 调用中，以便在返回前捕获偏离目标的生成。
3. **困难。** 在你选择的 5000 对领域语料库上微调 `nllb-200-distilled-600M`。测量微调前后保留集上的 BLEU。报告哪些类型的句子改进了，哪些退化了。

## 关键术语

| 术语 | 人们怎么说 | 实际含义 |
|------|------------|----------|
| BLEU | 翻译分数 | 带简洁性惩罚的 N-gram 精度。[0, 100]。 |
| chrF | 字符 F-score | 字符级 F-score。对形态丰富的语言更敏感。 |
| NMT | 神经 MT | 在平行文本上训练的 transformer 编码器-解码器。2017+ 默认。 |
| NLLB | 不落下任何语言 | Meta 的 200 语言 MT 模型系列。 |
| Constrained decoding | 受控输出 | 强制特定 token 或 n-gram 出现/不出现在输出中。 |
| Hallucination | 发明的内容 | 不被源支持的模型输出。 |

## 延伸阅读

- [Costa-jussà et al. (2022). No Language Left Behind: Scaling Human-Centered Machine Translation](https://arxiv.org/abs/2207.04672) — NLLB 论文。
- [Post (2018). A Call for Clarity in Reporting BLEU Scores](https://aclanthology.org/W18-6319/) — 为什么 `sacrebleu` 是报告 BLEU 的唯一正确方式。
- [Popović (2015). chrF: character n-gram F-score for automatic MT evaluation](https://aclanthology.org/W15-3049/) — chrF 论文。
- [Hugging Face MT guide](https://huggingface.co/docs/transformers/tasks/translation) — 实用微调演练。
