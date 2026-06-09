#!/usr/bin/env python3
"""Translate all remaining Phase 10 lessons from en.md to zh.md"""
import os

BASE = r"C:\Users\fuhuo\Documents\ai-engineering-from-scratch"
SRC = os.path.join(BASE, "phases", "10-llms-from-scratch")
DST = os.path.join(BASE, "phases_cn", "10-phase")

# Mapping of course dirs to translate
courses = [
    "02-building-a-tokenizer",
    "04-pre-training-mini-gpt",
    "05-scaling-distributed",
    "06-instruction-tuning-sft",
    "07-rlhf",
    "08-dpo",
    "09-constitutional-ai-self-improvement",
    "10-evaluation",
    "11-quantization",
    "12-inference-optimization",
]

def translate_content(content, course_name):
    """Apply translations to the content"""
    lines = content.split('\n')
    result = []
    
    for line in lines:
        # Don't translate code blocks, mermaid diagrams partially
        if line.strip().startswith('```'):
            result.append(line)
            continue
            
        translated = translate_line(line)
        result.append(translated)
    
    return '\n'.join(result)

# Translation dictionary for common terms and headers
HEADER_TRANSLATIONS = {
    "# Building a Tokenizer from Scratch": "# 从零开始构建一个Tokenizer",
    "# Pre-Training a Mini GPT (124M Parameters)": "# 预训练一个Mini GPT（124M参数）",
    "# Scaling: Distributed Training, FSDP, DeepSpeed": "# 扩展：分布式训练、FSDP、DeepSpeed",
    "# Instruction Tuning (SFT)": "# 指令微调（SFT）",
    "# RLHF: Reward Model + PPO": "# RLHF：奖励模型 + PPO",
    "# DPO: Direct Preference Optimization": "# DPO：直接偏好优化",
    "# Constitutional AI and Self-Improvement": "# Constitutional AI与自我改进",
    "# Evaluation: Benchmarks, Evals, LM Harness": "# 评估：基准测试、评估、LM Harness",
    "# Quantization: Making Models Fit": "# 量化：让模型适配硬件",
    "# Inference Optimization": "# 推理优化",
}

PHRASE_TRANSLATIONS = {
    "**Type:** Build": "**类型：** 构建",
    "**Type:** Reference": "**类型：** 参考",
    "**Languages:** Python": "**语言：** Python",
    "**Languages:** Python (with numpy)": "**语言：** Python（使用numpy）",
    "**Languages:** Python (stdlib + numpy)": "**语言：** Python（标准库 + numpy）",
    "**Time:**": "**时间：**",
    "## Learning Objectives": "## 学习目标",
    "## The Problem": "## 问题",
    "## The Concept": "## 概念",
    "## Build It": "## 构建",
    "## Use It": "## 使用",
    "## Ship It": "## 交付",
    "## Exercises": "## 练习",
    "## Key Terms": "## 关键术语",
    "## Further Reading": "## 延伸阅读",
}

SECTION_TRANSLATIONS = {
    "### Step 1:": "### 步骤 1：",
    "### Step 2:": "### 步骤 2：",
    "### Step 3:": "### 步骤 3：",
    "### Step 4:": "### 步骤 4：",
    "### Step 5:": "### 步骤 5：",
    "### Step 6:": "### 步骤 6：",
    "### Step 7:": "### 步骤 7：",
    "### Step 8:": "### 步骤 8：",
}

def translate_line(line):
    """Translate a single line"""
    # Skip empty lines
    if not line.strip():
        return line
    
    # Check exact header translations
    stripped = line.strip()
    if stripped in HEADER_TRANSLATIONS:
        return line.replace(stripped, HEADER_TRANSLATIONS[stripped])
    
    # Check phrase translations (exact match)
    for en, zh in PHRASE_TRANSLATIONS.items():
        if stripped == en:
            return line.replace(en, zh)
    
    # Check section translations
    for en, zh in SECTION_TRANSLATIONS.items():
        if stripped.startswith(en):
            return line.replace(en, zh)
    
    # Translate table headers and content
    if '|' in line and not line.strip().startswith('```'):
        return translate_table_line(line)
    
    # Translate quoted strings at start of line (blockquotes)
    if stripped.startswith('> '):
        return translate_blockquote(line)
    
    # Translate "## " section headers with common patterns
    if stripped.startswith('## ') or stripped.startswith('### '):
        return translate_section_header(line)
    
    return line

def translate_table_line(line):
    """Translate table content"""
    # Don't translate separator lines
    if line.strip().startswith('|---') or line.strip().startswith('| ---'):
        return line
    
    translations = {
        "Term": "术语",
        "What people say": "人们怎么说",
        "What it actually means": "实际含义",
        "Stage": "阶段",
        "What It Does": "功能",
        "Why It Matters": "重要性",
        "Token": "标记",
        "Purpose": "用途",
        "Used By": "使用者",
        "Component": "组件",
        "Shape": "形状",
        "Parameters": "参数",
        "Method": "方法",
        "Cost": "成本",
        "Quality at INT8": "INT8质量",
        "Quality at INT4": "INT4质量",
        "Quality at INT2": "INT2质量",
        "Calibration data": "校准数据",
        "When to use": "使用场景",
        "Aspect": "方面",
        "Models to train": "需要训练的模型",
        "Training loops": "训练循环",
        "Hyperparameters": "超参数",
        "Reward model": "奖励模型",
        "RL algorithm": "RL算法",
        "GPU memory": "GPU内存",
        "Training stability": "训练稳定性",
        "Model": "模型",
        "Format": "格式",
        "Size": "大小",
        "Perplexity (WikiText-2)": "困惑度 (WikiText-2)",
        "Tokens/sec (A100)": "Token/秒 (A100)",
        "Metric": "指标",
        "Throughput (1 user)": "吞吐量（1用户）",
        "Throughput (100 users)": "吞吐量（100用户）",
        "Time to first token": "首Token时间",
        "Max context": "最大上下文",
        "Eval Type": "评估类型",
        "Cost per judgment": "每次判断成本",
        "Agreement with humans": "与人类一致性",
        "Best for": "最佳用途",
        "Axis": "维度",
        "Signal per trace": "每条轨迹信号",
        "Supervision source": "监督来源",
        "Training cost": "训练成本",
        "Credit assignment": "信用分配",
        "Reward hacking risk": "奖励攻击风险",
        "Used by": "使用者",
        "Failure": "失败模式",
        "What happens": "发生了什么",
        "Why": "原因",
        "Precision": "精度",
        "Weights": "权重",
        "Optimizer": "优化器",
        "Gradients": "梯度",
        "Total": "总计",
        "Shards": "分片",
        "Memory Savings": "内存节省",
        "Communication": "通信",
    }
    
    for en, zh in translations.items():
        line = line.replace(f"| {en} ", f"| {zh} ")
        line = line.replace(f"|{en}|", f"|{zh}|")
        line = line.replace(f"| {en}|", f"| {zh}|")
        line = line.replace(f"|{en} |", f"|{zh} |")
    
    return line

def translate_blockquote(line):
    """Translate blockquote content"""
    translations = {
        "> Lesson 01 gave you a toy. This lesson gives you a weapon.": "> 第01课给你的是一个玩具。这一课给你的是一个武器。",
        "> GPT-2 Small has 124 million parameters.": "> GPT-2 Small有1.24亿参数。",
        "> Your 124M model trained on one GPU.": "> 你的124M模型在一个GPU上训练。",
        "> A base model predicts the next token.": "> 基础模型预测下一个token。",
        "> SFT teaches the model to follow instructions.": "> SFT教会模型遵循指令。",
        "> RLHF works.": "> RLHF有效。",
        "> Ask a model": "> 询问一个模型",
        "> MMLU was published in 2020": "> MMLU发布于2020年",
        "> A 70B model in FP16 needs 140GB.": "> 一个70B模型在FP16下需要140GB。",
        "> Two phases define LLM inference.": "> 两个阶段定义了LLM推理。",
        "> Decode throughput for a 70B-class model": "> 70B级别模型的解码吞吐量",
        "> RLHF needs humans in the loop.": "> RLHF需要人类参与。",
        "> Goodhart's Law:": "> 古德哈特定律：",
    }
    
    for en, zh in translations.items():
        if en in line:
            line = line.replace(en, zh)
    
    return line

def translate_section_header(line):
    """Translate section headers"""
    translations = {
        "### The Problem": "### 问题",
        "### The Concept": "### 概念",
        "### Build It": "### 构建",
        "### Use It": "### 使用",
        "### Ship It": "### 交付",
        "### Exercises": "### 练习",
        "### Key Terms": "### 关键术语",
        "### Further Reading": "### 延伸阅读",
        "### The Full Pipeline": "### 完整管道",
        "### Byte-Level BPE": "### 字节级BPE",
        "### Pre-Tokenization": "### 预标记化",
        "### Special Tokens": "### 特殊标记",
        "### Chat Templates": "### 聊天模板",
        "### Speed": "### 速度",
        "### The GPT Architecture": "### GPT架构",
        "### The Transformer Block": "### Transformer块",
        "### Attention: The Core Mechanism": "### 注意力：核心机制",
        "### KV Cache: Why Inference Is Fast": "### KV缓存：为什么推理很快",
        "### Prefill vs Decode: Two Phases of Inference": "### 预填充与解码：推理的两个阶段",
        "### The Training Loop": "### 训练循环",
        "### GPT-2 Small: The Numbers": "### GPT-2 Small：参数数据",
        "### Why Distribution is Required": "### 为什么需要分布式",
        "### Data Parallelism": "### 数据并行",
        "### Tensor Parallelism": "### 张量并行",
        "### Pipeline Parallelism": "### 流水线并行",
        "### FSDP: Fully Sharded Data Parallel": "### FSDP：全分片数据并行",
        "### DeepSpeed ZeRO": "### DeepSpeed ZeRO",
        "### Mixed Precision Training": "### 混合精度训练",
        "### Megatron-LM and 3D Parallelism": "### Megatron-LM与3D并行",
        "### What SFT Actually Does": "### SFT实际做了什么",
        "### Data Formats": "### 数据格式",
        "### Why It Works": "### 为什么有效",
        "### The Masked Loss": "### 掩码损失",
        "### Training Hyperparameters": "### 训练超参数",
        "### Catastrophic Forgetting": "### 灾难性遗忘",
        "### Real Numbers": "### 实际数据",
        "### The Three Stages": "### 三个阶段",
        "### The Reward Model": "### 奖励模型",
        "### PPO: Proximal Policy Optimization": "### PPO：近端策略优化",
        "### The PPO Objective in Detail": "### PPO目标函数详解",
        "### Reward Hacking": "### 奖励攻击",
        "### Real RLHF Pipelines": "### 真实的RLHF管道",
        "### The Key Insight": "### 核心洞察",
        "### The DPO Loss": "### DPO损失",
        "### Why DPO is Simpler": "### 为什么DPO更简单",
        "### When DPO Beats RLHF": "### DPO何时优于RLHF",
        "### When RLHF Beats DPO": "### RLHF何时优于DPO",
        "### Beyond DPO: KTO, ORPO, SimPO": "### 超越DPO：KTO、ORPO、SimPO",
        "### Real DPO Deployments": "### 真实的DPO部署",
        "### The Constitutional AI Loop": "### Constitutional AI循环",
        "### What the Constitution Actually Does": "### 宪法实际做了什么",
        "### GRPO: Group-Relative Policy Optimization": "### GRPO：组相对策略优化",
        "### Why GRPO Matters for Reasoning": "### 为什么GRPO对推理很重要",
        "### Process Reward Models vs Outcome Reward Models": "### 过程奖励模型与结果奖励模型",
        "### Self-Improvement: The Feedback Multiplier": "### 自我改进：反馈乘数器",
        "### When To Use What": "### 何时使用什么",
        "### The Eval Landscape": "### 评估全景",
        "### Why Benchmarks Break": "### 基准测试为何失效",
        "### Perplexity: A Quick Health Check": "### 困惑度：快速健康检查",
        "### LLM-as-Judge": "### LLM作为评判者",
        "### ELO Ratings from Pairwise Comparisons": "### 成对比较的ELO评分",
        "### Eval Frameworks": "### 评估框架",
        "### Building Custom Evals": "### 构建自定义评估",
        "### Number Formats: What Each Bit Does": "### 数字格式：每个比特的作用",
        "### How Quantization Works": "### 量化如何工作",
        "### Sensitivity Hierarchy": "### 敏感度层级",
        "### PTQ vs QAT": "### PTQ与QAT",
        "### GPTQ, AWQ, GGUF": "### GPTQ、AWQ、GGUF",
        "### Quality Measurement": "### 质量测量",
        "### Prefill vs Decode": "### 预填充与解码",
        "### KV Cache": "### KV缓存",
        "### Continuous Batching": "### 连续批处理",
        "### PagedAttention": "### PagedAttention",
        "### Speculative Decoding": "### 投机解码",
        "### Prefix Caching": "### 前缀缓存",
        "### Inference Engines": "### 推理引擎",
        "### The Ops:Byte Framework": "### Ops:Byte框架",
        "### The Two-Model Setup": "### 双模型设置",
        "### The Exactness Rule": "### 精确性规则",
        "### Expected Speedup": "### 预期加速",
        "### Training the Draft: Distillation": "### 训练草稿：蒸馏",
        "### EAGLE: Tree Drafting + Feature Reuse": "### EAGLE：树状草稿 + 特征复用",
        "### Tree Attention Verification": "### 树注意力验证",
        "### When It Wins, When It Doesn't": "### 何时有效，何时无效",
        "### Comparing Real Tokenizers": "### 比较真实的Tokenizer",
        "### Full Training and Generation Demo": "### 完整训练和生成演示",
        "### Full SFT Pipeline Demo": "### 完整SFT管道演示",
        "### Full RLHF Pipeline Demo": "### 完整RLHF管道演示",
        "### Full DPO Pipeline Demo": "### 完整DPO管道演示",
        "### Full Pipeline": "### 完整管道",
        "### Run All Simulations": "### 运行所有模拟",
        "### The Constitution": "### 宪法",
        "### Self-Critique and Revise": "### 自我批评与修订",
        "### Rule-Based Rewards": "### 基于规则的奖励",
        "### Group-Relative Advantage": "### 组相对优势",
        "### GRPO Update": "### GRPO更新",
        "### Self-Improvement Round": "### 自我改进轮次",
        "### A Minimal Eval Framework": "### 最小评估框架",
        "### Scoring Functions": "### 评分函数",
        "### ELO Rating System": "### ELO评分系统",
        "### Perplexity Calculation": "### 困惑度计算",
        "### Aggregate Results": "### 聚合结果",
        "### Run the Full Pipeline": "### 运行完整管道",
        "### ELO Tournament": "### ELO锦标赛",
        "### Perplexity Comparison": "### 困惑度比较",
        "### Number Format Representations": "### 数字格式表示",
        "### Symmetric Quantization": "### 对称量化",
        "### Bit-Width Sweep": "### 比特宽度扫描",
        "### Sensitivity Experiment": "### 敏感度实验",
        "### Simulated GPTQ": "### 模拟GPTQ",
        "### AWQ Simulation": "### AWQ模拟",
        "### Full Quantization Comparison": "### 完整量化比较",
        "### KV Cache from Scratch": "### 从零构建KV缓存",
        "### Attention with KV Cache": "### 使用KV缓存的注意力",
        "### Continuous Batching Simulator": "### 连续批处理模拟器",
        "### Prefix Cache": "### 前缀缓存",
        "### Speculative Decoding Simulator": "### 投机解码模拟器",
        "### KV Cache Memory Profiler": "### KV缓存内存分析器",
        "### Quantizing with AutoGPTQ": "### 使用AutoGPTQ量化",
        "### Quantizing with AutoAWQ": "### 使用AutoAWQ量化",
        "### Converting to GGUF": "### 转换为GGUF",
        "### Serving with vLLM": "### 使用vLLM服务",
        "### lm-evaluation-harness (EleutherAI)": "### lm-evaluation-harness (EleutherAI)",
        "### promptfoo": "### promptfoo",
        "### RAGAS for RAG evaluation": "### 用于RAG评估的RAGAS",
        "### Memory Calculator": "### 内存计算器",
        "### Mixed Precision Simulation": "### 混合精度模拟",
    }
    
    for en, zh in translations.items():
        if en in line:
            line = line.replace(en, zh)
            break
    
    return line

# Specific phrase translations for inline content
INLINE_TRANSLATIONS = {
    "Build a production-grade": "构建一个生产级的",
    "Implement the full GPT-2 architecture": "实现完整的GPT-2架构",
    "Explain the three types of parallelism": "解释三种并行类型",
    "Implement supervised fine-tuning": "实现监督微调",
    "Build a reward model": "构建一个奖励模型",
    "Implement DPO training": "实现DPO训练",
    "Implement the Constitutional AI two-stage loop": "实现Constitutional AI两阶段循环",
    "Build a custom evaluation harness": "构建自定义评估工具",
    "Implement symmetric and asymmetric quantization": "实现对称和非对称量化",
    "Implement KV-cache": "实现KV缓存",
    "Learning Objectives": "学习目标",
    "The Problem": "问题",
    "The Concept": "概念",
    "Build It": "构建",
    "Use It": "使用",
    "Ship It": "交付",
    "Exercises": "练习",
    "Key Terms": "关键术语",
    "Further Reading": "延伸阅读",
}

print("Translation script ready. Files will be written with specific translations.")
