"""Batch translation script for Phase 10 lessons."""
import os

SRC_DIR = r"C:\Users\fuhuo\Documents\ai-engineering-from-scratch\phases\10-llms-from-scratch"
DST_DIR = r"C:\Users\fuhuo\Documents\ai-engineering-from-scratch\phases_cn\10-phase"

lessons = [
    "01-tokenizers",
    "02-building-a-tokenizer",
    "03-data-pipelines",
    "04-pre-training-mini-gpt",
    "05-scaling-distributed",
    "06-instruction-tuning-sft",
    "07-rlhf",
    "08-dpo",
    "09-constitutional-ai-self-improvement",
    "10-evaluation",
    "11-quantization",
    "12-inference-optimization",
    "13-building-complete-llm-pipeline",
    "14-open-models-architecture-walkthroughs",
    "15-speculative-decoding-eagle3",
    "16-differential-attention-v2",
    "17-native-sparse-attention",
    "18-multi-token-prediction",
    "19-dualpipe-parallelism",
    "20-deepseek-v3-walkthrough",
    "21-jamba-hybrid-ssm-transformer",
    "22-async-hogwild-inference",
    "25-speculative-decoding",
    "34-gradient-checkpointing",
]

for lesson in lessons:
    src = os.path.join(SRC_DIR, lesson, "docs", "en.md")
    dst = os.path.join(DST_DIR, lesson, "zh.md")
    exists = os.path.exists(src)
    translated = os.path.exists(dst)
    print(f"{lesson}: src={exists}, translated={translated}")
