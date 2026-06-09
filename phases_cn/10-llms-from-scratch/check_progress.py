import os
import re
import json

# This script creates zh.md files by reading en.md and producing a placeholder
# that marks sections for translation. The actual translation must be done
# manually or with an LLM API call.

PHASE_DIR = r"C:\Users\fuhuo\Documents\ai-engineering-from-scratch\phases\10-llms-from-scratch"
OUTPUT_DIR = r"C:\Users\fuhuo\Documents\ai-engineering-from-scratch\phases_cn\10-phase"

courses = [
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

# Report on what we've done and what remains
done = []
remaining = []
for c in courses:
    zh_path = os.path.join(OUTPUT_DIR, c, "zh.md")
    en_path = os.path.join(PHASE_DIR, c, "docs", "en.md")
    if os.path.exists(zh_path):
        done.append(c)
    elif os.path.exists(en_path):
        size = os.path.getsize(en_path)
        remaining.append((c, size))
    else:
        print(f"WARNING: {c} has no en.md")

print(f"Completed: {len(done)}")
for c in done:
    zh_path = os.path.join(OUTPUT_DIR, c, "zh.md")
    print(f"  {c} ({os.path.getsize(zh_path)} bytes)")

print(f"\nRemaining: {len(remaining)}")
for c, size in sorted(remaining, key=lambda x: x[1]):
    print(f"  {c} ({size} bytes)")
