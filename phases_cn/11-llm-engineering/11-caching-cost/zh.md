# 缓存、速率限制和成本优化

> 大多数AI初创公司不是死于糟糕的模型。它们死于糟糕的单位经济学。单个GPT-4o调用成本不到一美分。一万名用户每天进行十次调用，仅输入token就需要$250——在你收取一分钱之前。存活下来的公司是那些将每次API调用视为财务交易而不是函数调用的公司。

**类型：** 实践
**语言：** Python
**先决条件：** 第11阶段第09课（函数调用）
**时间：** ~45分钟
**相关课程：** 第11阶段·15（提示缓存）——本课程涵盖应用层缓存（语义缓存、精确哈希缓存、模型路由）。第15课涵盖提供商层提示缓存（Anthropic cache_control、OpenAI自动、Gemini CachedContent）。结合两者可实现50-95%的成本降低。

## 学习目标

- 实现语义缓存，从缓存提供重复或相似查询，而不是进行新的API调用
- 计算跨提供商的每次请求成本，并实现token感知的速率限制和预算警报
- 构建成本优化层，包括提示压缩、模型路由（昂贵vs便宜）和响应缓存
- 设计分层缓存策略，使用精确匹配、语义相似性和前缀缓存处理不同查询类型

## 问题

你构建了一个RAG聊天机器人。它运行得很好。用户喜欢它。

然后账单来了。

GPT-5每百万输入token成本$5，每百万输出token成本$15。Claude Opus 4.7每百万输入$15/输出$75。Gemini 3 Pro每百万输入$1.25/输出$5。GPT-5-mini是$0.25/$2。下面的价格仅供参考；请始终检查提供商的当前定价页面。

这是杀死初创公司的数学：

- 10,000日活跃用户
- 每个用户每天10次查询
- 每次查询1,000个输入token（系统提示+上下文+用户消息）
- 每个响应500个输出token

**每日输入成本：** 10,000 x 10 x 1,000 / 1,000,000 x $2.50 = **$250/天**
**每日输出成本：** 10,000 x 10 x 500 / 1,000,000 x $10.00 = **$500/天**
**每月总计：** **$22,500/月**

这仅仅是LLM。加上嵌入、向量数据库托管、基础设施。你的聊天机器人每月将花费$30,000。

残酷的部分：40-60%的查询是近乎重复的。用户用稍微不同的词语问同样的问题。你的系统提示——在每个请求中相同——每次都被计费。RAG检索的上下文文档在询问相同主题的用户之间重复。

你正在为冗余计算支付全价。

## 概念

### LLM调用的成本剖析

每次API调用都有五个成本组件。

```mermaid
graph LR
    A[用户查询] --> B[系统提示<br/>500-2000 tokens]
    A --> C[检索的上下文<br/>500-4000 tokens]
    A --> D[用户消息<br/>50-500 tokens]
    B --> E[输入成本<br/>$2.50/1M tokens]
    C --> E
    D --> E
    E --> F[模型处理]
    F --> G[输出成本<br/>$10.00/1M tokens]
```

系统提示是沉默的杀手。每个请求发送的1,500 token系统提示仅此前缀就要花费$3.75/百万请求。每天100K请求，那就是$375/天——$11,250/月——用于永不更改的文本。

### 提供商缓存：内置折扣

三大主要提供商在2026年都提供提供商侧提示缓存，但机制不同。深入探讨请参见第11阶段·15。

| 提供商 | 机制 | 折扣 | 最低要求 | 缓存持续时间 |
|----------|-----------|----------|---------|----------------|
| Anthropic | 显式cache_control标记 | 缓存命中90%折扣（写入支付25%溢价） | 1,024 tokens（Sonnet/Opus），2,048（Haiku） | 默认5分钟；扩展1小时（2x写入溢价） |
| OpenAI | 自动前缀匹配 | 缓存命中50%折扣 | 1,024 tokens | 尽力而为，最长1小时 |
| Google Gemini | 显式CachedContent API | 约75%折扣（加存储） | 4,096（Flash）/32,768（Pro） | 用户可配置TTL |

**Anthropic的方法**是显式的。你用`cache_control: {"type": "ephemeral"}`标记提示的各个部分。第一个请求支付25%的写入溢价。具有相同前缀的后续请求获得90%折扣。通常花费$0.005的2,000 token系统提示在缓存命中时花费$0.000625。在100K请求上，每天节省$437.50。

**OpenAI的方法**是自动的。任何匹配先前请求的提示前缀都获得50%折扣。不需要标记。权衡：折扣较少，控制较少，但零实现工作量。

### 语义缓存：你的自定义层

提供商缓存仅适用于相同前缀。语义缓存处理更难的情况：具有相同含义的不同查询。

"退货政策是什么？"和"我如何退货？"是不同的字符串但意图相同。语义缓存嵌入两个查询，计算余弦相似性，如果相似性超过阈值（通常为0.92-0.95），则返回缓存的响应。

```mermaid
flowchart TD
    A[用户查询] --> B[嵌入查询]
    B --> C{缓存中有<br/>相似查询？}
    C -->|相似度>0.95| D[返回缓存响应]
    C -->|相似度<0.95| E[调用LLM API]
    E --> F[缓存响应<br/>及嵌入]
    F --> G[返回响应]
    D --> G
```

嵌入成本可以忽略不计。OpenAI的text-embedding-3-small每百万token成本$0.02。与完整的LLM调用相比，检查缓存几乎不花钱。

### 精确缓存：哈希匹配

对于确定性调用（temperature=0，相同模型，相同提示），精确缓存更简单、更快。哈希完整提示，检查缓存，如果找到则返回。

这完美适用于：
- 系统提示+固定上下文+相同的用户查询
- 具有相同工具定义的函数调用
- 同一文档被多次处理的批处理

### 速率限制：保护你的预算

速率限制不仅仅是关于公平。这是关于生存。

**令牌桶算法：**每个用户获得一个N令牌的桶，以每秒R的速率重新填充。请求消耗桶中的令牌。如果桶为空，请求被拒绝。这允许突发（一次使用整个桶）同时强制执行平均速率。

**每用户配额：**按用户层级设置每日/每月令牌限制。

| 层级 | 每日令牌限制 | 最大请求/分钟 | 模型访问 |
|------|------------------|------------------|-------------|
| 免费 | 50,000 | 10 | 仅GPT-4o-mini |
| 专业 | 500,000 | 60 | GPT-4o、Claude Sonnet |
| 企业 | 5,000,000 | 300 | 所有模型 |

### 模型路由：合适的模型做合适的工作

不是每个查询都需要GPT-4o。

"商店几点关门？"不需要$10/百万输出的模型。$0.60/百万输出的GPT-4o-mini就能完美处理。$1.25/百万输出的Claude Haiku也能处理。简单的分类器将廉价查询路由到廉价模型，复杂查询路由到昂贵模型。

```mermaid
flowchart TD
    A[用户查询] --> B[复杂性分类器]
    B -->|简单：查找、FAQ| C[GPT-4o-mini<br/>$0.15/$0.60 每1M]
    B -->|中等：分析、摘要| D[Claude Sonnet<br/>$3.00/$15.00 每1M]
    B -->|复杂：推理、代码| E[GPT-4o / Claude Opus<br/>$2.50/$10.00+]
```

良好调优的路由器仅在模型成本上就节省40-70%。

### 成本跟踪：知道钱花在哪里

你无法优化你不衡量的东西。记录每次API调用：

- 时间戳
- 模型名称
- 输入token
- 输出token
- 延迟（ms）
- 计算成本（$）
- 用户ID
- 缓存命中/未命中
- 请求类别

这些数据显示哪些功能昂贵，哪些用户是重度消费者，以及缓存影响最大的地方。

### 批处理：批量折扣

OpenAI的Batch API以50%折扣异步处理请求。你提交最多50,000个请求的批次，结果在24小时内返回。

将批处理用于：
- 夜间文档处理
- 批量分类
- 评估运行
- 数据丰富管道

不适用于：实时面向用户的查询（延迟很重要）。

### 预算警报和断路器

断路器在达到限制时停止支出。没有它，错误或滥用可以在几小时内耗尽你的月度预算。

设置三个阈值：
1. **警告**（预算的70%）：发送警报
2. **节流**（预算的85%）：仅切换到更便宜的模型
3. **停止**（预算的95%）：拒绝新请求，仅返回缓存的响应

### 优化栈

按顺序应用这些技术。每一层都在前几层的基础上复合。

| 层 | 技术 | 典型节省 | 实施工作 |
|-------|-----------|----------------|----------------------|
| 1 | 提供商提示缓存 | 30-50% | 低（添加缓存标记） |
| 2 | 精确缓存 | 10-20% | 低（哈希+字典） |
| 3 | 语义缓存 | 15-30% | 中（嵌入+相似性） |
| 4 | 模型路由 | 40-70% | 中（分类器） |
| 5 | 速率限制 | 预算保护 | 低（令牌桶） |
| 6 | 提示压缩 | 10-30% | 中（重写提示） |
| 7 | 批处理 | 合格请求50% | 低（批处理API） |

应用1-5层的RAG应用通常将成本从$22,500/月降低到$4,000-6,000/月。这是燃烧跑道和建立业务之间的区别。

### 真实节省：前后对比

这是一个服务10,000 DAU的RAG聊天机器人的实际细分。

| 指标 | 优化前 | 优化后 | 节省 |
|--------|--------------------|--------------------|---------|
| 每月LLM成本 | $22,500 | $5,200 | 77% |
| 每次查询平均成本 | $0.0075 | $0.0017 | 77% |
| 缓存命中率 | 0% | 52% | -- |
| 路由到mini的查询 | 0% | 65% | -- |
| P95延迟 | 2,800ms | 900ms（缓存命中：50ms） | 68% |
| 每月嵌入成本 | $0 | $180 | （新成本） |
| 每月总成本 | $22,500 | $5,380 | 76% |

语义缓存的嵌入成本（$180/月）在缓存命中的第一小时内就收回了。

## 实践

### 步骤1：成本计算器

构建一个知道主要模型当前定价的token成本计算器。

```python
import hashlib
import time
import json
import math
from dataclasses import dataclass, field


MODEL_PRICING = {
    "gpt-4o": {"input": 2.50, "output": 10.00, "cached_input": 1.25},
    "gpt-4o-mini": {"input": 0.15, "output": 0.60, "cached_input": 0.075},
    "gpt-4.1": {"input": 2.00, "output": 8.00, "cached_input": 0.50},
    "gpt-4.1-mini": {"input": 0.40, "output": 1.60, "cached_input": 0.10},
    "gpt-4.1-nano": {"input": 0.10, "output": 0.40, "cached_input": 0.025},
    "o3": {"input": 2.00, "output": 8.00, "cached_input": 0.50},
    "o3-mini": {"input": 1.10, "output": 4.40, "cached_input": 0.55},
    "o4-mini": {"input": 1.10, "output": 4.40, "cached_input": 0.275},
    "claude-opus-4": {"input": 15.00, "output": 75.00, "cached_input": 1.50},
    "claude-sonnet-4": {"input": 3.00, "output": 15.00, "cached_input": 0.30},
    "claude-haiku-3.5": {"input": 0.80, "output": 4.00, "cached_input": 0.08},
    "gemini-2.5-pro": {"input": 1.25, "output": 10.00, "cached_input": 0.3125},
    "gemini-2.5-flash": {"input": 0.15, "output": 0.60, "cached_input": 0.0375},
}


def calculate_cost(model, input_tokens, output_tokens, cached_input_tokens=0):
    if model not in MODEL_PRICING:
        return {"error": f"未知模型：{model}"}
    pricing = MODEL_PRICING[model]
    non_cached = input_tokens - cached_input_tokens
    input_cost = (non_cached / 1_000_000) * pricing["input"]
    cached_cost = (cached_input_tokens / 1_000_000) * pricing["cached_input"]
    output_cost = (output_tokens / 1_000_000) * pricing["output"]
    total = input_cost + cached_cost + output_cost
    return {
        "model": model,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cached_input_tokens": cached_input_tokens,
        "input_cost": round(input_cost, 6),
        "cached_input_cost": round(cached_cost, 6),
        "output_cost": round(output_cost, 6),
        "total_cost": round(total, 6),
    }
```

### 步骤2：精确缓存

哈希完整提示，为相同请求返回缓存的响应。

```python
class ExactCache:
    def __init__(self, max_size=1000, ttl_seconds=3600):
        self.cache = {}
        self.max_size = max_size
        self.ttl = ttl_seconds
        self.hits = 0
        self.misses = 0

    def _hash(self, model, messages, temperature):
        key_data = json.dumps({"model": model, "messages": messages, "temperature": temperature}, sort_keys=True)
        return hashlib.sha256(key_data.encode()).hexdigest()

    def get(self, model, messages, temperature=0.0):
        if temperature > 0:
            self.misses += 1
            return None
        key = self._hash(model, messages, temperature)
        if key in self.cache:
            entry = self.cache[key]
            if time.time() - entry["timestamp"] < self.ttl:
                self.hits += 1
                entry["access_count"] += 1
                return entry["response"]
            del self.cache[key]
        self.misses += 1
        return None

    def put(self, model, messages, temperature, response):
        if temperature > 0:
            return
        if len(self.cache) >= self.max_size:
            oldest_key = min(self.cache, key=lambda k: self.cache[k]["timestamp"])
            del self.cache[oldest_key]
        key = self._hash(model, messages, temperature)
        self.cache[key] = {
            "response": response,
            "timestamp": time.time(),
            "access_count": 1,
        }

    def stats(self):
        total = self.hits + self.misses
        return {
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": round(self.hits / total, 4) if total > 0 else 0,
            "cache_size": len(self.cache),
        }
```

### 步骤3：语义缓存

嵌入查询，当相似性超过阈值时返回缓存的响应。

```python
def simple_embed(text):
    words = text.lower().split()
    vocab = {}
    for w in words:
        vocab[w] = vocab.get(w, 0) + 1
    norm = math.sqrt(sum(v * v for v in vocab.values()))
    if norm == 0:
        return {}
    return {k: v / norm for k, v in vocab.items()}


def cosine_similarity(a, b):
    if not a or not b:
        return 0.0
    all_keys = set(a) | set(b)
    dot = sum(a.get(k, 0) * b.get(k, 0) for k in all_keys)
    return dot


class SemanticCache:
    def __init__(self, similarity_threshold=0.85, max_size=500, ttl_seconds=3600):
        self.entries = []
        self.threshold = similarity_threshold
        self.max_size = max_size
        self.ttl = ttl_seconds
        self.hits = 0
        self.misses = 0

    def get(self, query):
        query_embedding = simple_embed(query)
        now = time.time()
        best_match = None
        best_sim = 0.0
        for entry in self.entries:
            if now - entry["timestamp"] > self.ttl:
                continue
            sim = cosine_similarity(query_embedding, entry["embedding"])
            if sim > best_sim:
                best_sim = sim
                best_match = entry
        if best_match and best_sim >= self.threshold:
            self.hits += 1
            best_match["access_count"] += 1
            return {"response": best_match["response"], "similarity": round(best_sim, 4), "original_query": best_match["query"]}
        self.misses += 1
        return None

    def put(self, query, response):
        if len(self.entries) >= self.max_size:
            self.entries.sort(key=lambda e: e["timestamp"])
            self.entries.pop(0)
        self.entries.append({
            "query": query,
            "embedding": simple_embed(query),
            "response": response,
            "timestamp": time.time(),
            "access_count": 1,
        })

    def stats(self):
        total = self.hits + self.misses
        return {
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": round(self.hits / total, 4) if total > 0 else 0,
            "cache_size": len(self.entries),
        }
```

### 步骤4：速率限制器

具有每用户配额的令牌桶速率限制器。

```python
class TokenBucketRateLimiter:
    def __init__(self):
        self.buckets = {}
        self.tiers = {
            "free": {"capacity": 50_000, "refill_rate": 500, "max_requests_per_min": 10},
            "pro": {"capacity": 500_000, "refill_rate": 5_000, "max_requests_per_min": 60},
            "enterprise": {"capacity": 5_000_000, "refill_rate": 50_000, "max_requests_per_min": 300},
        }

    def _get_bucket(self, user_id, tier="free"):
        if user_id not in self.buckets:
            tier_config = self.tiers.get(tier, self.tiers["free"])
            self.buckets[user_id] = {
                "tokens": tier_config["capacity"],
                "capacity": tier_config["capacity"],
                "refill_rate": tier_config["refill_rate"],
                "last_refill": time.time(),
                "request_timestamps": [],
                "max_rpm": tier_config["max_requests_per_min"],
                "tier": tier,
                "total_tokens_used": 0,
            }
        return self.buckets[user_id]

    def _refill(self, bucket):
        now = time.time()
        elapsed = now - bucket["last_refill"]
        refill = int(elapsed * bucket["refill_rate"])
        if refill > 0:
            bucket["tokens"] = min(bucket["capacity"], bucket["tokens"] + refill)
            bucket["last_refill"] = now

    def check(self, user_id, tokens_needed, tier="free"):
        bucket = self._get_bucket(user_id, tier)
        self._refill(bucket)
        now = time.time()
        bucket["request_timestamps"] = [t for t in bucket["request_timestamps"] if now - t < 60]
        if len(bucket["request_timestamps"]) >= bucket["max_rpm"]:
            return {"allowed": False, "reason": "rate_limit", "retry_after_seconds": 60 - (now - bucket["request_timestamps"][0])}
        if bucket["tokens"] < tokens_needed:
            deficit = tokens_needed - bucket["tokens"]
            wait = deficit / bucket["refill_rate"]
            return {"allowed": False, "reason": "token_limit", "tokens_available": bucket["tokens"], "retry_after_seconds": round(wait, 1)}
        return {"allowed": True, "tokens_available": bucket["tokens"]}

    def consume(self, user_id, tokens_used, tier="free"):
        bucket = self._get_bucket(user_id, tier)
        bucket["tokens"] -= tokens_used
        bucket["request_timestamps"].append(time.time())
        bucket["total_tokens_used"] += tokens_used

    def get_usage(self, user_id):
        if user_id not in self.buckets:
            return {"error": "未找到用户"}
        b = self.buckets[user_id]
        return {
            "user_id": user_id,
            "tier": b["tier"],
            "tokens_remaining": b["tokens"],
            "capacity": b["capacity"],
            "total_tokens_used": b["total_tokens_used"],
            "utilization": round(b["total_tokens_used"] / b["capacity"], 4) if b["capacity"] else 0,
        }
```

### 步骤5：成本跟踪器

记录每次调用并计算累计总额。

```python
class CostTracker:
    def __init__(self, monthly_budget=1000.0):
        self.logs = []
        self.monthly_budget = monthly_budget
        self.alerts = []

    def log_call(self, model, input_tokens, output_tokens, cached_input_tokens=0, latency_ms=0, user_id="anonymous", cache_status="miss"):
        cost = calculate_cost(model, input_tokens, output_tokens, cached_input_tokens)
        entry = {
            "timestamp": time.time(),
            "model": model,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cached_input_tokens": cached_input_tokens,
            "latency_ms": latency_ms,
            "cost": cost["total_cost"],
            "user_id": user_id,
            "cache_status": cache_status,
        }
        self.logs.append(entry)
        self._check_budget()
        return entry

    def _check_budget(self):
        total = self.total_cost()
        pct = total / self.monthly_budget if self.monthly_budget > 0 else 0
        if pct >= 0.95 and not any(a["level"] == "stop" for a in self.alerts):
            self.alerts.append({"level": "stop", "message": f"预算消耗95%：${total:.2f}/${self.monthly_budget:.2f}", "timestamp": time.time()})
        elif pct >= 0.85 and not any(a["level"] == "throttle" for a in self.alerts):
            self.alerts.append({"level": "throttle", "message": f"预算消耗85%：${total:.2f}/${self.monthly_budget:.2f}", "timestamp": time.time()})
        elif pct >= 0.70 and not any(a["level"] == "warning" for a in self.alerts):
            self.alerts.append({"level": "warning", "message": f"预算消耗70%：${total:.2f}/${self.monthly_budget:.2f}", "timestamp": time.time()})

    def total_cost(self):
        return round(sum(e["cost"] for e in self.logs), 6)

    def cost_by_model(self):
        by_model = {}
        for e in self.logs:
            m = e["model"]
            if m not in by_model:
                by_model[m] = {"calls": 0, "cost": 0, "input_tokens": 0, "output_tokens": 0}
            by_model[m]["calls"] += 1
            by_model[m]["cost"] = round(by_model[m]["cost"] + e["cost"], 6)
            by_model[m]["input_tokens"] += e["input_tokens"]
            by_model[m]["output_tokens"] += e["output_tokens"]
        return by_model

    def cache_savings(self):
        cache_hits = [e for e in self.logs if e["cache_status"] == "hit"]
        if not cache_hits:
            return {"saved": 0, "cache_hits": 0}
        saved = 0
        for e in cache_hits:
            full_cost = calculate_cost(e["model"], e["input_tokens"], e["output_tokens"])
            saved += full_cost["total_cost"]
        return {"saved": round(saved, 4), "cache_hits": len(cache_hits)}

    def summary(self):
        if not self.logs:
            return {"total_calls": 0, "total_cost": 0}
        total_latency = sum(e["latency_ms"] for e in self.logs)
        cache_hits = sum(1 for e in self.logs if e["cache_status"] == "hit")
        return {
            "total_calls": len(self.logs),
            "total_cost": self.total_cost(),
            "avg_cost_per_call": round(self.total_cost() / len(self.logs), 6),
            "avg_latency_ms": round(total_latency / len(self.logs), 1),
            "cache_hit_rate": round(cache_hits / len(self.logs), 4),
            "cost_by_model": self.cost_by_model(),
            "cache_savings": self.cache_savings(),
            "budget_remaining": round(self.monthly_budget - self.total_cost(), 2),
            "budget_utilization": round(self.total_cost() / self.monthly_budget, 4) if self.monthly_budget > 0 else 0,
            "alerts": self.alerts,
        }
```

### 步骤6：模型路由器

将查询路由到可以处理它们的最便宜模型。

```python
SIMPLE_KEYWORDS = ["what time", "hours", "address", "phone", "price", "return policy", "hello", "hi", "thanks", "yes", "no"]
COMPLEX_KEYWORDS = ["analyze", "compare", "explain why", "write code", "debug", "architect", "design", "trade-off", "evaluate"]


def classify_complexity(query):
    q = query.lower()
    if len(q.split()) <= 5 or any(kw in q for kw in SIMPLE_KEYWORDS):
        return "simple"
    if any(kw in q for kw in COMPLEX_KEYWORDS):
        return "complex"
    return "medium"


def route_model(query, tier="pro"):
    complexity = classify_complexity(query)
    routing_table = {
        "simple": {"free": "gpt-4.1-nano", "pro": "gpt-4o-mini", "enterprise": "gpt-4o-mini"},
        "medium": {"free": "gpt-4o-mini", "pro": "claude-sonnet-4", "enterprise": "claude-sonnet-4"},
        "complex": {"free": "gpt-4o-mini", "pro": "gpt-4o", "enterprise": "claude-opus-4"},
    }
    model = routing_table[complexity].get(tier, "gpt-4o-mini")
    return {"query": query, "complexity": complexity, "model": model, "tier": tier}
```

### 步骤7：运行演示

```python
def simulate_llm_call(model, query):
    input_tokens = len(query.split()) * 4 + 500
    output_tokens = 150 + (len(query.split()) * 2)
    latency = 200 + (output_tokens * 2)
    return {
        "model": model,
        "response": f"[模拟{model}对以下内容的响应：{query[:50]}...]",
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "latency_ms": latency,
    }


def run_demo():
    print("=" * 60)
    print("  缓存、速率限制和成本优化演示")
    print("=" * 60)

    print("\n--- 模型定价 ---")
    for model, pricing in list(MODEL_PRICING.items())[:6]:
        cost_1k = calculate_cost(model, 1000, 500)
        print(f"  {model}：${cost_1k['total_cost']:.6f} 每1K输入 + 500输出")

    print("\n--- 成本比较：100K请求 ---")
    for model in ["gpt-4o", "gpt-4o-mini", "claude-sonnet-4", "claude-haiku-3.5"]:
        cost = calculate_cost(model, 1000 * 100_000, 500 * 100_000)
        print(f"  {model}：${cost['total_cost']:.2f}")

    print("\n--- Anthropic缓存节省 ---")
    no_cache = calculate_cost("claude-sonnet-4", 2000, 500, 0)
    with_cache = calculate_cost("claude-sonnet-4", 2000, 500, 1500)
    saving = no_cache["total_cost"] - with_cache["total_cost"]
    print(f"  无缓存：${no_cache['total_cost']:.6f}")
    print(f"  有1500个缓存token：${with_cache['total_cost']:.6f}")
    print(f"  每次调用节省：${saving:.6f} ({saving/no_cache['total_cost']*100:.1f}%)")

    exact_cache = ExactCache(max_size=100, ttl_seconds=300)
    semantic_cache = SemanticCache(similarity_threshold=0.75, max_size=100)
    rate_limiter = TokenBucketRateLimiter()
    tracker = CostTracker(monthly_budget=100.0)

    print("\n--- 精确缓存 ---")
    messages_1 = [{"role": "user", "content": "退货政策是什么？"}]
    result = exact_cache.get("gpt-4o-mini", messages_1, 0.0)
    print(f"  首次查找：{'命中' if result else '未命中'}")
    exact_cache.put("gpt-4o-mini", messages_1, 0.0, "您可以在30天内退货。")
    result = exact_cache.get("gpt-4o-mini", messages_1, 0.0)
    print(f"  第二次查找：{'命中' if result else '未命中'} -> {result}")
    result = exact_cache.get("gpt-4o-mini", messages_1, 0.7)
    print(f"  temp=0.7时：{'命中' if result else '未命中（非确定性，跳过缓存）'}")
    print(f"  统计：{exact_cache.stats()}")

    print("\n--- 语义缓存 ---")
    test_queries = [
        ("退货政策是什么？", "商品可在30天内凭收据退货。"),
        ("我如何退货？", None),
        ("你们的营业时间是什么？", "我们周一至周六上午9点至晚上9点营业。"),
        ("商店什么时候开门？", None),
        ("告诉我量子计算", "量子计算机使用量子比特..."),
        ("解释量子力学", None),
    ]
    for query, response in test_queries:
        cached = semantic_cache.get(query)
        if cached:
            print(f"  '{query[:40]}' -> 缓存命中（相似度={cached['similarity']}，原始查询='{cached['original_query'][:40]}')")
        elif response:
            semantic_cache.put(query, response)
            print(f"  '{query[:40]}' -> 未命中（已存储）")
        else:
            print(f"  '{query[:40]}' -> 未命中（无匹配）")
    print(f"  统计：{semantic_cache.stats()}")

    print("\n--- 速率限制 ---")
    for i in range(12):
        check = rate_limiter.check("user_1", 1000, "free")
        if check["allowed"]:
            rate_limiter.consume("user_1", 1000, "free")
        status = "正常" if check["allowed"] else f"阻止（{check['reason']}）"
        if i < 5 or not check["allowed"]:
            print(f"  请求{i+1}：{status}")
    print(f"  使用情况：{rate_limiter.get_usage('user_1')}")

    print("\n--- 模型路由 ---")
    routing_queries = [
        "你们几点关门？",
        "总结这份季度收益报告",
        "分析微服务和单体架构之间的权衡",
        "你好",
        "编写一个带有删除功能的二叉搜索树代码",
    ]
    for q in routing_queries:
        route = route_model(q, "pro")
        print(f"  '{q[:50]}' -> {route['model']}（{route['complexity']}）")

    print("\n--- 完整管道：优化前后对比 ---")
    queries = [
        "退货政策是什么？",
        "我如何退货？",
        "你们的营业时间是什么？",
        "你们什么时候开门？",
        "解释TCP和UDP的区别",
        "比较TCP vs UDP协议",
        "你好",
        "你的电话号码是什么？",
        "编写一个排序列表的Python函数",
        "分析无服务器架构的优缺点",
    ]

    print("\n  [优化前：无缓存，单一模型（gpt-4o）]")
    tracker_before = CostTracker(monthly_budget=1000.0)
    for q in queries:
        result = simulate_llm_call("gpt-4o", q)
        tracker_before.log_call("gpt-4o", result["input_tokens"], result["output_tokens"], latency_ms=result["latency_ms"], cache_status="miss")
    before = tracker_before.summary()
    print(f"  总成本：${before['total_cost']:.6f}")
    print(f"  平均成本/次调用：${before['avg_cost_per_call']:.6f}")
    print(f"  平均延迟：{before['avg_latency_ms']}ms")

    print("\n  [优化后：缓存+路由+速率限制]")
    exact_c = ExactCache()
    semantic_c = SemanticCache(similarity_threshold=0.75)
    tracker_after = CostTracker(monthly_budget=1000.0)

    for q in queries:
        messages = [{"role": "user", "content": q}]
        cached = exact_c.get("gpt-4o", messages, 0.0)
        if cached:
            tracker_after.log_call("gpt-4o-mini", 0, 0, latency_ms=5, cache_status="hit")
            continue
        sem_cached = semantic_c.get(q)
        if sem_cached:
            tracker_after.log_call("gpt-4o-mini", 0, 0, latency_ms=15, cache_status="hit")
            continue
        route = route_model(q)
        result = simulate_llm_call(route["model"], q)
        tracker_after.log_call(route["model"], result["input_tokens"], result["output_tokens"], latency_ms=result["latency_ms"], cache_status="miss")
        exact_c.put(route["model"], messages, 0.0, result["response"])
        semantic_c.put(q, result["response"])

    after = tracker_after.summary()
    print(f"  总成本：${after['total_cost']:.6f}")
    print(f"  平均成本/次调用：${after['avg_cost_per_call']:.6f}")
    print(f"  平均延迟：{after['avg_latency_ms']}ms")
    print(f"  缓存命中率：{after['cache_hit_rate']:.0%}")

    if before["total_cost"] > 0:
        savings_pct = (1 - after["total_cost"] / before["total_cost"]) * 100
        print(f"\n  节省：成本降低{savings_pct:.1f}%")
        print(f"  延迟改进：速度提高{(1 - after['avg_latency_ms'] / before['avg_latency_ms']) * 100:.1f}%")

    print("\n--- 预算警报演示 ---")
    alert_tracker = CostTracker(monthly_budget=0.01)
    for i in range(5):
        alert_tracker.log_call("gpt-4o", 5000, 2000, latency_ms=500)
    print(f"  总支出：${alert_tracker.total_cost():.6f} / ${alert_tracker.monthly_budget}")
    for alert in alert_tracker.alerts:
        print(f"  警报 [{alert['level'].upper()}]：{alert['message']}")

    print("\n--- 按模型细分成本 ---")
    multi_tracker = CostTracker(monthly_budget=500.0)
    for _ in range(50):
        multi_tracker.log_call("gpt-4o-mini", 800, 200, latency_ms=150)
    for _ in range(30):
        multi_tracker.log_call("claude-sonnet-4", 1500, 500, latency_ms=400)
    for _ in range(10):
        multi_tracker.log_call("gpt-4o", 2000, 800, latency_ms=600)
    for _ in range(10):
        multi_tracker.log_call("claude-opus-4", 3000, 1000, latency_ms=1200)
    breakdown = multi_tracker.cost_by_model()
    for model, data in sorted(breakdown.items(), key=lambda x: x[1]["cost"], reverse=True):
        print(f"  {model}：{data['calls']}次调用，${data['cost']:.6f}，{data['input_tokens']:,}输入 / {data['output_tokens']:,}输出")
    print(f"  总计：${multi_tracker.total_cost():.6f}")

    print("\n" + "=" * 60)
    print("  演示完成。")
    print("=" * 60)


if __name__ == "__main__":
    run_demo()
```

## 使用它

### Anthropic提示缓存

```python
# import anthropic
#
# client = anthropic.Anthropic()
#
# response = client.messages.create(
#     model="claude-sonnet-4-20250514",
#     max_tokens=1024,
#     system=[
#         {
#             "type": "text",
#             "text": "你是Acme公司有用的客户支持代理...",
#             "cache_control": {"type": "ephemeral"},
#         }
#     ],
#     messages=[{"role": "user", "content": "退货政策是什么？"}],
# )
#
# print(f"输入token：{response.usage.input_tokens}")
# print(f"缓存创建token：{response.usage.cache_creation_input_tokens}")
# print(f"缓存读取token：{response.usage.cache_read_input_tokens}")
```

第一次调用写入缓存（25%溢价）。具有相同系统提示前缀的每次后续调用从缓存读取（90%折扣）。缓存持续5分钟，并在每次命中时重置计时器。

### OpenAI自动缓存

```python
# from openai import OpenAI
#
# client = OpenAI()
#
# response = client.chat.completions.create(
#     model="gpt-4o",
#     messages=[
#         {"role": "system", "content": "你是一个有用的客户支持代理..."},
#         {"role": "user", "content": "退货政策是什么？"},
#     ],
# )
#
# print(f"提示token：{response.usage.prompt_tokens}")
# print(f"缓存token：{response.usage.prompt_tokens_details.cached_tokens}")
# print(f"完成token：{response.usage.completion_tokens}")
```

OpenAI自动缓存。任何1,024+ token的提示前缀匹配最近请求都会获得50%折扣。无需代码更改——只需检查响应中的`prompt_tokens_details.cached_tokens`以验证它是否正在工作。

### OpenAI Batch API

```python
# import json
# from openai import OpenAI
#
# client = OpenAI()
#
# requests = []
# for i, query in enumerate(queries):
#     requests.append({
#         "custom_id": f"request-{i}",
#         "method": "POST",
#         "url": "/v1/chat/completions",
#         "body": {
#             "model": "gpt-4o-mini",
#             "messages": [{"role": "user", "content": query}],
#         },
#     })
#
# with open("batch_input.jsonl", "w") as f:
#     for r in requests:
#         f.write(json.dumps(r) + "\n")
#
# batch_file = client.files.create(file=open("batch_input.jsonl", "rb"), purpose="batch")
# batch = client.batches.create(input_file_id=batch_file.id, endpoint="/v1/chat/completions", completion_window="24h")
# print(f"批处理ID：{batch.id}，状态：{batch.status}")
```

Batch API对所有token提供固定的50%折扣。结果在24小时内到达。非常适合非实时工作负载：评估、数据标签、批量摘要。

### 使用Redis的生产级语义缓存

```python
# import redis
# import numpy as np
# from openai import OpenAI
#
# r = redis.Redis()
# client = OpenAI()
#
# def get_embedding(text):
#     response = client.embeddings.create(model="text-embedding-3-small", input=text)
#     return response.data[0].embedding
#
# def semantic_cache_lookup(query, threshold=0.95):
#     query_emb = np.array(get_embedding(query))
#     keys = r.keys("cache:emb:*")
#     best_sim, best_key = 0, None
#     for key in keys:
#         stored_emb = np.frombuffer(r.get(key), dtype=np.float32)
#         sim = np.dot(query_emb, stored_emb) / (np.linalg.norm(query_emb) * np.linalg.norm(stored_emb))
#         if sim > best_sim:
#             best_sim, best_key = sim, key
#     if best_sim >= threshold and best_key:
#         response_key = best_key.decode().replace("cache:emb:", "cache:resp:")
#         return r.get(response_key).decode()
#     return None
```

在生产中，用向量索引（Redis Vector Search、Pinecone或pgvector）替换线性扫描。线性扫描适用于<1,000个条目。超过此数量，使用ANN（近似最近邻）进行O(log n)查找。

## 交付

本课程产生`outputs/prompt-cost-optimizer.md`——一个可重用的提示，分析你的LLM应用并推荐具有预计节省的特定成本优化。

它还产生`outputs/skill-cost-patterns.md`——一个决策框架，用于为你的用例选择正确的缓存策略、速率限制配置和模型路由规则。

## 练习

1. **为语义缓存实现LRU驱逐。** 用最近最少使用替换最先驱逐。跟踪每个条目的最后访问时间，当缓存满时驱逐访问时间最早的条目。比较两种策略在100个查询上的命中率。

2. **构建成本预测工具。** 给定API调用日志（CostTracker日志），基于过去7天的平均值预测月度成本。考虑工作日/周末模式。如果预测的月度成本超过预算20%以上，触发警报。

3. **实现分层语义缓存。** 使用两个相似性阈值：0.98用于高置信度命中（立即返回），0.90用于中等置信度命中（返回时附带免责声明："基于之前类似的问题..."）。跟踪每个命中来自哪个层级并测量用户满意度差异。

4. **构建模型路由分类器。** 用基于嵌入的分类器替换基于关键词的分类器。嵌入50个标记查询（简单/中等/复杂），然后通过找到最近的标记示例来分类新查询。在20个查询的测试集上测量分类准确性。

5. **实现具有降级级别的断路器。** 在70%预算时，记录警告。在85%时，自动将所有路由切换到最便宜的模型（gpt-4o-mini）。在95%时，仅提供缓存的响应并拒绝新查询。通过模拟1,000个请求针对$1.00预算进行测试，并验证每个阈值正确触发。

## 关键术语

| 术语 | 人们怎么说 | 实际含义 |
|------|----------------|----------------------|
| 提示缓存 | "缓存系统提示" | 提供商级缓存，重复的提示前缀获得折扣（Anthropic 90%，OpenAI 50%）——OpenAI无需代码更改，Anthropic需要显式标记 |
| 语义缓存 | "智能缓存" | 嵌入查询，计算与过去查询的相似性，如果相似性超过阈值则返回缓存响应——捕获精确匹配遗漏的释义 |
| 精确缓存 | "哈希缓存" | 哈希完整提示（模型+消息+温度），为相同输入返回缓存响应——仅适用于temperature=0的确定性调用 |
| 令牌桶 | "速率限制器" | 一种算法，每个用户有一个N令牌的桶，以每秒R的速率重新填充——允许最高N的突发，同时强制执行平均速率R |
| 模型路由 | "吝啬鬼路由" | 使用分类器将简单查询发送到廉价模型（GPT-4o-mini、Haiku），复杂查询发送到昂贵模型（GPT-4o、Opus）——在模型成本上节省40-70% |
| 成本跟踪 | "计量" | 记录每次API调用的模型、token、延迟、成本和用户ID，以便你确切知道钱花在哪里以及哪些功能昂贵 |
| 断路器 | "紧急开关" | 当支出接近预算限制时自动降级服务（更便宜的模型、仅缓存）或完全停止请求 |
| Batch API | "批量折扣" | OpenAI的异步处理，享受50%折扣——提交最多50,000个请求，24小时内获得结果 |
| 提示压缩 | "token节食" | 重写系统提示和上下文以使用更少的token同时保留含义——更短的提示成本更低且通常性能更好 |
| 缓存命中率 | "缓存效率" | 从缓存提供而不是调用LLM的请求百分比——生产聊天机器人为40-60%，按比例节省成本 |

## 延伸阅读

- [Anthropic提示缓存指南](https://docs.anthropic.com/en/docs/build-with-claude/prompt-caching) -- Anthropic显式cache_control标记、定价和缓存生命周期行为的官方文档
- [OpenAI提示缓存](https://platform.openai.com/docs/guides/prompt-caching) -- OpenAI的自动缓存，如何通过使用字段验证缓存命中，以及最低前缀长度
- [OpenAI Batch API](https://platform.openai.com/docs/guides/batch) -- 异步处理享受50%折扣，JSONL格式，24小时完成窗口，50K请求限制
- [GPTCache](https://github.com/zilliztech/GPTCache) -- 开源语义缓存库，支持多种嵌入后端、向量存储和驱逐策略
- [Martian Model Router](https://docs.withmartian.com) -- 生产级模型路由，自动选择能够处理每个查询的最便宜模型
- [Not Diamond](https://www.notdiamond.ai) -- 基于ML的模型路由器，从你的流量模式学习以优化跨提供商的成本/质量权衡
- [Helicone](https://www.helicone.ai) -- LLM可观测性平台，具有成本跟踪、缓存、速率限制和预算警报作为代理层
- [Dean & Barroso，"规模之尾"（CACM 2013）](https://research.google/pubs/the-tail-at-scale/) -- 延迟、吞吐量、TTFT/TPOT百分位数和对冲请求；"选择仍满足P95的最便宜模型"背后的成本模型。
- [Kwon等人，"使用PagedAttention进行大型语言模型服务的高效内存管理"（SOSP 2023）](https://arxiv.org/abs/2309.06180) -- vLLM论文；为什么分页KV缓存+连续批处理在吞吐量上击败朴素服务器24倍，"缓存和成本"下的基础设施层。
- [Dao等人，"FlashAttention-2：具有更好并行性和工作分区的更快注意力"（ICLR 2024）](https://arxiv.org/abs/2307.08691) -- 与提示缓存正交的内核级成本降低；与推测解码和GQA一起阅读以获得完整的成本曲线图景。