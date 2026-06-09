# 结构化输出：JSON、模式验证、约束解码

> 你的LLM返回一个字符串。你的应用程序需要JSON。这个差距比任何模型幻觉都更频繁地导致生产系统崩溃。结构化输出是自然语言和类型化数据之间的桥梁。做对了，你的LLM就变成了可靠的API。做错了，你就会在凌晨3点用正则表达式解析自由文本。

**类型：** 构建
**语言：** Python
**先修课程：** 阶段10，课程01-05（从零开始构建LLM）
**时间：** ~90分钟
**相关课程：** 阶段5 · 20（结构化输出与约束解码）涵盖解码器级别的理论（FSM/CFG logit处理器、Outlines、XGrammar）。本课程专注于生产SDK层面（OpenAI `response_format`、Anthropic工具使用、Instructor）——如果你想了解API之下发生的事情，请先阅读阶段5 · 20。

## 学习目标

- 使用OpenAI和Anthropic API参数实现JSON模式和模式约束的输出
- 构建一个Pydantic验证层，拒绝格式错误的LLM输出并带有错误反馈重试
- 解释约束解码如何在token级别强制有效JSON而无需后处理
- 设计健壮的提取提示，将非结构化文本可靠地转换为类型化数据结构

## 问题所在

你问LLM：“从这段文本中提取产品名称、价格和可用性。”它响应：

```
该产品是索尼WH-1000XM5耳机，价格为348.00美元，目前有货。
```

这是一个完全正确的答案。它对你的应用程序也完全无用。你的库存系统需要`{"product": "Sony WH-1000XM5", "price": 348.00, "in_stock": true}`。你需要一个具有特定键、特定类型和特定值约束的JSON对象。你不需要一个句子。

简单的解决方案：在提示中添加“用JSON响应”。这在90%的情况下有效。另外10%的情况下，模型会将JSON包装在markdown代码围栏中，或者添加“这是JSON：”之类的前言，或者因为过早关闭括号而产生语法上无效的JSON。你的JSON解析器崩溃了。你的管道中断了。你添加try/except和重试循环。重试有时会产生不同的数据。现在你在解析问题之上又有了一个一致性问题。

这不是提示工程问题。这是解码问题。模型从左到右生成token。在每个位置，它从100K+选项的词汇表中选择最可能的下一个token。在任何给定位置，这些选项中的大多数都会产生无效的JSON。如果模型刚刚发出`{"price":`，下一个token必须是数字、引号（用于字符串）、`null`、`true`、`false`或负号。任何其他都会产生无效的JSON。没有约束，模型可能会选择一个完全合理的英语单词，但在语法上是灾难性的错误。

## 概念

### 结构化输出谱

有四个级别的结构化输出控制，每个级别都比上一个更可靠。

```mermaid
graph LR
    subgraph Spectrum["结构化输出谱"]
        direction LR
        A["基于提示\n'返回JSON'\n约90%有效"] --> B["JSON模式\n保证有效JSON\n无模式保证"]
        B --> C["模式模式\nJSON + 匹配模式\n保证合规"]
        C --> D["约束解码\nToken级别强制\n100%合规"]
    end

    style A fill:#1a1a2e,stroke:#ff6b6b,color:#fff
    style B fill:#1a1a2e,stroke:#ffa500,color:#fff
    style C fill:#1a1a2e,stroke:#51cf66,color:#fff
    style D fill:#1a1a2e,stroke:#0f3460,color:#fff
```

**基于提示**（“用有效JSON响应”）：无强制。模型通常遵守但有时不遵守。可靠性：约90%。失败模式：markdown围栏、前言文本、截断输出、错误结构。

**JSON模式**：API保证输出是有效的JSON。OpenAI的`response_format: { type: "json_object" }`启用此功能。输出将无错误地解析。但它可能不匹配你期望的模式——额外的键、错误的类型、缺少字段。

**模式模式**：API接受JSON Schema并保证输出匹配它。到2026年，每个主要提供商都原生支持此功能：OpenAI的`response_format: { type: "json_schema", json_schema: {...} }`（也作为`tool_choice="required"`），Anthropic的工具使用`input_schema`，以及Gemini的`response_schema` + `response_mime_type: "application/json"`。输出具有你指定的确切键、类型和约束。

**约束解码**：在生成期间的每个token位置，解码器屏蔽所有会产生无效输出的token。如果模式需要一个数字，而模型即将发出一个字母，则该token被设置为概率零。模型只能产生导致有效输出的token。这就是OpenAI的结构化输出模式以及Outlines和Guidance等库在底层实现的功能。

### JSON Schema：契约语言

JSON Schema是你告诉模型（或验证层）输出必须具有什么形状的方式。每个主要的结构化输出系统都使用它。

```json
{
  "type": "object",
  "properties": {
    "product": { "type": "string" },
    "price": { "type": "number", "minimum": 0 },
    "in_stock": { "type": "boolean" },
    "categories": {
      "type": "array",
      "items": { "type": "string" }
    }
  },
  "required": ["product", "price", "in_stock"]
}
```

此模式表示：输出必须是一个对象，包含字符串`product`、非负数字`price`、布尔值`in_stock`和可选的字符串数组`categories`。任何不匹配的输出都会被拒绝。

模式处理困难情况：嵌套对象、带类型项目的数组、枚举（将字符串约束为特定值）、模式匹配（字符串上的正则表达式）和组合器（oneOf、anyOf、allOf用于多态输出）。

### Pydantic模式

在Python中，你不需要手写JSON Schema。你定义一个Pydantic模型，它会为你生成模式。

```python
from pydantic import BaseModel

class Product(BaseModel):
    product: str
    price: float
    in_stock: bool
    categories: list[str] = []
```

这会产生与上面相同的JSON Schema。Instructor库（和OpenAI的SDK）直接接受Pydantic模型：传递模型类，返回验证后的实例。如果LLM输出不匹配，Instructor会自动重试。

### 函数调用 / 工具使用

同一问题的替代接口。你不是要求模型直接产生JSON，而是定义带有类型化参数的“工具”（函数）。模型输出带有结构化参数的函数调用。OpenAI称之为“函数调用”。Anthropic称之为“工具使用”。结果是相同的：结构化数据。

```mermaid
graph TD
    subgraph ToolUse["工具使用流程"]
        U["用户：从这段评论文本\n中提取产品信息"] --> M["模型处理输入"]
        M --> TC["工具调用：\nextract_product(\n  product='Sony WH-1000XM5',\n  price=348.00,\n  in_stock=true\n)"]
        TC --> V["根据函数模式\n进行验证"]
        V --> R["结构化结果：\n{product, price, in_stock}"]
    end

    style U fill:#1a1a2e,stroke:#0f3460,color:#fff
    style TC fill:#1a1a2e,stroke:#e94560,color:#fff
    style V fill:#1a1a2e,stroke:#ffa500,color:#fff
    style R fill:#1a1a2e,stroke:#51cf66,color:#fff
```

当模型需要选择调用哪个函数而不仅仅是填写参数时，工具使用是首选。如果你有10个不同的提取模式，模型必须根据输入选择正确的模式，工具使用可以同时提供模式选择和结构化输出。

### 常见失败模式

即使有模式强制，结构化输出也可能以微妙的方式失败。

**幻觉值**：输出匹配模式但包含虚构数据。当文本说348美元时，模型产生`{"price": 299.99}`。模式验证无法捕获这一点——类型正确，但值错误。

**枚举混淆**：你将字段约束为`["in_stock", "out_of_stock", "preorder"]`。模型输出`"available"`——语义正确，但不在允许的集合中。好的约束解码可以防止这一点。基于提示的方法则不能。

**嵌套对象深度**：深度嵌套的模式（4+层）会产生更多错误。每一层嵌套都是模型可能失去结构跟踪的另一个地方。

**数组长度**：模型可能在数组中产生过多或过少的项目。模式支持`minItems`和`maxItems`，但并非所有提供商都在解码级别强制执行它们。

**可选字段省略**：模型省略了技术上可选但对你用例语义重要的字段。即使数据有时缺失，也要在模式中将它们设置为必需——强制模型显式产生`null`。

## 构建它

### 步骤1：JSON Schema验证器

从头开始构建一个验证器，检查Python对象是否匹配JSON Schema。这是在输出端运行以验证合规性的内容。

```python
import json

def validate_schema(data, schema):
    errors = []
    _validate(data, schema, "", errors)
    return errors

def _validate(data, schema, path, errors):
    schema_type = schema.get("type")

    if schema_type == "object":
        if not isinstance(data, dict):
            errors.append(f"{path}: expected object, got {type(data).__name__}")
            return
        for key in schema.get("required", []):
            if key not in data:
                errors.append(f"{path}.{key}: required field missing")
        properties = schema.get("properties", {})
        for key, value in data.items():
            if key in properties:
                _validate(value, properties[key], f"{path}.{key}", errors)

    elif schema_type == "array":
        if not isinstance(data, list):
            errors.append(f"{path}: expected array, got {type(data).__name__}")
            return
        min_items = schema.get("minItems", 0)
        max_items = schema.get("maxItems", float("inf"))
        if len(data) < min_items:
            errors.append(f"{path}: array has {len(data)} items, minimum is {min_items}")
        if len(data) > max_items:
            errors.append(f"{path}: array has {len(data)} items, maximum is {max_items}")
        items_schema = schema.get("items", {})
        for i, item in enumerate(data):
            _validate(item, items_schema, f"{path}[{i}]", errors)

    elif schema_type == "string":
        if not isinstance(data, str):
            errors.append(f"{path}: expected string, got {type(data).__name__}")
            return
        enum_values = schema.get("enum")
        if enum_values and data not in enum_values:
            errors.append(f"{path}: '{data}' not in allowed values {enum_values}")

    elif schema_type == "number":
        if not isinstance(data, (int, float)):
            errors.append(f"{path}: expected number, got {type(data).__name__}")
            return
        minimum = schema.get("minimum")
        maximum = schema.get("maximum")
        if minimum is not None and data < minimum:
            errors.append(f"{path}: {data} is less than minimum {minimum}")
        if maximum is not None and data > maximum:
            errors.append(f"{path}: {data} is greater than maximum {maximum}")

    elif schema_type == "boolean":
        if not isinstance(data, bool):
            errors.append(f"{path}: expected boolean, got {type(data).__name__}")

    elif schema_type == "integer":
        if not isinstance(data, int) or isinstance(data, bool):
            errors.append(f"{path}: expected integer, got {type(data).__name__}")
```

### 步骤2：Pydantic风格的模型到模式

构建一个最小的类到模式转换器。定义一个Python类并自动生成其JSON Schema。

```python
class SchemaField:
    def __init__(self, field_type, required=True, default=None, enum=None, minimum=None, maximum=None):
        self.field_type = field_type
        self.required = required
        self.default = default
        self.enum = enum
        self.minimum = minimum
        self.maximum = maximum

def python_type_to_schema(field):
    type_map = {
        str: "string",
        int: "integer",
        float: "number",
        bool: "boolean",
    }

    schema = {}

    if field.field_type in type_map:
        schema["type"] = type_map[field.field_type]
    elif field.field_type == list:
        schema["type"] = "array"
        schema["items"] = {"type": "string"}
    elif isinstance(field.field_type, dict):
        schema = field.field_type

    if field.enum:
        schema["enum"] = field.enum
    if field.minimum is not None:
        schema["minimum"] = field.minimum
    if field.maximum is not None:
        schema["maximum"] = field.maximum

    return schema

def model_to_schema(name, fields):
    properties = {}
    required = []

    for field_name, field in fields.items():
        properties[field_name] = python_type_to_schema(field)
        if field.required:
            required.append(field_name)

    return {
        "type": "object",
        "properties": properties,
        "required": required,
    }
```

### 步骤3：约束Token过滤器

模拟约束解码。给定部分JSON字符串和模式，确定在当前位置哪些token类别是有效的。

```python
def next_valid_tokens(partial_json, schema):
    stripped = partial_json.strip()

    if not stripped:
        return ["{"]

    try:
        json.loads(stripped)
        return ["<EOS>"]
    except json.JSONDecodeError:
        pass

    last_char = stripped[-1] if stripped else ""

    if last_char == "{":
        return ['"', "}"]
    elif last_char == '"':
        if stripped.endswith('":'):
            return ['"', "0-9", "true", "false", "null", "[", "{"]
        return ["a-z", '"']
    elif last_char == ":":
        return [" ", '"', "0-9", "true", "false", "null", "[", "{"]
    elif last_char == ",":
        return [" ", '"', "{", "["]
    elif last_char in "0123456789":
        return ["0-9", ".", ",", "}", "]"]
    elif last_char == "}":
        return [",", "}", "]", "<EOS>"]
    elif last_char == "]":
        return [",", "}", "<EOS>"]
    elif last_char == "[":
        return ['"', "0-9", "true", "false", "null", "{", "[", "]"]
    else:
        return ["any"]

def demonstrate_constrained_decoding():
    partial_states = [
        '',
        '{',
        '{"product"',
        '{"product":',
        '{"product": "Sony"',
        '{"product": "Sony",',
        '{"product": "Sony", "price":',
        '{"product": "Sony", "price": 348',
        '{"product": "Sony", "price": 348}',
    ]

    print(f"{'Partial JSON':<45} {'Valid Next Tokens'}")
    print("-" * 80)
    for state in partial_states:
        valid = next_valid_tokens(state, {})
        display = state if state else "(empty)"
        print(f"{display:<45} {valid}")
```

### 步骤4：提取管道

将所有内容组合到提取管道中：定义模式、模拟LLM产生结构化输出、验证输出并处理重试。

```python
def simulate_llm_extraction(text, schema, attempt=0):
    if "headphones" in text.lower() or "sony" in text.lower():
        if attempt == 0:
            return '{"product": "Sony WH-1000XM5", "price": 348.00, "in_stock": true, "categories": ["audio", "headphones"]}'
        return '{"product": "Sony WH-1000XM5", "price": 348.00, "in_stock": true}'

    if "laptop" in text.lower():
        return '{"product": "MacBook Pro 16", "price": 2499.00, "in_stock": false, "categories": ["computers"]}'

    return '{"product": "Unknown", "price": 0, "in_stock": false}'

def extract_with_retry(text, schema, max_retries=3):
    for attempt in range(max_retries):
        raw = simulate_llm_extraction(text, schema, attempt)

        try:
            data = json.loads(raw)
        except json.JSONDecodeError as e:
            print(f"  Attempt {attempt + 1}: JSON parse error -- {e}")
            continue

        errors = validate_schema(data, schema)
        if not errors:
            return data

        print(f"  Attempt {attempt + 1}: Schema validation errors -- {errors}")

    return None

product_schema = {
    "type": "object",
    "properties": {
        "product": {"type": "string"},
        "price": {"type": "number", "minimum": 0},
        "in_stock": {"type": "boolean"},
        "categories": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["product", "price", "in_stock"],
}
```

### 步骤5：运行完整管道

```python
def run_demo():
    print("=" * 60)
    print("  Structured Output Pipeline Demo")
    print("=" * 60)

    print("\n--- Schema Definition ---")
    product_fields = {
        "product": SchemaField(str),
        "price": SchemaField(float, minimum=0),
        "in_stock": SchemaField(bool),
        "categories": SchemaField(list, required=False),
    }
    generated_schema = model_to_schema("Product", product_fields)
    print(json.dumps(generated_schema, indent=2))

    print("\n--- Schema Validation ---")
    test_cases = [
        ({"product": "Test", "price": 10.0, "in_stock": True}, "Valid object"),
        ({"product": "Test", "price": -5.0, "in_stock": True}, "Negative price"),
        ({"product": "Test", "in_stock": True}, "Missing price"),
        ({"product": "Test", "price": "ten", "in_stock": True}, "String as price"),
        ("not an object", "String instead of object"),
    ]

    for data, label in test_cases:
        errors = validate_schema(data, product_schema)
        status = "PASS" if not errors else f"FAIL: {errors}"
        print(f"  {label}: {status}")

    print("\n--- Constrained Decoding Simulation ---")
    demonstrate_constrained_decoding()

    print("\n--- Extraction Pipeline ---")
    texts = [
        "The Sony WH-1000XM5 headphones are priced at $348 and currently available.",
        "The new MacBook Pro 16-inch laptop costs $2499 but is sold out.",
        "This is a random sentence with no product info.",
    ]

    for text in texts:
        print(f"\n  Input: {text[:60]}...")
        result = extract_with_retry(text, product_schema)
        if result:
            print(f"  Output: {json.dumps(result)}")
        else:
            print(f"  Output: FAILED after retries")
```

## 使用它

### OpenAI结构化输出

```python
# from openai import OpenAI
# from pydantic import BaseModel
#
# client = OpenAI()
#
# class Product(BaseModel):
#     product: str
#     price: float
#     in_stock: bool
#
# response = client.beta.chat.completions.parse(
#     model="gpt-5-mini",
#     messages=[
#         {"role": "system", "content": "Extract product information."},
#         {"role": "user", "content": "Sony WH-1000XM5, $348, in stock"},
#     ],
#     response_format=Product,
# )
#
# product = response.choices[0].message.parsed
# print(product.product, product.price, product.in_stock)
```

OpenAI的结构化输出模式在内部使用约束解码。模型生成的每个token都保证产生匹配Pydantic模式的输出。无需重试。无需验证。约束被烘焙到解码过程中。

### Anthropic工具使用

```python
# import anthropic
#
# client = anthropic.Anthropic()
#
# response = client.messages.create(
#     model="claude-opus-4-7",
#     max_tokens=1024,
#     tools=[{
#         "name": "extract_product",
#         "description": "Extract product information from text",
#         "input_schema": {
#             "type": "object",
#             "properties": {
#                 "product": {"type": "string"},
#                 "price": {"type": "number"},
#                 "in_stock": {"type": "boolean"},
#             },
#             "required": ["product", "price", "in_stock"],
#         },
#     }],
#     messages=[{"role": "user", "content": "Extract: Sony WH-1000XM5, $348, in stock"}],
# )
```

Anthropic通过工具使用实现结构化输出。模型发出一个工具调用，其结构化参数匹配input_schema。相同的结果，不同的API表面。

### Instructor库

```python
# pip install instructor
# import instructor
# from openai import OpenAI
# from pydantic import BaseModel
#
# client = instructor.from_openai(OpenAI())
#
# class Product(BaseModel):
#     product: str
#     price: float
#     in_stock: bool
#
# product = client.chat.completions.create(
#     model="gpt-5-mini",
#     response_model=Product,
#     messages=[{"role": "user", "content": "Sony WH-1000XM5, $348, in stock"}],
# )
```

Instructor包装任何LLM客户端并添加带验证的自动重试。如果第一次尝试验证失败，它会将错误作为上下文发送回模型，并要求其修复输出。这适用于任何提供商，而不仅仅是OpenAI。

## 交付它

本课程产生`outputs/prompt-structured-extractor.md` -- 一个可重用的提示模板，给定模式定义，从任何文本中提取结构化数据。输入JSON Schema和非结构化文本，它返回经过验证的JSON。

它还产生`outputs/skill-structured-outputs.md` -- 一个决策框架，根据你的提供商、可靠性要求和模式复杂性选择正确的结构化输出策略。

## 练习

1. 扩展模式验证器以支持`oneOf`（数据必须精确匹配多个模式之一）。这处理多态输出——例如，一个字段可以是具有不同形状的`Product`或`Service`对象。

2. 构建一个“模式差异”工具，比较两个模式并识别破坏性更改（删除必需字段、更改类型）与非破坏性更改（添加可选字段、放宽约束）。这对于在生产中对提取模式进行版本控制至关重要。

3. 实现一个更现实的约束解码模拟器。给定JSON Schema和100个token的词汇表（字母、数字、标点、关键字），逐步遍历生成过程，在每个位置屏蔽无效token。测量在每个步骤中词汇表的百分比是有效的。

4. 构建一个提取评估套件。创建50个带有手工标记JSON输出的产品描述。在所有50个上运行你的提取管道，并测量精确匹配、字段级准确性和类型合规性。识别哪些字段最难正确提取。

5. 向你的提取管道添加“置信度分数”。对于每个提取的字段，估计模型的置信度（基于token概率，或通过运行提取3次并测量一致性）。标记低置信度字段以供人工审查。

## 关键术语

| 术语 | 人们怎么说 | 实际含义 |
|------|----------------|----------------------|
| JSON模式 | “返回JSON” | 保证语法有效JSON输出的API标志，但不强制任何特定模式 |
| 结构化输出 | “类型化JSON” | 匹配特定JSON Schema的输出，具有正确的键、类型和约束 |
| 约束解码 | “引导生成” | 在每个token位置，屏蔽会产生无效输出的token——保证100%模式合规 |
| JSON Schema | “JSON模板” | 用于描述JSON数据的结构、类型和约束的声明性语言（由OpenAPI、JSON Forms等使用） |
| Pydantic | “Python数据类+” | 定义具有类型验证的数据模型的Python库，被FastAPI和Instructor用于生成JSON Schema |
| 函数调用 | “工具使用” | LLM输出结构化的函数调用（名称+类型化参数）而不是自由文本——OpenAI和Anthropic都支持此功能 |
| Instructor | “LLM的Pydantic” | 包装LLM客户端以返回经过验证的Pydantic实例的Python库，在验证失败时自动重试 |
| Token屏蔽 | “过滤词汇表” | 在生成期间将特定token概率设置为零，以便模型无法产生它们 |
| 模式合规 | “匹配形状” | 输出具有每个必需字段、正确的类型、约束内的值，以及没有额外的禁止字段 |
| 重试循环 | “重试直到成功” | 将验证错误发送回模型并要求其修复输出——Instructor自动执行此操作，最多可配置最大次数 |

## 延伸阅读

- [OpenAI结构化输出指南](https://platform.openai.com/docs/guides/structured-outputs) -- OpenAI API中基于JSON Schema约束解码的官方文档
- [Willard & Louf, 2023 -- "大型语言模型的高效引导生成"](https://arxiv.org/abs/2307.09702) -- Outlines论文，描述如何将JSON Schema编译为有限状态机以进行token级别约束
- [Instructor文档](https://python.useinstructor.com/) -- 使用Pydantic验证和重试从任何LLM获取结构化输出的标准库
- [Anthropic工具使用指南](https://docs.anthropic.com/en/docs/tool-use) -- Claude如何通过工具使用实现结构化输出，使用JSON Schema input_schema
- [JSON Schema规范](https://json-schema.org/) -- 每个主要结构化输出系统使用的模式语言的完整规范
- [Outlines库](https://github.com/outlines-dev/outlines) -- 使用正则表达式和JSON Schema编译为有限状态机的开源约束生成
- [Dong等人，“XGrammar：大型语言模型的灵活高效结构化生成引擎”（MLSys 2025）](https://arxiv.org/abs/2411.15100) -- 当前最先进的语法引擎；下推自动机编译，在约100纳秒/token时屏蔽token。
- [Beurer-Kellner等人，“提示即编程：大型语言模型的查询语言”（LMQL）](https://arxiv.org/abs/2212.06094) -- LMQL论文，将约束解码视为具有类型和值约束的查询语言。
- [Microsoft Guidance（框架文档）](https://github.com/guidance-ai/guidance) -- 模板驱动的约束生成；与Outlines和XGrammar互补的供应商无关工具