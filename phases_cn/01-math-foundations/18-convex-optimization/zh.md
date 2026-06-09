# 凸优化

> 凸问题有一个山谷。神经网络有数百万个。知道区别很重要。

**类型：** Build
**语言：** Python
**前置要求：** 阶段1，课程04（机器学习微积分）、08（优化）
**时间：** ~90分钟

## 学习目标

- 使用定义、二阶导数和Hessian准则测试函数是否为凸函数
- 实现牛顿法并将其二次收敛与梯度下降进行比较
- 使用拉格朗日乘数法求解约束优化问题并解释KKT条件
- 解释为什么神经网络损失景观是非凸的但SGD仍然找到好的解

## 问题

课程08教了你梯度下降、动量和Adam。这些优化器在任何表面上下坡。但它们没有保证。在非凸景观上的梯度下降可能落在糟糕的局部最小值，卡在鞍点，或永远振荡。你仍然使用它，因为神经网络是非凸的，没有替代方案。

但机器学习中的许多问题是凸的。线性回归、逻辑回归、SVM、LASSO、岭回归。对于这些，存在更强的东西：具有数学保证的优化。凸问题正好有一个山谷。任何下坡的算法都会达到全局最小值。不需要重启。不需要学习率调度。不需要祈祷。

理解凸性做三件事。首先，它告诉你你的问题何时是容易的（凸）与困难的（非凸）。其次，它为你提供更快的工具，如牛顿法用于凸问题。第三，它解释了出现在机器学习中的概念：正则化作为约束、SVM中的对偶性，以及为什么深度学习在违反凸性给出的每个良好属性时仍然有效。

## 概念

### 凸集

集合S是凸的，如果对于S中的任何两点，它们之间的线段也完全位于S中。

| 凸集 | 非凸 |
|---|---|
| **矩形**：内部任何两点都可以用保持在内部的线段连接 | **星形/新月形**：两个内部点之间的线段可以穿过集合外部 |
| **三角形**：所有内部点都保持相同性质 | **圆环/环形**：孔意味着某些线段离开集合 |
| 任何两点之间的线段保持在集合内 | 某些点对之间的线段离开集合 |

正式测试：对于S中的任何点x, y和[0, 1]中的任何t，点tx + (1-t)y也在S中。

凸集示例：
- 直线、平面、所有R^n
- 球（圆、球、超球）
- 半空间：{x : a^T x <= b}
- 任意数量凸集的交集

非凸集示例：
- 圆环（环形）
- 两个不相交圆的并集
- 任何有"凹痕"或"孔"的集合

### 凸函数

函数f是凸的，如果其域是凸集，并且对于其域中的任何两点x, y和[0, 1]中的任何t：

```
f(tx + (1-t)y) <= t*f(x) + (1-t)*f(y)
```

几何上：图上任何两点之间的线段位于图上方或图上。

| 性质 | 凸函数 | 非凸函数 |
|---|---|---|
| **线段测试** | 图上任何两点之间的线段位于曲线**上方或图上** | 图上某些点之间的线段**低于**曲线 |
| **形状** | 单个碗/山谷向上弯曲 | 具有混合曲率的多个峰谷 |
| **局部最小值** | 每个局部最小值都是全局最小值 | 可能存在不同高度的多个局部最小值 |

常见凸函数：
- f(x) = x^2（抛物线）
- f(x) = |x|（绝对值）
- f(x) = e^x（指数）
- f(x) = max(0, x)（ReLU，虽然是分段线性）
- f(x) = -log(x) 对于 x > 0（负对数）
- 任何线性函数 f(x) = a^T x + b（既是凸的也是凹的）

### 凸性测试

三种实用测试，从最容易到最严格。

**测试1：二阶导数测试（1D）。** 如果对于所有x，f''(x) >= 0，那么f是凸的。

- f(x) = x^2：f''(x) = 2 >= 0。凸的。
- f(x) = x^3：f''(x) = 6x。对于x < 0为负。非凸。
- f(x) = e^x：f''(x) = e^x > 0。凸的。

**测试2：Hessian测试（多变量）。** 如果Hessian矩阵H(x)对于所有x是半正定的，那么f是凸的。Hessian是二阶偏导数的矩阵。

**测试3：定义测试。** 直接检查不等式f(tx + (1-t)y) <= t*f(x) + (1-t)*f(y)。对于导数难以计算的函数有用。

### 为什么凸性很重要

凸优化的核心定理：

**对于凸函数，每个局部最小值都是全局最小值。**

这意味着梯度下降不能被困住。任何下坡路径都会导致相同的答案。算法保证收敛到最优解。

```mermaid
graph LR
    subgraph "凸：一个答案"
        direction TB
        C1["损失景观有一个山谷"] --> C2["梯度下降总是找到全局最小值"]
    end

    subgraph "非凸：多个答案"
        direction TB
        NC1["损失景观有多个山谷"] --> NC2["梯度下降可能卡在局部最小值"]
    end
```

### 凸优化算法

**梯度下降：** 对于凸函数，固定学习率保证收敛。

**牛顿法：** 使用二阶信息实现二次收敛。

```
牛顿更新：x_new = x - H^(-1) * ∇f(x)

收敛速度：二次（每次迭代正确数字翻倍）
代价：O(n^3) 每步（求逆Hessian）
```

**内点法：** 对于约束凸优化。

### 拉格朗日乘数法

将约束优化转换为无约束优化。

```
原始问题：
  最小化 f(x)
  约束于 g(x) = 0

拉格朗日函数：
  L(x, λ) = f(x) + λ * g(x)

最优性条件：
  ∇_x L = 0
  ∇_λ L = 0  =>  g(x) = 0
```

### KKT条件

对于不等式约束优化：

```
原始问题：
  最小化 f(x)
  约束于 g_i(x) <= 0, i = 1, ..., m

KKT条件：
  1. 平稳性：∇f(x*) + Σ λ_i * ∇g_i(x*) = 0
  2. 原始可行性：g_i(x*) <= 0
  3. 对偶可行性：λ_i >= 0
  4. 互补松弛：λ_i * g_i(x*) = 0
```

### 对偶性

每个优化问题（原始）都有一个对偶问题。

```
弱对偶：对偶问题的最优值 <= 原始问题的最优值
强对偶：在凸问题和某些条件下，对偶间隙为零
```

**SVM中的对偶：** 对偶问题通常更容易求解，并揭示支持向量。

### 为什么SGD在非凸问题上有效

尽管神经网络损失是非凸的，SGD仍然找到好的解。原因：

1. **高维中的鞍点比局部最小值更常见。** 在高维中，鞍点在所有维度上都是极值的概率随维度指数衰减。

2. **SGD的噪声有助于逃离鞍点。** 小批量梯度中的噪声提供了逃离鞍点的随机扰动。

3. **所有好的局部最小值都差不多好。** 在过参数化模型中，所有达到相似训练误差的局部最小值都具有相似的泛化性能。

4. **隐式正则化。** SGD倾向于找到平坦的最小值，这往往泛化得更好。

## 构建它

### 步骤1：凸性测试

```python
import numpy as np

def is_convex_1d(f, x_range, n_points=1000):
    """测试1D函数是否为凸的"""
    x = np.linspace(x_range[0], x_range[1], n_points)
    # 检查二阶导数
    h = (x_range[1] - x_range[0]) / n_points
    f_double_prime = (np.roll(x, -1) - 2 * x + np.roll(x, 1)) / h**2
    return np.all(f_double_prime >= -1e-10)  # 允许小数值误差

def is_convex_definition(f, x_range, n_points=100):
    """使用定义测试凸性"""
    x = np.linspace(x_range[0], x_range[1], n_points)
    for i in range(n_points):
        for j in range(i, n_points):
            for t in np.linspace(0, 1, 10):
                x1, x2 = x[i], x[j]
                lhs = f(t * x1 + (1 - t) * x2)
                rhs = t * f(x1) + (1 - t) * f(x2)
                if lhs > rhs + 1e-10:
                    return False
    return True

# 测试
f_convex = lambda x: x**2
f_nonconvex = lambda x: x**3

print(f"x^2是凸的: {is_convex_1d(f_convex, (-5, 5))}")
print(f"x^3是凸的: {is_convex_1d(f_nonconvex, (-5, 5))}")

print(f"x^2定义测试: {is_convex_definition(f_convex, (-5, 5))}")
print(f"x^3定义测试: {is_convex_definition(f_nonconvex, (-5, 5))}")
```

### 步骤2：牛顿法

```python
import numpy as np

def newton_method(f, grad_f, hessian_f, x0, tol=1e-6, max_iter=100):
    """牛顿法"""
    x = x0
    history = [x]

    for i in range(max_iter):
        grad = grad_f(x)
        hessian = hessian_f(x)

        # 求解 H * dx = -grad
        dx = np.linalg.solve(hessian, -grad)

        x = x + dx
        history.append(x.copy())

        if np.linalg.norm(dx) < tol:
            break

    return x, history

# 测试
f = lambda x: x[0]**2 + 4*x[1]**2  # 凸函数
grad_f = lambda x: np.array([2*x[0], 8*x[1]])
hessian_f = lambda x: np.array([[2, 0], [0, 8]])

x0 = np.array([10.0, 10.0])
x_min, history = newton_method(f, grad_f, hessian_f, x0)
print(f"牛顿法最小值: {x_min} (期望: [0, 0])")
print(f"迭代次数: {len(history)}")
```

### 步骤3：拉格朗日乘数法

```python
import numpy as np
from scipy.optimize import minimize

def lagrange_multiplier_example():
    """拉格朗日乘数法示例"""
    # 最小化 x^2 + y^2 约束于 x + y = 1
    def objective(x):
        return x[0]**2 + x[1]**2

    def constraint(x):
        return x[0] + x[1] - 1

    # 使用scipy
    cons = {'type': 'eq', 'fun': constraint}
    result = minimize(objective, [0.5, 0.5], constraints=cons)

    print(f"最小值: {result.x}")
    print(f"目标值: {result.fun}")
    print(f"约束满足: {constraint(result.x):.10f}")

    # 手动计算
    # L = x^2 + y^2 + λ(x + y - 1)
    # ∂L/∂x = 2x + λ = 0
    # ∂L/∂y = 2y + λ = 0
    # ∂L/∂λ = x + y - 1 = 0
    # 解得: x = y = 0.5, λ = -1
    print(f"手动解: x = y = 0.5")

lagrange_multiplier_example()
```

### 步骤4：KKT条件

```python
import numpy as np
from scipy.optimize import minimize

def kkt_example():
    """KKT条件示例"""
    # 最小化 x^2 + y^2 约束于 x + y >= 1
    def objective(x):
        return x[0]**2 + x[1]**2

    def constraint_ineq(x):
        return -(x[0] + x[1] - 1)  # <= 0 形式

    cons = {'type': 'ineq', 'fun': lambda x: x[0] + x[1] - 1}
    result = minimize(objective, [0.5, 0.5], constraints=cons)

    print(f"最小值: {result.x}")
    print(f"目标值: {result.fun}")

    # KKT条件
    x_opt = result.x
    grad = np.array([2*x_opt[0], 2*x_opt[1]])
    lambda_kkt = np.linalg.norm(grad)  # 简化

    print(f"梯度: {grad}")
    print(f"互补松弛: {lambda_kkt * (x_opt[0] + x_opt[1] - 1):.10f}")

kkt_example()
```

## 使用它

```python
import numpy as np
from scipy.optimize import minimize, linprog

# 简单凸优化
result = minimize(lambda x: x[0]**2 + x[1]**2, [1, 1])
print(f"最小值: {result.x}")

# 约束优化
cons = {'type': 'eq', 'fun': lambda x: x[0] + x[1] - 1}
result = minimize(lambda x: x[0]**2 + x[1]**2, [0.5, 0.5], constraints=cons)
print(f"约束最小值: {result.x}")

# 线性规划
c = [1, 2]  # 目标系数
A = [[-1, -1], [1, 0], [0, 1]]  # 不等式约束
b = [-1, 2, 2]  # 约束界限
result = linprog(c, A_ub=A, b_ub=b)
print(f"线性规划最小值: {result.x}")
```

## 练习

1. 实现内点法求解线性规划
2. 实现共轭梯度法用于凸二次优化
3. 比较牛顿法和梯度下降在Rosenbrock函数上的收敛速度
4. 实现SVM对偶问题的求解

## 关键术语

| 术语 | 人们怎么说 | 它实际意味着什么 |
|------|----------------|----------------------|
| 凸函数 | "碗形函数" | 任何局部最小值都是全局最小值的函数 |
| 凸集 | "无凹痕集合" | 任何两点之间的线段保持在集合内 |
| 牛顿法 | "二次收敛" | 使用二阶导数的优化算法 |
| 拉格朗日乘数 | "约束转换" | 将约束优化转换为无约束优化 |
| KKT条件 | "最优性条件" | 不等式约束优化的必要条件 |
| 对偶性 | "问题转换" | 每个优化问题都有一个对偶问题 |
| 强对偶 | "零对偶间隙" | 原始和对偶问题的最优值相等 |
| 正则化 | "约束" | 限制模型复杂度以防止过拟合 |
| 支持向量 | "关键点" | SVM中定义决策边界的数据点 |
| 鞍点 | "极小极大点" | 在一个方向上是最小值，在另一个方向上是最大值 |