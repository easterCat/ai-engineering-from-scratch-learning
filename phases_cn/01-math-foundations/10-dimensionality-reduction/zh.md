# 降维

> 高维数据有结构。你从正确的角度观察来找到它。

**类型：** Build
**语言：** Python
**前置要求：** 阶段1，课程01（线性代数直觉）、02（向量、矩阵与操作）、03（特征值与特征向量）、06（概率与分布）
**时间：** ~90分钟

## 学习目标

- 从零开始实现PCA：中心化数据、计算协方差矩阵、特征分解、投影
- 使用解释方差比和肘部法则选择主成分数量
- 比较PCA、t-SNE和UMAP在二维中可视化MNIST数字，并解释它们的权衡
- 应用带有RBF核的核PCA来分离标准PCA无法处理的非线性数据结构

## 问题

你有一个数据集，每个样本有784个特征。可能是手写数字的像素值。可能是基因表达水平。可能是用户行为信号。你无法可视化784维。你无法绘制它们。你甚至无法思考它们。

但这784个特征中大多数是冗余的。实际信息存在于一个小得多的表面上。手写"7"不需要784个独立数字来描述。它需要几个：笔画的角度、横杠的长度、它倾斜的程度。其余的是噪声。

降维找到那个较小的表面。它将你的784维数据压缩到2、10或50维，同时保留重要的结构。

## 概念

### 维度灾难

高维空间是不直观的。随着维度增长，三件事会破坏。

**距离变得无意义。** 在高维中，任何两个随机点之间的距离收敛到相同的值。如果每个点都大致与其他每个点距离相同，最近邻搜索就停止工作。

```
维度    平均距离比（随机点之间的最大/最小值）
2            ~5.0
10           ~1.8
100          ~1.2
1000         ~1.02
```

**体积集中在角落。** d维中的单位超立方体有2^d个角。在100维中，几乎所有体积都在角落，远离中心。数据点扩散到边缘，你的模型在内部缺乏数据。

**你需要指数级更多的数据。** 要在空间中保持相同的样本密度，从2D到20D意味着你需要10^18倍更多的数据。你永远没有足够的数据。减少维度使数据密度恢复到可工作的程度。

### PCA：找到重要的方向

主成分分析（PCA）找到数据变化最大的轴。它旋转你的坐标系，使第一个轴捕获最多的方差，第二个捕获次多的，依此类推。

算法：

```
1. 中心化数据        （从每个特征减去均值）
2. 计算协方差矩阵     （特征如何一起移动）
3. 特征分解         （找到主要方向）
4. 按特征值排序     （最大方差优先）
5. 投影               （保留前k个特征向量，丢弃其余）
```

为什么特征分解？协方差矩阵是对称半正定的。它的特征向量是特征空间中的正交方向。特征值告诉你每个方向捕获多少方差。具有最大特征值的特征向量指向最大方差方向。

```mermaid
graph LR
    A["原始数据（2D）\n数据在x和y方向上\n都有扩散"] -->|"PCA旋转"| B["PCA后\nPC1捕获细长扩散\nPC2捕获窄扩散\n丢弃PC2丢失很少信息"]
```

- **PCA前：** 数据云对角分布在x和y轴上
- **PCA后：** 坐标系旋转，使PC1与最大方差方向（细长扩散）对齐，PC2与最小方差方向（窄扩散）对齐
- **降维：** 丢弃PC2将数据投影到PC1上，丢失很少信息

### 解释方差比

每个主成分捕获总方差的一部分。解释方差比告诉你多少。

```
成分    特征值    解释比例    累积
PC1          4.73          0.473              0.473
PC2          2.51          0.251              0.724
PC3          1.12          0.112              0.836
PC4          0.89          0.089              0.925
...
```

当累积解释方差达到0.95时，你知道那么多成分捕获95%的信息。之后的一切主要是噪声。

### 选择成分数量

三种策略：

1. **阈值。** 保留足够成分以解释90-95%的方差。
2. **肘部法则。** 绘制每个成分的解释方差。寻找急剧下降。
3. **下游性能。** 将PCA用作预处理。扫描k并测量模型的准确性。最好的k是准确性趋于平稳的地方。

### t-SNE：保留邻域

t-分布随机邻域嵌入（t-SNE）是为可视化设计的。它将高维数据映射到2D（或3D），同时保留哪些点彼此接近。

直觉：在原始空间中，基于点之间的距离计算点对的概率分布。近点获得高概率。远点获得低概率。然后找到一个2D排列，其中相同的概率分布成立。在784维中是邻居的点在2D中保持邻居。

t-SNE的关键特性：
- 非线性。它可以展开PCA无法处理的复杂流形。
- 保留局部结构。近点保持接近。
- 对超参数敏感（困惑度、学习率）。
- 不保留全局结构。簇之间的距离没有意义。
- 不是确定性的。不同运行产生不同结果。

### UMAP：均匀流形近似和投影

UMAP是t-SNE的现代替代品。它更快，更好地保留全局结构。

关键差异：
- 更快（O(N) vs O(N^2)）
- 更好地保留全局结构
- 对超参数更鲁棒
- 可以用于通用降维，不仅仅是可视化

### 核PCA：非线性降维

标准PCA是线性的。它只能找到线性子空间。核PCA通过将数据映射到高维空间，在那里PCA变得有效来解决这个问题。

常用核：
- RBF（径向基函数）：k(x, y) = exp(-γ||x-y||²）
- 多项式：k(x, y) = (x·y + c)^d
- Sigmoid：k(x, y) = tanh(αx·y + c)

### 自编码器：学习降维

神经网络可以学习非线性降维。

```
编码器：x → 低维表示z
解码器：z → 重建x

训练目标：最小化 ||x - 解码器(encoder(x))||²

瓶颈层z就是降维后的表示。
```

## 构建它

### 步骤1：从零开始的PCA

```python
import numpy as np

def pca_from_scratch(X, n_components):
    """从零开始的PCA"""
    # 1. 中心化数据
    mean = np.mean(X, axis=0)
    X_centered = X - mean

    # 2. 计算协方差矩阵
    cov_matrix = np.cov(X_centered.T)

    # 3. 特征分解
    eigenvalues, eigenvectors = np.linalg.eig(cov_matrix)

    # 4. 按特征值排序
    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]

    # 5. 投影到前n_components个特征向量
    components = eigenvectors[:, :n_components]
    X_projected = np.dot(X_centered, components)

    # 计算解释方差比
    explained_variance_ratio = eigenvalues[:n_components] / np.sum(eigenvalues)

    return X_projected, components, explained_variance_ratio

# 测试
np.random.seed(42)
X = np.random.randn(100, 5)  # 100个样本，5个特征

X_projected, components, explained_variance = pca_from_scratch(X, n_components=2)
print(f"原始形状: {X.shape}")
print(f"投影后形状: {X_projected.shape}")
print(f"解释方差比: {explained_variance}")
print(f"累积解释方差: {np.sum(explained_variance):.4f}")
```

### 步骤2：肘部法则

```python
def elbow_method(X, max_components=None):
    """肘部法则选择成分数量"""
    if max_components is None:
        max_components = min(X.shape)

    explained_variances = []
    for n in range(1, max_components + 1):
        _, _, explained_variance = pca_from_scratch(X, n_components=n)
        explained_variances.append(np.sum(explained_variance))

    # 找到肘部（二阶导数最大）
    if len(explained_variances) > 2:
        diffs = np.diff(explained_variances)
        diffs2 = np.diff(diffs)
        elbow_point = np.argmax(diffs2) + 2  # +2因为diffs2偏移
        return elbow_point, explained_variances
    else:
        return 1, explained_variances

# 测试
np.random.seed(42)
X = np.random.randn(100, 10)

elbow_point, variances = elbow_method(X)
print(f"肘部点（建议成分数）: {elbow_point}")
print(f"各成分解释方差: {[f'{v:.3f}' for v in variances]}")
```

### 步骤3：t-SNE简化版

```python
import numpy as np

def simple_tsne(X, n_components=2, perplexity=30, learning_rate=100, n_iter=1000):
    """简化的t-SNE"""
    n_samples = X.shape[0]

    # 计算高维相似度
    from scipy.spatial.distance import cdist
    distances = cdist(X, X)

    # 计算高维概率
    P = np.zeros((n_samples, n_samples))
    for i in range(n_samples):
        # 设置困惑度对应的sigma
        sigma = find_sigma(distances[i], perplexity)
        P[i] = np.exp(-distances[i] ** 2 / (2 * sigma ** 2))
        P[i, i] = 0
        P[i] /= np.sum(P[i])

    # 对称化
    P = (P + P.T) / (2 * n_samples)

    # 初始化低维表示
    Y = np.random.randn(n_samples, n_components) * 0.01

    # 梯度下降
    for iteration in range(n_iter):
        # 计算低维相似度
        distances_low = cdist(Y, Y)
        Q = 1 / (1 + distances_low ** 2)
        np.fill_diagonal(Q, 0)
        Q /= np.sum(Q)

        # 计算梯度
        PQ = P - Q
        grad = np.zeros_like(Y)
        for i in range(n_samples):
            diff = Y[i] - Y
            grad[i] = 4 * np.sum((PQ[i] * Q[i])[:, np.newaxis] * diff, axis=0)

        # 更新
        Y -= learning_rate * grad

        if iteration % 100 == 0:
            cost = np.sum(P * np.log(P / (Q + 1e-10)))
            print(f"Iteration {iteration}: cost = {cost:.4f}")

    return Y

def find_sigma(distances, perplexity):
    """找到给定困惑度的sigma"""
    from scipy.stats import entropy
    target_entropy = np.log(perplexity)

    def binary_search(sigma):
        P = np.exp(-distances ** 2 / (2 * sigma ** 2))
        P[distances == 0] = 0
        P /= np.sum(P)
        return entropy(P)

    # 二分搜索
    sigma_min, sigma_max = 1e-10, 1e10
    for _ in range(50):
        sigma = (sigma_min + sigma_max) / 2
        ent = binary_search(sigma)
        if ent > target_entropy:
            sigma_min = sigma
        else:
            sigma_max = sigma
    return sigma

# 注意：这是一个非常简化的版本，实际t-SNE更复杂
print("t-SNE简化版实现")
```

### 步骤4：核PCA

```python
import numpy as np

def kernel_pca(X, n_components, kernel='rbf', gamma=1.0):
    """核PCA"""
    n_samples = X.shape[0]

    # 计算核矩阵
    if kernel == 'rbf':
        pairwise_sq_dists = np.sum(X**2, axis=1).reshape(-1, 1) + \
                           np.sum(X**2, axis=1).reshape(1, -1) - \
                           2 * np.dot(X, X.T)
        K = np.exp(-gamma * pairwise_sq_dists)
    elif kernel == 'poly':
        K = (np.dot(X, X.T) + 1) ** 3
    else:
        raise ValueError("未知核")

    # 中心化核矩阵
    one_n = np.ones((n_samples, n_samples)) / n_samples
    K_centered = K - one_n @ K - K @ one_n + one_n @ K @ one_n

    # 特征分解
    eigenvalues, eigenvectors = np.linalg.eig(K_centered)

    # 排序
    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx].real
    eigenvectors = eigenvectors[:, idx].real

    # 投影
    X_projected = eigenvectors[:, :n_components] * np.sqrt(eigenvalues[:n_components])

    return X_projected

# 测试
np.random.seed(42)
# 创建非线性数据（月牙形）
from sklearn.datasets import make_moons
X, y = make_moons(n_samples=200, noise=0.1, random_state=42)

X_projected = kernel_pca(X, n_components=2, kernel='rbf', gamma=15)
print(f"核PCA投影形状: {X_projected.shape}")
```

### 步骤5：自编码器

```python
import numpy as np

class Autoencoder:
    def __init__(self, input_dim, encoding_dim):
        # 初始化权重
        self.W1 = np.random.randn(input_dim, encoding_dim) * 0.01
        self.b1 = np.zeros(encoding_dim)
        self.W2 = np.random.randn(encoding_dim, input_dim) * 0.01
        self.b2 = np.zeros(input_dim)

    def sigmoid(self, x):
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))

    def encode(self, X):
        """编码器"""
        return self.sigmoid(np.dot(X, self.W1) + self.b1)

    def decode(self, Z):
        """解码器"""
        return self.sigmoid(np.dot(Z, self.W2) + self.b2)

    def forward(self, X):
        """前向传播"""
        self.Z = self.encode(X)
        self.X_reconstructed = self.decode(self.Z)
        return self.X_reconstructed

    def backward(self, X, learning_rate=0.01):
        """反向传播"""
        m = X.shape[0]

        # 重建误差
        recon_error = self.X_reconstructed - X

        # 解码器梯度
        dW2 = np.dot(self.Z.T, recon_error) / m
        db2 = np.sum(recon_error, axis=0) / m

        # 编码器梯度
        dZ = np.dot(recon_error, self.W2.T) * self.Z * (1 - self.Z)
        dW1 = np.dot(X.T, dZ) / m
        db1 = np.sum(dZ, axis=0) / m

        # 更新权重
        self.W2 -= learning_rate * dW2
        self.b2 -= learning_rate * db2
        self.W1 -= learning_rate * dW1
        self.b1 -= learning_rate * db1

        # 计算损失
        loss = np.mean(recon_error ** 2)
        return loss

    def fit(self, X, epochs=100, learning_rate=0.01):
        """训练自编码器"""
        losses = []
        for epoch in range(epochs):
            # 前向传播
            X_reconstructed = self.forward(X)

            # 反向传播
            loss = self.backward(X, learning_rate)
            losses.append(loss)

            if epoch % 20 == 0:
                print(f"Epoch {epoch}: loss = {loss:.6f}")

        return losses

# 测试
np.random.seed(42)
X = np.random.randn(100, 10)  # 100个样本，10个特征

autoencoder = Autoencoder(input_dim=10, encoding_dim=3)
losses = autoencoder.fit(X, epochs=100, learning_rate=0.1)

# 编码
Z = autoencoder.encode(X)
print(f"编码后形状: {Z.shape}")
```

## 使用它

```python
from sklearn.decomposition import PCA, KernelPCA
from sklearn.manifold import TSNE
import umap
from sklearn.datasets import load_digits

# 加载数据
digits = load_digits()
X, y = digits.data, digits.target

# PCA
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)
print(f"PCA: {X_pca.shape}, 解释方差: {pca.explained_variance_ratio_.sum():.4f}")

# 核PCA
kpca = KernelPCA(n_components=2, kernel='rbf', gamma=0.04)
X_kpca = kpca.fit_transform(X)
print(f"核PCA: {X_kpca.shape}")

# t-SNE
tsne = TSNE(n_components=2, perplexity=30, random_state=42)
X_tsne = tsne.fit_transform(X)
print(f"t-SNE: {X_tsne.shape}")

# UMAP
reducer = umap.UMAP(n_components=2, random_state=42)
X_umap = reducer.fit_transform(X)
print(f"UMAP: {X_umap.shape}")
```

## 练习

1. 实现增量PCA，处理无法放入内存的大数据集
2. 实现稀疏PCA，用于特征选择
3. 比较PCA和自编码器在MNIST上的重建误差
4. 实现t-SNE的早压缩（early compression），改善全局结构保留

## 关键术语

| 术语 | 人们怎么说 | 它实际意味着什么 |
|------|----------------|----------------------|
| 降维 | "压缩特征" | 将高维数据映射到低维空间 |
| PCA | "线性降维" | 找到数据变化最大的正交方向 |
| 主成分 | "新轴" | 数据方差最大的方向 |
| 解释方差比 | "信息保留" | 每个成分捕获的方差比例 |
| t-SNE | "可视化工具" | 保留邻域关系的非线性降维 |
| UMAP | "更快的t-SNE" | 保留全局结构的非线性降维 |
| 核PCA | "非线性PCA" | 通过核技巧进行非线性降维 |
| 自编码器 | "学习压缩" | 使用神经网络进行非线性降维 |
| 维度灾难 | "高维问题" | 随着维度增长，数据变得稀疏 |
| 流形假设 | "低维结构" | 高维数据存在于低维流形上 |