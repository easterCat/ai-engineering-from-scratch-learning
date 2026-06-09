# 机器学习图论

> 图是关系的数据结构。如果你的数据有连接，你需要图论。

**类型：** Build
**语言：** Python
**前置要求：** 阶段1，课程01-03（线性代数、矩阵）
**时间：** ~90分钟

## 学习目标

- 使用邻接矩阵/列表表示构建图类，并实现BFS和DFS遍历
- 计算图拉普拉斯矩阵并使用其特征值检测连通分量和聚类节点
- 实现一轮GNN风格的消息传递作为归一化邻接矩阵乘法
- 应用谱聚类使用Fiedler向量划分图

## 问题

社交网络、分子、知识库、引文网络、路线图——都是图。传统ML将数据视为扁平表。每行是独立的。每列是特征。但当连接结构重要时，表就失败了。

考虑一个社交网络。你想预测用户会购买什么产品。他们的购买历史很重要。但他们的朋友的购买历史更重要。连接携带信号。

或者考虑一个分子。你想预测它是否与蛋白质结合。原子很重要，但真正重要的是原子如何相互键合。结构就是数据。

图神经网络（GNN）是深度学习中增长最快的领域。它们驱动药物发现、社交推荐、欺诈检测和知识图谱推理。每个GNN都建立在相同的基础之上：基本图论。

你需要四件事：
1. 将图表示为矩阵的方法（这样你就可以乘以它们）
2. 遍历算法以探索图结构
3. 拉普拉斯矩阵——谱图论中最重要的单个矩阵
4. 消息传递——使GNN工作的操作

## 概念

### 图：节点和边

图G = (V, E)由顶点（节点）V和边E组成。每条边连接两个节点。

**有向与无向。** 在无向图中，边(u, v)意味着u连接到v且v连接到u。在有向图（有向图）中，边(u, v)意味着u指向v，但不一定相反。

**加权与无权。** 在无权图中，边要么存在要么不存在。在加权图中，每条边有一个数值权重——距离、成本、强度。

| 图类型 | 示例 |
|-----------|---------|
| 无向、无权 | Facebook友谊网络 |
| 有向、无权 | Twitter关注网络 |
| 无向、加权 | 路线图（距离） |
| 有向、加权 | 网页链接（PageRank分数） |

### 邻接矩阵

邻接矩阵A是核心表示。对于具有n个节点的图：

```
A[i][j] = 1    如果存在从节点i到节点j的边
A[i][j] = 0    否则
```

对于无向图，A是对称的：A[i][j] = A[j][i]。对于加权图，A[i][j] = 边(i, j)的权重。

**示例——一个三角形：**

```
节点：0, 1, 2
边：(0,1), (1,2), (0,2)

A = [[0, 1, 1],
     [1, 0, 1],
     [1, 1, 0]]
```

邻接矩阵是每个GNN的输入。A上的矩阵操作对应于图上的操作。

### 度

节点的度是连接到它的边数。对于有向图，你有入度（进入的边）和出度（出去的边）。

度矩阵D是对角的：

```
D[i][i] = 节点i的度
D[i][j] = 0    对于 i != j
```

对于三角形示例：D = diag(2, 2, 2)，因为每个节点连接到其他两个。

度告诉你节点的重要性。高度 = 枢纽节点。网络的度分布揭示其结构。社交网络遵循幂律（少数枢纽，许多叶节点）。随机图具有泊松分布的度。

### BFS和DFS

两种基本的图遍历算法。你两者都需要。

**广度优先搜索（BFS）：** 先探索所有邻居，然后探索邻居的邻居。使用队列（FIFO）。

```
从节点0开始的BFS：
  访问0
  队列：[1, 2]        （0的邻居）
  访问1
  队列：[2, 3]        （添加1的邻居）
  访问2
  队列：[3, 4]        （添加2的邻居）
  访问3
  队列：[4]
  访问4
  队列：[]
```

**深度优先搜索（DFS）：** 尽可能深地探索一条路径，然后回溯。使用栈（LIFO）或递归。

```
从节点0开始的DFS：
  访问0
  栈：[1]
  访问1
  栈：[2, 3]
  访问2
  栈：[3, 4]
  访问4
  栈：[3]
  访问3
  栈：[]
```

**何时使用：**
- BFS：最短路径、层次遍历、连通性检查
- DFS：拓扑排序、环检测、连通分量

### 图拉普拉斯矩阵

拉普拉斯矩阵L是图论中最重要的矩阵。

```
L = D - A

其中 D = 度矩阵，A = 邻接矩阵
```

**性质：**
- L是对称半正定的
- L的最小特征值总是0
- 0特征值的重数等于连通分量数
- 第二小特征值（代数连通度）衡量图的连通性

**对于三角形示例：**

```
D = [[2, 0, 0],
     [0, 2, 0],
     [0, 0, 2]]

A = [[0, 1, 1],
     [1, 0, 1],
     [1, 1, 0]]

L = D - A = [[2, -1, -1],
             [-1, 2, -1],
             [-1, -1, 2]]
```

### 谱聚类

谱聚类使用拉普拉斯矩阵的特征向量来聚类节点。

```
算法：
1. 计算归一化拉普拉斯：L_norm = D^(-1/2) L D^(-1/2)
2. 计算前k个特征向量
3. 将每行视为点，运行k-means
```

**Fiedler向量：** 第二小特征值对应的特征向量。它将图分为两部分。

### GNN消息传递

GNN通过消息传递在图上传播信息。

```
一轮消息传递：
1. 每个节点收集其邻居的消息
2. 聚合消息（求和、平均、最大值）
3. 使用聚合消息更新节点表示

数学上：
H^(l+1) = σ(D^(-1/2) A D^(-1/2) H^(l) W^(l))

其中 H^(l) 是第l层的节点特征矩阵
      W^(l) 是可学习的权重矩阵
```

## 构建它

### 步骤1：图类

```python
class Graph:
    def __init__(self, num_nodes, directed=False):
        self.num_nodes = num_nodes
        self.directed = directed
        self.adj_matrix = [[0] * num_nodes for _ in range(num_nodes)]

    def add_edge(self, u, v, weight=1):
        self.adj_matrix[u][v] = weight
        if not self.directed:
            self.adj_matrix[v][u] = weight

    def get_neighbors(self, node):
        neighbors = []
        for j in range(self.num_nodes):
            if self.adj_matrix[node][j] != 0:
                neighbors.append(j)
        return neighbors

    def degree(self, node):
        return sum(self.adj_matrix[node])

    def __repr__(self):
        return f"Graph({self.num_nodes} nodes)"

# 测试
g = Graph(4, directed=False)
g.add_edge(0, 1)
g.add_edge(1, 2)
g.add_edge(2, 3)
g.add_edge(0, 3)

print(f"图: {g}")
print(f"节点0的邻居: {g.get_neighbors(0)}")
print(f"节点0的度: {g.degree(0)}")
```

### 步骤2：BFS和DFS

```python
from collections import deque

def bfs(graph, start):
    """广度优先搜索"""
    visited = set()
    queue = deque([start])
    visited.add(start)
    order = []

    while queue:
        node = queue.popleft()
        order.append(node)

        for neighbor in graph.get_neighbors(node):
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append(neighbor)

    return order

def dfs(graph, start):
    """深度优先搜索"""
    visited = set()
    order = []

    def dfs_recursive(node):
        visited.add(node)
        order.append(node)
        for neighbor in graph.get_neighbors(node):
            if neighbor not in visited:
                dfs_recursive(neighbor)

    dfs_recursive(start)
    return order

# 测试
g = Graph(5, directed=False)
g.add_edge(0, 1)
g.add_edge(0, 2)
g.add_edge(1, 3)
g.add_edge(2, 4)

print(f"BFS顺序: {bfs(g, 0)}")
print(f"DFS顺序: {dfs(g, 0)}")
```

### 步骤3：拉普拉斯矩阵

```python
import numpy as np

def laplacian_matrix(adj_matrix):
    """计算拉普拉斯矩阵"""
    n = len(adj_matrix)
    degree_matrix = np.zeros((n, n))
    for i in range(n):
        degree_matrix[i, i] = sum(adj_matrix[i])

    return degree_matrix - np.array(adj_matrix)

def normalized_laplacian(adj_matrix):
    """计算归一化拉普拉斯矩阵"""
    n = len(adj_matrix)
    L = laplacian_matrix(adj_matrix)

    D = np.zeros((n, n))
    for i in range(n):
        D[i, i] = sum(adj_matrix[i])

    D_inv_sqrt = np.zeros((n, n))
    for i in range(n):
        if D[i, i] > 0:
            D_inv_sqrt[i, i] = 1 / np.sqrt(D[i, i])

    return D_inv_sqrt @ L @ D_inv_sqrt

# 测试
adj = [[0, 1, 1, 0],
       [1, 0, 1, 0],
       [1, 1, 0, 1],
       [0, 0, 1, 0]]

L = laplacian_matrix(adj)
print("拉普拉斯矩阵:")
print(L)

L_norm = normalized_laplacian(adj)
print("\n归一化拉普拉斯矩阵:")
print(L_norm)

# 特征值
eigenvalues, eigenvectors = np.linalg.eig(L)
print(f"\n特征值: {sorted(eigenvalues)}")
print(f"连通分量数: {sum(1 for x in eigenvalues if abs(x) < 1e-10)}")
```

### 步骤4：谱聚类

```python
import numpy as np

def spectral_clustering(adj_matrix, k):
    """谱聚类"""
    n = len(adj_matrix)
    L_norm = normalized_laplacian(adj_matrix)

    # 计算前k个特征向量
    eigenvalues, eigenvectors = np.linalg.eig(L_norm)
    idx = np.argsort(eigenvalues)[:k]
    U = eigenvectors[:, idx].real

    # 对行进行k-means
    from sklearn.cluster import KMeans
    kmeans = KMeans(n_clusters=k, random_state=0)
    labels = kmeans.fit_predict(U)

    return labels

# 测试
adj = [[0, 1, 1, 0, 0, 0],
       [1, 0, 1, 0, 0, 0],
       [1, 1, 0, 0, 0, 0],
       [0, 0, 0, 0, 1, 1],
       [0, 0, 0, 1, 0, 1],
       [0, 0, 0, 1, 1, 0]]

labels = spectral_clustering(adj, k=2)
print(f"聚类标签: {labels}")
print("预期: 两个簇 [0,0,0,1,1,1] 或类似")
```

### 步骤5：GNN消息传递

```python
import numpy as np

def gnn_message_passing(adj_matrix, features, weights):
    """一轮GNN消息传递"""
    n = len(adj_matrix)

    # 归一化邻接矩阵
    D_inv_sqrt = np.zeros((n, n))
    for i in range(n):
        degree = sum(adj_matrix[i])
        if degree > 0:
            D_inv_sqrt[i, i] = 1 / np.sqrt(degree)

    A_norm = D_inv_sqrt @ np.array(adj_matrix) @ D_inv_sqrt

    # 消息传递：聚合邻居
    aggregated = A_norm @ features

    # 更新：线性变换 + 激活
    output = aggregated @ weights
    output = np.maximum(0, output)  # ReLU

    return output

# 测试
adj = [[0, 1, 0],
       [1, 0, 1],
       [0, 1, 0]]

features = np.array([[1, 0],
                     [0, 1],
                     [1, 1]])

weights = np.array([[0.5, 0.5],
                    [0.5, 0.5]])

output = gnn_message_passing(adj, features, weights)
print("消息传递后:")
print(output)
```

## 使用它

```python
import networkx as nx
import numpy as np

# 创建图
G = nx.karate_club_graph()
print(f"节点数: {G.number_of_nodes()}")
print(f"边数: {G.number_of_edges()}")

# 拉普拉斯矩阵
L = nx.laplacian_matrix(G).toarray()
eigenvalues = np.linalg.eigvalsh(L)
print(f"前5个特征值: {sorted(eigenvalues)[:5]}")

# 谱聚类
from sklearn.cluster import SpectralClustering
sc = SpectralClustering(2, affinity='precomputed')
labels = sc.fit_predict(nx.adjacency_matrix(G).toarray())
print(f"聚类标签: {np.unique(labels, return_counts=True)}")
```

## 练习

1. 实现PageRank算法
2. 实现图注意力网络（GAT）层
3. 使用图卷积进行节点分类
4. 实现图同构测试

## 关键术语

| 术语 | 人们怎么说 | 它实际意味着什么 |
|------|----------------|----------------------|
| 图 | "节点和边" | 由节点和连接它们的边组成的数据结构 |
| 邻接矩阵 | "连接矩阵" | 表示图连接的矩阵 |
| 拉普拉斯矩阵 | "图矩阵" | L = D - A，图论中最重要的矩阵 |
| BFS | "层次遍历" | 逐层探索图 |
| DFS | "深度遍历" | 尽可能深地探索一条路径 |
| 度 | "连接数" | 节点连接的边数 |
| 谱聚类 | "特征向量聚类" | 使用拉普拉斯特征向量进行聚类 |
| 消息传递 | "信息传播" | GNN中在图上传播信息的操作 |
| 连通分量 | "孤立簇" | 图中相互连接的最大节点集 |
| Fiedler向量 | "分割向量" | 第二小特征值对应的特征向量 |