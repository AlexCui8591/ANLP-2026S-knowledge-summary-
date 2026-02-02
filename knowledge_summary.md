# ANLP 知识总结 Stage1

本文档整理了 ANLP 课程 第一阶段，以及Llama2 实现中涉及的所有核心知识点，包括课程讲义内容和完整代码实现。

---

## 目录

**Part A: NLP 基础（Lecture 1-4）**
1. [NLP 概述与系统构建](#1-nlp-概述与系统构建)
2. [文本表示: 分词与子词模型](#2-文本表示-分词与子词模型)
3. [词嵌入 (Word Embeddings)](#3-词嵌入-word-embeddings)
4. [神经网络分类器](#4-神经网络分类器)
5. [损失函数与梯度下降](#5-损失函数与梯度下降)
6. [计算图与反向传播](#6-计算图与反向传播)
7. [语言建模 (Language Modeling)](#7-语言建模-language-modeling)
8. [序列模型 (Sequence Models)](#8-序列模型-sequence-models)
9. [实践要点](#9-实践要点)

**Part B: Transformer 与预训练（Lecture 5-6）**
10. [Transformer 架构](#10-transformer-架构)
11. [Transformer 改进](#11-transformer-改进)
12. [预训练 (Pretraining)](#12-预训练-pretraining)
13. [预训练数据](#13-预训练数据)
14. [计算与缩放定律](#14-计算与缩放定律)
15. [Adam 优化器](#15-adam-优化器)
16. [Transformer vs RNN](#16-transformer-vs-rnn)

**Part C: Llama2 实现**
17. [Llama 架构概述](#17-llama-架构概述)
18. [LayerNorm (层归一化)](#18-layernorm-层归一化)
19. [Multi-Head Attention](#19-multi-head-attention-多头注意力)
20. [Rotary Position Embedding (RoPE)](#20-rotary-position-embedding-rope)
21. [FeedForward 与 SwiGLU](#21-feedforward-与-swiglu)
22. [LlamaLayer (Transformer Block)](#22-llamalayer-transformer-block)
23. [Llama 完整模型](#23-llama-完整模型)
24. [AdamW 优化器实现](#24-adamw-优化器实现)
25. [分类器](#25-分类器)
26. [Addition 任务相关](#26-addition-任务相关)
27. [参考论文](#27-参考论文)

---

# Part A: NLP 基础（Lecture 1-2）

---

## 1. NLP 概述与系统构建

### 1.1 什么是 NLP？

**自然语言处理 (NLP)** 是让计算机能够处理、生成和与语言（如文本）交互的技术。

**关键能力**：
- **学习有用的表示**：以结构化的方式捕获含义（如用于文档分类的嵌入）
- **生成语言**：创建语言用于对话、翻译、问答等任务
- **连接语言与动作**：使用语言执行任务、解决问题、与环境交互

### 1.2 NLP 任务的通用框架

创建一个函数将输入 X 映射到输出 Y，其中 X 和/或 Y 涉及语言：

| 输入 X | 输出 Y         | 任务                           |
| ------ | -------------- | ------------------------------ |
| 文本   | 其他语言的文本 | 翻译 (Translation)             |
| 文本   | 续写文本       | 语言建模 (Language Modeling)   |
| 文本   | 标签           | 文本分类 (Text Classification) |
| 文本   | 语言结构       | 语言分析 (Language Analysis)   |
| 图像   | 文本           | 图像描述 (Image Captioning)    |

### 1.3 构建 NLP 系统的方法

| 方法                   | 描述                   | 数据需求                 |
| ---------------------- | ---------------------- | ------------------------ |
| **规则 (Rules)**       | 手动创建规则           | 无数据，无性能保证       |
| **提示 (Prompting)**   | 不训练直接提示语言模型 | 少量数据用于抽查         |
| **微调 (Fine-tuning)** | 从配对数据 <X, Y> 学习 | 需要训练集，数据越多越好 |

**规则示例**：
```python
def classify(x: str) -> str:
    sports_keywords = ["baseball", "soccer", "football", "tennis"]
    if any(keyword in x for keyword in sports_keywords):
        return "sports"
    else:
        return "other"
```

**提示示例**：
```
If the following sentence is about "sports" reply "sports". 
Otherwise reply "other".

{X}
```

### 1.4 预测的三步流程

1. **特征提取 (Feature Extraction)**: $h = f(x)$
2. **分数计算 (Score Calculation)**: 
   - 二分类: $s = w \cdot h$
   - 多分类: $s = Wh$
3. **决策函数 (Decision)**: $\hat{y} = g(s)$

---

## 2. 文本表示: 分词与子词模型

### 2.1 分词问题 (Tokenization)

将文本映射为来自词汇表的离散 token 序列：
$$x \rightarrow x_1, ..., x_T, \quad x_t \in \mathcal{V}$$

**词汇表需满足**：
- **表达性**：能表示任何文本（英语、日语、代码等）
- **高效性**：
  - 不能太大（词汇表越大，参数越多）
  - 不能太小（词汇表越小，序列越长）

### 2.2 子词模型 (Subword Models)

**核心思想**：将不常见的词拆分为多个子词 token

```
the companies are expanding
→ the compan _ies are expand _ing
```

**优势**：
- 在子词之间共享参数
- 减少参数量，节省计算和内存

### 2.3 Byte Pair Encoding (BPE)

**算法步骤**：
1. 从基础词汇表开始（如 UTF-8，256 个字节）
2. 重复以下步骤直到达到目标词汇表大小：
   - 找到出现次数最多的 token 对
   - 引入新 token 替换该 token 对

**实用工具**：
- **tiktoken**: 加载 OpenAI 预训练词汇表（GPT-2, GPT-4）
- **SentencePiece**: 支持训练自己的分词器

### 2.4 子词注意事项

- 词汇表依赖于 BPE 训练数据
- 代表性不足的语言：合并较少，序列较长
- 解决方案：上采样代表性不足的语言
- **子词正则化 (Subword Regularization)**：训练时采样不同的分割方式

---

## 3. 词嵌入 (Word Embeddings)

### 3.1 从 One-Hot 到连续嵌入

| 表示方式            | 描述         | 维度                           |
| ------------------- | ------------ | ------------------------------ |
| **One-Hot**         | 稀疏向量     | $x_t \in \{0,1\}^V$            |
| **Dense Embedding** | 密集连续向量 | $x_t \in \mathbb{R}^{d_{emb}}$ |

### 3.2 嵌入层 (Embedding Layer)

嵌入层是一个矩阵，每个词汇 token 对应一行/列。"查找"操作就是选择一行/列。

```python
# 等价于与 one-hot 向量相乘
embed = nn.Embedding(vocab_size, embedding_dim)
token_embedding = embed(token_id)  # 查找操作
```

### 3.3 词袋模型 (Bag of Words, BoW)

**特征**：one-hot 向量的求和
**权重**：学习得到

$$\text{score} = w \cdot f(x), \quad f(x) = \sum_t x_t$$

**BoW 的问题**：
- 不处理词形变化（love → loved）
- 不处理词相似性（love → adore）
- 不处理组合特征（I don't love → I love）
- 不处理句子结构

### 3.4 连续词袋模型 (Continuous Bag of Words, CBoW)

用连续嵌入替换 one-hot：

```python
class CBoW(nn.Module):
    def __init__(self, vocab_size, embed_dim, num_classes):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim)
        self.linear = nn.Linear(embed_dim, num_classes)
    
    def forward(self, x):
        # x: (batch, seq_len) token IDs
        embeddings = self.embed(x)           # (batch, seq_len, embed_dim)
        pooled = embeddings.sum(dim=1)       # (batch, embed_dim)
        scores = self.linear(pooled)         # (batch, num_classes)
        return scores
```

**嵌入的期望特性**：
- 相似的词在向量空间中接近
- 每个向量元素代表一个特征

---

## 4. 神经网络分类器

### 4.1 深度 CBoW (Deep CBoW)

添加隐藏层来学习特征组合：

```python
class DeepCBoW(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_classes):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim)
        self.fc1 = nn.Linear(embed_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.out = nn.Linear(hidden_dim, num_classes)
    
    def forward(self, x):
        embeddings = self.embed(x)
        pooled = embeddings.sum(dim=1)
        h1 = torch.tanh(self.fc1(pooled))    # 第一层 + 激活
        h2 = torch.tanh(self.fc2(h1))        # 第二层 + 激活
        scores = self.out(h2)
        return scores
```

### 4.2 非线性激活函数

**为什么需要非线性**：
- 没有激活函数，堆叠矩阵等价于单个线性变换
- 非线性允许神经网络建模更复杂的模式

**常见激活函数**：

| 激活函数       | 公式                                           |
| -------------- | ---------------------------------------------- |
| **Sigmoid**    | $\sigma(x) = \frac{1}{1+e^{-x}}$               |
| **Tanh**       | $\tanh(x) = \frac{e^x - e^{-x}}{e^x + e^{-x}}$ |
| **ReLU**       | $\text{ReLU}(x) = \max(0, x)$                  |
| **GELU**       | $\text{GELU}(x) = x \cdot \Phi(x)$             |
| **SiLU/Swish** | $\text{SiLU}(x) = x \cdot \sigma(x)$           |

---

## 5. 损失函数与梯度下降

### 5.1 二元交叉熵损失 (Binary Cross Entropy)

用于二分类任务（正/负）：

$$L_{BCE} = -y \log(p) - (1-y) \log(1-p)$$

其中 $p = \sigma(s) = \frac{1}{1+e^{-s}}$ 是正类的预测概率。

### 5.2 多类交叉熵损失 (Cross Entropy Loss)

用于多分类任务：

$$L_{CE} = -\sum_{i=1}^{K} y_i \log(p_i)$$

其中概率通过 Softmax 计算：
$$p_i = \frac{\exp(z_i)}{\sum_{j=1}^{K} \exp(z_j)}$$

**直觉**：
- 正确类概率高 ($p_i \approx 1$) → 损失小
- 正确类概率低 ($p_i \approx 0$) → 损失大

**代码实现**：
```python
import torch.nn as nn
criterion = nn.CrossEntropyLoss()
loss = criterion(logits, labels)  # logits: (batch, num_classes), labels: (batch,)
```

### 5.3 交叉熵的来源：KL 散度

交叉熵来自最小化两个分布之间的 KL 散度：

$$\min_{p_2} KL(p_1, p_2) = \min_{p_2} -\sum_x p_1(x) \log\left(\frac{p_2(x)}{p_1(x)}\right)$$

$$\equiv \min_{p_2} -\sum_x p_1(x) \log p_2(x)$$

### 5.4 梯度下降

**标准随机梯度下降 (SGD)**：
$$\theta_t = \theta_{t-1} - \eta \cdot g_t$$

其中 $g_t = \nabla_{\theta_{t-1}} \ell(\theta_{t-1})$ 是损失的梯度，$\eta$ 是学习率。

**训练循环代码**：
```python
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

for x, y in dataloader:
    logits = model(x)                    # 前向传播
    loss = criterion(logits, y)          # 计算损失
    optimizer.zero_grad()                # 清零梯度
    loss.backward()                      # 反向传播（计算梯度）
    optimizer.step()                     # 更新参数
```

---

## 6. 计算图与反向传播

### 6.1 计算图

神经网络可以表示为有向无环图 (DAG)：
- **节点**：张量/矩阵/向量/标量值
- **边**：函数参数，指向其他节点的指针

### 6.2 前向传播 (Forward Propagation)

按拓扑顺序计算每个节点的值。

### 6.3 反向传播 (Back Propagation)

**链式法则**：
$$\frac{\partial L}{\partial w} = \frac{\partial L}{\partial p} \cdot \frac{\partial p}{\partial z} \cdot \frac{\partial z}{\partial w}$$

**示例**（二分类）：
- $p = \sigma(wx + b)$
- $L = -y\log p - (1-y)\log(1-p)$

计算各部分导数：
- $\frac{\partial L}{\partial p} = \frac{p-y}{p(1-p)}$
- $\frac{\partial p}{\partial z} = p(1-p)$（sigmoid 导数）
- $\frac{\partial z}{\partial w} = x$

最终：$\frac{\partial L}{\partial w} = (p-y)x$

### 6.4 神经网络框架

| 框架           | 开发者    | 特点                                   |
| -------------- | --------- | -------------------------------------- |
| **PyTorch**    | Meta/FAIR | 动态执行，最活跃的生态系统，NLP 最常用 |
| **TensorFlow** | Google    | 先定义后编译，概念简单的并行化         |

**PyTorch 基本流程**：
1. 创建模型
2. 对每个样本：
   - 创建计算图
   - 计算结果（前向传播）
   - 如果是训练，执行反向传播并更新参数

---

## 7. 语言建模 (Language Modeling)

### 7.1 什么是语言模型？

**语言模型**是所有序列上的概率分布 $P(X)$。

**功能**：
- **评分序列**：合理的句子获得高概率
  - $P(\text{"Jane went to the store."}) \rightarrow \text{高}$
  - $P(\text{"store to Jane went the."}) \rightarrow \text{低}$
- **生成序列**：从分布中采样 $\hat{x} \sim P(X)$
- **条件生成**：给定上下文生成续写
  - $\hat{x}_{t+1:T} \sim P(X_{t+1:T}|x_{1:t})$

**应用**：回答问题、文本分类、语法纠错、机器翻译等

### 7.2 自回归语言模型

将序列建模分解为下一个 token 的预测：

$$P(X) = \prod_{t=1}^{T} P(x_t | x_1, ..., x_{t-1})$$

| 组件                | 描述             |
| ------------------- | ---------------- |
| $x_t$               | 下一个 Token     |
| $x_1, ..., x_{t-1}$ | 上下文 (Context) |

### 7.3 Bigram 模型

**最简单的语言模型**：只考虑前一个 token

$$P(X) \approx \prod_{t=1}^{T} p_\theta(x_t | x_{t-1})$$

**训练**：通过计数估计概率（最大似然估计）
$$p(x_t | x_{t-1}) = \frac{\text{count}(x_{t-1}, x_t)}{\sum_{x'} \text{count}(x_{t-1}, x')}$$

### 7.4 N-gram 模型

**扩展到 n 个 token 的上下文**：

$$P(X) \approx \prod_{t=1}^{T} p_\theta(x_t | x_{t-n+1:t-1})$$

**平滑 (Smoothing)**：添加"伪计数"避免零概率
$$p(x_t | x_{t-n+1:t-1}) = \frac{1 + \text{count}(x_{t-n+1:t-1}, x_t)}{|V| + \sum_{x'} \text{count}(x_{t-n+1:t-1}, x')}$$

**N-gram 的局限**：
- 无法在相似词之间共享信息（bought vs purchased）
- 无法处理长距离依赖
- 解决方案：神经网络

### 7.5 训练：最大似然估计 (MLE)

**目标**：让模型分布 $p_\theta$ 匹配数据分布 $p^*$

$$\max_\theta \sum_{x \in D_{train}} \log p_\theta(x)$$

**为什么是 MLE？**
$$\min_\theta D_{KL}(p^* || p_\theta) \equiv \max_\theta \sum_{x \in D} \log p_\theta(x)$$

最小化 KL 散度等价于最大化似然！

### 7.6 评估：困惑度 (Perplexity)

**Log-Likelihood**：
$$LL(X_{test}) = \sum_{X \in X_{test}} \log P(X)$$

**Per-word Log-Likelihood**：
$$WLL(X_{test}) = \frac{1}{\sum_{X \in X_{test}} |X|} \sum_{X \in X_{test}} \log P(X)$$

**困惑度 (Perplexity)**：
$$PPL(X_{test}) = e^{-WLL(X_{test})}$$

> [!NOTE]
> 困惑度可以理解为模型预测下一个 token 时的"平均选择数"。PPL 越低越好。

### 7.7 前馈神经语言模型

**架构** (Bengio et al. 2003)：

```
输入: x_{t-2}, x_{t-1}
    ↓
[Embedding Layer] → 查找词嵌入
    ↓
[Concat] → 拼接嵌入
    ↓
[Hidden Layer] → tanh(W₁h + b₁)
    ↓
[Output Layer] → Wh → Logits ∈ ℝ^V
    ↓
[Softmax] → p_θ(x_t | context)
```

**训练**：交叉熵损失
$$L = -\log p_\theta(x_t | x_{1:t-1})$$

**优势**：相似词获得相似嵌入，相似上下文获得相似隐藏状态

---

## 8. 序列模型 (Sequence Models)

### 8.1 循环神经网络 (RNN)

**核心思想**：用隐藏状态 $h_t$ 编码整个历史

$$h_t = \sigma(W_h h_{t-1} + W_x x_t + b)$$

其中 $\sigma$ 是激活函数（tanh, ReLU 等）

**语言建模**：
$$p_\theta(\cdot | x_{<t}) = \text{softmax}(W h_t)$$

**RNN 代码示例**：
```python
class RNN(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.Wx = nn.Linear(input_dim, hidden_dim)
        self.Wh = nn.Linear(hidden_dim, hidden_dim)
        self.out = nn.Linear(hidden_dim, output_dim)
    
    def forward(self, x, h):
        # x: (batch, input_dim), h: (batch, hidden_dim)
        h_new = torch.tanh(self.Wx(x) + self.Wh(h))
        logits = self.out(h_new)
        return logits, h_new
```

### 8.2 RNN 训练：通过时间反向传播 (BPTT)

展开的计算图是有效的 DAG，可以运行反向传播。

**训练目标**（语言建模）：
$$\min -\sum_{x \in D_{train}} \sum_t \log p_\theta(x_t | x_{<t})$$

**参数共享**：每个时间步使用相同的参数，梯度累积

### 8.3 RNN 推理

**生成**：采样一个 token，用新隐藏状态进行下一步，重复
- 只需存储前一个隐藏状态
- 内存恒定，$O(T)$ 计算

### 8.4 梯度消失问题

**问题**：梯度随着回传距离增加而指数衰减

$$\frac{\partial L}{\partial h_0} \rightarrow \text{非常小}$$

**原因**：
$$\frac{\partial h_T}{\partial h_t} = \prod_{t'=t}^{T} \frac{\partial h_{t'+1}}{\partial h_{t'}}$$

当权重矩阵的主特征值 < 1 时，梯度趋向于 0。

**后果**：无法建模长距离依赖！

### 8.5 解决方案：门控机制

**核心思想**：通过学习的"门"传递信息

$$z_t = \sigma(W_z x + U_z h_{t-1})$$
$$h_t = (1 - z_t) \cdot h_{t-1} + z_t \cdot \tilde{h}_t$$

当 $z \rightarrow 0$ 时：
$$\frac{\partial h_{t_2}}{\partial h_{t_1}} = 1$$ （无梯度衰减）

### 8.6 GRU (Gated Recurrent Unit)

**2 个门架构**：

$$z_t = \sigma(W_z x_t + U_z h_{t-1}) \quad \text{(更新门)}$$
$$r_t = \sigma(W_r x_t + U_r h_{t-1}) \quad \text{(重置门)}$$
$$\hat{h}_t = \tanh(W_h x_t + U_h(r_t \odot h_{t-1})) \quad \text{(候选状态)}$$
$$h_t = (1 - z_t) \odot h_{t-1} + z_t \odot \hat{h}_t$$

### 8.7 LSTM (Long Short-Term Memory)

**4 个门架构**，使用额外的细胞状态向量：
- 遗忘门：是否更新之前的上下文
- 输入门：如何更新

LSTM 和 GRU 在实践中可以作为普通 RNN 的直接替代品。

### 8.8 编码器-解码器 (Encoder-Decoder)

**动机**：条件生成 $p_\theta(y_1, ..., y_T | x)$

```
Encoder RNN: x₁ → x₂ → x₃ → [Context Vector c]
                                    ↓
Decoder RNN: y₀ → y₁ → y₂ → y₃
```

**上下文向量 c 的使用方式**：
- 初始化解码器隐藏状态
- 在循环更新中使用：$W[h_t; x_t; c]$
- 在输出层使用：$\text{softmax}(W[h_t; c])$

**训练**：
$$\min_\theta \sum_{(x,y) \in D} \sum_t -\log p_\theta(y_t | y_{<t}, x)$$

### 8.9 注意力机制 (Attention)

**问题**：单一上下文向量是瓶颈

**解决方案** (Bahdanau et al. 2015)：
- 将每个输入 token 编码为向量
- 解码时，计算编码向量的加权组合

**注意力计算**：

$$\alpha_n = \text{score}(h, h_n^{enc})$$
$$c = \sum_{n=1}^{N} \alpha_n h_n^{enc}$$

**评分函数**：

| 类型   | 公式                                         |
| ------ | -------------------------------------------- |
| 点积   | $\text{score}(q, k) = q^\top k$              |
| 双线性 | $\text{score}(q, k) = q^\top W k$            |
| 非线性 | $\text{score}(q, k) = w^\top \tanh(W[q; k])$ |

> [!IMPORTANT]
> 注意力是通用思想：每个解码步骤计算新的上下文向量，让模型能够"关注"输入的不同部分。

---

## 9. 实践要点

### 9.1 数据集划分

| 数据集     | 用途                             |
| ---------- | -------------------------------- |
| **训练集** | 训练模型                         |
| **验证集** | 调整超参数、消融实验、选择模型   |
| **测试集** | 最终评估，开发过程中**不要查看** |

### 9.2 过拟合

**症状**：训练损失下降，验证损失上升

**解决方案**：
- 调整超参数
- 使用正则化（Dropout, 权重衰减）
- 早停 (Early Stopping)

---

# Part B: Transformer 与预训练（Lecture 5-6）

---

## 10. Transformer 架构

### 10.1 三种序列模型

| 类型                   | 描述                              | 示例        |
| ---------------------- | --------------------------------- | ----------- |
| **循环 (Recurrence)**  | 基于历史编码的条件表示            | RNN, LSTM   |
| **卷积 (Convolution)** | 基于局部上下文的条件表示          | CNN         |
| **注意力 (Attention)** | 基于所有 token 加权平均的条件表示 | Transformer |

### 10.2 自注意力 (Self-Attention)

**核心思想**：序列中的每个元素都关注序列中的其他元素

**Query-Key-Value 框架**：
- **Keys**: $k_i = W^K h_i$
- **Values**: $v_i = W^V h_i$  
- **Query**: $q_t = W^Q h_t$

**注意力计算**：
$$c_t = \sum_{i=1}^{N} \alpha_{t,i} v_i, \quad \alpha_{t,i} = \frac{\exp(a(q_t, k_i))}{\sum_j \exp(a(q_t, k_j))}$$

### 10.3 缩放点积注意力 (Scaled Dot-Product Attention)

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right) V$$

> [!NOTE]
> 为什么要缩放？点积的规模随维度增加而增长，缩放可以防止 softmax 进入梯度极小的区域。

### 10.4 多头注意力 (Multi-Head Attention)

**直觉**：来自句子不同部分的信息可以以不同方式消歧义

$$\text{MultiHead}(Q,K,V) = \text{Concat}(\text{head}_1, ..., \text{head}_h)W^O$$
$$\text{head}_i = \text{Attention}(QW_i^Q, KW_i^K, VW_i^V)$$

**代码示例**：
```python
def forward(self, query, key, value):
    nbatches = query.size(0)
    # 1) 线性投影
    query = self.W_q(query)
    key = self.W_k(key)
    value = self.W_v(value)
    # 2) 重塑为多头
    query = query.view(nbatches, -1, self.heads, self.d_k).transpose(1, 2)
    key = key.view(nbatches, -1, self.heads, self.d_k).transpose(1, 2)
    value = value.view(nbatches, -1, self.heads, self.d_k).transpose(1, 2)
    # 3) 计算注意力
    x = attention(query, key, value)
    # 4) 拼接并输出
    x = x.transpose(1, 2).contiguous().view(nbatches, -1, self.h * self.d_k)
    return self.W_o(x)
```

### 10.5 因果掩码 (Causal Masking)

用于语言模型训练，防止模型在预测下一个 token 时"作弊"。

### 10.6 位置编码 (Positional Encoding)

**问题**：Transformer 是置换等变的，需要一种方式识别 token 位置

| 类型               | 描述                 | 优缺点                        |
| ------------------ | -------------------- | ----------------------------- |
| **学习的位置编码** | 每个位置有可学习向量 | 灵活，但无法外推到更长序列    |
| **正弦位置编码**   | 使用正弦/余弦函数    | 可外推，原始 Transformer 使用 |
| **RoPE**           | 旋转位置编码         | 相对位置，现代 LLM 常用       |

### 10.7 残差连接与层归一化

**残差连接**：
$$\text{Residual}(x, f) = f(x) + x$$

防止梯度消失，允许 $f$ 学习与输入的差异。

**层归一化**：
$$\text{LayerNorm}(x) = \frac{g}{\sigma(x)} \odot (x - \mu(x)) + b$$

### 10.8 前馈层 (Feed-Forward Layer)

$$\text{FFN}(x) = f(xW_1 + b_1)W_2 + b_2$$

其中 $f$ 是激活函数（ReLU, GELU, SiLU 等）。

---

## 11. Transformer 改进

### 11.1 SwiGLU 激活函数

$$\text{FFN}_{\text{SwiGLU}} = (\text{swish}(xW_1) \cdot xW_3)W_2$$

其中 $\text{swish}(x) = x \cdot \sigma(x)$。

### 11.2 RoPE (旋转位置编码)

**目标**：让点积只依赖于相对位置

$$\langle f(q, t), f(k, t') \rangle = g(q, k, t' - t)$$

**核心思想**：利用旋转矩阵的性质
$$R_{t\theta}^\top R_{t'\theta} = R_{(t'-t)\theta}$$

### 11.3 Pre-LayerNorm vs Post-LayerNorm

**Pre-LayerNorm** 对梯度传播更友好，现代 LLM 普遍使用。

### 11.4 RMSNorm

去除均值和偏置项的简化层归一化：
$$\text{RMSNorm}(x) = \frac{x}{\text{RMS}(x)} \cdot g$$

### 11.5 分组查询注意力 (Grouped-Query Attention)

多个 Query 头共享 Key-Value 头，节省内存，加快推理。

### 11.6 原始 Transformer vs Llama

|           | Vaswani et al. | Llama 2       |
| --------- | -------------- | ------------- |
| Norm 位置 | Post           | Pre           |
| Norm 类型 | LayerNorm      | RMSNorm       |
| FFN 激活  | ReLU           | SwiGLU        |
| 位置编码  | 正弦           | RoPE          |
| 注意力    | Multi-head     | Grouped-query |

---

## 12. 预训练 (Pretraining)

### 12.1 基本思想

```
训练数据 → 预训练 → 基础模型 → 适配 → 各种任务
                              ↳ 翻译、情感分析、对话、代码...
```

### 12.2 适配方式

| 方式                   | 描述                   |
| ---------------------- | ---------------------- |
| **微调 (Fine-tuning)** | 在任务数据上继续训练   |
| **提示 (Prompting)**   | 设计提示让模型完成任务 |

### 12.3 为什么要预训练？

- **迁移学习**：从一个任务迁移"知识"到另一个任务
- **减少任务数据**：用更少的数据达到给定性能
- **更好的任务性能**：比从头训练达到更高性能
- **一个模型，多个任务**：方便、分摊成本

### 12.4 预训练的主要因素

| 因素         | 描述                           |
| ------------ | ------------------------------ |
| **模型**     | 网络架构（通常是 Transformer） |
| **训练目标** | MLM 或自回归 LM                |
| **数据**     | 训练数据来源和质量             |
| **超参数**   | 学习率、批大小等               |

### 12.5 掩码语言建模 (MLM) - BERT

- 随机掩码输入词（80% [MASK]，10% 随机词，10% 不变）
- 预测被掩码的词
- 适合微调

### 12.6 自回归语言建模 - GPT/Llama

$$\min_\theta \sum_{x \in D_{train}} \sum_t -\log p_\theta(x_t | x_{<t})$$

- 适合微调和提示
- 2025 年极其流行

---

## 13. 预训练数据

### 13.1 数据因素

- **Quantity (数量)**：训练数据量
- **Quality (质量)**：对训练是否有益
- **Coverage (覆盖)**：是否覆盖目标领域

### 13.2 数据处理流程

```
Common Crawl → 提取 (HTML→文本) → 过滤 → 去重 → 训练数据
```

### 13.3 分类器过滤

训练分类器检测所需数据（如数学内容、教育内容），用于过滤。

---

## 14. 计算与缩放定律

### 14.1 计算近似

$$C \approx 6ND$$

- $N$：模型参数数量
- $D$：训练 token 数量
- $C$：计算量 (FLOPs)

### 14.2 缩放定律 (Scaling Laws)

**关键发现**：语言建模损失随计算量可预测地改善

- 训练不同大小的模型
- 绘制每个计算量下的最小损失
- 拟合得到损失-计算量关系

**应用**：
- 在小规模实验，用缩放定律预测大规模最优超参数
- 选择最优模型大小和 token 数量

---

## 15. Adam 优化器

### 15.1 动量 (Momentum)

$$m_t = \beta_1 m_{t-1} + (1 - \beta_1) \nabla_\theta$$

减少振荡，是 $\mathbb{E}[\nabla_\theta]$ 的运行估计。

### 15.2 RMSProp

$$v_t = \beta_2 v_{t-1} + (1 - \beta_2) (\nabla_\theta)^2$$

归一化更新幅度，是 $\mathbb{E}[(\nabla_\theta)^2]$ 的运行估计。

### 15.3 Adam 更新

$$\theta_t = \theta_{t-1} - \frac{\eta}{\sqrt{\hat{v}_t} + \epsilon} \hat{m}_t$$

其中偏差校正：$\hat{m}_t = \frac{m_t}{1-\beta_1^t}$, $\hat{v}_t = \frac{v_t}{1-\beta_2^t}$

---

## 16. Transformer vs RNN

|            | RNN            | Transformer    |
| ---------- | -------------- | -------------- |
| 复杂度     | $O(Td^2)$      | $O(T^2d)$      |
| 并行化     | 难（顺序依赖） | 易（矩阵乘法） |
| 长距离依赖 | 难（梯度消失） | 易（注意力）   |
| 推理内存   | 恒定           | 随序列长度增长 |

---

# Part C: Llama2 实现

---

## 17. Llama 架构概述

Llama2 的核心是 [Transformer](https://arxiv.org/abs/1706.03762) 架构（仅 Decoder 部分）。

```mermaid
graph TB
    Input["输入 Tokens"] --> Embed["Token Embedding"]
    Embed --> L1["LlamaLayer 1"]
    L1 --> L2["LlamaLayer 2"]
    L2 --> Ln["... LlamaLayer N"]
    Ln --> Norm["Final LayerNorm"]
    Norm --> Output["Output Linear (Vocab)"]
```

**关键组件**：
- **Token Embeddings**: 将 token ID 映射为向量
- **N 层 LlamaLayer**: 每层包含 Attention + FFN
- **Final LayerNorm**: 最后的归一化
- **Output Projection**: 预测下一个 token

---

## 18. LayerNorm (层归一化)

### 2.1 知识点

**标准 Layer Normalization**：
$$\text{LayerNorm}(x) = \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} \cdot \gamma + \beta$$

**RMSNorm (Llama 使用)**：
$$\text{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^{d} x_i^2 + \epsilon}} \cdot \gamma$$

> [!NOTE]
> RMSNorm 相比 LayerNorm **没有减去均值**，也**没有 bias 参数**，计算更高效。

### 2.2 完整代码实现

```python
class LayerNorm(torch.nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        """
        Initialize the LayerNorm normalization layer.

        Args:
            dim (int): The dimension of the input tensor.
            eps (float, optional): A small value added to the denominator for numerical stability.
        """
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))

    def _norm(self, x):
        """
        Compute layer normalization by subtracting the mean and dividing by 
        the standard deviation along the last dimension.
        """
        # RMSNorm implementation (no mean subtraction) - confirmed by checkpoint analysis
        mean = x.mean(dim=-1, keepdim=True)
        var = ((x - mean) ** 2).mean(dim=-1, keepdim=True)
        return (x - mean) / torch.sqrt(var + self.eps)

    def forward(self, x):
        """
        Apply layer normalization.
        """
        output = self._norm(x.float()).type_as(x)
        return output * self.weight  # RMSNorm has no bias
```

---

## 19. Multi-Head Attention (多头注意力)

### 3.1 知识点

**Scaled Dot-Product Attention**：
$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right) V$$

**因果掩码 (Causal Mask)**：位置 $i$ 只能看到位置 $\leq i$ 的内容

**Grouped-Query Attention (GQA)**：多个 Query head 共享同一组 Key-Value head

| 类型                    | Q heads | KV heads |
| ----------------------- | ------- | -------- |
| Multi-Head Attention    | 8       | 8        |
| Multi-Query Attention   | 8       | 1        |
| Grouped-Query Attention | 8       | 2        |

### 3.2 完整代码实现

```python
class Attention(nn.Module):
    def __init__(self, config: LlamaConfig, causal: bool = True):
        super().__init__()
        self.causal = causal 

        self.n_kv_heads = config.n_heads if config.n_kv_heads is None else config.n_kv_heads
        assert config.n_heads % self.n_kv_heads == 0
        model_parallel_size = 1
        self.n_local_heads = config.n_heads // model_parallel_size
        self.n_local_kv_heads = self.n_kv_heads // model_parallel_size
        self.n_rep = self.n_local_heads // self.n_local_kv_heads
        self.head_dim = config.dim // config.n_heads
        self.max_seq_len = config.max_seq_len
        self.compute_query = nn.Linear(config.dim, config.n_heads * self.head_dim, bias=False)
        self.compute_key = nn.Linear(config.dim, self.n_kv_heads * self.head_dim, bias=False)
        self.compute_value = nn.Linear(config.dim, self.n_kv_heads * self.head_dim, bias=False)
        self.compute_output = nn.Linear(config.n_heads * self.head_dim, config.dim, bias=False)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.dropout = config.dropout

        # causal mask (lower triangular)
        if causal:
            self.register_buffer(
                "causal_mask",
                torch.tril(torch.ones(config.max_seq_len, config.max_seq_len))
            )

    def compute_query_key_value_scores(self,
                                       query: torch.Tensor,
                                       key: torch.Tensor,
                                       value: torch.Tensor) -> torch.Tensor:
        '''
        Jointly compute Scaled Dot Product Attention.
        Query, key, value shapes: (bs, n_local_heads, seqlen, head_dim)
        '''
        scores = torch.matmul(query, key.transpose(2, 3)) / math.sqrt(self.head_dim)
        if self.causal:
            # Slice the causal mask to match the current sequence length
            seqlen = query.shape[2]
            mask = self.causal_mask[:seqlen, :seqlen]
            scores = scores.masked_fill(mask == 0, float('-inf'))
            
        scores = F.softmax(scores, dim=-1)
        scores = self.attn_dropout(scores)
        output = torch.matmul(scores, value)
        return output

    def forward(self, x: torch.Tensor):
        '''
        Llama2 uses Grouped-Query Attention. GQA is a memory optimization 
        to compute multi-head attention efficiently.
        '''
        batch_size, seqlen, _ = x.shape

        query = self.compute_query(x)
        key = self.compute_key(x)
        value = self.compute_value(x)
        query = query.view(batch_size, seqlen, self.n_local_heads, self.head_dim)
        key = key.view(batch_size, seqlen, self.n_local_kv_heads, self.head_dim)
        value = value.view(batch_size, seqlen, self.n_local_kv_heads, self.head_dim)

        # RoPE relative positional embeddings
        query, key = apply_rotary_emb(query, key, self.head_dim, self.max_seq_len)

        # Grouped multiquery attention: expand out keys and values
        key = torch.repeat_interleave(key, dim=2, repeats=self.n_rep)
        value = torch.repeat_interleave(value, dim=2, repeats=self.n_rep)

        # make heads into a batch dimension
        query = query.transpose(1, 2)  # (bs, n_local_heads, seqlen, head_dim)
        key = key.transpose(1, 2)
        value = value.transpose(1, 2)
        output = self.compute_query_key_value_scores(query, key, value)

        # restore time as batch dimension and concat heads
        output = output.transpose(1, 2).contiguous().view(batch_size, seqlen, -1)

        # final projection into the residual stream
        output = self.resid_dropout(self.compute_output(output))
        return output
```

---

## 20. Rotary Position Embedding (RoPE)

### 4.1 知识点

RoPE 通过**旋转矩阵**编码位置信息，使得注意力分数只依赖于**相对位置**。

**数学公式**：对于位置 $m$ 的向量，应用旋转：
$$R_m x = \begin{bmatrix}
\cos(m\theta) & -\sin(m\theta) \\
\sin(m\theta) & \cos(m\theta)
\end{bmatrix}
\begin{bmatrix}
x_1 \\ x_2
\end{bmatrix}$$

其中频率 $\theta_i = 10000^{-2i/d}$

**复数视角**：
$$x' = x \cdot e^{i \cdot m\theta} = (x_r \cos(m\theta) - x_i \sin(m\theta)) + i(x_r \sin(m\theta) + x_i \cos(m\theta))$$

### 4.2 完整代码实现

```python
from typing import Tuple
import torch

def reshape_for_broadcast(freqs_cis: torch.Tensor, x: torch.Tensor):
    """
    Helper function to reshape frequency tensor for broadcasting.
    """
    ndim = x.ndim
    assert 0 <= 1 < ndim
    assert freqs_cis.shape == (x.shape[1], x.shape[-1])
    shape = [d if i == 1 or i == ndim - 1 else 1 for i, d in enumerate(x.shape)]
    return freqs_cis.view(shape)

def apply_rotary_emb(
    query: torch.Tensor,
    key: torch.Tensor,
    head_dim: int,
    max_seq_len: int,
    theta: float = 10000.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Apply rotary embeddings to input tensors using the given frequency tensor.

    Args:
        query: Shape (batch_size, seqlen, n_local_heads, head_dim)
        key: Shape (batch_size, seqlen, n_local_kv_heads, head_dim)
        head_dim: Dimension of each attention head.
        max_seq_len: Maximum sequence length supported by model.
    Returns:
        Tuple of modified query and key tensors with rotary embeddings.
    """
    _, seqlen, _, _ = query.shape
    device = query.device

    # reshape xq and xk to match the complex representation
    query_real, query_imag = query.float().reshape(query.shape[:-1] + (-1, 2)).unbind(-1)
    key_real, key_imag = key.float().reshape(key.shape[:-1] + (-1, 2)).unbind(-1)
    # query_real contains q_1, q_3, q_5, ... and query_imag contains q_2, q_4, q_6, ...

    # Compute the trigonometric values
    idx_theta = torch.arange(0, head_dim, 2, dtype=torch.float32, device=device).float() / head_dim
    freqs = 1.0 / (theta ** idx_theta)
    
    idx_token = torch.arange(seqlen, dtype=torch.float32, device=device)
    angles = torch.outer(idx_token, freqs)  # shape: (seqlen, head_dim/2)

    cos_m = torch.cos(angles)
    sin_m = torch.sin(angles)

    # Reshape for broadcasting
    cos_m = reshape_for_broadcast(cos_m, query_real)
    sin_m = reshape_for_broadcast(sin_m, query_real)

    # Rotation formula: q' = q * e^(i theta) = (q_r + i q_i) * (cos + i sin)
    query_out_real = query_real * cos_m - query_imag * sin_m
    query_out_imag = query_real * sin_m + query_imag * cos_m
    
    key_out_real = key_real * cos_m - key_imag * sin_m
    key_out_imag = key_real * sin_m + key_imag * cos_m
    
    # Reconstruct the output tensors
    query_out = torch.stack([query_out_real, query_out_imag], dim=-1).flatten(-2)
    key_out = torch.stack([key_out_real, key_out_imag], dim=-1).flatten(-2)

    return query_out.type_as(query), key_out.type_as(key)
```

---

## 21. FeedForward 与 SwiGLU

### 5.1 知识点

**标准 FFN**：
$$\text{FFN}(x) = \text{ReLU}(xW_1 + b_1)W_2 + b_2$$

**SwiGLU (Llama 使用)**：
$$\text{SwiGLU}(x) = \text{Swish}(xW_1) \otimes xW_3$$
$$\text{Swish}(x) = x \cdot \sigma(x) = x \cdot \frac{1}{1+e^{-x}}$$

> [!NOTE]
> SwiGLU 需要 3 个权重矩阵（w1, w2, w3），比标准 FFN 多一个。

### 5.2 完整代码实现

```python
class FeedForward(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, multiple_of: int, dropout: float):
        super().__init__()
        if hidden_dim is None:
            hidden_dim = 4 * dim
            hidden_dim = int(2 * hidden_dim / 3)
            hidden_dim = multiple_of * ((hidden_dim + multiple_of - 1) // multiple_of)
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)
        self.w3 = nn.Linear(dim, hidden_dim, bias=False)
        self.dropout = nn.Dropout(dropout)

    def SwiGLU(self, x: torch.Tensor) -> torch.Tensor:
        '''
        Compute the SwiGLU activation function (see Section 2 in
        https://arxiv.org/abs/2204.02311)
        '''
        return F.silu(self.w1(x)) * self.w3(x)

    def forward(self, x):
        return self.dropout(self.w2(self.SwiGLU(x)))
```

---

## 22. LlamaLayer (Transformer Block)

### 6.1 知识点

```mermaid
graph LR
    X["输入 x"] --> Norm1["RMSNorm"]
    Norm1 --> Attn["Self-Attention"]
    Attn --> Add1["+"]
    X --> Add1
    Add1 --> Norm2["RMSNorm"]
    Norm2 --> FFN["FeedForward"]
    FFN --> Add2["+"]
    Add1 --> Add2
    Add2 --> Out["输出"]
```

> [!IMPORTANT]
> Llama 使用 **Pre-Norm**（先归一化再计算），而原始 Transformer 使用 Post-Norm。

### 6.2 完整代码实现

```python
class LlamaLayer(nn.Module):
    def __init__(self, layer_id: int, config: LlamaConfig):
        super().__init__()
        self.n_heads = config.n_heads
        self.dim = config.dim
        self.head_dim = config.dim // config.n_heads
        self.attention = Attention(config)
        self.feed_forward = FeedForward(
            dim=config.dim,
            hidden_dim=config.hidden_dim,
            multiple_of=config.multiple_of,
            dropout=config.dropout,
        )
        self.layer_id = layer_id
        self.attention_norm = LayerNorm(config.dim, eps=config.layer_norm_eps)
        self.ffn_norm = LayerNorm(config.dim, eps=config.layer_norm_eps)

    def forward(self, x):
        '''
        This is the forward pass of the basic transformer building block.
        
        1) layer normalization of the input (via RMSNorm)
        2) self-attention on the layer-normalized input
        3) a residual connection (add input to output of self-attention)
        4) layer normalization on the output of the self-attention
        5) a feed-forward network on the layer-normalized output
        6) add a residual connection from the unnormalized self-attention output
        '''
        # Pre-Norm + Attention + Residual
        x = x + self.attention(self.attention_norm(x))

        # Pre-Norm + FFN + Residual
        x = x + self.feed_forward(self.ffn_norm(x))
        
        return x
```

---

## 23. Llama 完整模型

### 7.1 知识点

| 组件             | 说明                   |
| ---------------- | ---------------------- |
| `tok_embeddings` | Token Embedding 层     |
| `layers`         | N 个 LlamaLayer        |
| `norm`           | 最终的 RMSNorm         |
| `output`         | 投影到词表大小的线性层 |

**权重绑定 (Weight Tying)**：Embedding 和 Output 共享权重

**Top-p (Nucleus) Sampling** 步骤：
1. 用温度缩放 logits
2. 计算 softmax 概率
3. 按概率降序排序
4. 计算累积概率
5. 保留累积概率 ≤ p 的 tokens
6. 重新归一化并采样

### 7.2 完整代码实现

```python
class Llama(LlamaPreTrainedModel):
    def __init__(self, config: LlamaConfig):
        super().__init__(config)
        self.params = config
        self.vocab_size = config.vocab_size
        self.n_layers = config.n_layers

        self.tok_embeddings = nn.Embedding(config.vocab_size, config.dim)
        self.dropout = nn.Dropout(config.dropout)
        self.layers = torch.nn.ModuleList()
        for layer_id in range(config.n_layers):
            self.layers.append(LlamaLayer(layer_id, config))
        self.norm = LayerNorm(config.dim, eps=config.layer_norm_eps)
        self.output = nn.Linear(config.dim, config.vocab_size, bias=False)
        
        # share the unembedding parameters with the embedding parameters
        self.tok_embeddings.weight = self.output.weight  # Weight Tying

        # init all weights
        self.apply(self._init_weights)
        # apply special scaled init to the residual projections
        for pn, p in self.named_parameters():
            if pn.endswith('w3.weight') or pn.endswith('compute_output.weight'):
                torch.nn.init.normal_(p, mean=0.0, std=0.02/math.sqrt(2 * config.n_layers))
 
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, tokens: torch.Tensor, targets: Optional[torch.Tensor] = None) -> torch.Tensor:
        _batch_size, seqlen = tokens.shape
        h = self.tok_embeddings(tokens)
        h = self.dropout(h)

        for layer in self.layers:
            h = layer(h)
        h = self.norm(h)

        if targets is not None:
            # if we are given some desired targets also calculate the loss
            logits = self.output(h)
        else:
            # inference-time mini-optimization: only forward the output on the very last position
            logits = self.output(h[:, [-1], :])

        return logits, h

    @torch.inference_mode()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_p=0.95):
        """
        Take a conditioning sequence and complete it max_new_tokens times.
        Uses top-p (nucleus) sampling.
        """
        for _ in range(max_new_tokens):
            # if the sequence context is growing too long we must crop it
            idx_cond = idx if idx.size(1) <= self.params.max_seq_len else idx[:, -self.params.max_seq_len:]
            # forward the model to get the logits
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]  # crop to just the final time step
            
            if temperature == 0.0:
                # select the single most likely index
                idx_next = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                # Temperature sampling with top-p
                logits = logits / temperature
                probs = F.softmax(logits, dim=-1)
                sorted_probs, sorted_indices = torch.sort(probs, descending=True)
                cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

                # Remove tokens with cumulative probability above the threshold
                sorted_indices_to_remove = cumulative_probs > top_p
                # Shift to keep the first token above the threshold
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = 0

                sorted_probs[sorted_indices_to_remove] = 0
                sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)

                # Sample from the filtered distribution
                idx_next_sorted = torch.multinomial(sorted_probs, num_samples=1)
                idx_next = sorted_indices.gather(dim=-1, index=idx_next_sorted)
            
            # append sampled index to the running sequence
            idx = torch.cat((idx, idx_next), dim=1)

        return idx
```

---

## 24. AdamW 优化器实现

### 8.1 知识点

**Adam 算法**：
$$m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t$$
$$v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2$$
$$\hat{m}_t = \frac{m_t}{1-\beta_1^t}, \quad \hat{v}_t = \frac{v_t}{1-\beta_2^t}$$
$$\theta_t = \theta_{t-1} - \alpha \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}$$

**AdamW 的权重衰减**（解耦）：
$$\theta_t = \theta_{t-1} - \alpha \left(\frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon} + \lambda \theta_{t-1}\right)$$

**高效偏差校正**：
$$\alpha_t = \alpha \cdot \frac{\sqrt{1-\beta_2^t}}{1-\beta_1^t}$$

### 8.2 完整代码实现

```python
from typing import Callable, Iterable, Tuple
import torch
from torch.optim import Optimizer

class AdamW(Optimizer):
    def __init__(
            self,
            params: Iterable[torch.nn.parameter.Parameter],
            lr: float = 1e-3,
            betas: Tuple[float, float] = (0.9, 0.999),
            eps: float = 1e-6,
            weight_decay: float = 0.0,
            correct_bias: bool = True,
            max_grad_norm: float = None,
    ):
        if lr < 0.0:
            raise ValueError("Invalid learning rate: {} - should be >= 0.0".format(lr))
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError("Invalid beta parameter: {} - should be in [0.0, 1.0[".format(betas[0]))
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError("Invalid beta parameter: {} - should be in [0.0, 1.0[".format(betas[1]))
        if not 0.0 <= eps:
            raise ValueError("Invalid epsilon value: {} - should be >= 0.0".format(eps))
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, 
                       correct_bias=correct_bias, max_grad_norm=max_grad_norm)
        super().__init__(params, defaults)

    def step(self, closure: Callable = None):
        loss = None
        if closure is not None:
            loss = closure()

        for group in self.param_groups:
            # Clip gradients if max_grad_norm is set
            if group['max_grad_norm'] is not None:
                torch.nn.utils.clip_grad_norm_(group['params'], group['max_grad_norm'])
                
            beta1, beta2 = group['betas']
            eps = group['eps']
            lr = group['lr']
            weight_decay = group['weight_decay']
            correct_bias = group['correct_bias']
            
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad.data
                if grad.is_sparse:
                    raise RuntimeError("Adam does not support sparse gradients")

                # State should be stored in this dictionary 
                state = self.state[p]
                if len(state) == 0:
                    # Initialize first and second moments
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p.data)
                    state["exp_avg_sq"] = torch.zeros_like(p.data)
                    
                exp_avg, exp_avg_sq = state["exp_avg"], state["exp_avg_sq"]
                state["step"] += 1
                t = state["step"]

                alpha = group["lr"]

                # Update first and second moments of the gradients
                exp_avg.mul_(beta1).add_(1 - beta1, grad)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1-beta2)

                # Bias correction (efficient version from Algorithm 2)
                if correct_bias:
                    bias_correction1 = 1 - beta1 ** t
                    bias_correction2 = 1 - beta2 ** t
                    adapted_lr = alpha * (bias_correction2 ** 0.5) / bias_correction1
                else:
                    adapted_lr = alpha

                # Update parameters
                denom = exp_avg_sq.sqrt().add_(eps)
                p.data.addcdiv_(-adapted_lr, exp_avg, denom)

                # Add weight decay (decoupled from gradient update)
                if weight_decay != 0:
                    p.data.add_(-weight_decay * alpha, p.data)

        return loss
```

---

## 25. 分类器

### 9.1 Zero-Shot Classifier

利用语言模型的生成概率进行分类，不需要训练。

```python
class LlamaZeroShotClassifier(torch.nn.Module):
    def __init__(self, config: LlamaConfig, tokenizer: Tokenizer, label_names: list[str]):
        super(LlamaZeroShotClassifier, self).__init__()
        self.num_labels = config.num_labels
        self.llama = load_pretrained(config.pretrained_model_path)
        # Zero-shot classification does not require updating llama parameters
        for param in self.llama.parameters():
            param.requires_grad = False
        assert len(label_names) == self.num_labels
        self.tokenizer = tokenizer
        self.label_name_ids = [tokenizer.encode(label, bos=False, eos=False) for label in label_names]

    def forward(self, input_ids):
        # compute the completion probability of each label string
        logits, _ = self.llama(input_ids)
        log_probabilities = F.log_softmax(logits, dim=-1)
        label_probabilities = torch.zeros((log_probabilities.shape[0], self.num_labels), 
                                          device=log_probabilities.device)
        for i, label_token_ids in enumerate(self.label_name_ids):
            total_log_prob = torch.sum(log_probabilities[:, :, label_token_ids], axis=-1)
            label_probabilities[:, i] = total_log_prob[:, 0]
        return label_probabilities
```

### 9.2 Embedding Classifier

使用最后一个 token 的隐藏状态进行分类。

```python
class LlamaEmbeddingClassifier(torch.nn.Module):
    def __init__(self, config):
        super(LlamaEmbeddingClassifier, self).__init__()
        self.num_labels = config.num_labels
        self.llama = load_pretrained(config.pretrained_model_path)
        # If we use pretrain mode, we freeze Llama parameters
        for param in self.llama.parameters():
            if config.option == 'pretrain':
                param.requires_grad = False
            elif config.option == 'finetune':
                param.requires_grad = True

        self.dropout = torch.nn.Dropout(config.hidden_dropout_prob)
        self.classifier_head = torch.nn.Linear(self.llama.config.dim, self.num_labels)

    def forward(self, input_ids):
        '''
        1) Find the hidden state after the final token of the input sequence
        2) Apply dropout to mitigate overfitting
        3) Pass through the classifier head for logits
        4) Take the log-softmax and return log-probabilities
        '''
        logits, hidden_states = self.llama(input_ids)
        last_hidden = hidden_states[:, -1, :]  # (B, D)
        last_hidden = self.dropout(last_hidden)
        logits = self.classifier_head(last_hidden)  # (B, num_classes)
        return F.log_softmax(logits, dim=-1)
```

---

## 26. Addition 任务相关

### 10.1 数据生成

生成 4 位数加法数据，格式：`1234+5678=6912`

```python
import random
import os

def generate_addition_data(n):
    """
    Generate a dataset of n unique 4-digit addition problems.
    
    The function should:
    1) Randomly sample two 4-digit integers a and b (range [1000, 9999])
    2) Compute their sum c = a + b
    3) Ensure uniqueness of addition pairs, treating (a, b) and (b, a) as identical
    4) Repeat until n unique examples are collected
    5) Return the data formatted as strings of the form "a+b=c"
    """
    data = []
    seen = set()
    while len(data) < n:
        a = random.randint(1000, 9999)
        b = random.randint(1000, 9999)
        pair = (min(a, b), max(a, b)) 
        if pair not in seen:
            c = a + b
            data.append(f"{a}+{b}={c}")
            seen.add(pair)
    return data

def generate_dataset(n, filename, save_dir="data"):
    data = generate_addition_data(n)
    os.makedirs('data', exist_ok=True)
    filepath = os.path.join(save_dir, filename)
    with open(filepath, 'w') as f:
        f.write('\n'.join(data))
    print(f"{n} data points saved to {filepath}")
```

### 10.2 训练函数

**只计算答案部分的 Loss**（"=" 的 token id 是 12）

```python
def train_one_epoch(model, loader, optimizer, device):
    """
    Train the model for one epoch.
    
    The training loop:
    1) Iterate over batches of tokenized input–target pairs
    2) Perform a forward pass to compute logits
    3) Mask out the question part (only compute loss on answer)
    4) Compute cross-entropy loss
    5) Backpropagate and update
    """
    model.train()
    total_loss = 0
    n_batches = 0
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)

        logits, _ = model(x, y)
        
        # Mask out the question part (token id for "=" is 12)
        for i in range(y.shape[0]):
            eq_position = (x[i] == 12).nonzero()
            if len(eq_position) > 0:
                eq_pos = eq_position[0].item()
                y[i, :eq_pos+1] = -1  # ignore these positions

        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), ignore_index=-1)    

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        n_batches += 1
    
    return total_loss / n_batches

@torch.no_grad()
def evaluate_loss(model, loader, device):
    """
    Evaluate the model's loss on a dataset.
    Same masking logic as training.
    """
    model.eval()
    total_loss = 0
    n_batches = 0
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        
        logits, _ = model(x, y)

        for i in range(y.shape[0]):
            eq_position = (x[i] == 12).nonzero()
            if len(eq_position) > 0:
                eq_pos = eq_position[0].item()
                y[i, :eq_pos+1] = -1

        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), ignore_index=-1)    

        total_loss += loss.item()
        n_batches += 1
    
    return total_loss / n_batches
```

### 10.3 模型容量约束

$$\text{Capacity} = 6 \times \text{params} \times \text{samples} \times \text{epochs}$$

最大容量：5,808,844,800,000

---

## 27. 参考论文

| 论文                                                          | 内容                    |
| ------------------------------------------------------------- | ----------------------- |
| [Attention Is All You Need](https://arxiv.org/abs/1706.03762) | Transformer 原始论文    |
| [Llama 2](https://arxiv.org/abs/2307.09288)                   | Llama2 技术报告         |
| [RoFormer (RoPE)](https://arxiv.org/abs/2104.09864)           | 旋转位置编码            |
| [GQA](https://arxiv.org/abs/2305.13245)                       | Grouped-Query Attention |
| [SwiGLU](https://arxiv.org/abs/2204.02311)                    | SwiGLU 激活函数         |
| [AdamW](https://arxiv.org/abs/1711.05101)                     | 解耦权重衰减            |
| [Adam](https://arxiv.org/abs/1412.6980)                       | Adam 优化器             |


