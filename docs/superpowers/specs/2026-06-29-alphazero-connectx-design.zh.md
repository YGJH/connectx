# AlphaZero ConnectX — 设计规格

**日期：** 2026-06-29
**状态：** 已批准

## 概述

一个类似 AlphaZero 的强化学习训练流水线，用于四子棋（泛化为「ConnectX」），支持可变棋盘尺寸。该系统训练一个基于 Transformer 的神经网络，通过自我对弈（self-play）、MCTS 引导的探索以及迭代式策略改进，达到超越人类的 ConnectX 对弈水平。

### 核心目标

- 单机高效训练
- 在可变棋盘尺寸上（行：6–10，列：6–10，连子数：3–5）取得强大的模型表现
- 使用 Rust 游戏引擎 + MCTS 追求速度，使用 PyTorch 实现神经网络
- 标准的 AlphaZero 训练循环，配备评估门槛（evaluation gates）

---

## 架构

### 技术栈

| 层 | 技术 | 理由 |
|-------|-----------|-------|
| 游戏引擎 | Rust | 位棋盘（bitboard）运算、快速状态复制 |
| MCTS | Rust | 热循环，避免 Python 开销 |
| Rust↔Python 桥接 | PyO3 | 零拷贝 numpy 数组、直接函数调用 |
| 神经网络 | PyTorch | 完整生态（autograd、优化器、检查点） |
| 配置 | TOML | 人类可读、带类型 |

### 架构：同步批处理（方案 A）

```
┌──────────────────────────────────────────────────┐
│                   Python 主循环                  │
│                                                  │
│  ┌──────────┐    ┌──────────┐    ┌────────────┐ │
│  │ 自我对弈 │───▶│ 回放     │───▶│ 训练       │ │
│  │ 管理器   │    │ 缓冲区   │    │ 循环       │ │
│  └────┬─────┘    └──────────┘    └──────┬─────┘ │
│       │                                 │       │
│       │  批量叶子推理                    │       │
│       ▼                                 ▼       │
│  ┌───────────────────────────────────────────┐  │
│  │         PyTorch 模型 (GPU)                │  │
│  └───────────────────────────────────────────┘  │
│       ▲                                 │       │
│       │ PyO3 回调                       │ PyO3  │
│  ┌────┴─────────────────────────────────┴───┐  │
│  │           通过 PyO3 调用的 Rust          │  │
│  │  ┌──────────┐  ┌──────────────────┐     │  │
│  │  │  游戏    │  │  MCTS            │     │  │
│  │  │  引擎    │  │  (批量叶子       │     │  │
│  │  │          │  │   评估)          │     │  │
│  │  └──────────┘  └──────────────────┘     │  │
│  └──────────────────────────────────────────┘  │
└──────────────────────────────────────────────────┘
```

**流程：** 使用 MCTS 进行自我对弈 → 将 (state, π, z) 存入回放缓冲区 → 在采样批次上训练 → 评估新模型对旧最优模型 → 在 55% 胜率处设置替换门槛。

---

## 项目结构

```
connectx/
├── rust/
│   ├── Cargo.toml
│   └── src/
│       ├── lib.rs              # PyO3 模块入口点
│       ├── game.rs             # ConnectX 游戏引擎（位棋盘）
│       ├── mcts.rs             # 带批量叶子评估的 MCTS 搜索
│       └── arena.rs            # 节点竞技场分配器（基于 Vec）
├── python/
│   ├── pyproject.toml          # 由 uv 管理的 Python 项目
│   └── src/
│       ├── connectx/
│       │   ├── __init__.py
│       │   ├── model.py        # Transformer 策略-价值网络
│       │   ├── training.py     # 训练循环
│       │   ├── self_play.py    # 自我对弈编排器
│       │   ├── replay.py       # 回放缓冲区（FIFO，100K 局面）
│       │   ├── evaluate.py     # 模型两两对决评估
│       │   └── config.py       # 配置数据类
│       └── tests/
├── configs/
│   └── default.toml            # 默认训练超参数
├── docs/
│   └── superpowers/
│       └── specs/
│           └── 2026-06-29-alphazero-connectx-design.md
└── README.md
```

---

## 组件设计

### 1. 游戏引擎（`rust/src/game.rs`）

**数据结构：** 双位棋盘表示，配合列高度追踪。

```rust
pub struct ConnectX {
    pub rows: usize,          // 6..=10
    pub cols: usize,          // 6..=10
    pub connect: usize,       // 3..=5
    pub bitboards: [u64; 2],  // 0 = 玩家 1, 1 = 玩家 2
    pub heights: [u8; 10],    // 每列的棋子数（上限为行数）
    pub current_player: u8,   // 0 或 1
    pub move_count: u16,
}
```

**关键属性：**
- 落子语义：选择一列，棋子落到最低的空行
- 通过位模式进行胜利检测：水平、垂直、两条对角线
- `step(col) -> (is_terminal, reward)` 用于单步模拟
- `legal_moves() -> Vec<usize>` 返回仍有空间的列
- `clone()` 供 MCTS 从状态分支
- `to_tensor() -> [f32; 3 * H * W]`：3 通道表示
  - 通道 0：当前玩家的棋子
  - 通道 1：对手的棋子
  - 通道 2：当前玩家指示（全 1 或全 0）

**约束：**
- `rows` 属于 [6, 10]，`cols` 属于 [6, 10]，`connect` 属于 [3, 5]
- 在构造时强制 `connect ≤ min(rows, cols)`
- 最多 10 列；空列高度为 0，满列高度等于 rows

### 2. MCTS（`rust/src/mcts.rs`）

**算法：** 标准的基于 UCB 的选择，采用 PUCT 变体（AlphaZero 风格）。

```
选择：  a = argmax_a [ Q(s,a) + c_puct * P(s,a) * sqrt(N(s)) / (1 + N(s,a)) ]

其中：
  c_puct       = 2.0 (探索常数)
  Q(s,a)       = (s,a) 下子树的平均价值
  P(s,a)       = 来自神经网络的先验概率
  N(s)         = 状态 s 的访问次数
  N(s,a)       = 边 (s,a) 的访问次数
```

**关键实现细节：**
- **竞技场分配器**（`arena.rs`）：节点存储为 `Vec<Node>`，通过索引引用。避免递归的 `Box<Node>`，并改善缓存局部性。
- **批量叶子评估：** 在模拟过程中，当到达叶子节点时，搜索并不会立即调用神经网络，而是*收集*一批叶子状态。当批次达到配置的大小（例如 64）时，通过单次 PyO3 回调在 Python 中调用 `model.forward()`。这样可以保持 GPU 高利用率。
- **狄利克雷噪声（Dirichlet noise）：** 在根节点，向先验概率添加狄利克雷噪声：`P(s,a) = (1 - ε) * P_net(s,a) + ε * Dir(α)`，其中 `ε = 0.25`，`α = 0.3`。
- **虚拟损失（Virtual loss）：** 对于顺序自我对弈（方案 A）不需要。若之后并行化，则使用虚拟损失（在评估进行中时暂时从 Q 中扣减）。

**节点结构：**
```rust
pub struct Node {
    pub state: ConnectX,
    pub prior: f32,           // 来自网络的 P(s, a)
    pub visit_count: u32,
    pub total_value: f32,     // 反向传播价值之和
    pub children: Vec<usize>, // 竞技场中的节点索引
    pub parent: Option<usize>,
    pub action_taken: Option<usize>, // 导向此节点的列
}
```

**搜索流程：**
```
mcts.search(root_state, model_fn, num_simulations=800):
  for _ in 0..num_simulations:
    leaf = select(root)
    if not terminal:
      将 leaf 收集进批次
      if 批次已满:
        (policy_batch, value_batch) = model_fn(batch_states)  # PyO3 → Python
        用先验扩展每个叶子
    backpropagate(leaf, value)
  # 在搜索结束时刷新剩余批次（少于 batch_size）
  if 批次非空:
    评估并扩展剩余叶子
  return 根节点的访问次数（归一化 → π）
```

### 3. 神经网络（`python/src/connectx/model.py`）

**架构：** 卷积主干（Conv Stem）+ Transformer 编码器，配双头（dual heads）。

```
输入： [B, 3, H, W]

卷积主干：
  Conv2d(3, 64, 3x3, pad=1) → BatchNorm2d → GELU
  Conv2d(64, 128, 3x3, pad=1) → BatchNorm2d → GELU
  Conv2d(128, D, 3x3, pad=1) → BatchNorm2d → GELU
    # D = 256 (模型维度)

位置编码：
  可学习的 2D 嵌入 [D, H, W] 加到卷积输出上

展平： [B, D, H, W] → [B, H*W, D] (将每个格子视为一个 token)

Transformer 编码器 (6 层):
  Pre-LN, 8 头自注意力, 4× 扩展的 MLP
  残差连接, GELU 激活

头（Heads）：
  策略头（Policy Head）：
    对 token 取均值 → [B, D]
    Linear(D, 256) → GELU
    Linear(256, num_cols) → Softmax → 动作概率

  价值头（Value Head）：
    对 token 取均值 → [B, D]
    Linear(D, 256) → GELU
    Linear(256, 1) → Tanh → 标量 [-1, 1]
```

**可变棋盘尺寸处理：**
- 卷积主干是完全卷积的——原生支持任意 H×W。
- 位置编码：为最大尺寸（10×10）维护一组可学习嵌入。对于更小的棋盘，切片 `pos[:H, :W]`。这样一个模型即可服务所有棋盘尺寸。
- 策略头：动态投影到 `num_cols`（作为参数传入）。对于超出实际棋盘宽度的列，在 softmax 之前掩码为 -∞。
- 模型构造器接收 `(max_rows, max_cols)` = (10, 10)，并在前向传播时自适应。

**设计理由：**
- 卷积主干在 Transformer 进行全局推理之前，捕捉局部模式（水平/垂直/对角连子模式）。
- 可学习的 2D 位置编码赋予 Transformer 明确的棋盘位置感知。
- 每格一个 token：最多 100 个 token（10×10），完全处于高效注意力范围内。
- 策略头输出维度 = 列数（而非格子数），与 ConnectX 的动作空间（选择一列）匹配。
- 一个模型服务所有棋盘尺寸，避免为每种配置训练独立网络。

### 4. 自我对弈（`python/src/connectx/self_play.py`）

**每局流程：**
1. 使用游戏配置初始化环境
2. 每一步直到终局：
   - 从当前状态运行 MCTS（800 次模拟）
   - 从根节点提取访问次数分布 π
   - 应用温度：前 10 步 τ = 1.0，之后 τ → 0（argmax）
   - 从温度缩放后的分布中采样动作
   - 执行动作，存储 (state, π, current_player)
3. 局终：分配奖励 z = +1（获胜者）、-1（失败者）、0（平局）
4. 将该局所有 (s_t, π_t, z) 元组存入回放缓冲区

**截断对局（可选）：**
ConnectX 对局的步数受 `rows*cols ≤ 100` 约束且总会终局，因此截断是一种边缘情况
（仅在为提升吞吐量而强制设置步数上限时才相关）。若一局在非终局状态 `s_T` 处被
截断，就没有真实的结果 `z`，此时改为对价值目标进行自举（bootstrap）：

```
z_T = (1 - mcts_coef) * v_net(s_T) + mcts_coef * q_root(s_T)
      # v_net(s_T):  s_T 处的评论家（价值头）估计
      # q_root(s_T): s_T 处的 MCTS 根节点价值（经搜索精炼）
      # mcts_coef ∈ [0, 1]，默认约 0.75
```

随后将 `z_T` 按逐层（ply）符号翻转（交替视角）沿该局的存储状态反向传播，与真实终局
`z` 的处理方式完全一致。这属于 TD 风格的价值自举，与 AlphaZero 的价值目标一致。

**为何用凸组合（而非加法）：** `v_net` 与 `q_root` 是对*同一个量*的两种估计——即从
`s_T` 出发的期望结果，两者都在 `[-1, 1]` 内。凸组合 `(1-c)·v_net + c·q_root` 对任意 `c`
都落在 `[-1, 1]` 内，因此对于 `tanh` 价值头始终是可达的目标。而加法形式
（`v_net + c·q_root`）可能超出 `[-1, 1]`，只会驱使价值头饱和——应避免。注意 `q_root`
并不独立于 `v_net`：MCTS 通过在树中反向传播网络自身的价值估计来构建根节点价值，因此
`q_root ≈ v_net + 前瞻（lookahead）`，通常是更好的估计。这正是默认值偏高
（`mcts_coef ≈ 0.75–1.0`）的原因；评论家项主要在 `s_T` 处搜索预算较小、`q_root` 噪声较大
时用于降低方差。`mcts_coef = 1.0` 即退化为纯 MCTS 价值自举。

> **可选（实验性）：** 同样的混合也可应用于*非截断*的价值目标——
> `target = (1 - c)·z_outcome + c·q_root`——作为一种方差缩减技巧（参见 KataGo 风格的价值
> 混合）。这会改动 AlphaZero 的核心价值目标（原本是纯对局结果 `z`），因此**并非**默认；
> 请置于配置开关之后，并与 `c = 0` 做 A/B 对比。


**批量推理集成：**
MCTS 在 Rust 中运行。当它需要神经网络评估时，通过 PyO3 携带一批状态回调进 Python (Zero Copy)。这实现为传入 MCTS 搜索的回调函数。

### 5. 回放缓冲区（`python/src/connectx/replay.py`）

- **容量：** 最近 100,000 个局面（FIFO 窗口）
- **存储：** 状态、策略目标、价值目标的扁平张量
- **采样：** 均匀随机，batch_size=2048
- **数据增强：** 棋盘对称性——状态与策略的水平翻转（ConnectX 是对称的）

### 6. 训练（`python/src/connectx/training.py`）

**损失函数：**
```
L_total = L_policy + L_value + L_reg

L_policy = -mean(π_target * log(p_pred))     # 交叉熵
L_value  = MSE(v_pred, z_target)             # 均方误差
L_reg    = c * ||θ||²                          # L2 权重衰减, c = 1e-4
```

**优化器：** AdamW，配合余弦学习率调度（lr: 0.001 → 0.0001）

**每代训练：** 在 2048 大小的批次上进行 1000 次梯度步

**混合精度（FP16）：** 训练采用自动混合精度（AMP）以降低显存占用并加速 GPU 计算。

```python
scaler = torch.cuda.amp.GradScaler()
for batch in loader:
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        p_pred, v_pred = model(states)          # fp16 计算
        loss = policy_loss + value_loss + reg   # softmax/tanh/MSE 经 autocast 保持 fp32
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    scaler.step(optimizer)
    scaler.update()
```

- `autocast` 会自动将损失/softmax/Tanh 归约保持在 fp32；BatchNorm 的运行统计量也保持
  fp32——无需手动转换。
- `GradScaler` 防止 fp16 梯度下溢；梯度裁剪（`max_norm=1.0`）可抵御偶发的 scaler 溢出尖峰。
- **推理路径同样适用：** 在 `autocast(dtype=torch.float16)` 加 `torch.inference_mode()`
  下运行 MCTS 批量叶子的 `model.forward()`。此处无需 GradScaler（无反向传播），而这里
  正是 GPU 时间的主要消耗点，因此 fp16 收益最大。在把先验/价值交回 Rust 之前，将网络输出
  存为 fp32，以保持 MCTS 数值稳定。
- 可选：若 GPU 支持（Ampere 及以上），优先使用 `torch.bfloat16`——无需 GradScaler 且数值上
  更宽容；否则回退到 fp16 + scaler。

### 7. 评估（`python/src/connectx/evaluate.py`）

新模型与当前最优模型之间的两两对决锦标赛：
- 30 局（15 局作为玩家 1，15 局作为玩家 2）
- 双方均使用 800 次模拟的 MCTS
- 无温度（τ → 0，始终 argmax）
- 根节点无狄利克雷噪声
- **门槛：** 新模型必须赢得 ≥ 70% 的对局才能替换最优模型
- 若替换，则将检查点保存到磁盘

---

## 超参数

| 参数 | 值 | 说明 |
|-----------|-------|-------------|
| MCTS 模拟次数 | 10 | 自我对弈期间每步的模拟次数 |
| MCTS c_puct | 2.0 | 探索常数 |
| 狄利克雷 α | 0.3 | 探索噪声浓度 |
| 狄利克雷 ε | 0.25 | 噪声混合权重 |
| 温度 τ | 1.0 → 0 | 在前 10 步内退火 |
| 每代自我对弈局数 | 500 | 每代对局数 |
| 回放缓冲区容量 | 10000 | 近期局面的 FIFO 窗口 |
| 批大小 | 500 | 训练批大小 |
| 每代训练步数 | 1000 | 每代梯度步数 |
| 学习率 | 0.001 → 0.0001 | 余弦调度 |
| 权重衰减 c | 1e-4 | L2 正则化系数 |
| mcts_coef | 0.75 | 截断对局价值自举中 MCTS 价值的权重：`z_T = (1-mcts_coef)·v_net + mcts_coef·q_root`；范围 [0,1]，1.0 = 纯 MCTS 价值 |
| 评估局数 | 400 | 用于模型选择的两两对决局数 |
| 胜率阈值 | 70% | 替换最优模型所需的胜率 |
| 模型维度 D | 128 | Transformer 隐藏维度 |
| Transformer 头数 | 4 | 多头注意力头数 |
| Transformer 层数 | 6 | 编码器深度 |
| 卷积主干滤波器 | 64→128→256 | 渐进式通道扩展 |

---

## 错误处理与验证

- **游戏引擎：** 构造器验证 `connect ≤ min(rows, cols)`。`step()` 在非法列（满列或越界）时返回错误。
- **MCTS：** 优雅处理终局状态（无需网络调用即可立即反向传播）。
- **模型：** 在前向传播中验证输入张量形状。对损失值进行 NaN/Inf 检查，若检测到则中止训练。
- **回放缓冲区：** 过采样保护——若缓冲区条目少于 batch_size，则等待更多自我对弈数据。
- **检查点：** 保存最优模型 + 优化器状态 + 代号。可从任意检查点恢复训练。

---

## 测试策略

| 层 | 方法 |
|-------|----------|
| 游戏引擎 | 针对全部 4 个方向的胜利检测、平局检测、非法落子拒绝、棋盘对称性的单元测试 |
| MCTS | 使用已知棋盘的确定性测试，验证访问次数分布收敛到最优着法 |
| 模型 | 形状测试（所有棋盘尺寸的输出维度正确）、前向传播无错误运行 |
| 自我对弈 | 集成测试：运行 10 局，验证回放缓冲区包含条目 |
| 训练 | 过拟合测试：小模型 + 固定小数据集应达到接近零的损失 |
| 评估 | 冒烟测试：20 局评估对局无错误完成 |

---

## 实现顺序

1. **Rust 游戏引擎**（`game.rs`）——核心数据结构 + 胜利检测 + 落子语义
2. **Rust MCTS + 竞技场**（`mcts.rs`、`arena.rs`）——带用于批量叶子评估的 PyO3 回调机制
3. **PyO3 模块**（`lib.rs`）——将游戏与 MCTS 暴露为 Python 类
4. **Python 项目搭建**——uv、pyproject.toml、配置数据类
5. **Transformer 模型**（`model.py`）——卷积主干 + transformer + 双头
6. **回放缓冲区**（`replay.py`）——FIFO 存储与采样
7. **自我对弈编排器**（`self_play.py`）——调用 Rust MCTS 的游戏循环
8. **训练循环**（`training.py`）——损失计算、优化器、检查点
9. **评估**（`evaluate.py`）——两两对决锦标赛 + 模型门槛
10. **端到端集成**——将所有部件连接起来，运行完整的一代
