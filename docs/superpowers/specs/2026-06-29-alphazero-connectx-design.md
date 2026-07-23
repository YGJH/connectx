# AlphaZero ConnectX — Design Specification

**Date:** 2026-06-29
**Status:** Approved

## Overview

An AlphaZero-like reinforcement learning training pipeline for Connect Four (generalized as "ConnectX") with variable board sizes. The system trains a Transformer-based neural network to play ConnectX at superhuman strength through self-play, MCTS-guided exploration, and iterative policy improvement.

### Key Goals

- Single-machine high-efficiency training
- Strong model performance on variable board sizes (rows: 6–10, cols: 6–10, connect: 3–5)
- Rust game engine + MCTS for speed, PyTorch for the neural network
- Standard AlphaZero training loop with evaluation gates

---

## Architecture

### Technology Stack

| Layer | Technology | Rationale |
|-------|-----------|-----------|
| Game engine | Rust | Bitboard operations, fast state copying |
| MCTS | Rust | Hot loop, avoids Python overhead |
| Rust↔Python bridge | PyO3 | Zero-copy numpy arrays, direct function calls |
| Neural network | PyTorch | Full ecosystem (autograd, optimizers, checkpointing) |
| Configuration | TOML | Human-readable, typed |

### Architecture: Synchronous Batch (Scheme A)

```
┌──────────────────────────────────────────────────┐
│                   Python Main Loop               │
│                                                  │
│  ┌──────────┐    ┌──────────┐    ┌────────────┐ │
│  │Self-Play │───▶│ Replay   │───▶│ Training   │ │
│  │ Manager  │    │ Buffer   │    │ Loop       │ │
│  └────┬─────┘    └──────────┘    └──────┬─────┘ │
│       │                                 │       │
│       │  batched leaf inference         │       │
│       ▼                                 ▼       │
│  ┌───────────────────────────────────────────┐  │
│  │         PyTorch Model (GPU)               │  │
│  └───────────────────────────────────────────┘  │
│       ▲                                 │       │
│       │ PyO3 callback                   │ PyO3  │
│  ┌────┴─────────────────────────────────┴───┐  │
│  │           Rust via PyO3                  │  │
│  │  ┌──────────┐  ┌──────────────────┐     │  │
│  │  │  Game    │  │  MCTS            │     │  │
│  │  │  Engine  │  │  (batched leaf   │     │  │
│  │  │          │  │   evaluation)    │     │  │
│  │  └──────────┘  └──────────────────┘     │  │
│  └──────────────────────────────────────────┘  │
└──────────────────────────────────────────────────┘
```

**Flow:** Self-play with MCTS → store (state, π, z) in replay buffer → train on sampled batches → evaluate new vs best model → gate replacement at 55% win rate.

---

## Project Structure

```
connectx/
├── rust/
│   ├── Cargo.toml
│   └── src/
│       ├── lib.rs              # PyO3 module entry point
│       ├── game.rs             # ConnectX game engine (bitboard)
│       ├── mcts.rs             # MCTS search with batched leaf evaluation
│       └── arena.rs            # Node arena allocator (Vec-based)
├── python/
│   ├── pyproject.toml          # uv-managed Python project
│   └── src/
│       ├── connectx/
│       │   ├── __init__.py
│       │   ├── model.py        # Transformer policy-value network
│       │   ├── training.py     # Training loop
│       │   ├── self_play.py    # Self-play orchestrator
│       │   ├── replay.py       # Replay buffer (FIFO, 100K positions)
│       │   ├── evaluate.py     # Head-to-head model evaluation
│       │   └── config.py       # Configuration dataclass
│       └── tests/
├── configs/
│   └── default.toml            # Default training hyperparameters
├── docs/
│   └── superpowers/
│       └── specs/
│           └── 2026-06-29-alphazero-connectx-design.md
└── README.md
```

---

## Component Design

### 1. Game Engine (`rust/src/game.rs`)

**Data Structure:** Dual bitboard representation with column height tracking.

```rust
pub struct ConnectX {
    pub rows: usize,          // 6..=10
    pub cols: usize,          // 6..=10
    pub connect: usize,       // 3..=5
    pub bitboards: [u64; 2],  // 0 = player 1, 1 = player 2
    pub heights: [u8; 10],    // Pieces per column (capped at row count)
    pub current_player: u8,   // 0 or 1
    pub move_count: u16,
}
```

**Key Properties:**
- Drop-piece semantics: choose column, piece falls to lowest empty row
- Win detection via bit patterns: horizontal, vertical, two diagonals
- `step(col) -> (is_terminal, reward)` for single-step simulation
- `legal_moves() -> Vec<usize>` returns columns with space remaining
- `clone()` for MCTS to branch from states
- `to_tensor() -> [f32; 3 * H * W]`: 3-channel representation
  - Channel 0: current player's pieces
  - Channel 1: opponent's pieces
  - Channel 2: current player indicator (all 1s or all 0s)

**Constraints:**
- `rows` in [6, 10], `cols` in [6, 10], `connect` in [3, 5]
- `connect ≤ min(rows, cols)` enforced at construction
- Maximum 10 columns; empty columns have height 0, full column has height == rows

### 2. MCTS (`rust/src/mcts.rs`)

**Algorithm:** Standard UCB-based selection with PUCT variant (AlphaZero-style).

```
Selection:  a = argmax_a [ Q(s,a) + c_puct * P(s,a) * sqrt(N(s)) / (1 + N(s,a)) ]

where:
  c_puct       = 2.0 (exploration constant)
  Q(s,a)       = mean value of subtree under (s,a)
  P(s,a)       = prior probability from neural network
  N(s)         = visit count of state s
  N(s,a)       = visit count of edge (s,a)
```

**Key Implementation Details:**
- **Arena allocator** (`arena.rs`): Nodes stored as `Vec<Node>`, referenced by index. Avoids recursive `Box<Node>` and improves cache locality.
- **Batched leaf evaluation:** During simulation, when reaching a leaf node, instead of immediately calling the neural network, the search *collects* a batch of leaf states. When the batch reaches a configured size (e.g., 64), a single PyO3 callback invokes `model.forward()` in Python. This keeps GPU utilization high.
- **Dirichlet noise:** At the root node, add Dirichlet noise to prior probabilities: `P(s,a) = (1 - ε) * P_net(s,a) + ε * Dir(α)`, where `ε = 0.25`, `α = 0.3`.
- **Virtual loss:** Not needed for sequential self-play (Scheme A). If parallelized later, use virtual loss (temporarily subtract from Q during in-flight evaluations).

**Node structure:**
```rust
pub struct Node {
    pub state: ConnectX,
    pub prior: f32,           // P(s, a) from network
    pub visit_count: u32,
    pub total_value: f32,     // Sum of backpropagated values
    pub children: Vec<usize>, // Node indices in arena
    pub parent: Option<usize>,
    pub action_taken: Option<usize>, // Column that led to this node
}
```

**Search flow:**
```
mcts.search(root_state, model_fn, num_simulations=800):
  for _ in 0..num_simulations:
    leaf = select(root)
    if not terminal:
      collect leaf into batch
      if batch is full:
        (policy_batch, value_batch) = model_fn(batch_states)  # PyO3 → Python
        expand each leaf with priors
    backpropagate(leaf, value)
  # Flush remaining batch (less than batch_size) at end of search
  if batch not empty:
    evaluate and expand remaining leaves
  return visit_counts at root (normalized → π)
```

### 3. Neural Network (`python/src/connectx/model.py`)

**Architecture:** Conv Stem + Transformer Encoder with dual heads.

```
Input: [B, 3, H, W]

Conv Stem:
  Conv2d(3, 64, 3x3, pad=1) → BatchNorm2d → ReLU
  Conv2d(64, 128, 3x3, pad=1) → BatchNorm2d → ReLU
  Conv2d(128, D, 3x3, pad=1) → BatchNorm2d → ReLU
    # D = 256 (model dimension)

Positional Encoding:
  Learnable 2D embedding [D, H, W] added to conv output

Flatten: [B, D, H, W] → [B, H*W, D] (treat each cell as a token)

Transformer Encoder (6 layers):
  Pre-LN, 8-head self-attention, 4× expansion MLP
  Residual connections, GELU activation

Heads:
  Policy Head:
    Mean over tokens → [B, D]
    Linear(D, 256) → ReLU
    Linear(256, num_cols) → Softmax → action probabilities

  Value Head:
    Mean over tokens → [B, D]
    Linear(D, 256) → ReLU
    Linear(256, 1) → Tanh → scalar [-1, 1]
```

**Variable Board Size Handling:**
- Conv stem is fully convolutional — handles any H×W natively.
- Positional encoding: maintain a pool of learnable embeddings for max size (10×10). For smaller boards, slice `pos[:H, :W]`. This way one model serves all board sizes.
- Policy head: dynamically project to `num_cols` (passed as parameter). For columns beyond the actual board width, mask to -∞ before softmax.
- Model constructor takes `(max_rows, max_cols)` = (10, 10) and adapts at forward time.

**Design Rationale:**
- Conv stem captures local patterns (horizontal/vertical/diagonal connect patterns) before the Transformer reasons globally.
- Learnable 2D positional encoding gives the Transformer explicit board position awareness.
- Token-per-cell: max 100 tokens (10×10), well within efficient attention range.
- Policy head output dimension = number of columns (not cells), matching ConnectX action space (choose a column).
- One model for all board sizes avoids training separate networks per configuration.

### 4. Self-Play (`python/src/connectx/self_play.py`)

**Per-game procedure:**
1. Initialize environment with game config
2. For each step until terminal:
   - Run MCTS from current state (800 simulations)
   - Extract visit count distribution π from root
   - Apply temperature: τ = 1.0 for first 10 moves, τ → 0 (argmax) thereafter
   - Sample action from temperature-scaled distribution
   - Execute action, store (state, π, current_player)
3. On game end: assign reward z = +1 (winner), -1 (loser), 0 (draw)
4. Store all (s_t, π_t, z) tuples for the game in replay buffer

**Truncated games (optional):**
ConnectX games are bounded by `rows*cols ≤ 100` moves and always terminate, so
truncation is an edge case (only relevant if a hard move-cap is imposed for
throughput). If a game is cut at a non-terminal state `s_T`, there is no true
outcome `z`, so bootstrap the value target instead:

```
z_T = (1 - mcts_coef) * v_net(s_T) + mcts_coef * q_root(s_T)
      # v_net(s_T):  critic (value-head) estimate at s_T
      # q_root(s_T): MCTS root value at s_T (search-refined)
      # mcts_coef ∈ [0, 1], default ~0.75
```

Then propagate `z_T` back through the game's stored states with sign-flipping
per ply (alternating perspective), exactly as a terminal `z` would be. This is
TD-style value bootstrapping and is consistent with AlphaZero's value target.

**Why a convex combination (not additive):** `v_net` and `q_root` are two
estimates of the *same* quantity — the expected outcome from `s_T`, both in
`[-1, 1]`. A convex blend `(1-c)·v_net + c·q_root` stays in `[-1, 1]` for any
`c`, so it is always a reachable target for the `tanh` value head. An additive
form (`v_net + c·q_root`) can leave `[-1, 1]` and merely drives the head to
saturate — avoid it. Note that `q_root` is not independent of `v_net`: MCTS
builds the root value by backing up the network's own value estimates through
the tree, so `q_root ≈ v_net + lookahead` and is usually the better estimate.
That is why the default leans high (`mcts_coef ≈ 0.75–1.0`); the critic term
mainly reduces variance when the search budget at `s_T` is small and `q_root`
is noisy. `mcts_coef = 1.0` recovers the pure MCTS-value bootstrap.

> **Optional (experimental):** the same mix can be applied to *non-truncated*
> value targets too — `target = (1 - c)·z_outcome + c·q_root` — as a
> variance-reduction trick (cf. KataGo-style value mixing). This changes the
> core AlphaZero value target (which is the pure game outcome `z`), so it is
> **not** the default; enable behind a config flag and A/B against `c = 0`.


**Batch inference integration:**
MCTS runs in Rust. When it needs neural network evaluations, it calls back into Python via PyO3 (Zero Copy) with a batch of states. This is implemented as a callback function passed to the MCTS search.

### 5. Replay Buffer (`python/src/connectx/replay.py`)

- **Capacity:** 100,000 most recent positions (FIFO window)
- **Storage:** Flat tensors for states, policy targets, value targets
- **Sampling:** Uniform random, batch_size=2048
- **Augmentation:** Board symmetry — horizontal flip of state and policy (ConnectX is symmetric)

### 6. Training (`python/src/connectx/training.py`)

**Loss function:**
```
L_total = L_policy + L_value + L_reg

L_policy = -mean(π_target * log(p_pred))     # Cross-entropy
L_value  = MSE(v_pred, z_target)             # Mean squared error
L_reg    = c * ||θ||²                          # L2 weight decay, c = 1e-4
```

**Optimizer:** AdamW with cosine learning rate schedule (lr: 0.001 → 0.0001)

**Per-generation training:** 1000 gradient steps on batches of 2048

**Mixed precision (FP16):** Training uses automatic mixed precision (AMP) to cut
memory and speed up the GPU.

```python
scaler = torch.cuda.amp.GradScaler()
for batch in loader:
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        p_pred, v_pred = model(states)          # fp16 compute
        loss = policy_loss + value_loss + reg   # softmax/tanh/MSE in fp32 via autocast
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    scaler.step(optimizer)
    scaler.update()
```

- `autocast` keeps loss/softmax/Tanh reductions in fp32 automatically; BatchNorm
  running stats stay fp32 — no manual casting needed.
- `GradScaler` prevents fp16 gradient underflow; gradient clipping (`max_norm=1.0`)
  guards against occasional scaler overflow spikes.
- **Inference path too:** run the MCTS batched-leaf `model.forward()` under
  `autocast(dtype=torch.float16)` with `torch.inference_mode()`. No GradScaler
  there (no backward), and this is where most GPU time is spent, so the fp16 win
  is largest. Store network outputs as fp32 before handing priors/values back to
  Rust to keep MCTS math stable.
- Optional: prefer `torch.bfloat16` if the GPU supports it (Ampere+) — no
  GradScaler required and more numerically forgiving; fall back to fp16 + scaler
  otherwise.

### 7. Evaluation (`python/src/connectx/evaluate.py`)

Head-to-head tournament between new model and current best model:
- 400 games (200 as player 1, 200 as player 2)
- Both use MCTS with 800 simulations
- No temperature (τ → 0, always argmax)
- No Dirichlet noise at root
- **Gate:** new model must win ≥ 70% of games to replace best model
- If replaced, save checkpoint to disk

---

## Hyperparameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| MCTS simulations | 10 | Simulations per move during self-play |
| MCTS c_puct | 2.0 | Exploration constant |
| Dirichlet α | 0.3 | Exploration noise concentration |
| Dirichlet ε | 0.25 | Noise mixture weight |
| Temperature τ | 1.0 → 0 | Annealed over first 10 moves |
| Self-play games / gen | 500 | Games per generation |
| Replay buffer capacity | 10000 | FIFO window of recent positions |
| Batch size | 500 | Training batch size |
| Train steps / gen | 1000 | Gradient steps per generation |
| Learning rate | 0.001 → 0.0001 | Cosine schedule |
| Weight decay c | 1e-4 | L2 regularization coefficient |
| mcts_coef | 0.75 | MCTS-value weight in truncated-game value bootstrap: `z_T = (1-mcts_coef)·v_net + mcts_coef·q_root`; range [0,1], 1.0 = pure MCTS value |
| Evaluation games | 30 | Head-to-head games for model selection |
| Win threshold | 70% | Required win rate to replace best model |
| Model dim D | 128 | Transformer hidden dimension |
| Transformer heads | 4 | Multi-head attention heads |
| Transformer layers | 6 | Encoder depth |
| Conv stem filters | 64→128→256 | Progressive channel expansion |

write in config.yaml
---

## Error Handling & Validation

- **Game engine:** Constructor validates `connect ≤ min(rows, cols)`. `step()` returns error on illegal column (full or out of bounds).
- **MCTS:** Gracefully handles terminal states (immediate backpropagation without network call).
- **Model:** Input tensor shapes validated in forward pass. NaN/Inf checks on loss values with training abort if detected.
- **Replay buffer:** Oversampling protection — if buffer has fewer than batch_size entries, wait for more self-play data.
- **Checkpointing:** Save best model + optimizer state + generation number. Resume training from any checkpoint.

---

## Testing Strategy

| Layer | Approach |
|-------|----------|
| Game engine | Unit tests for win detection on all 4 directions, draw detection, illegal move rejection, board symmetry |
| MCTS | Deterministic tests with known boards, verify visit count distribution converges to optimal move |
| Model | Shape tests (output dimensions correct for all board sizes), forward pass runs without error |
| Self-play | Integration test: run 10 games, verify replay buffer contains entries |
| Training | Overfitting test: small model + fixed small dataset should reach near-zero loss |
| Evaluation | Smoke test: 20 evaluation games complete without error |

---

## Implementation Order

1. **Rust game engine** (`game.rs`) — core data structure + win detection + step semantics
2. **Rust MCTS + arena** (`mcts.rs`, `arena.rs`) — with PyO3 callback mechanism for batch leaf evaluation
3. **PyO3 module** (`lib.rs`) — expose game and MCTS as Python classes
4. **Python project setup** — uv, pyproject.toml, config dataclass
5. **Transformer model** (`model.py`) — conv stem + transformer + dual heads
6. **Replay buffer** (`replay.py`) — FIFO storage and sampling
7. **Self-play orchestrator** (`self_play.py`) — game loop calling Rust MCTS
8. **Training loop** (`training.py`) — loss computation, optimizer, checkpointing
9. **Evaluation** (`evaluate.py`) — head-to-head tournament + model gating
10. **End-to-end integration** — wire everything together, run full generation
