# Python Training Pipeline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the Python AlphaZero training pipeline on top of the `connectx_engine` module (game + MCTS from Plans 1–2): a size-parametric Transformer policy-value net, a replay buffer, a batched self-play manager, an FP16 training loop, head-to-head evaluation with a promotion gate, and an orchestrator that runs a full generation end to end.

**Architecture:** A `uv`-managed Python project at `python/` depends on the `connectx_engine` wheel. Self-play runs G independent MCTS trees (Rust) and feeds their pending leaves to the PyTorch net in one batched forward pass (the loop proven in Plan 2's `test_batched_selfplay.py`). Games produce `(state, π, z)` samples (with the `mcts_coef` value bootstrap for truncated games) into a FIFO replay buffer with horizontal-flip augmentation. Training samples minibatches, optimizes policy-CE + value-MSE with AdamW (weight decay = L2) under AMP/FP16, cosine-decays the LR, and checkpoints. Evaluation pits a candidate net against the best net over N MCTS games and promotes on a win-rate gate.

**Tech Stack:** Python 3.12, PyTorch (cu128 for the RTX 5070 Ti; CPU fallback), numpy, the `connectx_engine` extension, pytest, uv.

## Global Constraints

- **Single board size per run** (size-parametric model, but one `(rows, cols, connect)` per training run). Mixed-size batching is out of scope for this plan.
- Model is size-agnostic in principle: fully-conv stem, a learnable positional embedding of shape `[1, d_model, max_rows, max_cols]` sliced to `[:, :, :H, :W]`, and a policy head emitting `max_cols` logits sliced to the board's actual `W`. `max_rows = max_cols = 10`.
- Value target and value head are in `[-1, 1]` (tanh), from the perspective of the player to move at that state. Policy target `π` is the MCTS visit distribution over columns (length `cols`).
- **L2 regularization is applied via AdamW `weight_decay` = 1e-4** (do NOT add a separate L2 term to the loss). Loss = policy cross-entropy + value MSE.
- **FP16/AMP** on CUDA: `torch.autocast(device_type="cuda", dtype=torch.float16)` + `GradScaler`, with `clip_grad_norm_(max_norm=1.0)`. On CPU, AMP is disabled (no GradScaler). Prefer bf16 only if explicitly configured; default fp16 on CUDA.
- **Truncated-game bootstrap:** if a game is cut at a non-terminal state `s_T` (move cap), `z_T = (1 - mcts_coef)·v_net(s_T) + mcts_coef·q_root(s_T)`, `mcts_coef = 0.75`, `q_root = Mcts.root_value()`. Normal terminal games use the game outcome (+1 winner / −1 loser / 0 draw) from the perspective of the player to move at each stored state.
- **Temperature schedule:** τ = 1.0 for the first `temperature_moves` plies (default 10), then τ → 0 (argmax) via `Mcts.policy(τ)`.
- Reuse the batched self-play loop shape from `rust/tests_py/test_batched_selfplay.py::run_one_move`, swapping the uniform policy for `model`.
- **Build/env gotchas (from Plan 2 — carry forward):**
  - Run pytest with a `PYTHONPATH=` prefix (a ROS pytest plugin on the machine's `PYTHONPATH` crashes on missing `yaml`).
  - Do NOT rely on `uv run` to import `connectx_engine` — `uv run` auto-syncs a stale editable build. Install the wheel with `uv pip install --force-reinstall --no-deps <wheel>` into `python/`'s venv and run via `python/.venv/bin/python -m pytest`.
- Default model config for real runs: `d_model=128, n_heads=4, n_layers=6, conv_channels=(64,128)`. **Tests use tiny configs** (`d_model=32, n_heads=2, n_layers=2`, few sims, small boards) for speed.

## File Structure

```
python/
├── pyproject.toml                 # uv project; deps: torch, numpy, pytest, connectx_engine
├── src/connectx/
│   ├── __init__.py
│   ├── config.py                  # dataclasses (Game/Model/Mcts/Train/SelfPlay/Eval/Config)
│   ├── model.py                   # PolicyValueNet
│   ├── replay.py                  # ReplayBuffer + flip augmentation
│   ├── self_play.py               # batched self-play -> samples
│   ├── training.py                # loss, train_step, cosine LR, AMP, checkpoint
│   ├── evaluate.py                # head-to-head + gate
│   └── pipeline.py                # one-generation orchestrator + entrypoint
└── tests/
    ├── conftest.py
    ├── test_config.py
    ├── test_model.py
    ├── test_replay.py
    ├── test_self_play.py
    ├── test_training.py
    ├── test_evaluate.py
    └── test_pipeline.py
```

---

### Task 1: Project scaffold + config dataclasses

**Files:**
- Create: `python/pyproject.toml`, `python/src/connectx/__init__.py`, `python/src/connectx/config.py`
- Create: `python/tests/conftest.py`, `python/tests/test_config.py`

**Interfaces:**
- Produces `connectx.config` dataclasses: `GameConfig, ModelConfig, MctsConfig, TrainConfig, SelfPlayConfig, EvalConfig, Config`, plus `Config.tiny()` (a small preset for tests) and `Config.default()`.

- [ ] **Step 1: Create `python/pyproject.toml`**

```toml
[project]
name = "connectx"
version = "0.1.0"
requires-python = ">=3.10"
dependencies = ["numpy", "torch"]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["src/connectx"]

[tool.pytest.ini_options]
testpaths = ["tests"]
```

- [ ] **Step 2: Create the venv, install torch (cu128) + tooling + the engine wheel**

Run from `python/` (a `./.venv` is auto-detected by `uv pip`, as in Plan 2). Build the engine wheel from Plan 2 first if `rust/dist` is empty:
```bash
cd python && uv venv --python 3.12
uv pip install numpy pytest
uv pip install torch --index-url https://download.pytorch.org/whl/cu128
# Engine wheel (rebuild if missing):
( cd ../rust && uv run maturin build --out dist )
uv pip install --force-reinstall --no-deps ../rust/dist/connectx_engine-*.whl
```
Verify:
```bash
PYTHONPATH= .venv/bin/python -c "import torch, connectx_engine, numpy; print(torch.__version__, torch.cuda.is_available())"
```
Expected: prints a torch version and `True` (CUDA available on the RTX 5070 Ti). If the cu128 wheel fails to import/init on this GPU, fall back to `--index-url https://download.pytorch.org/whl/cpu` — tests still pass on CPU (just slower).

- [ ] **Step 3: Write the failing test**

Create `python/tests/conftest.py` (empty), then `python/tests/test_config.py`:

```python
from connectx.config import Config, GameConfig, ModelConfig


def test_default_config_is_well_formed():
    c = Config.default()
    assert c.game.rows == 6 and c.game.cols == 7 and c.game.connect == 4
    assert c.model.d_model == 128 and c.model.n_heads == 4 and c.model.n_layers == 6
    assert c.model.max_rows == 10 and c.model.max_cols == 10
    assert 0.0 <= c.mcts.mcts_coef <= 1.0
    assert c.train.weight_decay == 1e-4


def test_tiny_config_is_small():
    c = Config.tiny()
    assert c.model.d_model <= 64
    assert c.model.n_layers <= 2
    assert c.mcts.num_simulations <= 32
    # tiny board still valid for the engine (rows,cols in [6,10], connect in [3,5])
    assert c.game.rows >= 6 and c.game.connect >= 3


def test_game_config_matches_engine_bounds():
    g = GameConfig()
    assert 6 <= g.rows <= 10 and 6 <= g.cols <= 10 and 3 <= g.connect <= 5
```

- [ ] **Step 4: Run the test to verify it fails**

Run: `cd python && PYTHONPATH= .venv/bin/python -m pytest tests/test_config.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'connectx'` (package not importable yet — install editable in Step 5) or `ImportError` on `Config`.

- [ ] **Step 5: Implement `config.py` and make the package importable**

Create `python/src/connectx/__init__.py` (empty). Then `python/src/connectx/config.py`:

```python
from dataclasses import dataclass, field


@dataclass
class GameConfig:
    rows: int = 6
    cols: int = 7
    connect: int = 4


@dataclass
class ModelConfig:
    max_rows: int = 10
    max_cols: int = 10
    conv_channels: tuple = (64, 128)
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 6


@dataclass
class MctsConfig:
    num_simulations: int = 128
    c_puct: float = 2.0
    dirichlet_alpha: float = 0.3
    dirichlet_epsilon: float = 0.25
    temperature_moves: int = 10
    mcts_coef: float = 0.75
    move_cap: int | None = None  # None = play to terminal; int = truncate + bootstrap


@dataclass
class TrainConfig:
    replay_capacity: int = 100_000
    batch_size: int = 512
    lr: float = 1e-3
    lr_min: float = 1e-4
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    steps_per_gen: int = 1000
    use_amp: bool = True


@dataclass
class SelfPlayConfig:
    games_per_gen: int = 64
    parallel_games: int = 16


@dataclass
class EvalConfig:
    games: int = 40
    win_threshold: float = 0.55


@dataclass
class Config:
    game: GameConfig = field(default_factory=GameConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    mcts: MctsConfig = field(default_factory=MctsConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    self_play: SelfPlayConfig = field(default_factory=SelfPlayConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)

    @classmethod
    def default(cls) -> "Config":
        return cls()

    @classmethod
    def tiny(cls) -> "Config":
        return cls(
            game=GameConfig(rows=6, cols=6, connect=4),
            model=ModelConfig(conv_channels=(8, 16), d_model=32, n_heads=2, n_layers=2),
            mcts=MctsConfig(num_simulations=16, temperature_moves=4),
            train=TrainConfig(replay_capacity=2000, batch_size=32, steps_per_gen=20),
            self_play=SelfPlayConfig(games_per_gen=4, parallel_games=4),
            eval=EvalConfig(games=6, win_threshold=0.55),
        )
```

Install the package editable so `import connectx` works (run from `python/`, `./.venv` auto-detected):
```bash
cd python && uv pip install -e . --no-deps
```

- [ ] **Step 6: Run the test to verify it passes**

Run: `cd python && PYTHONPATH= .venv/bin/python -m pytest tests/test_config.py -q`
Expected: PASS — 3 tests pass.

- [ ] **Step 7: Ignore Python artifacts**

Create `python/.gitignore`:
```
/.venv
__pycache__/
*.egg-info/
checkpoints/
```

---

### Task 2: Policy-value Transformer (`model.py`)

**Files:**
- Create: `python/src/connectx/model.py`, `python/tests/test_model.py`

**Interfaces:**
- Consumes: `ModelConfig`.
- Produces:
  - `class PolicyValueNet(nn.Module)` with `__init__(self, cfg: ModelConfig)`.
  - `forward(self, x: Tensor[B,3,H,W]) -> tuple[Tensor[B,W] logits, Tensor[B] value]` — value via tanh in `[-1,1]`; policy logits sliced to the board's actual width `W`.

- [ ] **Step 1: Write the failing tests**

Create `python/tests/test_model.py`:

```python
import torch
from connectx.config import ModelConfig
from connectx.model import PolicyValueNet


def tiny_cfg():
    return ModelConfig(conv_channels=(8, 16), d_model=32, n_heads=2, n_layers=2)


def test_forward_shapes_6x7():
    net = PolicyValueNet(tiny_cfg())
    x = torch.zeros(5, 3, 6, 7)
    logits, value = net(x)
    assert logits.shape == (5, 7)   # one logit per column
    assert value.shape == (5,)
    assert torch.all(value >= -1.0) and torch.all(value <= 1.0)


def test_forward_shapes_other_board_size():
    net = PolicyValueNet(tiny_cfg())
    x = torch.zeros(2, 3, 8, 9)
    logits, value = net(x)
    assert logits.shape == (2, 9)   # policy width tracks the input board width
    assert value.shape == (2,)


def test_softmax_policy_is_a_distribution():
    net = PolicyValueNet(tiny_cfg())
    x = torch.randn(3, 3, 6, 7)
    logits, _ = net(x)
    probs = torch.softmax(logits, dim=1)
    assert torch.allclose(probs.sum(dim=1), torch.ones(3), atol=1e-5)


def test_backward_runs():
    net = PolicyValueNet(tiny_cfg())
    x = torch.randn(4, 3, 6, 7, requires_grad=False)
    logits, value = net(x)
    loss = logits.sum() + value.sum()
    loss.backward()
    # at least one parameter received a gradient
    assert any(p.grad is not None and torch.any(p.grad != 0) for p in net.parameters())
```

- [ ] **Step 2: Run to verify it fails**

Run: `cd python && PYTHONPATH= .venv/bin/python -m pytest tests/test_model.py -q`
Expected: FAIL — `ModuleNotFoundError`/`ImportError` on `connectx.model`.

- [ ] **Step 3: Implement `model.py`**

Create `python/src/connectx/model.py`:

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig


class PolicyValueNet(nn.Module):
    """Conv stem + Transformer encoder with policy and value heads.

    Fully-convolutional stem supports any H x W; the learnable positional
    embedding is stored at max size and sliced to the input board. The policy
    head emits `max_cols` logits, sliced to the input's actual width W.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        c1, c2 = cfg.conv_channels
        d = cfg.d_model

        self.stem = nn.Sequential(
            nn.Conv2d(3, c1, 3, padding=1), nn.BatchNorm2d(c1), nn.ReLU(inplace=True),
            nn.Conv2d(c1, c2, 3, padding=1), nn.BatchNorm2d(c2), nn.ReLU(inplace=True),
            nn.Conv2d(c2, d, 3, padding=1), nn.BatchNorm2d(d), nn.ReLU(inplace=True),
        )
        self.pos_embed = nn.Parameter(torch.zeros(1, d, cfg.max_rows, cfg.max_cols))
        nn.init.normal_(self.pos_embed, std=0.02)

        layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=cfg.n_heads, dim_feedforward=4 * d,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=cfg.n_layers)

        self.policy_head = nn.Sequential(
            nn.Linear(d, 256), nn.ReLU(inplace=True), nn.Linear(256, cfg.max_cols)
        )
        self.value_head = nn.Sequential(
            nn.Linear(d, 256), nn.ReLU(inplace=True), nn.Linear(256, 1)
        )

    def forward(self, x: torch.Tensor):
        # x: [B, 3, H, W]
        b, _, h, w = x.shape
        feat = self.stem(x)                          # [B, d, H, W]
        feat = feat + self.pos_embed[:, :, :h, :w]    # add positional embedding
        tokens = feat.flatten(2).transpose(1, 2)      # [B, H*W, d]
        enc = self.encoder(tokens)                    # [B, H*W, d]
        pooled = enc.mean(dim=1)                       # [B, d]

        policy_logits = self.policy_head(pooled)      # [B, max_cols]
        policy_logits = policy_logits[:, :w]          # [B, W]
        value = torch.tanh(self.value_head(pooled)).squeeze(-1)  # [B]
        return policy_logits, value
```

- [ ] **Step 4: Run to verify it passes**

Run: `cd python && PYTHONPATH= .venv/bin/python -m pytest tests/test_model.py -q`
Expected: PASS — 4 tests pass.

---

### Task 3: Replay buffer + flip augmentation (`replay.py`)

**Files:**
- Create: `python/src/connectx/replay.py`, `python/tests/test_replay.py`

**Interfaces:**
- Produces:
  - `flip_sample(state: np.ndarray[3,H,W], pi: np.ndarray[cols]) -> (np.ndarray, np.ndarray)` — horizontal flip (reverse the width axis of the state and reverse `pi`).
  - `class ReplayBuffer(capacity: int)` with `add(state, pi, z)`, `__len__`, and `sample(batch_size, rng, augment=True) -> (states[B,3,H,W] f32, pis[B,cols] f32, zs[B] f32)`. FIFO eviction past capacity.

- [ ] **Step 1: Write the failing tests**

Create `python/tests/test_replay.py`:

```python
import numpy as np
from connectx.replay import ReplayBuffer, flip_sample


def make_sample(rows=6, cols=7, marker_col=0):
    state = np.zeros((3, rows, cols), dtype=np.float32)
    state[0, 0, marker_col] = 1.0  # a piece at row 0, marker_col in channel 0
    pi = np.zeros(cols, dtype=np.float32)
    pi[marker_col] = 1.0
    z = 1.0
    return state, pi, z


def test_flip_is_horizontal_mirror():
    state, pi, _ = make_sample(cols=7, marker_col=0)
    fs, fpi = flip_sample(state, pi)
    assert fs[0, 0, 6] == 1.0 and fs[0, 0, 0] == 0.0  # moved to the mirror column
    assert fpi[6] == 1.0 and fpi[0] == 0.0


def test_double_flip_is_identity():
    state, pi, _ = make_sample(cols=7, marker_col=2)
    fs, fpi = flip_sample(*flip_sample(state, pi))
    assert np.array_equal(fs, state) and np.array_equal(fpi, pi)


def test_fifo_eviction():
    buf = ReplayBuffer(capacity=3)
    for i in range(5):
        buf.add(*make_sample(marker_col=i % 7))
    assert len(buf) == 3


def test_sample_shapes():
    buf = ReplayBuffer(capacity=100)
    for i in range(20):
        buf.add(*make_sample(marker_col=i % 7))
    rng = np.random.default_rng(0)
    states, pis, zs = buf.sample(8, rng, augment=True)
    assert states.shape == (8, 3, 6, 7)
    assert pis.shape == (8, 7)
    assert zs.shape == (8,)
    assert states.dtype == np.float32
```

- [ ] **Step 2: Run to verify it fails**

Run: `cd python && PYTHONPATH= .venv/bin/python -m pytest tests/test_replay.py -q`
Expected: FAIL — import error on `connectx.replay`.

- [ ] **Step 3: Implement `replay.py`**

Create `python/src/connectx/replay.py`:

```python
from collections import deque

import numpy as np


def flip_sample(state: np.ndarray, pi: np.ndarray):
    """Horizontal mirror: reverse the width (column) axis of the state and pi."""
    return np.ascontiguousarray(state[:, :, ::-1]), np.ascontiguousarray(pi[::-1])


class ReplayBuffer:
    """FIFO buffer of (state, pi, z) with optional horizontal-flip augmentation."""

    def __init__(self, capacity: int):
        self.capacity = capacity
        self._buf = deque(maxlen=capacity)

    def add(self, state: np.ndarray, pi: np.ndarray, z: float):
        self._buf.append(
            (state.astype(np.float32), pi.astype(np.float32), np.float32(z))
        )

    def __len__(self):
        return len(self._buf)

    def sample(self, batch_size: int, rng: np.random.Generator, augment: bool = True):
        idx = rng.integers(0, len(self._buf), size=batch_size)
        states, pis, zs = [], [], []
        for i in idx:
            s, p, z = self._buf[int(i)]
            if augment and rng.random() < 0.5:
                s, p = flip_sample(s, p)
            states.append(s)
            pis.append(p)
            zs.append(z)
        return (
            np.stack(states).astype(np.float32),
            np.stack(pis).astype(np.float32),
            np.asarray(zs, dtype=np.float32),
        )
```

- [ ] **Step 4: Run to verify it passes**

Run: `cd python && PYTHONPATH= .venv/bin/python -m pytest tests/test_replay.py -q`
Expected: PASS — 4 tests pass.

---

### Task 4: Batched self-play (`self_play.py`)

**Files:**
- Create: `python/src/connectx/self_play.py`, `python/tests/test_self_play.py`

**Interfaces:**
- Consumes: `connectx_engine` (`ConnectX`, `Mcts`), `PolicyValueNet`, `GameConfig`, `MctsConfig`.
- Produces:
  - `def evaluate_batch(model, leaf_tensors: list[np.ndarray], rows, cols, device) -> (policies: np.ndarray[P,cols], values: np.ndarray[P])` — reshape flat leaves to `[P,3,rows,cols]`, run the net (inference mode), return softmax-over-cols policies and values.
  - `def play_games(model, game_cfg, mcts_cfg, num_games, device, rng, seed=0) -> list[sample]` where `sample = (state: np.ndarray[3,rows,cols], pi: np.ndarray[cols], z: float)`. Plays `num_games` in parallel with batched leaf evaluation, applies the temperature schedule, and assigns `z` per stored state (perspective of the player to move), using the `mcts_coef` bootstrap if `move_cap` truncates a game.

- [ ] **Step 1: Write the failing tests**

Create `python/tests/test_self_play.py`:

```python
import numpy as np
import torch
from connectx.config import GameConfig, MctsConfig, ModelConfig
from connectx.model import PolicyValueNet
from connectx.self_play import play_games, evaluate_batch


def tiny_model():
    return PolicyValueNet(ModelConfig(conv_channels=(8, 16), d_model=32, n_heads=2, n_layers=2))


def test_evaluate_batch_shapes():
    model = tiny_model().eval()
    leaves = [np.zeros(3 * 6 * 7, dtype=np.float32) for _ in range(5)]
    pols, vals = evaluate_batch(model, leaves, rows=6, cols=7, device="cpu")
    assert pols.shape == (5, 7)
    assert vals.shape == (5,)
    assert np.allclose(pols.sum(axis=1), 1.0, atol=1e-4)


def test_play_games_produces_valid_samples():
    model = tiny_model().eval()
    gc = GameConfig(rows=6, cols=6, connect=4)
    mc = MctsConfig(num_simulations=8, temperature_moves=2, dirichlet_epsilon=0.25)
    rng = np.random.default_rng(0)
    samples = play_games(model, gc, mc, num_games=3, device="cpu", rng=rng, seed=1)
    assert len(samples) > 0
    for state, pi, z in samples:
        assert state.shape == (3, 6, 6)
        assert pi.shape == (6,)
        assert abs(pi.sum() - 1.0) < 1e-4
        assert z in (-1.0, 0.0, 1.0)


def test_terminal_reward_assignment_winner_positive():
    # A trivially short game: with connect=4 on 6x6, run and confirm at least one
    # sample has z == +1 (a winner exists in most self-play games) OR all draws.
    model = tiny_model().eval()
    gc = GameConfig(rows=6, cols=6, connect=4)
    mc = MctsConfig(num_simulations=8, temperature_moves=2, dirichlet_epsilon=0.25)
    rng = np.random.default_rng(3)
    samples = play_games(model, gc, mc, num_games=5, device="cpu", rng=rng, seed=2)
    zs = {z for _, _, z in samples}
    assert zs.issubset({-1.0, 0.0, 1.0})
    # A game that ended in a win must contribute both a +1 and a -1 (alternating players).
    if 1.0 in zs:
        assert -1.0 in zs
```

- [ ] **Step 2: Run to verify it fails**

Run: `cd python && PYTHONPATH= .venv/bin/python -m pytest tests/test_self_play.py -q`
Expected: FAIL — import error on `connectx.self_play`.

- [ ] **Step 3: Implement `self_play.py`**

Create `python/src/connectx/self_play.py`:

```python
import numpy as np
import torch

import connectx_engine as ce

from .config import GameConfig, MctsConfig


@torch.inference_mode()
def evaluate_batch(model, leaf_tensors, rows, cols, device):
    """Run the net on a list of flat leaf tensors. Returns (policies[P,cols], values[P])."""
    batch = np.stack(leaf_tensors).reshape(len(leaf_tensors), 3, rows, cols)
    x = torch.from_numpy(batch).to(device=device, dtype=torch.float32)
    logits, values = model(x)
    policies = torch.softmax(logits, dim=1)
    return policies.cpu().numpy().astype(np.float32), values.cpu().numpy().astype(np.float32)


def _run_search(trees, model, rows, cols, num_sims, device):
    """One move of batched MCTS across `trees` (in place)."""
    for _ in range(num_sims):
        pending = []  # (tree_index, leaf)
        for t_idx, tree in enumerate(trees):
            leaf = tree.select()
            if leaf is not None:
                pending.append((t_idx, leaf))
        if not pending:
            continue
        leaves = [leaf for _, leaf in pending]
        policies, values = evaluate_batch(model, leaves, rows, cols, device)
        for (t_idx, _), pol, val in zip(pending, policies, values):
            trees[t_idx].expand_and_backprop(np.ascontiguousarray(pol), float(val))


def play_games(model, game_cfg: GameConfig, mcts_cfg: MctsConfig, num_games, device, rng, seed=0):
    """Play `num_games` in parallel; return a flat list of (state, pi, z) samples."""
    rows, cols, connect = game_cfg.rows, game_cfg.cols, game_cfg.connect
    move_cap = mcts_cfg.move_cap if mcts_cfg.move_cap is not None else rows * cols

    games = [ce.ConnectX(rows, cols, connect) for _ in range(num_games)]
    # Per-game record: list of (state_tensor, pi, player_to_move); final outcome filled later.
    histories = [[] for _ in range(num_games)]
    done = [False] * num_games
    truncated_z = [None] * num_games  # bootstrap value for truncated games (mover perspective at s_T)
    winners = [None] * num_games       # player index that won, or None for draw/ongoing
    ply = 0

    while not all(done):
        active = [i for i in range(num_games) if not done[i]]
        trees = [ce.Mcts(games[i], c_puct=mcts_cfg.c_puct,
                         dirichlet_alpha=mcts_cfg.dirichlet_alpha,
                         dirichlet_epsilon=mcts_cfg.dirichlet_epsilon,
                         seed=seed + ply * 1000 + i) for i in active]
        _run_search(trees, model, rows, cols, mcts_cfg.num_simulations, device)

        temperature = 1.0 if ply < mcts_cfg.temperature_moves else 0.0
        for tree, i in zip(trees, active):
            g = games[i]
            player = g.current_player
            state = np.asarray(g.to_tensor(), dtype=np.float32).reshape(3, rows, cols)
            pi = np.asarray(tree.policy(temperature), dtype=np.float32)
            histories[i].append((state, pi, player))

            # Sample a column from the policy (renormalize over its support).
            probs = pi / pi.sum() if pi.sum() > 0 else np.full(cols, 1.0 / cols, dtype=np.float32)
            col = int(rng.choice(cols, p=probs))

            terminal, reward = g.step(col)
            if terminal:
                done[i] = True
                if reward == 1.0:
                    winners[i] = player  # the player who just moved won
                # draw -> winners[i] stays None
            elif g.move_count >= move_cap:
                # Truncation: bootstrap z at s_T from the mover's perspective.
                q_root = tree.root_value()  # value from the player-to-move perspective at s_T
                # v_net at s_T from the same perspective:
                _, v = evaluate_batch(model, [np.asarray(g.to_tensor(), dtype=np.float32)],
                                      rows, cols, device)
                v_net = float(v[0])
                truncated_z[i] = (1.0 - mcts_cfg.mcts_coef) * v_net + mcts_cfg.mcts_coef * q_root
                done[i] = True
        ply += 1

    # Assign z to every stored sample from the perspective of that state's player-to-move.
    samples = []
    for i in range(num_games):
        for state, pi, player in histories[i]:
            if truncated_z[i] is not None:
                # Bootstrap value was computed for the player to move at s_T; flip per ply
                # so each stored state gets it from its own perspective.
                z = truncated_z[i] if player == games[i].current_player else -truncated_z[i]
            elif winners[i] is None:
                z = 0.0
            else:
                z = 1.0 if player == winners[i] else -1.0
            samples.append((state, pi, float(z)))
    return samples
```

- [ ] **Step 4: Run to verify it passes**

Run: `cd python && PYTHONPATH= .venv/bin/python -m pytest tests/test_self_play.py -q`
Expected: PASS — 3 tests pass.

Note on the truncation perspective: `games[i].current_player` after the loop is the player to move at the truncation state `s_T`. `truncated_z[i]` is from that player's perspective; a stored state whose `player` matches gets `+truncated_z`, else the negation. This mirrors the sign-flipping the design spec specifies for the bootstrap.

---

### Task 5: Training loop (`training.py`)

**Files:**
- Create: `python/src/connectx/training.py`, `python/tests/test_training.py`

**Interfaces:**
- Consumes: `PolicyValueNet`, `ReplayBuffer`, `TrainConfig`.
- Produces:
  - `def compute_loss(logits, value, target_pi, target_z) -> (loss, policy_loss, value_loss)`.
  - `def make_optimizer(model, train_cfg) -> (optimizer, scheduler)` — AdamW + cosine annealing over `steps_per_gen` from `lr` to `lr_min`.
  - `def train_step(model, optimizer, scaler, batch, device, use_amp) -> dict` — one AMP step; returns loss components.
  - `def train_generation(model, buffer, train_cfg, device, rng) -> list[dict]` — `steps_per_gen` steps sampling from the buffer.
  - `def save_checkpoint(path, model, optimizer, generation)` / `def load_checkpoint(path, model, optimizer=None) -> int`.

- [ ] **Step 1: Write the failing tests**

Create `python/tests/test_training.py`:

```python
import numpy as np
import torch
from connectx.config import ModelConfig, TrainConfig
from connectx.model import PolicyValueNet
from connectx.replay import ReplayBuffer
from connectx.training import (
    compute_loss, make_optimizer, train_step, train_generation,
    save_checkpoint, load_checkpoint,
)


def tiny_model():
    return PolicyValueNet(ModelConfig(conv_channels=(8, 16), d_model=32, n_heads=2, n_layers=2))


def test_compute_loss_is_nonnegative_scalar():
    model = tiny_model()
    x = torch.randn(4, 3, 6, 7)
    logits, value = model(x)
    tpi = torch.full((4, 7), 1.0 / 7)
    tz = torch.zeros(4)
    loss, pl, vl = compute_loss(logits, value, tpi, tz)
    assert loss.ndim == 0 and loss.item() >= 0.0


def test_overfits_single_batch():
    torch.manual_seed(0)
    model = tiny_model()
    cfg = TrainConfig(batch_size=8, lr=1e-2, steps_per_gen=200, use_amp=False)
    opt, sched = make_optimizer(model, cfg)
    # Fixed synthetic batch with a peaked policy target and a definite value.
    x = torch.randn(8, 3, 6, 7)
    tpi = torch.zeros(8, 7); tpi[:, 3] = 1.0
    tz = torch.full((8,), 0.5)
    first = None
    for _ in range(200):
        logits, value = model(x)
        loss, _, _ = compute_loss(logits, value, tpi, tz)
        opt.zero_grad(); loss.backward(); opt.step()
        if first is None:
            first = loss.item()
    assert loss.item() < first * 0.5, f"loss did not drop: {first} -> {loss.item()}"


def test_train_step_and_generation_run():
    model = tiny_model()
    cfg = TrainConfig(batch_size=8, steps_per_gen=5, use_amp=False)
    buf = ReplayBuffer(capacity=100)
    for _ in range(30):
        s = np.random.randn(3, 6, 7).astype(np.float32)
        p = np.full(7, 1.0 / 7, dtype=np.float32)
        buf.add(s, p, 0.0)
    logs = train_generation(model, buf, cfg, device="cpu", rng=np.random.default_rng(0))
    assert len(logs) == 5
    assert all("loss" in d for d in logs)


def test_checkpoint_roundtrip(tmp_path):
    model = tiny_model()
    cfg = TrainConfig(use_amp=False)
    opt, _ = make_optimizer(model, cfg)
    path = tmp_path / "ckpt.pt"
    save_checkpoint(path, model, opt, generation=7)
    model2 = tiny_model()
    gen = load_checkpoint(path, model2)
    assert gen == 7
    for p1, p2 in zip(model.parameters(), model2.parameters()):
        assert torch.allclose(p1, p2)
```

- [ ] **Step 2: Run to verify it fails**

Run: `cd python && PYTHONPATH= .venv/bin/python -m pytest tests/test_training.py -q`
Expected: FAIL — import error on `connectx.training`.

- [ ] **Step 3: Implement `training.py`**

Create `python/src/connectx/training.py`:

```python
import torch
import torch.nn.functional as F

from .config import TrainConfig


def compute_loss(logits, value, target_pi, target_z):
    logp = F.log_softmax(logits, dim=1)
    policy_loss = -(target_pi * logp).sum(dim=1).mean()
    value_loss = F.mse_loss(value, target_z)
    return policy_loss + value_loss, policy_loss, value_loss


def make_optimizer(model, cfg: TrainConfig):
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, cfg.steps_per_gen), eta_min=cfg.lr_min
    )
    return opt, sched


def train_step(model, optimizer, scaler, batch, device, use_amp):
    states, pis, zs = batch
    x = torch.from_numpy(states).to(device)
    tpi = torch.from_numpy(pis).to(device)
    tz = torch.from_numpy(zs).to(device)

    optimizer.zero_grad(set_to_none=True)
    amp_on = use_amp and device == "cuda"
    with torch.autocast(device_type="cuda" if amp_on else "cpu",
                        dtype=torch.float16, enabled=amp_on):
        logits, value = model(x)
        loss, pl, vl = compute_loss(logits, value, tpi, tz)

    if scaler is not None and amp_on:
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
    else:
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    return {"loss": float(loss.item()), "policy_loss": float(pl.item()), "value_loss": float(vl.item())}


def train_generation(model, buffer, cfg: TrainConfig, device, rng):
    model.train()
    opt, sched = make_optimizer(model, cfg)
    amp_on = cfg.use_amp and device == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=amp_on) if amp_on else None
    logs = []
    for _ in range(cfg.steps_per_gen):
        batch = buffer.sample(cfg.batch_size, rng, augment=True)
        logs.append(train_step(model, opt, scaler, batch, device, cfg.use_amp))
        sched.step()
    return logs


def save_checkpoint(path, model, optimizer, generation: int):
    torch.save(
        {"model": model.state_dict(),
         "optimizer": optimizer.state_dict() if optimizer is not None else None,
         "generation": generation},
        path,
    )


def load_checkpoint(path, model, optimizer=None) -> int:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    if optimizer is not None and ckpt.get("optimizer") is not None:
        optimizer.load_state_dict(ckpt["optimizer"])
    return int(ckpt["generation"])
```

- [ ] **Step 4: Run to verify it passes**

Run: `cd python && PYTHONPATH= .venv/bin/python -m pytest tests/test_training.py -q`
Expected: PASS — 4 tests pass (including the single-batch overfit).

---

### Task 6: Evaluation + promotion gate (`evaluate.py`)

**Files:**
- Create: `python/src/connectx/evaluate.py`, `python/tests/test_evaluate.py`

**Interfaces:**
- Consumes: `connectx_engine`, `PolicyValueNet`, `GameConfig`, `MctsConfig`, `EvalConfig`, `evaluate_batch`.
- Produces:
  - `def play_match(model_a, model_b, game_cfg, mcts_cfg, device, seed) -> int` — one game, `model_a` moves first; returns `+1` if A wins, `-1` if B wins, `0` draw. Uses MCTS with τ→0 and no Dirichlet noise.
  - `def evaluate_models(candidate, best, game_cfg, mcts_cfg, eval_cfg, device, seed=0) -> float` — plays `eval_cfg.games` split evenly with colors swapped; returns candidate win rate (draws = 0.5).
  - `def should_promote(win_rate, eval_cfg) -> bool` — `win_rate >= eval_cfg.win_threshold`.

- [ ] **Step 1: Write the failing tests**

Create `python/tests/test_evaluate.py`:

```python
import numpy as np
from connectx.config import GameConfig, MctsConfig, EvalConfig, ModelConfig
from connectx.model import PolicyValueNet
from connectx.evaluate import play_match, evaluate_models, should_promote


def tiny_model(seed=0):
    import torch
    torch.manual_seed(seed)
    return PolicyValueNet(ModelConfig(conv_channels=(8, 16), d_model=32, n_heads=2, n_layers=2)).eval()


def test_play_match_returns_valid_outcome():
    gc = GameConfig(rows=6, cols=6, connect=4)
    mc = MctsConfig(num_simulations=8, dirichlet_epsilon=0.0)
    r = play_match(tiny_model(1), tiny_model(2), gc, mc, device="cpu", seed=0)
    assert r in (-1, 0, 1)


def test_evaluate_models_winrate_in_range():
    gc = GameConfig(rows=6, cols=6, connect=4)
    mc = MctsConfig(num_simulations=8, dirichlet_epsilon=0.0)
    ec = EvalConfig(games=6, win_threshold=0.55)
    wr = evaluate_models(tiny_model(1), tiny_model(1), gc, mc, ec, device="cpu", seed=0)
    assert 0.0 <= wr <= 1.0


def test_should_promote_threshold():
    ec = EvalConfig(games=40, win_threshold=0.55)
    assert should_promote(0.6, ec) is True
    assert should_promote(0.55, ec) is True
    assert should_promote(0.54, ec) is False
```

- [ ] **Step 2: Run to verify it fails**

Run: `cd python && PYTHONPATH= .venv/bin/python -m pytest tests/test_evaluate.py -q`
Expected: FAIL — import error on `connectx.evaluate`.

- [ ] **Step 3: Implement `evaluate.py`**

Create `python/src/connectx/evaluate.py`:

```python
import numpy as np

import connectx_engine as ce

from .config import GameConfig, MctsConfig, EvalConfig
from .self_play import evaluate_batch


def _search_move(model, game, mcts_cfg, rows, cols, device, seed):
    tree = ce.Mcts(game, c_puct=mcts_cfg.c_puct,
                   dirichlet_alpha=mcts_cfg.dirichlet_alpha,
                   dirichlet_epsilon=0.0,  # deterministic evaluation
                   seed=seed)
    for _ in range(mcts_cfg.num_simulations):
        leaf = tree.select()
        if leaf is not None:
            pol, val = evaluate_batch(model, [leaf], rows, cols, device)
            tree.expand_and_backprop(np.ascontiguousarray(pol[0]), float(val[0]))
    visits = tree.visit_counts()
    return int(np.argmax(visits))


def play_match(model_a, model_b, game_cfg: GameConfig, mcts_cfg: MctsConfig, device, seed) -> int:
    rows, cols, connect = game_cfg.rows, game_cfg.cols, game_cfg.connect
    game = ce.ConnectX(rows, cols, connect)
    models = (model_a, model_b)  # A is player 0, B is player 1
    move = 0
    while True:
        mover = game.current_player
        col = _search_move(models[mover], game, mcts_cfg, rows, cols, device, seed + move)
        terminal, reward = game.step(col)
        move += 1
        if terminal:
            if reward == 0.0:
                return 0
            return 1 if mover == 0 else -1  # mover (just moved) won


def evaluate_models(candidate, best, game_cfg, mcts_cfg, eval_cfg: EvalConfig, device, seed=0) -> float:
    score = 0.0
    n = eval_cfg.games
    for i in range(n):
        if i % 2 == 0:
            r = play_match(candidate, best, game_cfg, mcts_cfg, device, seed + i)
            score += 1.0 if r == 1 else (0.5 if r == 0 else 0.0)
        else:
            r = play_match(best, candidate, game_cfg, mcts_cfg, device, seed + i)
            # candidate is player 1 here; it wins when r == -1
            score += 1.0 if r == -1 else (0.5 if r == 0 else 0.0)
    return score / n


def should_promote(win_rate: float, eval_cfg: EvalConfig) -> bool:
    return win_rate >= eval_cfg.win_threshold
```

- [ ] **Step 4: Run to verify it passes**

Run: `cd python && PYTHONPATH= .venv/bin/python -m pytest tests/test_evaluate.py -q`
Expected: PASS — 3 tests pass.

---

### Task 7: One-generation orchestrator (`pipeline.py`) — the RL loop

**Files:**
- Create: `python/src/connectx/pipeline.py`, `python/tests/test_pipeline.py`

**Interfaces:**
- Consumes: everything above.
- Produces:
  - `def run_generation(cfg, model, best_model, buffer, device, rng, seed, ckpt_dir) -> dict` — self-play into the buffer, train, evaluate candidate vs best, promote on gate; returns a summary dict (`{"samples", "final_loss", "win_rate", "promoted"}`) and saves a checkpoint when promoted.
  - `def main(generations=1, tiny=False)` — build config/model/buffer and loop `run_generation`. CLI entry via `if __name__ == "__main__"`.

- [ ] **Step 1: Write the failing test**

Create `python/tests/test_pipeline.py`:

```python
import copy
import numpy as np
import torch
from connectx.config import Config
from connectx.model import PolicyValueNet
from connectx.replay import ReplayBuffer
from connectx.pipeline import run_generation


def test_one_generation_runs_end_to_end(tmp_path):
    cfg = Config.tiny()
    device = "cpu"
    torch.manual_seed(0)
    model = PolicyValueNet(cfg.model)
    best = copy.deepcopy(model)
    buffer = ReplayBuffer(cfg.train.replay_capacity)
    summary = run_generation(
        cfg, model, best, buffer, device=device,
        rng=np.random.default_rng(0), seed=0, ckpt_dir=str(tmp_path),
    )
    assert summary["samples"] > 0
    assert isinstance(summary["final_loss"], float)
    assert 0.0 <= summary["win_rate"] <= 1.0
    assert isinstance(summary["promoted"], bool)
    assert len(buffer) == summary["samples"]
```

- [ ] **Step 2: Run to verify it fails**

Run: `cd python && PYTHONPATH= .venv/bin/python -m pytest tests/test_pipeline.py -q`
Expected: FAIL — import error on `connectx.pipeline`.

- [ ] **Step 3: Implement `pipeline.py`**

Create `python/src/connectx/pipeline.py`:

```python
import copy
import os

import numpy as np
import torch

from .config import Config
from .model import PolicyValueNet
from .replay import ReplayBuffer
from .self_play import play_games
from .training import train_generation, save_checkpoint
from .evaluate import evaluate_models, should_promote


def run_generation(cfg: Config, model, best_model, buffer, device, rng, seed, ckpt_dir) -> dict:
    # 1) Self-play with the current best model to generate fresh samples.
    best_model.eval()
    samples = play_games(
        best_model, cfg.game, cfg.mcts,
        num_games=cfg.self_play.games_per_gen, device=device, rng=rng, seed=seed,
    )
    for state, pi, z in samples:
        buffer.add(state, pi, z)

    # 2) Train the candidate model on the buffer.
    logs = train_generation(model, buffer, cfg.train, device=device, rng=rng)
    final_loss = float(logs[-1]["loss"]) if logs else float("nan")

    # 3) Evaluate candidate vs best; promote on the gate.
    model.eval()
    win_rate = evaluate_models(model, best_model, cfg.game, cfg.mcts, cfg.eval, device=device, seed=seed)
    promoted = should_promote(win_rate, cfg.eval)
    if promoted:
        best_model.load_state_dict(model.state_dict())
        os.makedirs(ckpt_dir, exist_ok=True)
        save_checkpoint(os.path.join(ckpt_dir, "best.pt"), best_model, None, generation=seed)

    return {
        "samples": len(samples),
        "final_loss": final_loss,
        "win_rate": float(win_rate),
        "promoted": bool(promoted),
    }


def main(generations: int = 1, tiny: bool = False):
    cfg = Config.tiny() if tiny else Config.default()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    rng = np.random.default_rng(0)

    model = PolicyValueNet(cfg.model).to(device)
    best_model = copy.deepcopy(model).to(device)
    buffer = ReplayBuffer(cfg.train.replay_capacity)

    for gen in range(generations):
        summary = run_generation(cfg, model, best_model, buffer, device, rng, seed=gen, ckpt_dir="checkpoints")
        print(f"[gen {gen}] " + " ".join(f"{k}={v}" for k, v in summary.items()))


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--generations", type=int, default=1)
    ap.add_argument("--tiny", action="store_true")
    args = ap.parse_args()
    main(generations=args.generations, tiny=args.tiny)
```

- [ ] **Step 4: Run to verify it passes**

Run: `cd python && PYTHONPATH= .venv/bin/python -m pytest tests/test_pipeline.py -q`
Expected: PASS — one generation runs end to end (self-play → buffer → train → evaluate → gate).

- [ ] **Step 5: Full suite + a real tiny run on the GPU**

Run:
```bash
cd python && PYTHONPATH= .venv/bin/python -m pytest tests -q
PYTHONPATH= .venv/bin/python -m connectx.pipeline --tiny --generations 1
```
Expected: all tests pass; the CLI prints a `[gen 0] samples=... final_loss=... win_rate=... promoted=...` line (on CUDA if available).

---

## Notes / Follow-ups

- **Mixed board sizes:** the model is size-parametric, but this plan trains one `(rows, cols, connect)` per run. To train the single net across sizes, group self-play games by board size, keep per-size minibatches (or pad + mask), and sample sizes per generation.
- **Full-scale run:** bump `Config.default()` sims (→ ~800), games/gen, and `steps_per_gen`; enable `use_amp=True` on CUDA. The RTX 5070 Ti (sm_120) requires a cu128 torch build.
- **Subtree reuse** in MCTS (currently one fresh tree per move) is the next perf lever if search dominates.
- **Best-model self-play:** this pipeline self-plays with `best_model` and trains `model`; an alternative is self-play with the latest `model`. Kept best-model generation for stability.
