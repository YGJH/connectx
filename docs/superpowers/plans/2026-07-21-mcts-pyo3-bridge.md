# MCTS + PyO3 Bridge Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add AlphaZero-style MCTS to the Rust crate and expose both the game engine and the searcher to Python via PyO3, so a Python driver can run batched, GPU-fed self-play.

**Architecture:** A single-tree `Mcts` (arena-backed) drives one move's search. It is **Python-driven and yields leaves**: `select()` descends via PUCT to an unexpanded leaf and returns that leaf's tensor (or resolves a terminal leaf internally and returns `None`); Python batches leaves **across many independent game trees** (one tree per game — no virtual loss), runs the neural net once, then calls `expand_and_backprop(policy, value)` on each tree. PyO3 wrappers (`PyConnectX`, `PyMcts`) in `lib.rs` expose this to Python with zero-copy numpy tensors; the pure-Rust `game`/`arena`/`mcts` modules carry the logic and are unit-tested with `cargo test`.

**Tech Stack:** Rust (edition 2021) + PyO3 0.22 + rust-numpy 0.22 + rand 0.8 / rand_distr 0.4. Built as a Python extension with maturin. Python-side tests use uv-managed venv with numpy + pytest (no PyTorch needed — a dummy uniform "model" stands in for the net).

## Global Constraints

- Batching is **across parallel games**: one `Mcts` per game, one leaf per tree per simulation round; Python stacks leaves into a batch. **No virtual loss.** Do not implement within-tree leaf parallelization.
- Control flow is **Python-driven**: Rust never holds or invokes a Python callable. The only NN-facing methods are `select()` (Rust → returns leaf tensor) and `expand_and_backprop()` (Python → feeds results back).
- MCTS reuses the existing engine (`rust/src/game.rs`): `ConnectX::{new, legal_moves, step, to_tensor, clone}` and public fields `rows/cols/current_player`. Do not modify `game.rs` except as a task explicitly states.
- PUCT: `score(child) = Q + c_puct * P * sqrt(N_parent) / (1 + N_child)`, where `Q` is the edge value **from the parent's perspective** = `-(child.value_sum / child.visit_count)` (0 for an unvisited child). Defaults: `c_puct = 2.0`.
- Two-player value convention: a node's `value_sum` is from the perspective of the player to move **at that node**. Backprop negates the value once per ply toward the root. A terminal child's stored value is `-reward` (reward is from the just-moved player's perspective, per the engine's `step`).
- Dirichlet noise applied **once, at root expansion only**: `P = (1-ε)·P_net + ε·Dir(α)` over legal moves, `α = 0.3`, `ε = 0.25`.
- Priors from the net are masked to legal moves and renormalized; if the legal mass is 0, fall back to uniform over legal moves.
- `pyo3` is feature-gated (`extension-module` OFF by default) so `cargo test` links libpython and runs; maturin builds enable the feature. Pure-Rust modules (`arena`, `mcts`) must not import `pyo3`/`numpy`.
- The Cargo `[lib] name` and the `#[pymodule]` function name are both `connectx_engine` and must stay in sync.

---

### Task 1: PyO3 build scaffold + expose the game engine to Python

**Files:**
- Modify: `rust/Cargo.toml` (deps, crate-type, feature)
- Create: `rust/src/lib_py.rs` → actually add PyO3 bindings in `rust/src/lib.rs`
- Modify: `rust/src/lib.rs` (add module decls + `PyConnectX` + `#[pymodule]`)
- Create: `rust/pyproject.toml` (maturin backend)
- Create: `rust/tests_py/test_engine.py` (pytest, drives the engine through Python)
- Create: `rust/tests_py/conftest.py` (empty marker so pytest roots here)

**Interfaces:**
- Consumes: `game::ConnectX` (existing).
- Produces (Python): class `connectx_engine.ConnectX(rows, cols, connect)` with read-only properties `rows, cols, connect, current_player, move_count`; methods `legal_moves() -> list[int]`, `step(col) -> (bool, float)`, `to_tensor() -> np.ndarray[float32]` (flat, length `3*rows*cols`), `clone_board() -> ConnectX`.

- [ ] **Step 1: Update `rust/Cargo.toml`**

Replace the `[lib]` section and add dependencies + a feature. The file becomes:

```toml
[package]
name = "connectx-engine"
version = "0.1.0"
edition = "2021"

[lib]
name = "connectx_engine"
crate-type = ["cdylib", "rlib"]

[dependencies]
pyo3 = { version = "0.22" }
numpy = { version = "0.22" }
rand = "0.8"
rand_distr = "0.4"

[features]
extension-module = ["pyo3/extension-module"]
```

- [ ] **Step 2: Create `rust/pyproject.toml`**

```toml
[build-system]
requires = ["maturin>=1.5,<2.0"]
build-backend = "maturin"

[project]
name = "connectx-engine"
version = "0.1.0"
requires-python = ">=3.10"

[tool.maturin]
features = ["extension-module"]
```

- [ ] **Step 3: Write the failing Python test**

Create `rust/tests_py/conftest.py` (empty file), then `rust/tests_py/test_engine.py`:

```python
import numpy as np
import connectx_engine as ce


def test_construct_and_properties():
    g = ce.ConnectX(6, 7, 4)
    assert g.rows == 6 and g.cols == 7 and g.connect == 4
    assert g.current_player == 0
    assert g.move_count == 0
    assert g.legal_moves() == [0, 1, 2, 3, 4, 5, 6]


def test_step_and_tensor():
    g = ce.ConnectX(6, 7, 4)
    terminal, reward = g.step(3)
    assert terminal is False and reward == 0.0
    assert g.move_count == 1 and g.current_player == 1
    t = g.to_tensor()
    assert isinstance(t, np.ndarray) and t.dtype == np.float32
    assert t.shape == (3 * 6 * 7,)
    # After P0 played col 3, P1 to move: piece is in opponent channel (1), and
    # channel 2 (current-player indicator) is all 1.0.
    plane = 6 * 7
    idx = 0 * 7 + 3  # row 0, col 3
    assert t[1 * plane + idx] == 1.0
    assert np.all(t[2 * plane:3 * plane] == 1.0)


def test_illegal_step_raises():
    g = ce.ConnectX(6, 7, 4)
    import pytest
    with pytest.raises(ValueError):
        g.step(99)


def test_clone_is_independent():
    g = ce.ConnectX(6, 7, 4)
    g.step(3)
    h = g.clone_board()
    g.step(3)
    assert h.move_count == 1 and g.move_count == 2
```

- [ ] **Step 4: Run the test to verify it fails**

Run:
```bash
cd rust && uv venv --python 3.12 && uv pip install maturin numpy pytest && uv run maturin develop && uv run pytest tests_py -v
```
Expected: FAIL — `ModuleNotFoundError: No module named 'connectx_engine'` (bindings not written yet) or a maturin build error because `lib.rs` has no `#[pymodule]`.

- [ ] **Step 5: Write the PyO3 bindings in `rust/src/lib.rs`**

Replace `rust/src/lib.rs` (currently `pub mod game;`) with:

```rust
pub mod game;

use numpy::{IntoPyArray, PyArray1};
use pyo3::prelude::*;

use game::ConnectX;

#[pyclass(name = "ConnectX")]
#[derive(Clone)]
struct PyConnectX {
    inner: ConnectX,
}

#[pymethods]
impl PyConnectX {
    #[new]
    fn new(rows: usize, cols: usize, connect: usize) -> PyResult<Self> {
        ConnectX::new(rows, cols, connect)
            .map(|inner| PyConnectX { inner })
            .map_err(pyo3::exceptions::PyValueError::new_err)
    }

    #[getter]
    fn rows(&self) -> usize {
        self.inner.rows
    }
    #[getter]
    fn cols(&self) -> usize {
        self.inner.cols
    }
    #[getter]
    fn connect(&self) -> usize {
        self.inner.connect
    }
    #[getter]
    fn current_player(&self) -> u8 {
        self.inner.current_player
    }
    #[getter]
    fn move_count(&self) -> u16 {
        self.inner.move_count
    }

    fn legal_moves(&self) -> Vec<usize> {
        self.inner.legal_moves()
    }

    fn step(&mut self, col: usize) -> PyResult<(bool, f32)> {
        self.inner
            .step(col)
            .map_err(pyo3::exceptions::PyValueError::new_err)
    }

    fn to_tensor<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f32>> {
        self.inner.to_tensor().into_pyarray_bound(py)
    }

    fn clone_board(&self) -> PyConnectX {
        self.clone()
    }
}

#[pymodule]
fn connectx_engine(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyConnectX>()?;
    Ok(())
}
```

- [ ] **Step 6: Run the test to verify it passes**

Run:
```bash
cd rust && uv run maturin develop && uv run pytest tests_py -v
```
Expected: PASS — 4 tests pass. Also confirm `cargo test` still passes (pure-Rust engine tests, extension-module feature off):
```bash
cd rust && cargo test
```
Expected: PASS — 19 engine tests.

- [ ] **Step 7: Ignore Python build artifacts**

Append to `rust/.gitignore`:

```
/.venv
tests_py/__pycache__
*.so
```

- [ ] **Step 8: Commit**

```bash
git add rust/Cargo.toml rust/pyproject.toml rust/src/lib.rs rust/tests_py/ rust/.gitignore
git commit -m "feat(bridge): PyO3 scaffold exposing ConnectX engine to Python"
```

---

### Task 2: Node + arena data structure

**Files:**
- Create: `rust/src/arena.rs`
- Modify: `rust/src/lib.rs` (add `mod arena;` — non-public, internal)
- Test: inline `#[cfg(test)] mod tests` in `rust/src/arena.rs`

**Interfaces:**
- Consumes: `game::ConnectX`.
- Produces:
  - `pub(crate) struct Node { pub state: ConnectX, pub prior: f32, pub visit_count: u32, pub value_sum: f32, pub children: Vec<usize>, pub parent: Option<usize>, pub action_taken: Option<usize>, pub is_terminal: bool, pub terminal_value: f32, pub is_expanded: bool }`
  - `Node::new_root(state) -> Node` and `Node::new_child(state, prior, parent, action, is_terminal, terminal_value) -> Node`.

- [ ] **Step 1: Write the failing test**

Create `rust/src/arena.rs` (only the test module for now — `Node` and the `ConnectX` import arrive in Step 3, so this fails to compile, which is the RED state):

```rust
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_root_is_unexpanded_and_parentless() {
        let g = ConnectX::new(6, 7, 4).unwrap();
        let n = Node::new_root(g.clone());
        assert_eq!(n.visit_count, 0);
        assert_eq!(n.value_sum, 0.0);
        assert!(n.children.is_empty());
        assert_eq!(n.parent, None);
        assert_eq!(n.action_taken, None);
        assert!(!n.is_terminal);
        assert!(!n.is_expanded);
        assert_eq!(n.prior, 0.0);
    }

    #[test]
    fn new_child_records_edge_metadata() {
        let g = ConnectX::new(6, 7, 4).unwrap();
        let c = Node::new_child(g.clone(), 0.25, 7, 3, true, -1.0);
        assert_eq!(c.prior, 0.25);
        assert_eq!(c.parent, Some(7));
        assert_eq!(c.action_taken, Some(3));
        assert!(c.is_terminal);
        assert_eq!(c.terminal_value, -1.0);
        assert!(!c.is_expanded);
        assert_eq!(c.visit_count, 0);
    }
}
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `cd rust && cargo test --lib arena::tests`
Expected: FAIL — `cannot find type Node` / `new_root` not found. (Also `mod arena;` must be added to compile — do that in Step 3.)

- [ ] **Step 3: Implement `Node` and add the module**

Prepend to `rust/src/arena.rs` (above the test module):

```rust
use crate::game::ConnectX;

/// A single MCTS tree node stored in the arena `Vec<Node>` and referenced by index.
/// `value_sum` accumulates backpropagated values from the perspective of the player
/// to move **at this node**.
pub(crate) struct Node {
    pub state: ConnectX,
    pub prior: f32,
    pub visit_count: u32,
    pub value_sum: f32,
    pub children: Vec<usize>,
    pub parent: Option<usize>,
    pub action_taken: Option<usize>,
    pub is_terminal: bool,
    /// Value from THIS node's to-move perspective when `is_terminal` (else unused).
    pub terminal_value: f32,
    pub is_expanded: bool,
}

impl Node {
    pub fn new_root(state: ConnectX) -> Node {
        Node {
            state,
            prior: 0.0,
            visit_count: 0,
            value_sum: 0.0,
            children: Vec::new(),
            parent: None,
            action_taken: None,
            is_terminal: false,
            terminal_value: 0.0,
            is_expanded: false,
        }
    }

    pub fn new_child(
        state: ConnectX,
        prior: f32,
        parent: usize,
        action: usize,
        is_terminal: bool,
        terminal_value: f32,
    ) -> Node {
        Node {
            state,
            prior,
            visit_count: 0,
            value_sum: 0.0,
            children: Vec::new(),
            parent: Some(parent),
            action_taken: Some(action),
            is_terminal,
            terminal_value,
            is_expanded: false,
        }
    }
}
```

The `use crate::game::ConnectX;` at the top of this block is the file's single import; `super::*` makes both `Node` and `ConnectX` visible to the test module. Then add the module to `rust/src/lib.rs`, directly under `pub mod game;`:

```rust
mod arena;
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `cd rust && cargo test --lib arena::tests`
Expected: PASS — 2 tests pass. (`cargo` will warn about unused code; that is expected until Task 3 uses `Node`. If warnings block a `-D warnings` setup, add `#![allow(dead_code)]`-free handling by simply proceeding — the next task consumes it.)

- [ ] **Step 5: Commit**

```bash
git add rust/src/arena.rs rust/src/lib.rs
git commit -m "feat(mcts): arena Node data structure"
```

---

### Task 3: MCTS core — select, expand, backprop (PUCT, sign-flipping)

**Files:**
- Create: `rust/src/mcts.rs`
- Modify: `rust/src/lib.rs` (add `mod mcts;`)
- Test: inline `#[cfg(test)] mod tests` in `rust/src/mcts.rs`

**Interfaces:**
- Consumes: `arena::Node`, `game::ConnectX`.
- Produces (pure Rust):
  - `pub(crate) struct Mcts { ... }`
  - `Mcts::new(root_state: ConnectX, c_puct: f32, dir_alpha: f64, dir_eps: f32, seed: u64) -> Mcts`
  - `Mcts::select(&mut self) -> Option<Vec<f32>>` — descend via PUCT; terminal leaf → backprop internally, return `None`; unexpanded non-terminal leaf → store pending, return `Some(leaf.to_tensor())`.
  - `Mcts::expand_and_backprop(&mut self, policy: &[f32], value: f32)` — expand the pending leaf (priors masked+renormalized over legal moves; Dirichlet noise if pending==root and not yet noised) and backprop `value`.
  - `Mcts::simulations_done(&self) -> u32` (= root visit count).

  (Dirichlet, `visit_counts`, `policy`, `root_value` are Task 4.)

- [ ] **Step 1: Write the failing tests**

Create `rust/src/mcts.rs`:

```rust
use crate::arena::Node;
use crate::game::ConnectX;
use rand::rngs::StdRng;
use rand::SeedableRng;

#[cfg(test)]
mod tests {
    use super::*;

    fn uniform(cols: usize) -> Vec<f32> {
        vec![1.0 / cols as f32; cols]
    }

    #[test]
    fn first_select_returns_root_tensor_then_expands() {
        let g = ConnectX::new(6, 7, 4).unwrap();
        let mut m = Mcts::new(g, 2.0, 0.3, 0.0, 1); // eps=0 → no noise, deterministic
        let leaf = m.select().expect("root is an unexpanded leaf");
        assert_eq!(leaf.len(), 3 * 6 * 7);
        m.expand_and_backprop(&uniform(7), 0.5);
        assert_eq!(m.simulations_done(), 1); // root visited once
    }

    #[test]
    fn backprop_flips_sign_each_ply() {
        let g = ConnectX::new(6, 7, 4).unwrap();
        let mut m = Mcts::new(g, 2.0, 0.3, 0.0, 1);
        // Sim 1: expand root with value +0.5.
        m.select().unwrap();
        m.expand_and_backprop(&uniform(7), 0.5);
        // Sim 2: descend to some child leaf, expand with value +0.3.
        let leaf = m.select().expect("a child leaf");
        assert_eq!(leaf.len(), 3 * 6 * 7);
        m.expand_and_backprop(&uniform(7), 0.3);
        // Root value_sum = 0.5 (sim1) + (-0.3) (sim2, one ply below root) = 0.2.
        assert!((m.root_value_sum_for_test() - 0.2).abs() < 1e-6);
        assert_eq!(m.simulations_done(), 2);
    }

    #[test]
    fn mcts_prefers_immediate_winning_move() {
        // 6x7 connect-4. Set up P0 with three in column 0 (rows 0,1,2); P1 scattered.
        // Playing col 0 wins immediately for the player to move (P0).
        let mut g = ConnectX::new(6, 7, 4).unwrap();
        for &c in &[0usize, 1, 0, 1, 0, 1] {
            g.step(c).unwrap(); // P0: col0 x3 (rows 0,1,2); P1: col1 x3
        }
        assert_eq!(g.current_player, 0); // P0 to move, col 0 wins
        let mut m = Mcts::new(g, 2.0, 0.3, 0.0, 42);
        // Run 60 simulations with a uniform "network" that returns value 0.
        for _ in 0..60 {
            match m.select() {
                Some(_leaf) => m.expand_and_backprop(&uniform(7), 0.0),
                None => {} // terminal leaf already handled
            }
        }
        // The winning move (col 0) should have the most visits.
        let visits = m.visit_counts_for_test();
        let best = (0..7).max_by_key(|&c| visits[c]).unwrap();
        assert_eq!(best, 0, "MCTS should concentrate visits on the winning column");
    }
}
```

Note: `root_value_sum_for_test`, `visit_counts_for_test` are tiny test-only accessors; add them in Step 3 under `#[cfg(test)]`.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `cd rust && cargo test --lib mcts::tests`
Expected: FAIL — `cannot find type Mcts`.

- [ ] **Step 3: Implement `Mcts` (select / expand_and_backprop / backprop / PUCT)**

Prepend to `rust/src/mcts.rs` (above the test module):

```rust
use crate::arena::Node;
use crate::game::ConnectX;
use rand::rngs::StdRng;
use rand::SeedableRng;

pub(crate) struct Mcts {
    arena: Vec<Node>,
    root: usize,
    c_puct: f32,
    dir_alpha: f64,
    dir_eps: f32,
    rng: StdRng,
    pending_leaf: Option<usize>,
    root_noised: bool,
}

impl Mcts {
    pub fn new(root_state: ConnectX, c_puct: f32, dir_alpha: f64, dir_eps: f32, seed: u64) -> Mcts {
        Mcts {
            arena: vec![Node::new_root(root_state)],
            root: 0,
            c_puct,
            dir_alpha,
            dir_eps,
            rng: StdRng::seed_from_u64(seed),
            pending_leaf: None,
            root_noised: false,
        }
    }

    pub fn simulations_done(&self) -> u32 {
        self.arena[self.root].visit_count
    }

    /// Descend from the root via PUCT. A terminal leaf is backpropagated in place
    /// (returns `None`); an unexpanded non-terminal leaf is parked as pending and
    /// its tensor returned for the caller to evaluate.
    pub fn select(&mut self) -> Option<Vec<f32>> {
        let mut node = self.root;
        loop {
            if self.arena[node].is_terminal {
                let tv = self.arena[node].terminal_value;
                self.backpropagate(node, tv);
                return None;
            }
            if !self.arena[node].is_expanded {
                self.pending_leaf = Some(node);
                return Some(self.arena[node].state.to_tensor());
            }
            if self.arena[node].children.is_empty() {
                // Expanded but no legal moves (shouldn't happen for a non-terminal
                // node); treat as a drawn leaf to stay robust.
                self.backpropagate(node, 0.0);
                return None;
            }
            node = self.best_child(node);
        }
    }

    fn best_child(&self, parent: usize) -> usize {
        let sqrt_parent = (self.arena[parent].visit_count as f32).sqrt();
        let mut best = usize::MAX;
        let mut best_score = f32::NEG_INFINITY;
        for &c in &self.arena[parent].children {
            let child = &self.arena[c];
            let q = if child.visit_count > 0 {
                // child.value_sum is from the child's perspective; the edge value
                // from the parent's perspective is its negation.
                -(child.value_sum / child.visit_count as f32)
            } else {
                0.0
            };
            let u = self.c_puct * child.prior * sqrt_parent / (1.0 + child.visit_count as f32);
            let score = q + u;
            if score > best_score {
                best_score = score;
                best = c;
            }
        }
        best
    }

    pub fn expand_and_backprop(&mut self, policy: &[f32], value: f32) {
        let leaf = self
            .pending_leaf
            .take()
            .expect("expand_and_backprop called without a pending leaf");
        let legal = self.arena[leaf].state.legal_moves();
        let is_root = leaf == self.root;
        let apply_noise = is_root && !self.root_noised;

        // Renormalize priors over legal moves.
        let mut sum = 0.0f32;
        for &a in &legal {
            sum += policy[a].max(0.0);
        }

        let noise: Vec<f32> = if apply_noise {
            self.sample_dirichlet(legal.len())
        } else {
            Vec::new()
        };

        for (i, &a) in legal.iter().enumerate() {
            let mut prior = if sum > 0.0 {
                policy[a].max(0.0) / sum
            } else {
                1.0 / legal.len() as f32
            };
            if apply_noise {
                prior = (1.0 - self.dir_eps) * prior + self.dir_eps * noise[i];
            }
            let mut child_state = self.arena[leaf].state.clone();
            let (is_term, reward) = child_state.step(a).expect("legal move must succeed");
            let child = Node::new_child(child_state, prior, leaf, a, is_term, -reward);
            let idx = self.arena.len();
            self.arena.push(child);
            self.arena[leaf].children.push(idx);
        }

        self.arena[leaf].is_expanded = true;
        if apply_noise {
            self.root_noised = true;
        }
        self.backpropagate(leaf, value);
    }

    fn backpropagate(&mut self, leaf: usize, value: f32) {
        let mut v = value;
        let mut cur = Some(leaf);
        while let Some(n) = cur {
            self.arena[n].visit_count += 1;
            self.arena[n].value_sum += v;
            v = -v;
            cur = self.arena[n].parent;
        }
    }

    // --- Task 4 will add sample_dirichlet, visit_counts, policy, root_value. ---
    // Temporary Dirichlet stub so this task compiles and eps=0 tests are deterministic.
    fn sample_dirichlet(&mut self, n: usize) -> Vec<f32> {
        vec![1.0 / n as f32; n]
    }
}

#[cfg(test)]
impl Mcts {
    fn root_value_sum_for_test(&self) -> f32 {
        self.arena[self.root].value_sum
    }
    fn visit_counts_for_test(&self) -> Vec<u32> {
        let cols = self.arena[self.root].state.cols;
        let mut v = vec![0u32; cols];
        for &c in &self.arena[self.root].children {
            if let Some(a) = self.arena[c].action_taken {
                v[a] = self.arena[c].visit_count;
            }
        }
        v
    }
}
```

Then add to `rust/src/lib.rs`, under `mod arena;`:

```rust
mod mcts;
```

Note: `sample_dirichlet` is a deterministic uniform stub here so Task 3 tests (which use `dir_eps = 0.0`) are unaffected; Task 4 replaces it with a real Dirichlet sample and adds noise tests.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `cd rust && cargo test --lib mcts::tests`
Expected: PASS — 3 tests pass, including `mcts_prefers_immediate_winning_move`.

- [ ] **Step 5: Run the full crate test suite**

Run: `cd rust && cargo test`
Expected: PASS — engine (19) + arena (2) + mcts (3).

- [ ] **Step 6: Commit**

```bash
git add rust/src/mcts.rs rust/src/lib.rs
git commit -m "feat(mcts): PUCT select, expand, and sign-flipping backprop"
```

---

### Task 4: Dirichlet noise + policy/visit-count/root-value readouts

**Files:**
- Modify: `rust/src/mcts.rs` (replace the `sample_dirichlet` stub; add `visit_counts`, `policy`, `root_value`; add tests)
- Modify: `rust/Cargo.toml` — `rand_distr` already added in Task 1; no change expected.

**Interfaces:**
- Produces:
  - `Mcts::sample_dirichlet(&mut self, n: usize) -> Vec<f32>` — a real `Dir(α)` sample of length `n` (returns `[1.0]` when `n == 1`).
  - `Mcts::visit_counts(&self) -> Vec<u32>` — length `cols`, child visit counts by action (0 elsewhere).
  - `Mcts::policy(&self, temperature: f32) -> Vec<f32>` — length `cols`; `temperature ≤ 1e-6` → one-hot argmax of visits; else `visits^(1/τ)` normalized. All-zero if no visits.
  - `Mcts::root_value(&self) -> f32` — `root.value_sum / root.visit_count` (0 if unvisited).

- [ ] **Step 1: Write the failing tests**

Add to the `#[cfg(test)] mod tests` block in `rust/src/mcts.rs`:

```rust
    #[test]
    fn dirichlet_sample_is_a_distribution() {
        let g = ConnectX::new(6, 7, 4).unwrap();
        let mut m = Mcts::new(g, 2.0, 0.3, 0.25, 7);
        let s = m.sample_dirichlet(7);
        assert_eq!(s.len(), 7);
        let sum: f32 = s.iter().sum();
        assert!((sum - 1.0).abs() < 1e-4, "dirichlet sample must sum to 1, got {sum}");
        assert!(s.iter().all(|&x| x >= 0.0));
    }

    #[test]
    fn dirichlet_single_move_is_degenerate() {
        let g = ConnectX::new(6, 7, 4).unwrap();
        let mut m = Mcts::new(g, 2.0, 0.3, 0.25, 7);
        assert_eq!(m.sample_dirichlet(1), vec![1.0]);
    }

    #[test]
    fn policy_zero_temperature_is_argmax_one_hot() {
        let mut g = ConnectX::new(6, 7, 4).unwrap();
        for &c in &[0usize, 1, 0, 1, 0, 1] {
            g.step(c).unwrap();
        }
        let mut m = Mcts::new(g, 2.0, 0.3, 0.0, 42);
        for _ in 0..60 {
            if m.select().is_some() {
                m.expand_and_backprop(&uniform(7), 0.0);
            }
        }
        let p = m.policy(0.0);
        assert_eq!(p.len(), 7);
        assert!((p.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        assert_eq!(p[0], 1.0); // winning column gets all mass
        assert!(p.iter().enumerate().all(|(i, &x)| i == 0 || x == 0.0));
    }

    #[test]
    fn policy_high_temperature_spreads_mass() {
        let g = ConnectX::new(6, 7, 4).unwrap();
        let mut m = Mcts::new(g, 2.0, 0.3, 0.0, 42);
        for _ in 0..40 {
            if m.select().is_some() {
                m.expand_and_backprop(&uniform(7), 0.0);
            }
        }
        let p = m.policy(1.0);
        assert!((p.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        // With τ=1 the policy is proportional to visits; more than one column has mass.
        let nonzero = p.iter().filter(|&&x| x > 0.0).count();
        assert!(nonzero > 1, "τ=1 should spread mass over multiple columns");
    }

    #[test]
    fn root_value_reflects_backprop() {
        let g = ConnectX::new(6, 7, 4).unwrap();
        let mut m = Mcts::new(g, 2.0, 0.3, 0.0, 1);
        m.select().unwrap();
        m.expand_and_backprop(&uniform(7), 0.5);
        assert!((m.root_value() - 0.5).abs() < 1e-6); // one visit, value 0.5
    }
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `cd rust && cargo test --lib mcts::tests`
Expected: FAIL — `dirichlet_sample_is_a_distribution` fails (stub returns uniform, not a random sample summing to 1 — actually the uniform stub DOES sum to 1, so this test may pass by accident; the real signal is `policy`/`root_value`/`visit_counts` methods not existing → compile error). Expect a compile error: `no method named policy` / `root_value`.

- [ ] **Step 3: Replace the stub and add the readouts**

In `rust/src/mcts.rs`, update the imports at the top to add the distribution trait:

```rust
use rand_distr::{Dirichlet, Distribution};
```

Replace the temporary `sample_dirichlet` stub with the real implementation, and add the three readout methods (inside the main `impl Mcts` block):

```rust
    fn sample_dirichlet(&mut self, n: usize) -> Vec<f32> {
        if n == 1 {
            return vec![1.0];
        }
        let dir = Dirichlet::new_with_size(self.dir_alpha, n)
            .expect("alpha > 0 and n >= 2");
        let sample = dir.sample(&mut self.rng);
        sample.iter().map(|&x| x as f32).collect()
    }

    pub fn visit_counts(&self) -> Vec<u32> {
        let cols = self.arena[self.root].state.cols;
        let mut v = vec![0u32; cols];
        for &c in &self.arena[self.root].children {
            if let Some(a) = self.arena[c].action_taken {
                v[a] = self.arena[c].visit_count;
            }
        }
        v
    }

    pub fn policy(&self, temperature: f32) -> Vec<f32> {
        let counts = self.visit_counts();
        let cols = counts.len();
        let total: u32 = counts.iter().sum();
        if total == 0 {
            return vec![0.0; cols];
        }
        if temperature <= 1e-6 {
            let best = (0..cols).max_by_key(|&i| counts[i]).unwrap();
            let mut out = vec![0.0; cols];
            out[best] = 1.0;
            return out;
        }
        let inv = 1.0 / temperature;
        let powered: Vec<f32> = counts.iter().map(|&c| (c as f32).powf(inv)).collect();
        let s: f32 = powered.iter().sum();
        powered.iter().map(|&x| x / s).collect()
    }

    pub fn root_value(&self) -> f32 {
        let r = &self.arena[self.root];
        if r.visit_count == 0 {
            0.0
        } else {
            r.value_sum / r.visit_count as f32
        }
    }
```

Now remove the two test-only helpers `root_value_sum_for_test` and `visit_counts_for_test` from the `#[cfg(test)] impl Mcts` block **only if** the Task 3 tests no longer need them. `backprop_flips_sign_each_ply` uses `root_value_sum_for_test`; keep that one. `mcts_prefers_immediate_winning_move` used `visit_counts_for_test` — switch it to the now-public `visit_counts()`:

In `mcts_prefers_immediate_winning_move`, replace `let visits = m.visit_counts_for_test();` with `let visits = m.visit_counts();`, then delete `visit_counts_for_test` from the `#[cfg(test)] impl Mcts` block (leave `root_value_sum_for_test`).

- [ ] **Step 4: Run the tests to verify they pass**

Run: `cd rust && cargo test --lib mcts::tests`
Expected: PASS — all mcts tests (Task 3 + Task 4) pass.

- [ ] **Step 5: Run the full crate test suite**

Run: `cd rust && cargo test`
Expected: PASS — engine + arena + mcts all green.

- [ ] **Step 6: Commit**

```bash
git add rust/src/mcts.rs
git commit -m "feat(mcts): Dirichlet root noise, temperature policy, root value"
```

---

### Task 5: PyO3 bindings for `Mcts` + Python search-loop integration test

**Files:**
- Modify: `rust/src/lib.rs` (add `PyMcts` + register it in the module)
- Create: `rust/tests_py/test_mcts.py`

**Interfaces:**
- Consumes: `mcts::Mcts`, `PyConnectX`.
- Produces (Python): class `connectx_engine.Mcts(game, c_puct=2.0, dirichlet_alpha=0.3, dirichlet_epsilon=0.25, seed=0)` with:
  - `select() -> Optional[np.ndarray]` (flat float32 leaf tensor, or `None` for a resolved terminal leaf)
  - `expand_and_backprop(policy: np.ndarray[float32], value: float) -> None`
  - `visit_counts() -> list[int]`, `policy(temperature: float) -> list[float]`, `root_value() -> float`, `simulations_done() -> int`

- [ ] **Step 1: Write the failing Python test**

Create `rust/tests_py/test_mcts.py`:

```python
import numpy as np
import connectx_engine as ce


def run_search(mcts, cols, num_sims, value=0.0):
    """Drive one tree with a uniform dummy 'network' (uniform policy, fixed value)."""
    uniform = np.full(cols, 1.0 / cols, dtype=np.float32)
    for _ in range(num_sims):
        leaf = mcts.select()
        if leaf is not None:
            mcts.expand_and_backprop(uniform, value)


def test_search_returns_valid_policy():
    g = ce.ConnectX(6, 7, 4)
    m = ce.Mcts(g, seed=1)
    run_search(m, cols=7, num_sims=50)
    p = m.policy(1.0)
    assert len(p) == 7
    assert abs(sum(p) - 1.0) < 1e-5
    assert m.simulations_done() == 50


def test_mcts_finds_immediate_win():
    g = ce.ConnectX(6, 7, 4)
    for c in [0, 1, 0, 1, 0, 1]:
        g.step(c)  # P0 three in col 0, P1 three in col 1; P0 to move, col 0 wins
    assert g.current_player == 0
    m = ce.Mcts(g, dirichlet_epsilon=0.0, seed=42)  # no noise for a crisp test
    run_search(m, cols=7, num_sims=80)
    visits = m.visit_counts()
    assert int(np.argmax(visits)) == 0
    assert m.policy(0.0)[0] == 1.0


def test_leaf_tensor_shape_matches_board():
    g = ce.ConnectX(6, 7, 4)
    m = ce.Mcts(g, seed=1)
    leaf = m.select()
    assert leaf is not None
    assert leaf.shape == (3 * 6 * 7,)
    assert leaf.dtype == np.float32
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `cd rust && uv run maturin develop && uv run pytest tests_py/test_mcts.py -v`
Expected: FAIL — `AttributeError: module 'connectx_engine' has no attribute 'Mcts'`.

- [ ] **Step 3: Add `PyMcts` to `rust/src/lib.rs`**

Add these imports at the top of `rust/src/lib.rs` (extend the existing `use numpy::...` line):

```rust
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
```

Add the `PyMcts` class (after `PyConnectX`'s `#[pymethods]` block) and register it in the module:

```rust
use mcts::Mcts;

#[pyclass(name = "Mcts")]
struct PyMcts {
    inner: Mcts,
}

#[pymethods]
impl PyMcts {
    #[new]
    #[pyo3(signature = (game, c_puct = 2.0, dirichlet_alpha = 0.3, dirichlet_epsilon = 0.25, seed = 0))]
    fn new(
        game: &PyConnectX,
        c_puct: f32,
        dirichlet_alpha: f64,
        dirichlet_epsilon: f32,
        seed: u64,
    ) -> Self {
        PyMcts {
            inner: Mcts::new(
                game.inner.clone(),
                c_puct,
                dirichlet_alpha,
                dirichlet_epsilon,
                seed,
            ),
        }
    }

    fn select<'py>(&mut self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f32>>> {
        self.inner.select().map(|t| t.into_pyarray_bound(py))
    }

    fn expand_and_backprop(&mut self, policy: PyReadonlyArray1<f32>, value: f32) -> PyResult<()> {
        let slice = policy.as_slice()?;
        self.inner.expand_and_backprop(slice, value);
        Ok(())
    }

    fn visit_counts(&self) -> Vec<u32> {
        self.inner.visit_counts()
    }

    fn policy(&self, temperature: f32) -> Vec<f32> {
        self.inner.policy(temperature)
    }

    fn root_value(&self) -> f32 {
        self.inner.root_value()
    }

    fn simulations_done(&self) -> u32 {
        self.inner.simulations_done()
    }
}
```

The `mcts` module fields used by `Mcts::new` are internal; `PyConnectX.inner` is accessed here, so ensure `PyConnectX`'s `inner` field is visible to this code (same module — it is). Update the `#[pymodule]` function to register the class:

```rust
#[pymodule]
fn connectx_engine(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyConnectX>()?;
    m.add_class::<PyMcts>()?;
    Ok(())
}
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `cd rust && uv run maturin develop && uv run pytest tests_py -v`
Expected: PASS — all engine + mcts Python tests pass. Also confirm `cargo test` still green:
```bash
cd rust && cargo test
```
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add rust/src/lib.rs rust/tests_py/test_mcts.py
git commit -m "feat(bridge): expose Mcts to Python with numpy leaf tensors"
```

---

### Task 6: Batched multi-tree self-play smoke test (integration readiness)

**Files:**
- Create: `rust/tests_py/test_batched_selfplay.py`

**Interfaces:**
- Consumes: `connectx_engine.ConnectX`, `connectx_engine.Mcts` (Python).
- Produces: an executable demonstration of the cross-game batching loop that Plan 3's self-play manager will use — no new Rust code.

- [ ] **Step 1: Write the batched self-play test**

Create `rust/tests_py/test_batched_selfplay.py`:

```python
import numpy as np
import connectx_engine as ce


def run_one_move(games, num_sims, cols, seed=0):
    """Run `num_sims` batched MCTS simulations across G independent game trees,
    then return each tree's move policy. This is the exact loop Plan 3 will use."""
    trees = [ce.Mcts(g, dirichlet_epsilon=0.0, seed=seed + i) for i, g in enumerate(games)]
    uniform_row = np.full(cols, 1.0 / cols, dtype=np.float32)
    for _ in range(num_sims):
        pending = []  # (tree_index, leaf_tensor)
        for t_idx, tree in enumerate(trees):
            leaf = tree.select()
            if leaf is not None:
                pending.append((t_idx, leaf))
        if not pending:
            continue
        # Batch the pending leaves into one array (all same board size here).
        batch = np.stack([leaf for _, leaf in pending])  # [P, 3*rows*cols]
        # Dummy "network": uniform policy, value 0 for every leaf in the batch.
        policies = np.broadcast_to(uniform_row, (batch.shape[0], cols)).astype(np.float32)
        values = np.zeros(batch.shape[0], dtype=np.float32)
        for (t_idx, _), pol, val in zip(pending, policies, values):
            trees[t_idx].expand_and_backprop(np.ascontiguousarray(pol), float(val))
    return [tree.policy(1.0) for tree in trees]


def test_batched_selfplay_runs_and_returns_valid_policies():
    games = [ce.ConnectX(6, 7, 4) for _ in range(4)]
    policies = run_one_move(games, num_sims=30, cols=7, seed=100)
    assert len(policies) == 4
    for p in policies:
        assert len(p) == 7
        assert abs(sum(p) - 1.0) < 1e-5
        assert all(x >= 0.0 for x in p)


def test_batched_selfplay_can_play_a_full_game():
    """Play a whole game to terminal using batched search for a single tree per move,
    proving the ConnectX + Mcts pair integrates end to end."""
    g = ce.ConnectX(6, 7, 4)
    moves = 0
    terminal = False
    while not terminal and moves < 6 * 7:
        policies = run_one_move([g], num_sims=20, cols=7, seed=moves)
        col = int(np.argmax(policies[0]))
        terminal, _reward = g.step(col)
        moves += 1
    assert moves <= 6 * 7
    assert g.move_count == moves
```

The dummy "network" is the inline uniform policy inside `run_one_move`; Plan 3 swaps it for the real PyTorch model at the marked line.

- [ ] **Step 2: Run the test to verify it passes (no new Rust — should pass immediately)**

Run: `cd rust && uv run pytest tests_py/test_batched_selfplay.py -v`
Expected: PASS — both tests pass.

- [ ] **Step 3: Full test sweep**

Run:
```bash
cd rust && cargo test && uv run pytest tests_py -v
```
Expected: PASS — all Rust unit tests and all Python integration tests green.

- [ ] **Step 4: Commit**

```bash
git add rust/tests_py/test_batched_selfplay.py
git commit -m "test(bridge): batched multi-tree self-play integration smoke test"
```

---

## Notes for the Next Plan (Python pipeline)

- The self-play manager (Plan 3) reuses the exact loop in `test_batched_selfplay.py::run_one_move`, swapping the inline uniform policy for a real PyTorch model: `policies, values = model(batch.reshape(P, 3, rows, cols))`. Group trees by board size before stacking if a generation mixes sizes.
- `Mcts.root_value()` is the `q_root(s_T)` term for the truncated-game value bootstrap (`z_T = (1-mcts_coef)·v_net + mcts_coef·q_root`) from the design spec.
- One `Mcts` is single-use per move: build it from the current `ConnectX`, run the simulations, read `policy(temperature)`, sample a column, `step` the game, and construct a fresh `Mcts` for the next move (no subtree reuse — YAGNI; add later if search cost dominates).
- Temperature schedule (τ=1 for the first ~10 plies, then τ→0) lives in the Python self-play driver, applied via `policy(temperature)`.
- Field visibility: engine struct fields stay `pub` because the in-crate MCTS reads `state.cols`/`current_player` and the PyO3 wrapper delegates to the public API — the earlier "tighten to `pub(crate)`" review note is resolved in favor of `pub` (the MCTS layer is the intended in-crate consumer).
- PyO3/rust-numpy versions are pinned to 0.22; if a newer pair is required, bump `pyo3` and `numpy` together (they must match) and re-run both `cargo test` and `pytest`.
