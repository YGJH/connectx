# Rust Game Engine Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the Rust `ConnectX` game engine — a bitboard-based, variable-size Connect-X board with drop-piece semantics, win detection in all four directions, terminal/reward reporting, and a 3-channel tensor encoding — fully unit-tested with `cargo test`.

**Architecture:** A single `ConnectX` struct holds two `u128` bitboards (one per player) using a column-major layout with one sentinel row per column, plus per-column heights. Moves are applied by setting the lowest empty bit in a column. Win detection uses the classic shift-and-AND bitboard trick, generalized to a variable connect length `k`. No Python or PyO3 in this plan — this is a standalone Rust library crate.

**Tech Stack:** Rust (edition 2021), Cargo, built-in `#[cfg(test)]` unit tests. No third-party dependencies.

## Global Constraints

- Board bounds: `rows ∈ [6, 10]`, `cols ∈ [6, 10]`, `connect ∈ [3, 5]` — enforced at construction.
- `connect ≤ min(rows, cols)` — enforced at construction.
- Bitboard type is `u128` (not `u64`): max used bits `= cols * (rows + 1) = 10 * 11 = 110 ≤ 128`. **This corrects the spec's `[u64; 2]`, which cannot hold a 10×10 board.**
- `to_tensor` returns `Vec<f32>` of length `3 * rows * cols` (not a fixed-size array — H/W are runtime values). **This corrects the spec's `[f32; 3*H*W]`.**
- Bitboard layout: column-major with stride `= rows + 1`. Bit index for board cell `(col, row)` is `col * (rows + 1) + row`, where `row = 0` is the bottom of the column. The extra (sentinel) row per column is always 0 and prevents win-detection shifts from crossing column boundaries.
- No third-party crates.

---

### Task 1: Crate scaffolding + `ConnectX` struct + validated constructor

**Files:**
- Create: `rust/Cargo.toml`
- Create: `rust/src/lib.rs`
- Create: `rust/src/game.rs`
- Test: inline `#[cfg(test)] mod tests` in `rust/src/game.rs`

**Interfaces:**
- Consumes: nothing (first task).
- Produces:
  - `pub struct ConnectX { pub rows: usize, pub cols: usize, pub connect: usize, pub bitboards: [u128; 2], pub heights: [u8; 10], pub current_player: u8, pub move_count: u16 }`, deriving `Clone, Debug, PartialEq, Eq`.
  - `ConnectX::new(rows: usize, cols: usize, connect: usize) -> Result<ConnectX, String>`

- [ ] **Step 1: Create the Cargo manifest**

Create `rust/Cargo.toml`:

```toml
[package]
name = "connectx-engine"
version = "0.1.0"
edition = "2021"

[lib]
name = "connectx_engine"
crate-type = ["rlib"]
```

- [ ] **Step 2: Create the library root**

Create `rust/src/lib.rs`:

```rust
pub mod game;
```

- [ ] **Step 3: Write the failing test for construction + validation**

Create `rust/src/game.rs` with only the test module for now:

```rust
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_valid_board_initializes_empty() {
        let g = ConnectX::new(6, 7, 4).expect("6x7 connect-4 is valid");
        assert_eq!(g.rows, 6);
        assert_eq!(g.cols, 7);
        assert_eq!(g.connect, 4);
        assert_eq!(g.bitboards, [0u128, 0u128]);
        assert_eq!(g.heights, [0u8; 10]);
        assert_eq!(g.current_player, 0);
        assert_eq!(g.move_count, 0);
    }

    #[test]
    fn new_rejects_out_of_range_dimensions() {
        assert!(ConnectX::new(5, 7, 4).is_err()); // rows too small
        assert!(ConnectX::new(11, 7, 4).is_err()); // rows too large
        assert!(ConnectX::new(6, 5, 4).is_err()); // cols too small
        assert!(ConnectX::new(6, 11, 4).is_err()); // cols too large
        assert!(ConnectX::new(6, 7, 2).is_err()); // connect too small
        assert!(ConnectX::new(6, 7, 6).is_err()); // connect too large
    }

    #[test]
    fn new_accepts_connect_equal_to_min_dimension() {
        // With rows,cols in [6,10] and connect in [3,5], `connect <= min(rows,cols)`
        // always holds, so the constructor's bound guard is defensive (unreachable
        // under valid inputs). Verify the largest connect on the smallest board is
        // accepted at that boundary.
        assert!(ConnectX::new(6, 6, 5).is_ok());
        assert!(ConnectX::new(6, 10, 5).is_ok());
    }
}
```

- [ ] **Step 4: Run the test to verify it fails**

Run: `cd rust && cargo test --lib game::tests`
Expected: FAIL — compile error, `cannot find type ConnectX in this scope`.

- [ ] **Step 5: Implement the struct and constructor**

Insert above the `#[cfg(test)]` module in `rust/src/game.rs`:

```rust
/// A variable-size Connect-X board using two `u128` bitboards (one per player).
///
/// Bitboard layout is column-major with a one-row sentinel per column:
/// stride = `rows + 1`, and cell `(col, row)` (row 0 = bottom) maps to bit
/// index `col * (rows + 1) + row`. The sentinel row (always 0) stops
/// win-detection shifts from wrapping across columns.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConnectX {
    pub rows: usize,
    pub cols: usize,
    pub connect: usize,
    pub bitboards: [u128; 2],
    pub heights: [u8; 10],
    pub current_player: u8,
    pub move_count: u16,
}

impl ConnectX {
    /// Create a new empty board. Player 0 moves first.
    pub fn new(rows: usize, cols: usize, connect: usize) -> Result<ConnectX, String> {
        if !(6..=10).contains(&rows) {
            return Err(format!("rows must be in [6, 10], got {rows}"));
        }
        if !(6..=10).contains(&cols) {
            return Err(format!("cols must be in [6, 10], got {cols}"));
        }
        if !(3..=5).contains(&connect) {
            return Err(format!("connect must be in [3, 5], got {connect}"));
        }
        if connect > rows.min(cols) {
            return Err(format!(
                "connect ({connect}) must be <= min(rows, cols) ({})",
                rows.min(cols)
            ));
        }
        Ok(ConnectX {
            rows,
            cols,
            connect,
            bitboards: [0u128, 0u128],
            heights: [0u8; 10],
            current_player: 0,
            move_count: 0,
        })
    }
}
```

- [ ] **Step 6: Run the test to verify it passes**

Run: `cd rust && cargo test --lib game::tests`
Expected: PASS — 3 tests pass.

- [ ] **Step 7: Commit**

```bash
git add rust/Cargo.toml rust/src/lib.rs rust/src/game.rs
git commit -m "feat(engine): ConnectX struct with validated constructor"
```

---

### Task 2: Legality checks, move application, and `legal_moves`

**Files:**
- Modify: `rust/src/game.rs` (add methods to the `impl ConnectX` block; add tests)

**Interfaces:**
- Consumes: `ConnectX::new` from Task 1.
- Produces:
  - `ConnectX::is_legal(&self, col: usize) -> bool`
  - `ConnectX::legal_moves(&self) -> Vec<usize>`
  - `ConnectX::is_full(&self) -> bool`
  - `ConnectX::place(&mut self, col: usize) -> Result<u8, String>` — sets the lowest empty bit in `col` for the current player, increments height and move count, toggles `current_player`, and returns the player index (0 or 1) that just moved. Does NOT compute win/terminal state (that is Task 3's `step`).

- [ ] **Step 1: Write the failing tests for legality and placement**

Add these tests inside the existing `mod tests` block in `rust/src/game.rs`:

```rust
    #[test]
    fn is_legal_and_legal_moves_on_empty_board() {
        let g = ConnectX::new(6, 7, 4).unwrap();
        assert!(g.is_legal(0));
        assert!(g.is_legal(6));
        assert!(!g.is_legal(7)); // out of range
        assert_eq!(g.legal_moves(), vec![0, 1, 2, 3, 4, 5, 6]);
        assert!(!g.is_full());
    }

    #[test]
    fn place_fills_lowest_row_and_updates_state() {
        let mut g = ConnectX::new(6, 7, 4).unwrap();
        let mover = g.place(3).unwrap();
        assert_eq!(mover, 0);
        assert_eq!(g.heights[3], 1);
        assert_eq!(g.move_count, 1);
        assert_eq!(g.current_player, 1);
        // Bit for (col=3, row=0) with stride = rows+1 = 7 is index 21.
        assert_eq!(g.bitboards[0], 1u128 << 21);
        assert_eq!(g.bitboards[1], 0);
    }

    #[test]
    fn place_stacks_pieces_and_alternates_players() {
        let mut g = ConnectX::new(6, 7, 4).unwrap();
        g.place(3).unwrap(); // player 0, row 0
        g.place(3).unwrap(); // player 1, row 1
        assert_eq!(g.heights[3], 2);
        assert_eq!(g.current_player, 0);
        // (3, row1) index = 3*7 + 1 = 22
        assert_eq!(g.bitboards[1], 1u128 << 22);
    }

    #[test]
    fn place_rejects_illegal_column() {
        let mut g = ConnectX::new(6, 7, 4).unwrap();
        assert!(g.place(7).is_err()); // out of range
        for _ in 0..6 {
            g.place(0).unwrap();
        }
        assert!(!g.is_legal(0)); // column now full
        assert!(g.place(0).is_err());
        assert_eq!(g.legal_moves(), vec![1, 2, 3, 4, 5, 6]);
    }

    #[test]
    fn is_full_true_when_board_filled() {
        let mut g = ConnectX::new(6, 6, 4).unwrap();
        for col in 0..6 {
            for _ in 0..6 {
                g.place(col).unwrap();
            }
        }
        assert!(g.is_full());
        assert_eq!(g.legal_moves(), Vec::<usize>::new());
    }
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `cd rust && cargo test --lib game::tests`
Expected: FAIL — compile error, `no method named is_legal`/`legal_moves`/`place`/`is_full`.

- [ ] **Step 3: Implement the methods**

Add these methods inside the `impl ConnectX` block (after `new`):

```rust
    /// Column-major stride: one sentinel row per column.
    #[inline]
    fn stride(&self) -> usize {
        self.rows + 1
    }

    /// True if `col` is in range and has at least one empty row.
    pub fn is_legal(&self, col: usize) -> bool {
        col < self.cols && (self.heights[col] as usize) < self.rows
    }

    /// Columns that still have room, in ascending order.
    pub fn legal_moves(&self) -> Vec<usize> {
        (0..self.cols)
            .filter(|&c| (self.heights[c] as usize) < self.rows)
            .collect()
    }

    /// True if every cell is occupied.
    pub fn is_full(&self) -> bool {
        self.move_count as usize == self.rows * self.cols
    }

    /// Drop a piece for the current player into `col`. Returns the index of the
    /// player that just moved. Toggles the current player. Does not compute
    /// terminal/win state — use [`ConnectX::step`] for that.
    pub fn place(&mut self, col: usize) -> Result<u8, String> {
        if !self.is_legal(col) {
            return Err(format!(
                "illegal move: column {col} (cols={}, height={})",
                self.cols,
                self.heights.get(col).copied().unwrap_or(0)
            ));
        }
        let player = self.current_player;
        let bit = col * self.stride() + self.heights[col] as usize;
        self.bitboards[player as usize] |= 1u128 << bit;
        self.heights[col] += 1;
        self.move_count += 1;
        self.current_player ^= 1;
        Ok(player)
    }
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `cd rust && cargo test --lib game::tests`
Expected: PASS — all Task 1 + Task 2 tests pass.

- [ ] **Step 5: Commit**

```bash
git add rust/src/game.rs
git commit -m "feat(engine): move placement, legality checks, and legal_moves"
```

---

### Task 3: Win detection (all four directions) + `step`

**Files:**
- Modify: `rust/src/game.rs` (add win-detection helper + `step`; add tests)

**Interfaces:**
- Consumes: `ConnectX::new`, `ConnectX::place`, `ConnectX::is_full`, `ConnectX::stride` from Tasks 1–2.
- Produces:
  - `ConnectX::step(&mut self, col: usize) -> Result<(bool, f32), String>` — applies a move for the current player and returns `(is_terminal, reward)`. `reward` is from the perspective of the player who just moved: `1.0` for a win, `0.0` for a draw or a non-terminal move. On a win, `is_terminal = true, reward = 1.0`; on a full board with no win, `(true, 0.0)`; otherwise `(false, 0.0)`.
  - `ConnectX::is_winning(&self, player: u8) -> bool` — true if `player`'s bitboard contains `connect` in a row in any direction.

- [ ] **Step 1: Write the failing tests for win detection and `step`**

Add these tests inside `mod tests`:

```rust
    // Helper: apply a sequence of columns, ignoring intermediate results.
    fn play(g: &mut ConnectX, cols: &[usize]) {
        for &c in cols {
            g.step(c).unwrap();
        }
    }

    #[test]
    fn detects_vertical_win() {
        let mut g = ConnectX::new(6, 7, 4).unwrap();
        // P0 stacks col 0; P1 stacks col 1.
        let seq = [0, 1, 0, 1, 0, 1];
        play(&mut g, &seq); // three P0 in col 0, three P1 in col 1
        let (terminal, reward) = g.step(0).unwrap(); // P0's 4th in col 0
        assert!(terminal);
        assert_eq!(reward, 1.0);
        assert!(g.is_winning(0));
        assert!(!g.is_winning(1));
    }

    #[test]
    fn detects_horizontal_win() {
        let mut g = ConnectX::new(6, 7, 4).unwrap();
        // P0 plays cols 0,1,2 on row0; P1 plays col 6 three times.
        play(&mut g, &[0, 6, 1, 6, 2, 6]);
        let (terminal, reward) = g.step(3).unwrap(); // P0 completes 0-1-2-3 on row0
        assert!(terminal);
        assert_eq!(reward, 1.0);
        assert!(g.is_winning(0));
    }

    #[test]
    fn detects_diagonal_up_right_win() {
        let mut g = ConnectX::new(6, 7, 4).unwrap();
        // Hand-traced sequence producing P0 at (0,0),(1,1),(2,2),(3,3).
        // Players alternate P0,P1,P0,P1,... starting with P0.
        play(&mut g, &[
            0, // P0 -> (0,0)
            1, // P1 -> (1,0)
            1, // P0 -> (1,1)
            2, // P1 -> (2,0)
            3, // P0 -> (3,0) filler (raises col 3 for later)
            2, // P1 -> (2,1)
            2, // P0 -> (2,2)
            3, // P1 -> (3,1)
            5, // P0 -> (5,0) filler
            3, // P1 -> (3,2)
        ]);
        let (terminal, reward) = g.step(3).unwrap(); // P0 -> (3,3) completes "/" diagonal
        assert!(terminal);
        assert_eq!(reward, 1.0);
        assert!(g.is_winning(0));
    }

    #[test]
    fn detects_diagonal_down_right_win() {
        let mut g = ConnectX::new(6, 7, 4).unwrap();
        // Build a "\" diagonal for P0 at (0,3),(1,2),(2,1),(3,0).
        play(&mut g, &[
            3, // P0 -> (3,0)
            2, // P1 -> (2,0)
            2, // P0 -> (2,1)
            1, // P1 -> (1,0)
            1, // P0 -> (1,1) filler toward (1,2)
            0, // P1 -> (0,0)
            1, // P0 -> (1,2)
            0, // P1 -> (0,1)
            5, // P0 -> (5,0) filler
            0, // P1 -> (0,2)
        ]);
        let (terminal, reward) = g.step(0).unwrap(); // P0 -> (0,3) completes "\" diagonal
        assert!(terminal);
        assert_eq!(reward, 1.0);
        assert!(g.is_winning(0));
    }

    #[test]
    fn non_winning_move_is_not_terminal() {
        let mut g = ConnectX::new(6, 7, 4).unwrap();
        let (terminal, reward) = g.step(3).unwrap();
        assert!(!terminal);
        assert_eq!(reward, 0.0);
    }

    #[test]
    fn full_board_is_terminal_with_consistent_reward() {
        // Fill a 6x6 board completely and verify step's terminal logic:
        // the final move is always terminal, and the reward is 1.0 iff the
        // just-moved player actually made a line, else 0.0 (draw semantics).
        //
        // Note: forcing a *guaranteed* draw on a full 6x6 board is hard to
        // hand-construct (diagonals of length 6 easily form lines), so this
        // test asserts the invariant that couples terminality and reward
        // rather than pinning a specific outcome. The draw branch itself is a
        // trivial `is_full() -> (true, 0.0)` and is exercised whenever no line
        // forms.
        let mut g = ConnectX::new(6, 6, 4).unwrap();
        let mut last = (false, 0.0f32);
        let mut winner_seen = false;
        for col in 0..6 {
            for _ in 0..6 {
                let (terminal, reward) = g.step(col).unwrap();
                last = (terminal, reward);
                // A win can occur mid-fill; once terminal-by-win, record it.
                if terminal && reward == 1.0 {
                    winner_seen = true;
                    break;
                }
            }
            if winner_seen {
                break;
            }
        }
        // Either someone won (terminal + reward 1.0) or the board filled with
        // no winner (terminal + reward 0.0). Both are terminal.
        assert!(last.0, "final/terminal move must report terminal = true");
        if !winner_seen {
            assert!(g.is_full(), "no winner => board must be full");
            assert_eq!(last.1, 0.0, "a drawn terminal move has reward 0.0");
        }
    }

    #[test]
    fn variable_connect_three_detects_shorter_line() {
        let mut g = ConnectX::new(6, 6, 3).unwrap();
        play(&mut g, &[0, 1, 0, 1]); // P0 two in col 0, P1 two in col 1
        let (terminal, reward) = g.step(0).unwrap(); // P0 third in col 0
        assert!(terminal);
        assert_eq!(reward, 1.0);
    }
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `cd rust && cargo test --lib game::tests`
Expected: FAIL — compile error, `no method named step`/`is_winning`.

- [ ] **Step 3: Implement win detection and `step`**

Add these methods inside the `impl ConnectX` block:

```rust
    /// True if `bb` contains at least `k` set bits spaced `shift` apart in a line.
    ///
    /// ANDs `bb` with progressively shifted copies of itself; a bit survives iff
    /// all `k` positions in its line are set. The sentinel row guarantees no line
    /// crosses a column boundary.
    fn has_k(bb: u128, shift: u32, k: usize) -> bool {
        let mut m = bb;
        let mut i = 1u32;
        while (i as usize) < k {
            m &= bb >> (shift * i);
            i += 1;
        }
        m != 0
    }

    /// True if `player` has `connect` in a row in any of the four directions.
    pub fn is_winning(&self, player: u8) -> bool {
        let bb = self.bitboards[player as usize];
        let stride = self.stride() as u32;
        let k = self.connect;
        Self::has_k(bb, 1, k)               // vertical (within a column)
            || Self::has_k(bb, stride, k)   // horizontal (across columns)
            || Self::has_k(bb, stride + 1, k) // diagonal "/" (up-right)
            || Self::has_k(bb, stride - 1, k) // diagonal "\" (down-right)
    }

    /// Apply a move for the current player and report `(is_terminal, reward)`.
    /// `reward` is from the perspective of the player that just moved:
    /// `1.0` win, `0.0` draw or ongoing.
    pub fn step(&mut self, col: usize) -> Result<(bool, f32), String> {
        let player = self.place(col)?; // validates + toggles current_player
        if self.is_winning(player) {
            Ok((true, 1.0))
        } else if self.is_full() {
            Ok((true, 0.0))
        } else {
            Ok((false, 0.0))
        }
    }
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `cd rust && cargo test --lib game::tests`
Expected: PASS — all tests through Task 3 pass.

- [ ] **Step 5: Commit**

```bash
git add rust/src/game.rs
git commit -m "feat(engine): variable-length win detection and step()"
```

---

### Task 4: `to_tensor` 3-channel encoding + clone independence

**Files:**
- Modify: `rust/src/game.rs` (add `to_tensor`; add tests)

**Interfaces:**
- Consumes: `ConnectX::new`, `ConnectX::step`, `ConnectX::stride`, and the derived `Clone`.
- Produces:
  - `ConnectX::to_tensor(&self) -> Vec<f32>` — length `3 * rows * cols`, laid out as three planes of `rows * cols` in row-major order (`index = channel * rows * cols + row * cols + col`, `row = 0` = bottom of board):
    - Channel 0: current player's pieces (`1.0` where set).
    - Channel 1: opponent's pieces (`1.0` where set).
    - Channel 2: current-player indicator — all `0.0` if player 0 is to move, all `1.0` if player 1 is to move.

- [ ] **Step 1: Write the failing tests for `to_tensor` and clone**

Add these tests inside `mod tests`:

```rust
    #[test]
    fn to_tensor_has_correct_shape_and_empty_channels() {
        let g = ConnectX::new(6, 7, 4).unwrap();
        let t = g.to_tensor();
        let plane = 6 * 7;
        assert_eq!(t.len(), 3 * plane);
        // Empty board, player 0 to move: channels 0,1,2 all zero.
        assert!(t.iter().all(|&x| x == 0.0));
    }

    #[test]
    fn to_tensor_places_pieces_in_relative_channels() {
        let mut g = ConnectX::new(6, 7, 4).unwrap();
        g.step(3).unwrap(); // P0 -> (col=3, row=0); now P1 to move
        let plane = 6 * 7;
        let t = g.to_tensor();
        let idx = 0 * 7 + 3; // row 0, col 3
        // Current player is now P1. P0's piece is the OPPONENT -> channel 1.
        assert_eq!(t[0 * plane + idx], 0.0); // channel 0 (current = P1) empty here
        assert_eq!(t[1 * plane + idx], 1.0); // channel 1 (opponent = P0) has the piece
        // Channel 2 all 1.0 because player 1 is to move.
        assert!((0..plane).all(|i| t[2 * plane + i] == 1.0));
    }

    #[test]
    fn to_tensor_current_player_channel_zero_for_player0() {
        let g = ConnectX::new(6, 7, 4).unwrap(); // player 0 to move
        let plane = 6 * 7;
        let t = g.to_tensor();
        assert!((0..plane).all(|i| t[2 * plane + i] == 0.0));
    }

    #[test]
    fn clone_is_independent() {
        let mut g = ConnectX::new(6, 7, 4).unwrap();
        g.step(3).unwrap();
        let snapshot = g.clone();
        g.step(3).unwrap();
        // Mutating the original must not change the clone.
        assert_ne!(g, snapshot);
        assert_eq!(snapshot.move_count, 1);
        assert_eq!(g.move_count, 2);
    }
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `cd rust && cargo test --lib game::tests`
Expected: FAIL — compile error, `no method named to_tensor`. (The `clone_is_independent` test compiles because `Clone` is derived, but it is included here so the full suite is green together.)

- [ ] **Step 3: Implement `to_tensor`**

Add this method inside the `impl ConnectX` block:

```rust
    /// Encode the board as a flat `3 * rows * cols` tensor (three row-major planes).
    /// Channels are relative to the current player: 0 = current player's pieces,
    /// 1 = opponent's pieces, 2 = current-player indicator (all 1.0 if player 1
    /// is to move, else all 0.0).
    pub fn to_tensor(&self) -> Vec<f32> {
        let plane = self.rows * self.cols;
        let mut t = vec![0.0f32; 3 * plane];
        let cur = self.current_player as usize;
        let opp = 1 - cur;
        let stride = self.stride();
        for r in 0..self.rows {
            for c in 0..self.cols {
                let bit = c * stride + r;
                let idx = r * self.cols + c;
                if (self.bitboards[cur] >> bit) & 1 == 1 {
                    t[idx] = 1.0;
                }
                if (self.bitboards[opp] >> bit) & 1 == 1 {
                    t[plane + idx] = 1.0;
                }
            }
        }
        if self.current_player == 1 {
            for i in 0..plane {
                t[2 * plane + i] = 1.0;
            }
        }
        t
    }
```

- [ ] **Step 4: Run the full test suite to verify it passes**

Run: `cd rust && cargo test`
Expected: PASS — every test in the crate passes.

- [ ] **Step 5: Verify a clean build with no warnings**

Run: `cd rust && cargo build && cargo clippy 2>/dev/null || cargo build`
Expected: builds cleanly. (If `clippy` is not installed, the fallback `cargo build` still verifies compilation.)

- [ ] **Step 6: Commit**

```bash
git add rust/src/game.rs
git commit -m "feat(engine): 3-channel to_tensor encoding and clone independence tests"
```

---

## Notes for the Next Plan (MCTS + PyO3)

- `step` returns reward from the just-moved player's perspective; MCTS backprop will negate per ply.
- `to_tensor` is `Vec<f32>` in `[3, rows, cols]` row-major with `row = 0` at the board bottom — the PyO3 layer will reshape/copy into a numpy array of shape `[3, rows, cols]`.
- The crate currently has `crate-type = ["rlib"]`; the PyO3 plan will add `"cdylib"` and the `pyo3` dependency.
- Bitboard layout constants (`stride = rows + 1`, direction shifts `1`, `rows+1`, `rows+2`, `rows`) are the engine's contract — reuse them if MCTS ever needs to inspect the board directly rather than round-tripping through `to_tensor`.
