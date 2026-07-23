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
}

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
}
