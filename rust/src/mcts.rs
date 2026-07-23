use crate::arena::Node;
use crate::game::ConnectX;
use rand::rngs::StdRng;
use rand::SeedableRng;
use rand_distr::{Dirichlet, Distribution};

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

    fn sample_dirichlet(&mut self, n: usize) -> Vec<f32> {
        if n == 1 {
            return vec![1.0];
        }
        let dir = Dirichlet::new_with_size(self.dir_alpha, n).expect("alpha > 0 and n >= 2");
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
}

#[cfg(test)]
impl Mcts {
    fn root_value_sum_for_test(&self) -> f32 {
        self.arena[self.root].value_sum
    }
}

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
        let visits = m.visit_counts();
        let best = (0..7).max_by_key(|&c| visits[c]).unwrap();
        assert_eq!(best, 0, "MCTS should concentrate visits on the winning column");
    }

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
}
