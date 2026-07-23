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
