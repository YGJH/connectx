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
