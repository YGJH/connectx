import numpy as np
import torch
from connectx.config import GameConfig, MctsConfig, ModelConfig
from connectx.model import PolicyValueNet
from connectx.self_play import play_games, evaluate_batch, summarize_selfplay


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
    samples, stats = play_games(model, gc, mc, num_games=3, device="cpu", rng=rng, seed=1)
    assert len(samples) > 0
    for state, pi, z in samples:
        assert state.shape == (3, 6, 6)
        assert pi.shape == (6,)
        assert abs(pi.sum() - 1.0) < 1e-4
        assert z in (-1.0, 0.0, 1.0)
    # per-game stats returned
    assert len(stats) == 3
    for s in stats:
        assert s["length"] >= 1
        assert s["outcome"] in ("p0", "p1", "draw", "truncated")


def test_summarize_selfplay_rates_sum_to_one():
    stats = [
        {"length": 10, "outcome": "p0"},
        {"length": 12, "outcome": "p1"},
        {"length": 20, "outcome": "draw"},
        {"length": 8, "outcome": "p0"},
    ]
    s = summarize_selfplay(stats)
    assert s["num_games"] == 4
    assert s["length_mean"] == 12.5
    assert s["length_min"] == 8 and s["length_max"] == 20
    total = s["p0_win_rate"] + s["p1_win_rate"] + s["draw_rate"] + s["truncated_rate"]
    assert abs(total - 1.0) < 1e-9
    assert s["p0_win_rate"] == 0.5


def test_summarize_selfplay_empty():
    s = summarize_selfplay([])
    assert s["num_games"] == 0 and s["length_mean"] == 0.0


def test_terminal_reward_assignment_winner_positive():
    model = tiny_model().eval()
    gc = GameConfig(rows=6, cols=6, connect=4)
    mc = MctsConfig(num_simulations=8, temperature_moves=2, dirichlet_epsilon=0.25)
    rng = np.random.default_rng(3)
    samples, _stats = play_games(model, gc, mc, num_games=5, device="cpu", rng=rng, seed=2)
    zs = {z for _, _, z in samples}
    assert zs.issubset({-1.0, 0.0, 1.0})
    # A game that ended in a win must contribute both a +1 and a -1 (alternating players).
    if 1.0 in zs:
        assert -1.0 in zs
