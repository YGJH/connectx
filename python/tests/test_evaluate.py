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
