from connectx.config import Config, GameConfig, ModelConfig


def test_default_config_is_well_formed():
    c = Config.default()
    assert c.game.rows == 6 and c.game.cols == 7 and c.game.connect == 4
    assert c.model.d_model == 128 and c.model.n_heads == 4 and c.model.n_layers == 15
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
