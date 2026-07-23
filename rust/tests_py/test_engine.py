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
