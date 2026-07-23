import torch
from connectx.config import ModelConfig
from connectx.model import PolicyValueNet


def tiny_cfg():
    return ModelConfig(conv_channels=(8, 16), d_model=32, n_heads=2, n_layers=2)


def test_forward_shapes_6x7():
    net = PolicyValueNet(tiny_cfg())
    x = torch.zeros(5, 3, 6, 7)
    logits, value = net(x)
    assert logits.shape == (5, 7)   # one logit per column
    assert value.shape == (5,)
    assert torch.all(value >= -1.0) and torch.all(value <= 1.0)


def test_forward_shapes_other_board_size():
    net = PolicyValueNet(tiny_cfg())
    x = torch.zeros(2, 3, 8, 9)
    logits, value = net(x)
    assert logits.shape == (2, 9)   # policy width tracks the input board width
    assert value.shape == (2,)


def test_softmax_policy_is_a_distribution():
    net = PolicyValueNet(tiny_cfg())
    x = torch.randn(3, 3, 6, 7)
    logits, _ = net(x)
    probs = torch.softmax(logits, dim=1)
    assert torch.allclose(probs.sum(dim=1), torch.ones(3), atol=1e-5)


def test_backward_runs():
    net = PolicyValueNet(tiny_cfg())
    x = torch.randn(4, 3, 6, 7, requires_grad=False)
    logits, value = net(x)
    loss = logits.sum() + value.sum()
    loss.backward()
    # at least one parameter received a gradient
    assert any(p.grad is not None and torch.any(p.grad != 0) for p in net.parameters())
