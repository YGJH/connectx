import math

import numpy as np
import torch
from connectx.config import ModelConfig, TrainConfig
from connectx.model import PolicyValueNet
from connectx.replay import ReplayBuffer
from connectx.training import (
    compute_loss, make_optimizer, train_step, train_generation,
    save_checkpoint, load_checkpoint, policy_entropy, explained_variance,
)


def tiny_model():
    return PolicyValueNet(ModelConfig(conv_channels=(8, 16), d_model=32, n_heads=2, n_layers=2))


def test_policy_entropy_uniform_equals_log_cols():
    logits = torch.zeros(4, 7)  # uniform distribution over 7 columns
    h = policy_entropy(logits)
    assert abs(h.item() - math.log(7)) < 1e-5


def test_policy_entropy_peaked_is_near_zero():
    logits = torch.full((3, 7), -1e4)
    logits[:, 2] = 1e4  # almost one-hot
    assert policy_entropy(logits).item() < 1e-3


def test_explained_variance_perfect_and_zero():
    z = torch.tensor([1.0, -1.0, 0.5, -0.5])
    assert explained_variance(z, z) > 0.99            # perfect prediction -> ~1
    assert abs(explained_variance(z, torch.zeros(4))) < 1e-4  # constant -> ~0


def test_train_step_reports_all_signals():
    model = tiny_model()
    cfg = TrainConfig(batch_size=8, use_amp=False)
    opt, _ = make_optimizer(model, cfg)
    batch = (np.random.randn(8, 3, 6, 7).astype(np.float32),
             np.full((8, 7), 1.0 / 7, np.float32),
             np.zeros(8, np.float32))
    m = train_step(model, opt, None, batch, "cpu", None)  # amp_dtype=None -> fp32
    for k in ["loss", "pg", "vf", "entropy", "ev", "grad_norm", "step_time"]:
        assert k in m, f"missing training signal: {k}"
    assert m["step_time"] >= 0.0


def test_nonfinite_grad_skips_step_and_preserves_weights():
    # dtype-agnostic guard: a non-finite gradient must NOT update the weights.
    torch.manual_seed(0)
    model = tiny_model()
    cfg = TrainConfig(batch_size=4, use_amp=False)
    opt, _ = make_optimizer(model, cfg)
    before = [p.detach().clone() for p in model.parameters()]
    bad_batch = (np.full((4, 3, 6, 7), np.inf, np.float32),  # inf inputs -> non-finite grads
                 np.full((4, 7), 1.0 / 7, np.float32),
                 np.zeros(4, np.float32))
    m = train_step(model, opt, None, bad_batch, "cpu", None)
    assert m["skipped"] is True
    for p, b in zip(model.parameters(), before):
        assert torch.equal(p, b), "weights must be unchanged when the step is skipped"


def test_train_generation_calls_log_fn_each_step():
    model = tiny_model()
    cfg = TrainConfig(batch_size=8, steps_per_gen=5, use_amp=False)
    buf = ReplayBuffer(capacity=100)
    for _ in range(30):
        buf.add(np.random.randn(3, 6, 7).astype(np.float32),
                np.full(7, 1.0 / 7, np.float32), 0.0)
    seen = []
    train_generation(model, buf, cfg, device="cpu", rng=np.random.default_rng(0),
                     log_fn=lambda step, m: seen.append((step, m)), global_step_start=100)
    assert [s for s, _ in seen] == [100, 101, 102, 103, 104]
    assert all("lr" in m for _, m in seen)


def test_compute_loss_is_nonnegative_scalar():
    model = tiny_model()
    x = torch.randn(4, 3, 6, 7)
    logits, value = model(x)
    tpi = torch.full((4, 7), 1.0 / 7)
    tz = torch.zeros(4)
    loss, pl, vl = compute_loss(logits, value, tpi, tz)
    assert loss.ndim == 0 and loss.item() >= 0.0


def test_overfits_single_batch():
    torch.manual_seed(0)
    model = tiny_model()
    cfg = TrainConfig(batch_size=8, lr=1e-2, steps_per_gen=200, use_amp=False)
    opt, sched = make_optimizer(model, cfg)
    x = torch.randn(8, 3, 6, 7)
    tpi = torch.zeros(8, 7); tpi[:, 3] = 1.0
    tz = torch.full((8,), 0.5)
    first = None
    for _ in range(200):
        logits, value = model(x)
        loss, _, _ = compute_loss(logits, value, tpi, tz)
        opt.zero_grad(); loss.backward(); opt.step()
        if first is None:
            first = loss.item()
    assert loss.item() < first * 0.5, f"loss did not drop: {first} -> {loss.item()}"


def test_train_step_and_generation_run():
    model = tiny_model()
    cfg = TrainConfig(batch_size=8, steps_per_gen=5, use_amp=False)
    buf = ReplayBuffer(capacity=100)
    for _ in range(30):
        s = np.random.randn(3, 6, 7).astype(np.float32)
        p = np.full(7, 1.0 / 7, dtype=np.float32)
        buf.add(s, p, 0.0)
    logs = train_generation(model, buf, cfg, device="cpu", rng=np.random.default_rng(0))
    assert len(logs) == 5
    assert all("loss" in d for d in logs)


def test_checkpoint_roundtrip(tmp_path):
    model = tiny_model()
    cfg = TrainConfig(use_amp=False)
    opt, _ = make_optimizer(model, cfg)
    path = tmp_path / "ckpt.pt"
    save_checkpoint(path, model, opt, generation=7)
    model2 = tiny_model()
    gen = load_checkpoint(path, model2)
    assert gen == 7
    for p1, p2 in zip(model.parameters(), model2.parameters()):
        assert torch.allclose(p1, p2)
