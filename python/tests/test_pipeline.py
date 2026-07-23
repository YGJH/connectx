import copy
import numpy as np
import torch
from connectx.config import Config
from connectx.model import PolicyValueNet
from connectx.replay import ReplayBuffer
from connectx.pipeline import run_generation


def test_one_generation_runs_end_to_end(tmp_path):
    cfg = Config.tiny()
    device = "cpu"
    torch.manual_seed(0)
    model = PolicyValueNet(cfg.model)
    best = copy.deepcopy(model)
    buffer = ReplayBuffer(cfg.train.replay_capacity)
    summary, _ = run_generation(
        cfg, model, best, buffer, device=device,
        rng=np.random.default_rng(0), seed=0, ckpt_dir=str(tmp_path),
    )
    assert summary["samples"] > 0
    assert isinstance(summary["final_loss"], float)
    assert 0.0 <= summary["win_rate"] <= 1.0
    assert isinstance(summary["promoted"], bool)
    assert len(buffer) == summary["samples"]
    # training signals + per-component timings + self-play diagnostics are reported
    for k in ["loss", "pg", "vf", "entropy", "ev", "grad_norm", "steps",
              "length_mean", "p0_win_rate", "p1_win_rate", "draw_rate", "truncated_rate",
              "time_self_play", "time_train", "time_eval", "time_generation"]:
        assert k in summary, f"missing summary key: {k}"
    assert summary["time_generation"] >= 0.0
    rate_sum = (summary["p0_win_rate"] + summary["p1_win_rate"]
                + summary["draw_rate"] + summary["truncated_rate"])
    assert abs(rate_sum - 1.0) < 1e-9


def test_generation_logs_to_wandb_disabled_run():
    import numpy as np
    import torch
    from connectx.config import Config
    from connectx.model import PolicyValueNet
    from connectx.replay import ReplayBuffer
    from connectx.wblog import RunLogger
    from connectx.pipeline import run_generation
    import tempfile

    cfg = Config.tiny()
    torch.manual_seed(0)
    model = PolicyValueNet(cfg.model)
    best = PolicyValueNet(cfg.model)
    best.load_state_dict(model.state_dict())
    buffer = ReplayBuffer(cfg.train.replay_capacity)
    logger = RunLogger(enabled=True, mode="disabled", project="connectx-test")
    with tempfile.TemporaryDirectory() as d:
        summary, _ = run_generation(cfg, model, best, buffer, device="cpu",
                                    rng=np.random.default_rng(0), seed=0, ckpt_dir=d,
                                    logger=logger, global_step=0)
    logger.finish()
    assert summary["steps"] == cfg.train.steps_per_gen
