from connectx.wblog import RunLogger


def test_disabled_logger_is_noop():
    log = RunLogger(enabled=False)
    assert log.enabled is False
    log.log({"train/loss": 1.0}, step=0)  # must not raise
    log.finish()


def test_disabled_mode_run_is_offline_safe():
    # enabled but mode="disabled": wandb creates a no-op run, no network/login.
    log = RunLogger(enabled=True, mode="disabled", project="connectx-test", config={"a": 1})
    assert log.enabled is True
    log.log({"train/entropy": 0.5, "time/train_step": 0.01}, step=0)
    log.finish()
