"""Thin Weights & Biases wrapper.

No-ops entirely when disabled, so training/tests run without wandb installed,
logged in, or online. `wandb` is imported lazily only when a run is enabled.
"""


class RunLogger:
    def __init__(self, enabled: bool = False, project: str = "connectx-alphazero",
                 run_name: str | None = None, mode: str = "online", config: dict | None = None):
        self._run = None
        if enabled:
            import wandb  # lazy: only needed when logging is on
            self._run = wandb.init(project=project, name=run_name, mode=mode, config=config or {})

    @property
    def enabled(self) -> bool:
        return self._run is not None

    def log(self, data: dict, step: int | None = None):
        if self._run is not None:
            self._run.log(data, step=step)

    def log_histogram(self, name: str, values, step: int | None = None):
        if self._run is not None and len(values) > 0:
            import wandb
            self._run.log({name: wandb.Histogram(values)}, step=step)

    def finish(self):
        if self._run is not None:
            self._run.finish()
            self._run = None
