from dataclasses import dataclass, field


@dataclass
class GameConfig:
    rows: int = 6
    cols: int = 7
    connect: int = 4


@dataclass
class ModelConfig:
    max_rows: int = 10
    max_cols: int = 10
    conv_channels: tuple = (64, 128)
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 15


@dataclass
class MctsConfig:
    num_simulations: int = 128
    c_puct: float = 2.0
    dirichlet_alpha: float = 0.3
    dirichlet_epsilon: float = 0.25
    temperature_moves: int = 10
    mcts_coef: float = 0.75
    move_cap: int | None = None  # None = play to terminal; int = truncate + bootstrap


@dataclass
class TrainConfig:
    replay_capacity: int = 100_000
    batch_size: int = 512
    lr: float = 1e-4
    lr_min: float = 1e-5
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    steps_per_gen: int = 42
    use_amp: bool = True


@dataclass
class SelfPlayConfig:
    games_per_gen: int = 64
    # Concurrent games (inference batch size). For SPEED keep this >= games_per_gen
    # (all-at-once = fewest, largest GPU forwards). Lower it only to CAP VRAM for a
    # large model — smaller pools run more, smaller forward calls and are slower.
    parallel_games: int = 64


@dataclass
class EvalConfig:
    games: int = 40
    win_threshold: float = 0.55


@dataclass
class HofConfig:
    # Hall-of-Fame gating with dual (P0/P1) Elo. When enabled and non-empty, the
    # candidate is rated against the pool and promoted via should_promote_elo;
    # otherwise the pipeline falls back to the win_threshold gate.
    enabled: bool = True
    capacity: int = 10
    warmup_size: int = 10                # fill the pool to this many before gating on promotion only
    # NOTE: rating games use the policy head directly (no MCTS), so play is
    # deterministic and each opponent contributes exactly two games (one per colour).
    # games_per_opponent is retained for config compatibility but no longer sets a count.
    games_per_opponent: int = 8
    elo_base: float = 1500.0
    elo_k: float = 32.0
    elo_iters: int = 200
    p1_loss_weight: float = 0.2          # survival weight for a P1 loss (< 0.5)
    promote_p0_regression: float = 15.0  # tolerated drop in offensive Elo
    promote_p1_margin: float = 0.0       # required gain in defensive Elo
    save_path: str = "checkpoints/hof.pt"


@dataclass
class LogConfig:
    use_wandb: bool = False
    project: str = "connectx-alphazero"
    run_name: str | None = None
    mode: str = "online"  # online | offline | disabled


@dataclass
class Config:
    game: GameConfig = field(default_factory=GameConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    mcts: MctsConfig = field(default_factory=MctsConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    self_play: SelfPlayConfig = field(default_factory=SelfPlayConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    hof: HofConfig = field(default_factory=HofConfig)
    log: LogConfig = field(default_factory=LogConfig)

    @classmethod
    def default(cls) -> "Config":
        return cls()

    @classmethod
    def tiny(cls) -> "Config":
        """A fast, small configuration for tests and smoke runs."""
        return cls(
            model=ModelConfig(conv_channels=(16, 32), d_model=32, n_heads=2, n_layers=1),
            mcts=MctsConfig(num_simulations=8),
            train=TrainConfig(replay_capacity=1_000, batch_size=32, steps_per_gen=2),
            self_play=SelfPlayConfig(games_per_gen=4, parallel_games=4),
            eval=EvalConfig(games=4),
            hof=HofConfig(games_per_opponent=2),
        )
