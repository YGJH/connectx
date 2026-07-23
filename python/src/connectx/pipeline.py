import copy
import dataclasses
import os
import time

import numpy as np
import torch

from .config import Config
from .model import PolicyValueNet
from .replay import ReplayBuffer
from .self_play import play_games, summarize_selfplay
from .training import train_generation, save_checkpoint, load_checkpoint
from .evaluate import evaluate_models, should_promote, rate_against_hof
from .hall_of_fame import HallOfFame, Rating, should_promote_elo, expected_score
from .wblog import RunLogger


import math


def _mean(logs, key):
    return float(sum(d[key] for d in logs) / len(logs)) if logs else float("nan")


def _mean_finite(logs, key):
    vals = [d[key] for d in logs if math.isfinite(d[key])]
    return float(sum(vals) / len(vals)) if vals else float("nan")


def _cpu_state(model) -> dict:
    """Detached CPU snapshot of a model's weights for storage in the Hall of Fame."""
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def run_generation(cfg: Config, model, best_model, buffer, device, rng, seed, ckpt_dir,
                   hof: HallOfFame | None = None, best_rating: Rating | None = None,
                   logger: RunLogger | None = None, global_step: int = 0):
    """Run one generation. Returns ``(summary, best_rating)`` -- the latter is the
    best model's cached Hall-of-Fame rating, reused across generations and only
    recomputed when the champion pool or the best model itself changes."""
    # 1) Self-play with the current best model to generate fresh samples.
    best_model.eval()
    t = time.perf_counter()
    samples, sp_stats = play_games(
        best_model, cfg.game, cfg.mcts,
        num_games=cfg.self_play.games_per_gen, device=device, rng=rng, seed=seed,
        parallel_games=cfg.self_play.parallel_games,
    )
    t_self_play = time.perf_counter() - t
    for state, pi, z in samples:
        buffer.add(state, pi, z)
    sp = summarize_selfplay(sp_stats)
    game_lengths = [s["length"] for s in sp_stats]

    # 2) Train the candidate model, logging every training signal per step.
    def _log_step(step, m):
        if logger is not None:
            logger.log(
                {
                    "train/loss": m["loss"], "train/pg": m["pg"], "train/vf": m["vf"],
                    "train/entropy": m["entropy"], "train/ev": m["ev"],
                    "train/grad_norm": m["grad_norm"], "train/lr": m["lr"],
                    "time/train_step": m["step_time"],
                },
                step=step,
            )

    t = time.perf_counter()
    logs = train_generation(model, buffer, cfg.train, device=device, rng=rng,
                            log_fn=_log_step, global_step_start=global_step)
    t_train = time.perf_counter() - t

    # 3) Evaluate candidate vs best; promote on the gate.
    model.eval()
    t = time.perf_counter()
    cand_rating: Rating | None = None
    use_hof = cfg.hof.enabled and hof is not None and not hof.is_empty()
    if use_hof:
        # Dual-Elo gate: rate candidate and best against the champion pool, then
        # promote on offense-held / defense-improved (survival keeps the P1 signal
        # alive even when the raw second-player win rate is pinned near zero).
        make_model = lambda: PolicyValueNet(cfg.model).to(device)
        cand_rating = rate_against_hof(model, hof, make_model, cfg.game, cfg.mcts,
                                       cfg.hof, device, seed=seed)
        # best only changes on promotion; reuse its cached rating when the pool is
        # unchanged so we don't replay its matches every generation.
        if best_rating is None:
            best_rating = rate_against_hof(best_model, hof, make_model, cfg.game,
                                           cfg.mcts, cfg.hof, device, seed=seed + 50_000)
        promoted = should_promote_elo(cand_rating, best_rating,
                                      cfg.hof.promote_p0_regression,
                                      cfg.hof.promote_p1_margin)
        # Informational: candidate's offense vs best's defense as a win probability.
        win_rate = expected_score(cand_rating.elo_p0, best_rating.elo_p1)
    else:
        # Bootstrap gate (empty pool): plain colour-balanced win rate vs best.
        win_rate = evaluate_models(model, best_model, cfg.game, cfg.mcts, cfg.eval,
                                   device=device, seed=seed)
        promoted = should_promote(win_rate, cfg.eval)
    t_eval = time.perf_counter() - t
    best_rating_log = best_rating  # snapshot for logging before any cache invalidation
    added_to_hof = False
    if promoted:
        best_model.load_state_dict(model.state_dict())
        os.makedirs(ckpt_dir, exist_ok=True)
        save_checkpoint(os.path.join(ckpt_dir, "best.pt"), best_model, None, generation=seed)
        if cfg.hof.enabled and hof is not None:
            # Add the newly promoted champion to the pool. Under the bootstrap gate
            # it has no fitted Elo yet, so seed it at base and let later matches rate it.
            hof.add(_cpu_state(model), cand_rating or Rating(), generation=seed)
            hof.save(cfg.hof.save_path)
            added_to_hof = True

    # Warmup fill: early on, promotions are rare and the pool is thin, so the
    # dual-Elo gate has too few opponents to rate against. While the pool is below
    # warmup_size, add every generation's candidate as a distinct checkpoint to
    # build opponent diversity (this replaces opening randomisation).
    if (cfg.hof.enabled and hof is not None and not added_to_hof
            and len(hof) < cfg.hof.warmup_size):
        hof.add(_cpu_state(model), cand_rating or Rating(), generation=seed)
        hof.save(cfg.hof.save_path)
        added_to_hof = True

    # The pool (or the best model) changed this generation, so the cached best
    # rating is stale -- force a recompute next generation.
    if added_to_hof:
        best_rating = None

    t_generation = t_self_play + t_train + t_eval
    summary = {
        "samples": len(samples),
        "steps": len(logs),
        "final_loss": float(logs[-1]["loss"]) if logs else float("nan"),
        "loss": _mean(logs, "loss"),
        "pg": _mean(logs, "pg"),
        "vf": _mean(logs, "vf"),
        "entropy": _mean(logs, "entropy"),
        "ev": _mean(logs, "ev"),
        "grad_norm": _mean_finite(logs, "grad_norm"),
        "skip_rate": (sum(1 for d in logs if d.get("skipped")) / len(logs)) if logs else 0.0,
        "win_rate": float(win_rate),
        "promoted": bool(promoted),
        "cand_elo_p0": float(cand_rating.elo_p0) if cand_rating else float("nan"),
        "cand_elo_p1": float(cand_rating.elo_p1) if cand_rating else float("nan"),
        "best_elo_p0": float(best_rating_log.elo_p0) if best_rating_log else float("nan"),
        "best_elo_p1": float(best_rating_log.elo_p1) if best_rating_log else float("nan"),
        "hof_size": len(hof) if hof is not None else 0,
        "length_mean": sp["length_mean"],
        "p0_win_rate": sp["p0_win_rate"],
        "p1_win_rate": sp["p1_win_rate"],
        "draw_rate": sp["draw_rate"],
        "truncated_rate": sp["truncated_rate"],
        "time_self_play": t_self_play,
        "time_train": t_train,
        "time_eval": t_eval,
        "time_generation": t_generation,
    }

    # Generation-level rollup logged one step past the last training step.
    if logger is not None:
        gen_step = global_step + len(logs)
        logger.log(
            {
                "selfplay/samples": summary["samples"],
                "selfplay/num_games": sp["num_games"],
                "selfplay/length_mean": sp["length_mean"],
                "selfplay/length_min": sp["length_min"],
                "selfplay/length_max": sp["length_max"],
                "selfplay/p0_win_rate": sp["p0_win_rate"],
                "selfplay/p1_win_rate": sp["p1_win_rate"],
                "selfplay/draw_rate": sp["draw_rate"],
                "selfplay/truncated_rate": sp["truncated_rate"],
                "gen/loss": summary["loss"], "gen/pg": summary["pg"], "gen/vf": summary["vf"],
                "gen/entropy": summary["entropy"], "gen/ev": summary["ev"],
                "eval/win_rate": summary["win_rate"], "eval/promoted": int(promoted),
                "eval/cand_elo_p0": summary["cand_elo_p0"],
                "eval/cand_elo_p1": summary["cand_elo_p1"],
                "eval/best_elo_p0": summary["best_elo_p0"],
                "eval/best_elo_p1": summary["best_elo_p1"],
                "hof/size": summary["hof_size"],
                "time/self_play": t_self_play, "time/train": t_train,
                "time/eval": t_eval, "time/generation": t_generation,
            },
            step=gen_step,
        )
        logger.log_histogram("selfplay/game_length", game_lengths, step=gen_step)
    return summary, best_rating


def main(generations: int = 1, use_wandb: bool = False,
         wandb_mode: str = "online", wandb_project: str = "connectx-alphazero"):
    cfg = Config.default()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    rng = np.random.default_rng(0)

    logger = RunLogger(
        enabled=use_wandb, project=wandb_project, run_name=cfg.log.run_name,
        mode=wandb_mode, config=dataclasses.asdict(cfg),
    )

    model = PolicyValueNet(cfg.model).to(device)
    best_model = copy.deepcopy(model).to(device)
    buffer = ReplayBuffer(cfg.train.replay_capacity)

    # Resume the best model from a previous run if a checkpoint exists, so a
    # cancelled run continues instead of restarting from random weights. The
    # candidate starts from the same weights, and generation numbering resumes.
    ckpt_dir = "checkpoints"
    start_gen = 0
    best_ckpt = os.path.join(ckpt_dir, "best.pt")
    if os.path.exists(best_ckpt):
        gen_loaded = load_checkpoint(best_ckpt, best_model)
        model.load_state_dict(best_model.state_dict())
        if isinstance(gen_loaded, int):
            start_gen = gen_loaded + 1
        print(f"Resumed best model from {best_ckpt} (generation {gen_loaded}); "
              f"continuing at generation {start_gen}")

    # Hall of Fame: resume the champion pool if one is on disk, otherwise seed it
    # with the initial best model so the dual-Elo gate is active from generation 0.
    hof = None
    if cfg.hof.enabled:
        if os.path.exists(cfg.hof.save_path):
            hof = HallOfFame.load(cfg.hof.save_path, capacity=cfg.hof.capacity)
        else:
            hof = HallOfFame(capacity=cfg.hof.capacity)
            hof.add(_cpu_state(best_model), Rating(), generation=-1)

    global_step = 0
    best_rating = None
    try:
        for gen in range(start_gen, start_gen + generations):
            summary, best_rating = run_generation(
                cfg, model, best_model, buffer, device, rng, seed=gen,
                ckpt_dir=ckpt_dir, hof=hof, best_rating=best_rating, logger=logger,
                global_step=global_step)
            global_step += summary["steps"] + 1
            print(f"[gen {gen}] " + " ".join(
                f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                for k, v in summary.items()))
    finally:
        logger.finish()


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--generations", type=int, default=10000)
    ap.add_argument("--wandb", action="store_true", help="enable Weights & Biases logging")
    ap.add_argument("--wandb-project", default="connectx-alphazero")
    args = ap.parse_args()
    main(generations=args.generations, use_wandb=True,
         wandb_mode='online', wandb_project=args.wandb_project)
