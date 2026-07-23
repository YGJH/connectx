import numpy as np
import torch

import connectx_engine as ce

from .config import GameConfig, MctsConfig


@torch.inference_mode()
def evaluate_batch(model, leaf_tensors, rows, cols, device):
    """Run the net on a list of flat leaf tensors. Returns (policies[P,cols], values[P])."""
    batch = np.stack(leaf_tensors).reshape(len(leaf_tensors), 3, rows, cols)
    x = torch.from_numpy(batch).to(device=device, dtype=torch.float32)
    logits, values = model(x)
    policies = torch.softmax(logits, dim=1)
    return policies.cpu().numpy().astype(np.float32), values.cpu().numpy().astype(np.float32)


def _run_search(trees, model, rows, cols, num_sims, device):
    """One move of batched MCTS across `trees` (in place)."""
    for _ in range(num_sims):
        pending = []  # (tree_index, leaf)
        for t_idx, tree in enumerate(trees):
            leaf = tree.select()
            if leaf is not None:
                pending.append((t_idx, leaf))
        if not pending:
            continue
        leaves = [leaf for _, leaf in pending]
        policies, values = evaluate_batch(model, leaves, rows, cols, device)
        for (t_idx, _), pol, val in zip(pending, policies, values):
            trees[t_idx].expand_and_backprop(np.ascontiguousarray(pol), float(val))


def summarize_selfplay(stats: list) -> dict:
    """Aggregate per-game stats (each {'length', 'outcome'}) into scalar diagnostics.

    outcome is one of 'p0' (player 0 won), 'p1' (player 1 won), 'draw', 'truncated'.
    """
    n = len(stats)
    if n == 0:
        return {"num_games": 0, "length_mean": 0.0, "length_min": 0, "length_max": 0,
                "p0_win_rate": 0.0, "p1_win_rate": 0.0, "draw_rate": 0.0, "truncated_rate": 0.0}
    lengths = [s["length"] for s in stats]
    outcomes = [s["outcome"] for s in stats]
    return {
        "num_games": n,
        "length_mean": float(sum(lengths) / n),
        "length_min": int(min(lengths)),
        "length_max": int(max(lengths)),
        "p0_win_rate": outcomes.count("p0") / n,
        "p1_win_rate": outcomes.count("p1") / n,
        "draw_rate": outcomes.count("draw") / n,
        "truncated_rate": outcomes.count("truncated") / n,
    }


def _finalize_slot(slot, samples, stats):
    """Turn a finished game slot into (state, pi, z) samples + a stats entry."""
    g = slot["game"]
    winner = slot["winner"]
    trunc_z = slot["trunc_z"]
    s_t_player = g.current_player  # player to move at the terminal / truncation state
    for state, pi, player in slot["history"]:
        if trunc_z is not None:
            z = trunc_z if player == s_t_player else -trunc_z
        elif winner is None:
            z = 0.0
        else:
            z = 1.0 if player == winner else -1.0
        samples.append((state, pi, float(z)))

    if trunc_z is not None:
        outcome = "truncated"
    elif winner is None:
        outcome = "draw"
    else:
        outcome = "p0" if winner == 0 else "p1"
    stats.append({"length": len(slot["history"]), "outcome": outcome})


def play_games(model, game_cfg: GameConfig, mcts_cfg: MctsConfig, num_games, device, rng,
               seed=0, parallel_games=None):
    """Play `num_games` self-play games with a rolling pool of in-flight games.

    At most `parallel_games` games run concurrently (a "slot"); whenever one
    finishes, a fresh game fills its slot until `num_games` have been started.
    This keeps the batched-inference batch size steady instead of draining as
    games finish. `parallel_games=None` (or >= num_games) runs all games at once
    (the batch drains — the original behavior).

    Returns `(samples, stats)`: a flat list of (state, pi, z) and a per-game list
    of {'length': plies, 'outcome': 'p0'|'p1'|'draw'|'truncated'}.
    """
    rows, cols, connect = game_cfg.rows, game_cfg.cols, game_cfg.connect
    move_cap = mcts_cfg.move_cap if mcts_cfg.move_cap is not None else rows * cols
    pool = min(parallel_games or num_games, num_games)

    samples, stats = [], []
    started = 0

    def make_slot():
        nonlocal started
        slot = {"game": ce.ConnectX(rows, cols, connect), "ply": 0, "history": [],
                "gid": started, "winner": None, "trunc_z": None}
        started += 1
        return slot

    slots = [make_slot() for _ in range(pool)]

    while slots:
        trees = [ce.Mcts(s["game"], c_puct=mcts_cfg.c_puct,
                         dirichlet_alpha=mcts_cfg.dirichlet_alpha,
                         dirichlet_epsilon=mcts_cfg.dirichlet_epsilon,
                         seed=seed + s["gid"] * 100_003 + s["ply"]) for s in slots]
        _run_search(trees, model, rows, cols, mcts_cfg.num_simulations, device)

        next_slots = []
        for s, tree in zip(slots, trees):
            g = s["game"]
            player = g.current_player
            state = np.asarray(g.to_tensor(), dtype=np.float32).reshape(3, rows, cols)
            temperature = 1.0 if s["ply"] < mcts_cfg.temperature_moves else 0.0
            pi = np.asarray(tree.policy(temperature), dtype=np.float32)
            s["history"].append((state, pi, player))

            total = pi.sum()
            probs = pi / total if total > 0 else np.full(cols, 1.0 / cols, dtype=np.float32)
            col = int(rng.choice(cols, p=probs))
            terminal, reward = g.step(col)
            s["ply"] += 1

            done = False
            if terminal:
                done = True
                if reward == 1.0:
                    s["winner"] = player  # the player who just moved won
            elif g.move_count >= move_cap:
                done = True
                q_root = tree.root_value()  # perspective of the player to move at s_T
                _, v = evaluate_batch(model, [np.asarray(g.to_tensor(), dtype=np.float32)],
                                      rows, cols, device)
                s["trunc_z"] = (1.0 - mcts_cfg.mcts_coef) * float(v[0]) + mcts_cfg.mcts_coef * q_root

            if done:
                _finalize_slot(s, samples, stats)
                if started < num_games:
                    next_slots.append(make_slot())  # refill the slot
            else:
                next_slots.append(s)
        slots = next_slots

    return samples, stats
