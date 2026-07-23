import numpy as np

import connectx_engine as ce

from .config import GameConfig, MctsConfig, EvalConfig
from .self_play import evaluate_batch, _run_search
from . import hall_of_fame as hof_mod


def _search_move(model, game, mcts_cfg, rows, cols, device, seed):
    """Single-game, batch-1 search. Kept for one-off matches; evaluate_models uses
    the batched cohort path below."""
    tree = ce.Mcts(game, c_puct=mcts_cfg.c_puct,
                   dirichlet_alpha=mcts_cfg.dirichlet_alpha,
                   dirichlet_epsilon=0.0,  # deterministic evaluation
                   seed=seed)
    for _ in range(mcts_cfg.num_simulations):
        leaf = tree.select()
        if leaf is not None:
            pol, val = evaluate_batch(model, [leaf], rows, cols, device)
            tree.expand_and_backprop(np.ascontiguousarray(pol[0]), float(val[0]))
    visits = tree.visit_counts()
    return int(np.argmax(visits))


def play_match(model_a, model_b, game_cfg: GameConfig, mcts_cfg: MctsConfig, device, seed) -> int:
    """One game, model_a is player 0. Returns +1 (A wins), -1 (B wins), 0 (draw)."""
    rows, cols, connect = game_cfg.rows, game_cfg.cols, game_cfg.connect
    game = ce.ConnectX(rows, cols, connect)
    models = (model_a, model_b)  # A is player 0, B is player 1
    move = 0
    while True:
        mover = game.current_player
        col = _search_move(models[mover], game, mcts_cfg, rows, cols, device, seed + move)
        terminal, reward = game.step(col)
        move += 1
        if terminal:
            if reward == 0.0:
                return 0
            return 1 if mover == 0 else -1  # mover (just moved) won


def _play_cohort(model_p0, model_p1, game_cfg: GameConfig, mcts_cfg: MctsConfig,
                 num_games, device, seed):
    """Play `num_games` in lockstep with batched cross-game MCTS.

    `model_p0` plays player 0, `model_p1` plays player 1 in every game. Because the
    games advance ply-by-ply together, all active games share the same player-to-move
    at each ply, so a single model evaluates the whole batch of pending leaves.
    Returns `(results, lengths)`: results from player 0's perspective -- +1 (P0 win),
    -1 (P1 win), 0 (draw) -- and `lengths[i]` the number of plies that game lasted.
    """
    rows, cols, connect = game_cfg.rows, game_cfg.cols, game_cfg.connect
    games = [ce.ConnectX(rows, cols, connect) for _ in range(num_games)]
    done = [False] * num_games
    results = [0] * num_games
    lengths = [0] * num_games
    ply = 0
    while not all(done):
        active = [i for i in range(num_games) if not done[i]]
        mover_model = model_p0 if ply % 2 == 0 else model_p1
        trees = [ce.Mcts(games[i], c_puct=mcts_cfg.c_puct,
                         dirichlet_alpha=mcts_cfg.dirichlet_alpha,
                         dirichlet_epsilon=0.0,  # deterministic evaluation
                         seed=seed + ply * 1000 + i) for i in active]
        _run_search(trees, mover_model, rows, cols, mcts_cfg.num_simulations, device)
        for tree, i in zip(trees, active):
            col = int(np.argmax(tree.visit_counts()))
            terminal, reward = games[i].step(col)
            if terminal:
                done[i] = True
                lengths[i] = int(games[i].move_count)
                if reward == 1.0:
                    results[i] = 1 if ply % 2 == 0 else -1  # mover (this ply) won
                # draw -> 0
        ply += 1
    return results, lengths


def evaluate_models(candidate, best, game_cfg, mcts_cfg, eval_cfg: EvalConfig, device, seed=0) -> float:
    """Candidate win rate over eval_cfg.games with colors swapped (draws = 0.5).

    Batched across games: two lockstep cohorts (candidate as P0, then candidate as
    P1), each doing one batched NN forward per simulation instead of per leaf.
    """
    n = eval_cfg.games
    n1 = n // 2          # candidate plays player 0
    n2 = n - n1          # candidate plays player 1
    score = 0.0

    # Cohort 1: candidate = P0, best = P1. Candidate wins when result == +1.
    results, _ = _play_cohort(candidate, best, game_cfg, mcts_cfg, n1, device, seed)
    for r in results:
        score += 1.0 if r == 1 else (0.5 if r == 0 else 0.0)
    # Cohort 2: best = P0, candidate = P1. Candidate wins when result == -1.
    results, _ = _play_cohort(best, candidate, game_cfg, mcts_cfg, n2, device, seed + 10_000)
    for r in results:
        score += 1.0 if r == -1 else (0.5 if r == 0 else 0.0)

    return score / n


def should_promote(win_rate: float, eval_cfg: EvalConfig) -> bool:
    return win_rate >= eval_cfg.win_threshold


def _policy_move(pol, legal):
    """Legal argmax of a policy vector -- the move a net makes with no search."""
    return max(legal, key=lambda c: pol[c])


def _play_pool(candidate, opp_models, game_cfg: GameConfig, device):
    """Play the candidate once per colour against every opponent, in one lockstep loop.

    Moves come straight from each net's policy head (the legal argmax) -- no MCTS.
    Because all games advance one ply together they share the same player-to-move
    parity, so at each ply the games split into: those where the *candidate* moves --
    batched together against the candidate net regardless of opponent, one forward --
    and the rest, grouped by opponent net (one forward each). That is one batched
    forward per group per ply, versus the ``num_simulations`` searches MCTS needed.

    Play is deterministic, so a fixed (candidate, opponent, colour) triple yields a
    single game; diversity comes from the distinct pool members (opponent diversity
    replacing opening randomisation). Each opponent contributes exactly two games:
    the candidate as P0 and as P1.

    Returns a list of ``(opp_index, candidate_is_p0, label, length)`` per game, where
    ``label`` is the candidate's ``"win"``/``"draw"``/``"loss"``.
    """
    rows, cols, connect = game_cfg.rows, game_cfg.cols, game_cfg.connect
    games, opp_of, cand_p0 = [], [], []
    for k in range(len(opp_models)):
        for cand_is_p0 in (True, False):
            games.append(ce.ConnectX(rows, cols, connect))
            opp_of.append(k)
            cand_p0.append(cand_is_p0)
    n = len(games)
    done = [False] * n
    labels: list[str | None] = [None] * n
    lengths = [0] * n

    ply = 0
    while not all(done):
        active = [i for i in range(n) if not done[i]]
        if not active:
            break
        mover_is_p0 = (ply % 2 == 0)

        def _policy_and_step(idxs, model):
            if not idxs:
                return
            tensors = [games[i].to_tensor() for i in idxs]
            policies, _ = evaluate_batch(model, tensors, rows, cols, device)
            for i, pol in zip(idxs, policies):
                col = _policy_move(pol, games[i].legal_moves())
                terminal, reward = games[i].step(col)
                if terminal:
                    done[i] = True
                    lengths[i] = int(games[i].move_count)
                    if reward == 1.0:
                        candidate_moved = (mover_is_p0 == cand_p0[i])
                        labels[i] = "win" if candidate_moved else "loss"
                    else:
                        labels[i] = "draw"

        # Candidate moves in games where its colour matches the ply parity.
        cand_group = [i for i in active if (mover_is_p0 == cand_p0[i])]
        opp_groups: dict[int, list[int]] = {}
        for i in active:
            if mover_is_p0 != cand_p0[i]:
                opp_groups.setdefault(opp_of[i], []).append(i)

        _policy_and_step(cand_group, candidate)
        for k, idxs in opp_groups.items():
            _policy_and_step(idxs, opp_models[k])
        ply += 1

    return [(opp_of[i], cand_p0[i], labels[i], lengths[i]) for i in range(n)]


def rate_against_hof(candidate, hof, make_model, game_cfg, mcts_cfg, hof_cfg,
                     device, seed=0):
    """Rate ``candidate`` against every Hall-of-Fame member and return a dual Elo.

    ``make_model`` is a zero-arg factory returning a fresh model on ``device`` into
    which a member's ``state_dict`` is loaded. Opponent Elos are held fixed (they
    are established champions), so only the candidate's ``elo_p0`` / ``elo_p1`` are
    fitted -- offense and defense separately. Moves come from the policy head with no
    search (see :func:`_play_pool`); ``mcts_cfg`` and ``seed`` are unused and kept
    only for a stable call signature.
    """
    members = hof.opponents()
    if not members:
        return hof_mod.Rating()
    max_len = game_cfg.rows * game_cfg.cols

    opp_models = []
    for member in members:
        opp = make_model()
        opp.load_state_dict(member.state_dict)
        opp.eval()
        opp_models.append(opp)

    records = _play_pool(candidate, opp_models, game_cfg, device)

    p0_games = []        # (opponent.elo_p1, candidate score) -> fits candidate.elo_p0
    p1_games = []        # (opponent.elo_p0, candidate score) -> fits candidate.elo_p1
    for opp_index, candidate_is_p0, label, length in records:
        member = members[opp_index]
        if candidate_is_p0:
            p0_games.append((member.rating.elo_p1, hof_mod.p0_game_score(label)))
        else:
            p1_games.append((
                member.rating.elo_p0,
                hof_mod.p1_game_score(label, length, max_len, hof_cfg.p1_loss_weight),
            ))

    elo_p0 = hof_mod.fit_elo(p0_games, hof_cfg.elo_base, hof_cfg.elo_iters, hof_cfg.elo_k)
    elo_p1 = hof_mod.fit_elo(p1_games, hof_cfg.elo_base, hof_cfg.elo_iters, hof_cfg.elo_k)
    return hof_mod.Rating(elo_p0=elo_p0, elo_p1=elo_p1)
