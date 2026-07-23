"""Hall of Fame with dual (Player-0 / Player-1) Elo ratings for champion gating.

Connect-X is asymmetric: the first player (P0) has a structural advantage, and in
6x7 connect-4 P0 wins with perfect play. Blending both colours into a single win
rate therefore caps a fair match near 50%, which makes a high promotion threshold
unreachable. Instead we rate every model with **two** Elos:

* ``elo_p0`` -- offensive strength, playing first.
* ``elo_p1`` -- defensive strength, playing second.

A game between A-as-P0 and B-as-P1 is scored with ``A.elo_p0`` vs ``B.elo_p1``, so
the first-move edge is modelled explicitly rather than averaged away.

Two ideas from the design discussion are folded in:

* **Opponent diversity replaces opening diversity.** Playing the candidate against
  a Hall of Fame of distinct past champions yields many different deterministic
  games (different opponents -> different lines), so we don't need to randomise
  openings to get a meaningful spread of outcomes.
* **Survival as a dense P1 signal.** When the candidate loses as P1 (the common
  case against a strong P0), the game is scored by how long it survived, always
  ranked below a draw. This keeps a usable gradient even when the raw P1 win rate
  is pinned near zero -- see :func:`p1_game_score`.
"""

from __future__ import annotations

import dataclasses
import os

ELO_BASE = 1500.0
ELO_SCALE = 400.0
ELO_CLAMP = 1200.0  # max deviation of a fitted rating from the base


@dataclasses.dataclass
class Rating:
    """Dual Elo rating: first-player (offense) and second-player (defense)."""

    elo_p0: float = ELO_BASE
    elo_p1: float = ELO_BASE

    @property
    def overall(self) -> float:
        return 0.5 * (self.elo_p0 + self.elo_p1)

    def as_dict(self) -> dict:
        return {"elo_p0": self.elo_p0, "elo_p1": self.elo_p1}

    @classmethod
    def from_dict(cls, d: dict) -> "Rating":
        return cls(elo_p0=float(d["elo_p0"]), elo_p1=float(d["elo_p1"]))


def expected_score(offense_elo: float, defense_elo: float) -> float:
    """Logistic expected score of the offensive side against the defensive side."""
    return 1.0 / (1.0 + 10.0 ** ((defense_elo - offense_elo) / ELO_SCALE))


def fit_elo(games, base: float = ELO_BASE, iters: int = 200, step: float = 32.0) -> float:
    """Maximum-likelihood rating explaining ``games`` against fixed opponents.

    ``games`` is an iterable of ``(opponent_elo, observed_score)`` where
    ``observed_score`` is in ``[0, 1]`` (a generalised score -- it may be a shaped
    survival value, not just win/draw/loss). Deterministic batched gradient ascent
    on the Bernoulli log-likelihood, so the result is independent of game order.
    The rating is clamped to ``base +/- ELO_CLAMP`` (an all-win or all-loss record
    otherwise diverges).
    """
    games = list(games)
    if not games:
        return base
    n = len(games)
    lo, hi = base - ELO_CLAMP, base + ELO_CLAMP
    r = base
    for _ in range(iters):
        grad = sum(s - expected_score(r, opp) for opp, s in games) / n
        r = min(hi, max(lo, r + step * grad))
    return r


def p0_game_score(result: str) -> float:
    """Score of one first-player game from the first player's view (win/draw/loss)."""
    if result == "win":
        return 1.0
    if result == "draw":
        return 0.5
    return 0.0


def p1_game_score(result: str, length: int, max_length: int,
                  loss_weight: float = 0.2) -> float:
    """Score of one second-player game, with a *survival* signal on losses.

    ``win`` -> 1.0, ``draw`` -> 0.5, ``loss`` -> ``loss_weight * length/max_length``.
    Because ``loss_weight < 0.5`` the longest possible loss still ranks below any
    draw, giving the ordering win > draw > long loss > short loss.
    """
    if result == "win":
        return 1.0
    if result == "draw":
        return 0.5
    frac = (length / max_length) if max_length > 0 else 0.0
    return loss_weight * max(0.0, min(1.0, frac))


@dataclasses.dataclass(eq=False)
class Member:
    """One Hall-of-Fame champion: its weights, rating, and origin generation.

    Equality is identity-based (``eq=False``): ``state_dict`` holds tensors, and the
    default field-wise ``__eq__`` would compare them element-wise, raising "truth
    value of an array is ambiguous". Identity is also what eviction (``list.remove``)
    actually wants -- remove *this* member, not one that merely looks equal.
    """

    state_dict: dict
    rating: Rating
    generation: int

    @property
    def label(self) -> str:
        return f"gen{self.generation}"


class HallOfFame:
    """A bounded pool of past champions used as evaluation opponents.

    When full, the weakest member (lowest overall Elo) is evicted, keeping the
    pool strong while still spanning several distinct opponents.
    """

    def __init__(self, capacity: int = 6):
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self.capacity = capacity
        self.members: list[Member] = []

    def __len__(self) -> int:
        return len(self.members)

    def is_empty(self) -> bool:
        return not self.members

    def opponents(self) -> list[Member]:
        return list(self.members)

    def add(self, state_dict: dict, rating: Rating, generation: int) -> Member:
        member = Member(state_dict=state_dict, rating=rating, generation=generation)
        self.members.append(member)
        if len(self.members) > self.capacity:
            weakest = min(self.members, key=lambda m: m.rating.overall)
            self.members.remove(weakest)
        return member

    # --- persistence -------------------------------------------------------- #

    def save(self, path: str) -> None:
        """Serialise the whole pool to a single torch file."""
        import torch

        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        payload = {
            "capacity": self.capacity,
            "members": [
                {
                    "state_dict": m.state_dict,
                    "rating": m.rating.as_dict(),
                    "generation": m.generation,
                }
                for m in self.members
            ],
        }
        torch.save(payload, path)

    @classmethod
    def load(cls, path: str, capacity: int | None = None) -> "HallOfFame":
        import torch

        payload = torch.load(path, map_location="cpu", weights_only=False)
        hof = cls(capacity=capacity or int(payload["capacity"]))
        for m in payload["members"]:
            hof.members.append(
                Member(
                    state_dict=m["state_dict"],
                    rating=Rating.from_dict(m["rating"]),
                    generation=int(m["generation"]),
                )
            )
        return hof


def should_promote_elo(candidate: Rating, best: Rating,
                       p0_regression: float = 15.0,
                       p1_margin: float = 0.0) -> bool:
    """Promote iff offense did not regress and defense strictly improved.

    * Offense guard: ``candidate.elo_p0 >= best.elo_p0 - p0_regression`` -- we never
      promote a model that got worse at winning as the first player.
    * Defense gain: ``candidate.elo_p1 >= best.elo_p1 + p1_margin`` -- the promotion
      signal lives in second-player strength, where survival keeps the gradient
      alive even at a near-zero win rate.
    """
    offense_ok = candidate.elo_p0 >= best.elo_p0 - p0_regression
    defense_gain = candidate.elo_p1 >= best.elo_p1 + p1_margin
    return offense_ok and defense_gain
