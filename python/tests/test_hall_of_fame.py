import math

import pytest

from connectx.hall_of_fame import (
    ELO_BASE,
    ELO_CLAMP,
    HallOfFame,
    Member,
    Rating,
    expected_score,
    fit_elo,
    p0_game_score,
    p1_game_score,
    should_promote_elo,
)


# --- expected_score --------------------------------------------------------- #

def test_expected_score_equal_ratings_is_half():
    assert expected_score(1500, 1500) == pytest.approx(0.5)


def test_expected_score_monotone_in_offense():
    assert expected_score(1600, 1500) > 0.5
    assert expected_score(1400, 1500) < 0.5


def test_expected_score_400_gap_is_ten_to_one():
    # A 400-point edge is ~10:1 odds -> ~0.909.
    assert expected_score(1900, 1500) == pytest.approx(10 / 11, abs=1e-6)


# --- fit_elo ---------------------------------------------------------------- #

def test_fit_elo_empty_returns_base():
    assert fit_elo([], base=1500) == 1500


def test_fit_elo_all_wins_rates_far_above_base_within_clamp():
    r = fit_elo([(1500, 1.0)] * 20, base=1500)
    assert r > 1500 + 400  # clearly dominant
    assert r <= 1500 + ELO_CLAMP + 1e-6  # never exceeds the safety clamp


def test_fit_elo_all_losses_rates_far_below_base_within_clamp():
    r = fit_elo([(1500, 0.0)] * 20, base=1500)
    assert r < 1500 - 400
    assert r >= 1500 - ELO_CLAMP - 1e-6


def test_fit_elo_even_record_recovers_opponent_rating():
    # Half wins, half losses vs a 1500 pool -> performance rating ~= 1500.
    games = [(1500, 1.0)] * 50 + [(1500, 0.0)] * 50
    assert fit_elo(games, base=1500) == pytest.approx(1500, abs=1.0)


def test_fit_elo_is_order_independent():
    a = [(1500, 1.0), (1600, 0.0), (1400, 0.5)]
    b = [(1400, 0.5), (1500, 1.0), (1600, 0.0)]
    assert fit_elo(a, base=1500) == pytest.approx(fit_elo(b, base=1500))


def test_fit_elo_survival_scores_are_monotone():
    # A model that "loses but survives" (higher shaped score) rates above one that
    # gets crushed quickly -- the dense P1 gradient we want.
    weak = fit_elo([(1500, 0.05)] * 20, base=1500)
    strong = fit_elo([(1500, 0.15)] * 20, base=1500)
    assert strong > weak


# --- shaped scores ---------------------------------------------------------- #

def test_p0_game_score_values():
    assert p0_game_score("win") == 1.0
    assert p0_game_score("draw") == 0.5
    assert p0_game_score("loss") == 0.0


def test_p1_longest_loss_ranks_below_any_draw():
    longest_loss = p1_game_score("loss", length=42, max_length=42, loss_weight=0.2)
    assert longest_loss < p1_game_score("draw", 0, 42)
    assert longest_loss == pytest.approx(0.2)


def test_p1_survival_is_monotone_in_length():
    short = p1_game_score("loss", length=8, max_length=42)
    long = p1_game_score("loss", length=30, max_length=42)
    assert long > short


# --- HallOfFame container --------------------------------------------------- #

def _member(overall, gen):
    # Build a member whose overall Elo == `overall`.
    return Rating(elo_p0=overall, elo_p1=overall)


def test_add_and_len():
    hof = HallOfFame(capacity=3)
    assert hof.is_empty()
    hof.add({"w": 1}, _member(1500, 0), generation=0)
    assert len(hof) == 1 and not hof.is_empty()


def test_evicts_weakest_when_over_capacity():
    hof = HallOfFame(capacity=2)
    hof.add({}, _member(1500, 0), 0)
    hof.add({}, _member(1600, 1), 1)
    hof.add({}, _member(1550, 2), 2)  # over capacity -> drop the 1500 one
    overalls = sorted(m.rating.overall for m in hof.members)
    assert overalls == [1550, 1600]
    assert len(hof) == 2


def test_evicts_with_tensor_state_dicts():
    # Eviction must not compare tensor state_dicts (element-wise __eq__ -> ambiguous
    # truth value). Real members hold tensor weights, so this guards the eviction path.
    import torch

    hof = HallOfFame(capacity=2)
    hof.add({"w": torch.zeros(3)}, _member(1500, 0), 0)
    hof.add({"w": torch.ones(3)}, _member(1600, 1), 1)
    hof.add({"w": torch.full((3,), 2.0)}, _member(1550, 2), 2)  # over capacity
    overalls = sorted(m.rating.overall for m in hof.members)
    assert overalls == [1550, 1600]
    assert len(hof) == 2


def test_capacity_must_be_positive():
    with pytest.raises(ValueError):
        HallOfFame(capacity=0)


def test_save_and_load_roundtrip(tmp_path):
    hof = HallOfFame(capacity=4)
    hof.add({"layer.weight": [1, 2, 3]}, Rating(1600, 1450), generation=5)
    hof.add({"layer.weight": [4, 5, 6]}, Rating(1500, 1500), generation=6)
    path = str(tmp_path / "hof.pt")
    hof.save(path)

    loaded = HallOfFame.load(path)
    assert loaded.capacity == 4
    assert len(loaded) == 2
    assert loaded.members[0].generation == 5
    assert loaded.members[0].rating.elo_p0 == pytest.approx(1600)
    assert loaded.members[0].rating.elo_p1 == pytest.approx(1450)
    assert loaded.members[0].state_dict == {"layer.weight": [1, 2, 3]}


# --- promotion rule --------------------------------------------------------- #

def test_promote_when_defense_improves_and_offense_holds():
    best = Rating(elo_p0=1600, elo_p1=1400)
    cand = Rating(elo_p0=1600, elo_p1=1450)  # defense up, offense equal
    assert should_promote_elo(cand, best)


def test_no_promote_when_offense_regresses():
    best = Rating(elo_p0=1600, elo_p1=1400)
    cand = Rating(elo_p0=1550, elo_p1=1500)  # defense up but offense down 50 > 15
    assert not should_promote_elo(cand, best)


def test_no_promote_when_defense_does_not_improve():
    best = Rating(elo_p0=1600, elo_p1=1400)
    cand = Rating(elo_p0=1650, elo_p1=1399)  # offense up but defense down
    assert not should_promote_elo(cand, best)


def test_small_offense_dip_is_tolerated_within_regression_budget():
    best = Rating(elo_p0=1600, elo_p1=1400)
    cand = Rating(elo_p0=1590, elo_p1=1450)  # -10 offense within 15 budget, defense up
    assert should_promote_elo(cand, best, p0_regression=15.0)
