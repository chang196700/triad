from copy import deepcopy

import pytest

from triad_ml.selfplay_readiness import assess_promotion, assess_readiness


def _league(families, outcomes, seed=21):
    candidates = {}
    for name, outcome in outcomes.items():
        matches = []
        for family, (information, opponent) in enumerate(families):
            for seat in range(2):
                matches.append({
                    "index": 2 * family + seat, "family": family, "seat": seat,
                    "information": information, "opponent": opponent, "outcome": outcome(family, seat),
                })
        candidates[name] = {"matches": matches, "checkpoint_sha256": name}
    return {
        "seed": seed, "games": 2 * len(families), "alpha": 0.5,
        "historical_sha256": "frozen", "opponent_budgets": {}, "learner_policy": "legal_policy_logit_argmax",
        "candidates": candidates,
    }


def _win(*_):
    return "win"


def _draw(*_):
    return "draw"


def _mixed_recovery(family, seat):
    return "draw" if family == seat == 0 else "win"


def test_development_sign_flip_treats_both_seats_as_one_family():
    settings = {"bootstrap_samples": 256}
    outcomes = {"champion": _draw, "challenger": _win}
    for games, promoted in ((4, False), (5, True)):
        report = _league([("observed", "historical")] * games, outcomes)
        gate = assess_promotion(report, source="champion", **settings)
        overall = gate["comparisons"]["versus_champion"]["overall"]
        assert overall["games"] == 2 * games
        assert overall["families"] == games
        assert overall["p_value_one_sided"] == 1 / 2**games
        assert overall["wins_gained"] == 2 * games
        assert gate["promoted"] == promoted


def test_starting_checkpoint_is_a_separate_promotion_floor():
    outcomes = {"source": _win, "champion": _draw, "challenger": _mixed_recovery}
    report = _league([("observed", "historical")] * 100, outcomes)
    gate = assess_promotion(report, bootstrap_samples=256)
    assert gate["tests"]["more_wins_versus_champion"]
    assert not gate["tests"]["starting_checkpoint_win_floor"]
    assert gate["comparisons"]["versus_source"]["overall"]["net_wins"] == -1
    assert not gate["promoted"]


def test_observed_historical_floor_catches_regression_hidden_by_overall_win_gain():
    families = [("observed", "historical")] * 5 + [("observed", "random")] * 10
    outcomes = {"champion": lambda family, _: "win" if family < 5 else "draw",
                "challenger": lambda family, _: "draw" if family < 5 else "win"}
    report = _league(families, outcomes)
    gate = assess_promotion(report, source="champion", bootstrap_samples=256)
    assert gate["comparisons"]["versus_source"]["overall"]["net_wins"] == 10
    assert gate["tests"]["observed_floor_versus_source"]
    assert not gate["tests"]["historical/observed_floor_versus_source"]
    assert not gate["promoted"]


def test_readiness_checks_subgroup_uncertainty_and_prohibits_reusing_selection_seeds():
    families = [("observed", "historical")] * 25 + [("full", "random")] * 75
    outcomes = {"source": lambda family, _: "win" if family < 25 else "draw",
                "challenger": _mixed_recovery}
    report = _league(families, outcomes)
    gate = assess_promotion(report, champion="source", bootstrap_samples=1000)
    assert gate["promoted"]

    result = assess_readiness(report, candidate="challenger", bootstrap_samples=1000)
    observed = result["comparisons"]["versus_source"]["historical/observed"]
    assert observed["win_rate_delta"] == pytest.approx(-0.02)
    assert observed["lower_bound"] < -0.02
    assert result["tests"]["more_wins_versus_source"]
    assert not result["ready"]
    assert result == assess_readiness(reports=[report], candidate="challenger", bootstrap_samples=1000)

    report = _league(families, {"source": _draw, "trained": _win})
    assert assess_readiness(report, bootstrap_samples=1000)["ready"]
    reused = assess_readiness(report, development_seeds=[21], bootstrap_samples=1000)
    assert reused["reused_seeds"] == [21]
    assert not reused["ready"]


def test_bootstrap_adds_distinct_seeds_and_checks_fixed_checkpoint_identity():
    outcomes = {"source": _draw, "trained": _win}
    first = _league([("observed", "historical")] * 25, outcomes, seed=21)
    second = _league([("observed", "historical")] * 25, outcomes, seed=35)
    result = assess_readiness([second, first], bootstrap_samples=256)
    assert result["seeds"] == [21, 35]
    assert result["comparisons"]["versus_source"]["observed"]["families"] == 50
    assert result["ready"]
    with pytest.raises(ValueError, match="distinct"):
        assess_readiness([first, first], bootstrap_samples=256)
    invalid = deepcopy(second)
    invalid["candidates"]["trained"]["checkpoint_sha256"] = "different"
    with pytest.raises(ValueError, match="same fixed"):
        assess_readiness([first, invalid], bootstrap_samples=256)


def test_missing_historical_observed_coverage_cannot_pass_readiness():
    outcomes = {"source": _draw, "trained": _win}
    report = _league([("observed", "random")] * 20, outcomes)
    result = assess_readiness(report, bootstrap_samples=256)
    assert not result["tests"]["historical/observed_noninferior_to_source"]
    assert result["comparisons"]["versus_source"]["historical/observed"]["lower_bound"] is None
    assert not result["ready"]
