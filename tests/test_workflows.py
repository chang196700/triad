import json
from pathlib import Path

import numpy as np
import pytest

from triad_ml.decks import opponent_distribution, rank_decks
from triad_ml.play import recommend
from triad_ml.scenarios import RULES, RULE_PROFILES, synthetic_request
from triad_ml.runtime import game_from_request


def deck(rank, kind=0):
    return [[rank, rank, rank, rank, kind] for _ in range(5)]


def test_partial_candidates_and_explicit_background_are_weighted():
    hand = deck(2)
    alternate = deck(5)
    alternate[0] = hand[0]
    request = {
        "known_opponent": [hand[0], None, None, None, None],
        "opponent_candidates": [
            {"cards": hand, "weight": 2},
            {"cards": deck(9), "weight": 100},
            {"cards": [None] * 5, "weight": 3},
        ],
        "priors": {"opponent": {"source": "candidates", "decks": [{"cards": alternate}]}},
    }
    # Different rows are conditioned on the base prior. The conflicting rows
    # do not contribute, and the background uses its eligible complete hand.
    rows, metadata = opponent_distribution(request, 8, 42)
    assert len(rows) == 1 and rows[0][0] == tuple(map(tuple, alternate))
    assert rows[0][1] == 1
    assert not metadata["approximate"]
    request["priors"]["opponent"]["decks"].append({"cards": hand})
    rows, _ = opponent_distribution(request, 8, 42)
    assert dict(rows)[tuple(map(tuple, hand))] == pytest.approx(0.7)
    assert dict(rows)[tuple(map(tuple, alternate))] == pytest.approx(0.3)


def test_absent_and_impossible_opponent_priors():
    one = opponent_distribution({}, 9, 123)
    assert one == opponent_distribution({}, 9, 123)
    assert len(one[0]) == 9
    assert one[1] == {"source": "random", "approximate": True, "samples": 9}
    with pytest.raises(ValueError, match="no opponent deck"):
        opponent_distribution({
            "known_opponent": deck(8),
            "priors": {"opponent": {"source": "pool", "cards": deck(5)}},
        }, 9, 123)


def test_paired_ranking_respects_source_and_starter():
    cards = deck(6)
    opponents = [
        {"cards": deck(2), "weight": 1}, {"cards": deck(7), "weight": 3}
    ]

    def evaluate(features):
        assert [row["first"] for row in features] == [True, False, True, False]
        assert [row["opponent"][0][0] for row in features] == [2, 2, 7, 7]
        return [[1, 0, 0] if x["first"] and x["opponent"][0][0] == 2 else
                [0, 1, 0] if not x["first"] and x["opponent"][0][0] == 2 else
                [0, 0, 1] for x in features]

    answer = rank_decks({"me": cards, "opponent_candidates": opponents}, evaluate)
    assert answer["candidates"][0]["going_first"] == {"win": 0.25, "draw": 0.0, "loss": 0.75}
    assert answer["candidates"][0]["going_second"] == {"win": 0.0, "draw": 0.25, "loss": 0.75}


def test_setup_uses_paired_random_events_and_partial_cards():
    known = [2, 2, 2, 2, 0]

    def evaluate(features):
        assert all(features[i]["own"] == features[i + 1]["own"] for i in range(0, len(features), 2))
        assert all(row["opponent"][3] == known for row in features)
        return [[0.0, 1.0, 0.0] for _ in features]

    result = rank_decks({
        "rules": ["random"], "me": deck(1),
        "known_opponent": [None, None, None, known, None],
        "pools": {"me": deck(3) + deck(4)[:1], "opponent": deck(8) + [known]},
    }, evaluate, samples=12)
    assert result["candidates"][0]["going_second"]["draw"] == pytest.approx(1.0)


def test_every_rule_setup_terminates_and_has_legal_moves():
    seen = set()
    for index in range(len(RULE_PROFILES)):
        request = synthetic_request(9, index)
        game = game_from_request(request, 10)
        seen.update(request["rules"])
        moves = 0
        while game.scores() is None:
            game.sample_chance()
            legal = game.legal_actions()
            assert legal
            game.step(legal[-1])
            moves += 1
        assert 9 <= moves <= 54 and sum(game.scores()) == 10
    assert seen == set(RULES)


def test_broad_observed_recommendation_reconditions_on_public_cards():
    example = Path(__file__).resolve().parents[1] / "examples" / "observed-position.json"
    request = json.loads(example.read_text())

    def evaluate(observations, beliefs=None):
        return np.full((len(observations), 45), 1 / 45), np.tile([0.2, 0.6, 0.2], (len(observations), 1))

    answer = recommend(request, evaluate, particles=8, depth=1, iterations=2)
    assert answer["status"] == "recommended"
    assert answer["belief"]["approximate"]
    assert sum(row["probability"] for row in answer["moves"]) == pytest.approx(1.0)


def test_swap_conditions_deck_prior_before_exchange():
    own, opponent = deck(6), deck(4)
    prior = {"source": "candidates", "decks": [{"cards": own}]}
    request = {
        "rules": ["swap"], "information": "observed", "first": "me",
        "me": own, "opponent": opponent,
        "priors": {"me": prior, "opponent": {**prior, "decks": [{"cards": opponent}]}},
    }

    def evaluate(observations, beliefs=None):
        return np.ones((len(observations), 45)), np.tile([0.2, 0.6, 0.2], (len(observations), 1))

    answer = recommend(request, evaluate, particles=8, depth=1, iterations=2)
    assert answer["status"] == "recommended"
    assert answer["belief"]["worlds"] == 1
    assert not answer["belief"]["private_query"]


def test_position_preserves_unplayed_known_card():
    from triad_ml.play import _initial_real, _position_request

    revealed = [8, 9, 7, 6, 4]
    request = _position_request({
        "phase": "position", "information": "observed", "first": "me",
        "me": deck(6), "known_opponent": [revealed, None, None, None, None],
    })
    game = _initial_real(request, 20)
    assert game.observe(0)["hands"][1] == [revealed, None, None, None, None]


@pytest.mark.parametrize("information", ["full", "observed"])
def test_direct_recommendation_uses_risk_input_and_masks_illegal_moves(information):
    class RiskEvaluator:
        def evaluate_with_risk(self, observations, beliefs=None, *, risk_alpha):
            assert len(observations) == 1
            assert (beliefs is None) == (information == "full")
            assert (observations[0]["hands"][1][0] is None) == (information == "observed")
            policy = np.ones((1, 45))
            policy[0, 9] = 100
            policy[0, int(risk_alpha[0]) + 2] = 10
            return policy, np.array([[0.4, 0.5, 0.1]])

    request = {"me": deck(6), "opponent": deck(4), "information": information, "rules": ["order"],
               "first": "me"}
    evaluator = RiskEvaluator()
    for alpha, cell in ((0, 3), (1, 4)):
        answer = recommend({**request, "risk_alpha": alpha}, evaluator, direct=True, particles=4)
        assert answer["recommended"] == {"slot": 1, "cell": cell}
        assert answer["decision_method"] == "network"
        assert answer["expected_score"] == pytest.approx(0.4 + alpha * 0.5)


def test_opening_labels_are_always_from_own_perspective(monkeypatch):
    from triad_ml import _native
    from triad_ml.training import exact_family

    def labels(games, **kwargs):
        return [{"wdl": [1.0, 0.0, 0.0], "optimal_actions": g.legal_actions(), "nodes": 1}
                for g in games]

    monkeypatch.setattr(_native, "exact_batch", labels)
    _, opening_rows, _ = exact_family((11, 0, 100))
    assert [row["first"] for row in opening_rows] == [True, False]
    assert [row["wdl"] for row in opening_rows] == [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
