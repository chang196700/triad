from copy import deepcopy
from json import dumps

import numpy as np
import pytest

from triad_ml._native import Game
from triad_ml.belief import BeliefExhaustedError, PublicBelief, private_histories
from triad_ml.play import advance_move
from triad_ml.strict_search import NetworkPlanner, ReBeLPlanner, StrictWinPlanner


REQUEST = {
    "phase": "position", "information": "observed", "first": "me",
    "me": [[7, 7, 1, 5, 0], [9, 8, 7, 5, 0], [8, 6, 10, 4, 0], [9, 3, 5, 3, 0], [2, 10, 5, 9, 0]],
    "opponent": [[10, 3, 5, 2, 0], [2, 6, 8, 9, 0], [2, 6, 7, 6, 0], [10, 4, 9, 8, 0], [8, 9, 5, 1, 0]],
}


def endgame(request=REQUEST, seed=0):
    game = Game(dumps(request), seed)
    for action in (35, 0, 3, 43, 41, 22):
        game.step(action)
    return game


def neutral(observations, beliefs=None):
    return np.ones((len(observations), 45)), np.tile([0.0, 1.0, 0.0], (len(observations), 1))


def test_strict_planner_counts_draw_as_zero_in_exact_endgame():
    game = endgame()
    initial = game.state_key()
    plan = StrictWinPlanner(neutral, neutral).search(game)

    # Three replies to this move eventually lose to the acting player, and the
    # remaining reply draws with probability 7/24 under the modeled mixture.
    assert plan.action == 24
    assert plan.win_probability == pytest.approx(17 / 24)
    assert np.flatnonzero(plan.policy).tolist() == [24]
    assert game.state_key() == initial
    assert StrictWinPlanner(neutral, neutral).search(endgame(seed=71)).action == plan.action


def test_observed_planner_only_uses_full_strategy_on_singleton_support():
    game = endgame()
    hidden_alternative = deepcopy(REQUEST)
    hidden_alternative["opponent"][1] = [1, 1, 1, 1, 0]
    alternative = endgame(hidden_alternative)
    private = private_histories(game)[game.turn()]
    singleton = PublicBelief.from_games([game])

    planned = StrictWinPlanner(neutral, neutral).search_observed(singleton, private)
    assert planned.inferred_full
    assert planned.action == 24
    np.testing.assert_array_equal(planned.behavior(singleton.worlds[0]), planned.policy)
    with pytest.raises(BeliefExhaustedError):
        StrictWinPlanner(neutral, neutral).search_observed(singleton, ())

    def unused_evaluator(*args, **kwargs):
        raise AssertionError("observed depth-three search should reach terminal scores")

    candidates = PublicBelief.from_games([game, alternative])
    observed = StrictWinPlanner(unused_evaluator, unused_evaluator).search_observed(candidates, private)
    assert observed.depth == 3
    assert not observed.inferred_full
    assert observed.action in game.legal_actions()
    for world in candidates.worlds:
        np.testing.assert_array_equal(observed.behavior(world), observed.policy)


def test_rebel_full_information_evaluates_complete_hands_from_movers_view():
    game = Game(dumps({**REQUEST, "rules": ["chaos"]}), 5)
    for _ in range(4):
        game.sample_chance()
        game.step(game.legal_actions()[0])
    game.sample_chance()
    assert any(card is None for card in game.observe()["hands"][1 - game.turn()])

    evaluated = []

    def evaluate(observations, beliefs=None):
        assert beliefs is None
        for observation in observations:
            assert observation["viewer"] == observation["turn"]
            assert observation["forced"] is not None
            assert all(card is not None for hand in observation["hands"] for card in hand)
        evaluated.extend(observations)
        return neutral(observations)

    planned = ReBeLPlanner(evaluate, full_information=True).search(game)
    assert evaluated
    assert planned.depth == 2
    assert planned.action in game.legal_actions()


def test_rebel_observed_singleton_still_runs_cfr():
    game = endgame()
    belief = PublicBelief.from_games([game])
    history = belief.worlds[0].histories[game.turn()]
    planned = ReBeLPlanner(neutral).search_observed(belief, history)
    assert planned.depth == 3
    assert not planned.inferred_full
    assert planned.action in game.legal_actions()
    np.testing.assert_array_equal(planned.behavior(belief.worlds[0]), planned.policy)


def test_network_argmax_ignores_illegal_scores_and_breaks_ties_by_action_id():
    game = endgame()
    legal = game.legal_actions()
    logits = np.full((1, 45), 100.0)
    logits[0, legal] = -3.0
    logits[0, legal[-2:]] = 1.0

    def predict(observations):
        assert all(card is not None for hand in observations[0]["hands"] for card in hand)
        return logits

    planned = NetworkPlanner(predict).search(game)
    assert planned.action == min(legal[-2:])
    assert np.flatnonzero(planned.policy).tolist() == [planned.action]


def test_network_observed_uses_each_private_infoset_argmax_to_update_belief():
    different_own = deepcopy(REQUEST)
    different_own["me"][-1][0] = 10
    different_opponent = deepcopy(REQUEST)
    different_opponent["opponent"][-1][0] = 1
    game, own_alternative, opponent_alternative = [
        Game(dumps(request), 0) for request in (REQUEST, different_own, different_opponent)
    ]
    belief = PublicBelief.from_games([game, own_alternative, opponent_alternative])

    def predict(observations, beliefs):
        assert len(observations) == len(beliefs) == 2
        assert all(row["viewer"] == 0 and row["hands"][1] == [None] * 5 for row in observations)
        logits = np.zeros((len(observations), 45))
        for i, row in enumerate(observations):
            logits[i, int(row["hands"][0][-1][0] == 10)] = 1.0
        return logits

    private = private_histories(game)
    planned = NetworkPlanner(predict).search_observed(belief, private[0])
    assert planned.action == 0
    posterior, _ = advance_move(game, planned.action, belief, private, planned.behavior)
    assert len(posterior.worlds) == 2
    assert all(world.hands[0][-1][0] == 2 for world in posterior.worlds)
