from json import dumps

import numpy as np
import pytest

from triad_ml._native import Game
from triad_ml.belief import BeliefExhaustedError, PublicBelief, ReBeLSearch, placed_card, private_histories
from triad_ml.opponents import OpponentKind, OpponentMix, exact_policy, observed_baseline, random_policy
from triad_ml.search import PUCTSearch, sample_action


def make_game(rules=(), own_last=3, other_last=6):
    request = {
        "phase": "position",
        "information": "observed",
        "first": "me",
        "rules": list(rules),
        "me": [[3, 4, 5, 6, 0]] * 4 + [[own_last] * 4 + [0]],
        "opponent": [[6, 5, 4, 3, 0]] * 4 + [[other_last] * 4 + [0]],
    }
    return Game(dumps(request), 1)


def neutral(observations, beliefs=None):
    return np.ones((len(observations), 45)), np.tile([0.0, 1.0, 0.0], (len(observations), 1))


def test_puct_uses_full_observation_and_legal_chaos_actions():
    game = make_game(("chaos",))
    game.apply_chance(3)
    initial = game.state_key()

    def evaluate(observations, beliefs=None):
        for observation in observations:
            assert all(card is not None for deck in observation["hands"] for card in deck)
            assert observation["forced"] is not None
        return neutral(observations, beliefs)

    search = PUCTSearch(evaluate, simulations=20)
    rng = np.random.default_rng(7)
    policy = search.search(game, rng, add_noise=True).policy
    assert policy.sum() == pytest.approx(1.0)
    assert set(np.flatnonzero(policy)) <= set(game.legal_actions()) == set(range(27, 36))
    assert game.state_key() == initial


def test_chaos_slot_stays_private_and_identical_infoset_shares_policy():
    real = make_game(("chaos",))
    alternative = make_game(("chaos",), other_last=9)
    belief = PublicBelief.from_games([real, alternative], [2, 1])
    private = private_histories(real)
    real.apply_chance(2)
    alternative.apply_chance(2)
    private = private_histories(real, private)
    belief = belief.advance(observed=real)
    assert len(belief.worlds) == 10
    assert {forced for _, _, forced in belief.payload()} == set(range(5))

    solved = observed_baseline(iterations=4).search(belief)
    selection = solved.decision(real, private[0], sampled=True)
    np.testing.assert_array_equal(selection.policy, solved.decision(alternative, private[0], sampled=True).policy)
    assert set(np.flatnonzero(selection.policy)) <= set(real.legal_actions())

    action = sample_action(selection.policy, np.random.default_rng(7))
    card = placed_card(real, action)
    real.step(action)
    private = private_histories(real, private, action=action, card=card)
    next_belief = belief.advance(action, real, lambda world: solved.policy_for(world, sampled=True), card=card)
    assert len(next_belief.worlds) == 2
    assert [world.weight for world in next_belief.worlds] == pytest.approx([2 / 3, 1 / 3])
    assert any(world.histories[0] == private[0] for world in next_belief.worlds)


def test_public_posterior_updates_by_actor_likelihood():
    low = make_game(own_last=1)
    high = make_game(own_last=10)
    belief = PublicBelief.from_games([low, high])
    action = 0
    card = placed_card(low, action)
    low.step(action)

    def policy(world):
        probabilities = np.zeros(45)
        probabilities[action] = 0.25 if world.hands[0][-1][0] == 1 else 0.75
        probabilities[action + 1] = 1 - probabilities[action]
        return probabilities

    posterior = belief.advance(action, low, policy, card=card)
    assert [world.weight for world in posterior.worlds] == pytest.approx([0.25, 0.75])
    with pytest.raises(BeliefExhaustedError):
        PublicBelief.from_games([])


def test_rebel_reuses_frontier_predictions_and_reduces_depth_at_budget():
    game = make_game()
    belief = PublicBelief.from_games([game])
    rows = []

    def evaluate(observations, beliefs=None):
        rows.append(len(observations))
        return neutral(observations, beliefs)

    solved = ReBeLSearch(evaluate, depth=2, iterations=4, state_budget=46).search(belief)
    assert solved.depth == 1
    assert solved.states == 46
    assert rows == [90]
    assert solved.decision(game).policy.sum() == pytest.approx(1.0)
    assert len(solved.training_examples()) == 2


def test_epsilon_boundaries_and_per_match_selection():
    game = make_game()
    for _ in range(7):
        game.step(game.legal_actions()[0])
    np.testing.assert_array_equal(exact_policy(game, epsilon=1, node_limit=0), random_policy(game))
    pure = exact_policy(game, epsilon=0)
    assert set(np.flatnonzero(pure)) == set(game.exact()["optimal_actions"])
    np.testing.assert_allclose(exact_policy(game, epsilon=0.4), 0.6 * pure + 0.4 * random_policy(game))
    mix = OpponentMix({OpponentKind.EPSILON_MINIMAX: 1}, epsilons=[0.25, 0.75])
    rng = np.random.default_rng(7)
    samples = [mix.sample(rng) for _ in range(20)]
    assert {sample.kind for sample in samples} == {OpponentKind.EPSILON_MINIMAX}
    assert {sample.epsilon for sample in samples} == {0.25, 0.75}


def test_private_lookahead_uses_conditional_hands_without_changing_public_strategy():
    represented = make_game(own_last=1)
    actual = make_game(own_last=10, other_last=9)
    alternate_actual = make_game(own_last=10, other_last=10)
    private_games = [(make_game(own_last=10, other_last=4), 0.4),
                     (make_game(own_last=10, other_last=5), 0.6)]
    belief = PublicBelief.from_games([represented])

    def evaluate(observations, beliefs=None):
        values = []
        for observer, worlds in zip(observations, beliefs):
            if observer["viewer"] == 0:
                assert observer["hands"][1][-1] is None
            if observer["viewer"] == 0 and observer["board"][4] is not None:
                values.append([1.0, 0.0, 0.0])
            else:
                values.append([0.0, 1.0, 0.0])
        return np.ones((len(observations), 45)), np.array(values)

    solved = ReBeLSearch(evaluate, iterations=3).search(belief)
    before = solved.policy_for(belief.worlds[0], sampled=True).copy()
    with pytest.raises(BeliefExhaustedError):
        solved.decision(actual)
    queried = solved.decision(actual, private_games=private_games)
    assert set(np.flatnonzero(queried.policy)) == {4, 13, 22, 31, 40}
    assert queried.value == pytest.approx(1.0)
    np.testing.assert_array_equal(
        queried.policy, solved.decision(alternate_actual, private_games=private_games).policy,
    )
    np.testing.assert_array_equal(before, solved.policy_for(belief.worlds[0], sampled=True))
    with pytest.raises(ValueError, match="disagrees"):
        solved.decision(actual, private_games=[(represented, 1.0)])


def test_rebel_and_puct_value_matches_terminal_score_from_acting_seat():
    game = make_game()
    for _ in range(8):
        game.step(game.legal_actions()[0])
    actions = game.legal_actions()
    assert len(actions) == 1
    after = game.clone()
    after.step(actions[0])
    actor = game.turn()
    score = after.scores()
    expected = np.sign(score[actor] - score[1 - actor])
    query = PublicBelief.from_games([game])
    assert ReBeLSearch(neutral, iterations=3).search(query).decision(game).value == expected
    assert PUCTSearch(neutral, simulations=4).search(game).value == expected


def test_hidden_endgame_average_policy_matches_exhaustive_best_response():
    me = [[8, 9, 8, 8, 0], [9, 10, 4, 3, 0], [9, 8, 10, 3, 0],
          [2, 8, 5, 3, 0], [2, 9, 1, 10, 0]]
    opponent = [[7, 8, 10, 3, 0], [10, 1, 9, 2, 0], [1, 1, 4, 4, 0],
                [10, 1, 8, 6, 0], [8, 10, 4, 9, 0]]
    worlds = [Game(dumps({"me": me[:4] + [last], "opponent": opponent, "first": "me"}), 1)
              for last in (me[-1], [10, 10, 10, 10, 0])]
    for game in worlds:
        for action in (14, 20, 28, 0, 4, 35, 25):
            game.step(action)
    actions = worlds[0].legal_actions()
    assert worlds[0].observe(1) == worlds[1].observe(1)
    weighted_values = np.zeros(len(actions))
    for state, mass in zip(worlds, (0.25, 0.75)):
        for index, action in enumerate(actions):
            end = state.clone()
            end.step(action)
            assert len(end.legal_actions()) == 1
            end.step(end.legal_actions()[0])
            mine, theirs = end.scores()
            weighted_values[index] += mass * ((theirs > mine) - (theirs < mine))
    belief = PublicBelief.from_games(worlds, [0.25, 0.75])
    solved = ReBeLSearch(neutral, depth=2, iterations=128).search(belief)
    decision = solved.decision(worlds[0])
    np.testing.assert_allclose(weighted_values, [-1.0, -1.0, -0.75, -0.75])
    assert weighted_values.max() - decision.policy[actions] @ weighted_values < 0.002
    assert decision.value == pytest.approx(decision.policy[actions] @ weighted_values)
