import numpy as np
import pytest

from triad_ml.win_expert_data import _collect_match
from triad_ml.belief import PublicBelief
from triad_ml.observed_win_search import ObservedWinSearch
from triad_ml.runtime import game_from_request
from triad_ml.search import action_policy, terminal_wdl
from triad_ml.strict_search import NetworkPlanner


class UniformEvaluator:
    def __call__(self, observations, beliefs=None):
        return np.ones((len(observations), 45)), np.tile([0.25, 0.5, 0.25], (len(observations), 1))

    def policy_logits(self, observations, beliefs=None, *, risk_alpha):
        assert risk_alpha == 0.5
        return np.zeros((len(observations), 45))


@pytest.mark.parametrize(("index", "mode"), [(0, "full"), (6, "observed")])
def test_expert_labels_a_direct_trajectory_with_legal_counterfactuals(index, mode):
    evaluator = UniformEvaluator()
    match = _collect_match(
        index, configuration={"particles": 4, "simulations": 2, "depth": 1, "iterations": 2},
        seed=42, teacher=evaluator, student=evaluator, frozen=evaluator, alpha=0.5,
        teacher_fraction=0.0, expert_options={"beam": 1, "observed_depth": 2,
                                            "observed_iterations": 2, "observed_extra_iterations": 2},
    )
    assert match["behavior"] == "student"
    assert match["information"] == mode
    assert match["moves"]
    for row in match["moves"]:
        assert row["alpha"] == 0.5
        assert row["student_action"] == row["played_action"] == min(row["legal"])
        assert row["teacher_action"] in row["legal"]
        assert sum(row["pi"]) == 1
        assert row["pi"][row["teacher_action"]] == 1
        assert sum(row["wdl"]) == 1
        if row["expert_scores"] is not None:
            assert row["teacher_gap"] == pytest.approx(
                row["expert_scores"][row["teacher_action"]] - row["expert_scores"][row["student_action"]],
                abs=1e-8,
            )
            assert all(score is None or action in row["legal"]
                       for action, score in enumerate(row["expert_scores"]))
        observation = row["observation"]
        opponent = observation["hands"][1 - observation["viewer"]]
        if mode == "full":
            assert row["belief"] is None
            assert None not in opponent
        elif row["action_wdl"] is not None:
            assert row["belief"] is not None
            for action, wdl in enumerate(row["action_wdl"]):
                if wdl is not None:
                    assert action in row["legal"]
                    assert sum(wdl) == pytest.approx(1)
                    assert row["expert_scores"][action] == pytest.approx(wdl[0])
    if mode == "observed":
        assert any(row["action_wdl"] is not None for row in match["moves"])
        first = match["moves"][0]["observation"]
        assert None in first["hands"][1 - first["viewer"]]


def test_observed_reply_expert_integrates_hidden_worlds_and_terminal_replies():
    own = [[6, 7, 5, 4, 0]] * 5
    opponent = [[3, 5, 4, 6, 0]] * 5
    games = [
        game_from_request({
            "me": own, "opponent": opponent[:3] + [[rank] * 4 + [0]] + opponent[4:],
            "rules": ["order"], "information": "observed", "first": "me",
        }, 4)
        for rank in (2, 9)
    ]
    for game in games:
        for cell in range(6):
            action = next(a for a in game.legal_actions() if a % 9 == cell)
            game.step(action)
    belief = PublicBelief.from_games(games, [0.3, 0.7])
    assert len(belief.worlds) == 2
    learner_history = belief.worlds[0].histories[0]
    assert belief.worlds[1].histories[0] == learner_history
    assert belief.worlds[0].histories[1] != belief.worlds[1].histories[1]

    def rival_action(game):
        legal = game.legal_actions()
        card = game.observe(1)["hands"][1][legal[0] // 9]
        return min(legal) if card[0] < 5 else max(legal)

    class Historical:
        def search(self, incoming):
            # An off-policy learner placement must not collapse rival support.
            assert len(incoming.worlds) == 2
            return self

        def policy_for(self, world):
            return action_policy([rival_action(world.game)])

    def forbidden_evaluate(observations, beliefs):
        raise AssertionError("the three-cell endgame should reach terminal scores")

    reply = ObservedWinSearch(
        forbidden_evaluate, Historical(), NetworkPlanner(
            lambda observations, beliefs: np.zeros((len(observations), 45)),
        ), opponent="historical", tail=3,
    )
    actions = games[0].legal_actions()
    predictions = reply.score(belief, {learner_history: actions})
    for action in actions:
        values = []
        for game in games:
            child = game.clone()
            child.step(action)
            child.step(rival_action(child))
            child.step(child.legal_actions()[0])
            values.append(terminal_wdl(child.scores(), 0))
        np.testing.assert_allclose(predictions[learner_history][action], (0.3 * values[0] + 0.7 * values[1]))


def test_targeted_observed_historical_expert_labeled_action_gap():
    evaluator = UniformEvaluator()
    match = _collect_match(
        0, configuration={"particles": 4, "simulations": 2, "depth": 1, "iterations": 2},
        seed=12, teacher=evaluator, student=evaluator, frozen=evaluator, alpha=0.5,
        teacher_fraction=0.0, expert_options={"beam": 1, "observed_depth": 1,
                                            "observed_iterations": 2, "observed_extra_iterations": 2},
        mode="observed", opponent="historical", observed_planner="best_response",
        observed_reply_beam=1, observed_tail=3, rule_profiles=[()],
    )
    assert match["information"] == "observed"
    assert match["opponent"] == "historical"
    assert match["observed_planner"] == "best_response"
    assert match["moves"]
    for row in match["moves"]:
        assert row["alpha"] == 0.5
        assert row["teacher_gap"] >= 0
        assert row["expert_scores"][row["student_action"]] is not None
        assert row["expert_scores"][row["teacher_action"]] is not None
        for wdl in row["action_wdl"]:
            if wdl is not None:
                assert sum(wdl) == pytest.approx(1)


def test_deeper_expert_scores_same_information_set_continuations_and_falls_back():
    hand = [[4, 3, 2, 5, 0]] * 5
    game = game_from_request({
        "me": hand, "opponent": hand, "rules": ["order"], "information": "observed", "first": "me",
    }, 10)
    for cell in range(4):
        game.step(next(action for action in game.legal_actions() if action % 9 == cell))
    belief = PublicBelief.from_games([game])
    history = belief.worlds[0].histories[0]
    proposals = {history: [min(game.legal_actions())]}
    continued_group_sizes = []

    def value_after_placement(observations, beliefs):
        assert len(observations) == len(beliefs)
        continued_group_sizes.append(len(observations))
        learner_values = [
            [0.9, 0.0, 0.1] if row["board"][8] and row["board"][8]["owner"] == 0 else [0.1, 0.0, 0.9]
            for row in observations
        ]
        scores = [wdl if row["viewer"] == 0 else wdl[::-1]
                  for row, wdl in zip(observations, learner_values, strict=True)]
        return np.zeros((len(observations), 45)), np.asarray(scores)

    class Historical:
        def search(self, incoming):
            return self

        def policy_for(self, world):
            return action_policy([min(world.game.legal_actions())])

    class MixedHistorical(Historical):
        def policy_for(self, world):
            legal = world.game.legal_actions()
            return action_policy([min(legal), max(legal)], [0.8, 0.2])

    def search(depth, budget, historical=None, opponent_beam=6):
        return ObservedWinSearch(
            value_after_placement, historical or Historical(),
            NetworkPlanner(lambda observations, beliefs: np.zeros((len(observations), 45))),
            opponent="historical", tail=3, depth=depth, opponent_beam=opponent_beam, node_budget=budget,
        )

    shallow, deep, bounded = search(1, 12), search(2, 12), search(2, 3)
    action = proposals[history][0]
    shallow_values = shallow.score(belief, proposals)[history][action]
    deep_values = deep.score(belief, proposals)[history][action]
    bounded_values = bounded.score(belief, proposals)[history][action]
    np.testing.assert_allclose(shallow_values, [0.1, 0.0, 0.9])
    np.testing.assert_allclose(deep_values, [0.9, 0.0, 0.1])
    np.testing.assert_allclose(bounded_values, shallow_values)
    assert (shallow.last_depth, deep.last_depth, bounded.last_depth) == (1, 2, 1)
    assert max(continued_group_sizes) == 3
    beam_values = search(2, 12, MixedHistorical(), opponent_beam=1).score(belief, proposals)[history][action]
    np.testing.assert_allclose(beam_values, 0.8 * deep_values + 0.2 * shallow_values)
