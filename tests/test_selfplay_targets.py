import numpy as np
import pytest

from triad_ml.runtime import wdl_from_scores
from triad_ml.scenarios import synthetic_request
from triad_ml.selfplay_targets import _prefer_strict_win, _supported_wdls, collect_selfplay_game


class _Evaluator:
    def policy_logits(self, observations, beliefs=None, *, risk_alpha):
        return np.tile(np.linspace(0, -1, 45), (len(observations), 1))

    def evaluate_with_risk(self, observations, beliefs=None, *, risk_alpha):
        policy = np.exp(self.policy_logits(observations, beliefs, risk_alpha=risk_alpha))
        return policy / policy.sum(axis=1, keepdims=True), np.tile([0.3, 0.3, 0.4], (len(observations), 1))


def test_win_correction_needs_visits_and_consistent_advantage():
    first = {0: [0.30, 0.40, 0.30], 1: [0.40, 0.30, 0.30], 2: [0.31, 0.30, 0.39]}
    later = {0: [0.33, 0.40, 0.27], 1: [0.45, 0.25, 0.30], 2: [0.51, 0.10, 0.39], 3: [1, 0, 0]}
    supported = _supported_wdls(first, later, visits=[6, 4, 4, 1], min_visits=3)
    assert set(supported) == {0, 1}
    chosen, gain = _prefer_strict_win(0, supported, first, 0.03)
    assert chosen == 1 and gain == pytest.approx(0.12)
    assert _prefer_strict_win(2, supported, first, 0.03) == (2, 0.0)
    reversed_early = {0: first[1], 1: first[0]}
    assert _prefer_strict_win(0, supported, reversed_early, 0.03) == (0, 0.0)


@pytest.mark.parametrize("mode", ["full", "observed"])
def test_complete_selfplay_keeps_outcomes_and_supported_actions_distinct(mode):
    result = collect_selfplay_game(
        synthetic_request(321, 0, mode), _Evaluator(),
        {"simulations": 6, "extra_simulations": 6, "iterations": 2, "extra_iterations": 2,
         "particles": 4, "exploration": 0.2},
        seed=79,
    )
    assert result["information"] == mode
    assert len(result["moves"]) == 9
    assert sum(result["scores"]) == 10
    assert result["search"]["supported_actions"] > 0
    last = result["moves"][-1]
    assert last["target_source"] == "terminal"
    assert last["action_wdl"][last["played_action"]] == last["wdl"]
    assert any(
        outcomes is not None and any(wdl is not None and wdl != row["wdl"] for wdl in outcomes)
        for row in result["moves"] if (outcomes := row["action_wdl"]) is not None
    )
    for row in result["moves"]:
        observation = row["observation"]
        assert row["played_action"] in row["legal"]
        assert row["teacher_action"] in row["legal"]
        assert row["wdl"] == wdl_from_scores(result["scores"], observation["viewer"])
        if row["action_wdl"] is not None:
            for action, wdl in enumerate(row["action_wdl"]):
                if wdl is not None:
                    assert action in row["legal"] and sum(wdl) == pytest.approx(1.0)
                    assert row["expert_scores"][action] == wdl[0]
        if mode == "observed":
            rival = 1 - observation["viewer"]
            public_slots = observation["revealed"][rival] | ~observation["remaining"][rival]
            assert all(card is None or public_slots & (1 << slot)
                       for slot, card in enumerate(observation["hands"][rival]))
            if row["ply"] < 5:
                assert row["action_wdl"] is None
