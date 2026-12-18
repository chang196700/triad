from copy import copy

import numpy as np
import pytest

from triad_ml.reward import STANDARD_REWARD, WDLReward, reward_for_alpha
from triad_ml.search import PUCTSearch


class _DrawOrLottery:
    def __init__(self, root, opponent_choice=False):
        self.root = root
        self.opponent_choice = opponent_choice
        self.stage = "root"

    def clone(self):
        return copy(self)

    def turn(self):
        return 1 - self.root if self.stage == "reply" else self.root

    def observe(self, viewer, full=False):
        return {"viewer": viewer}

    def legal_actions(self):
        if self.stage == "root" and self.opponent_choice:
            return [0]
        return [0, 1] if self.stage in ("root", "reply") else []

    def step(self, action):
        if self.stage == "root" and self.opponent_choice:
            self.stage = "reply"
        else:
            self.stage = "draw" if action == 0 else "lottery"

    def chance_outcomes(self):
        return [(0, 0.4), (1, 0.6)] if self.stage == "lottery" else []

    def apply_chance(self, outcome):
        self.stage = "win" if outcome == 0 else "loss"

    def scores(self):
        if self.stage == "draw":
            return [5, 5]
        if self.stage not in ("win", "loss"):
            return None
        score = [6, 4] if self.stage == "win" else [4, 6]
        return score if self.root == 0 else score[::-1]


def _evaluate(observations, beliefs=None):
    return np.ones((len(observations), 45)), np.tile([0.0, 1.0, 0.0], (len(observations), 1))


@pytest.mark.parametrize("root", [0, 1])
def test_draw_reward_changes_root_action_from_each_seat(root):
    game = _DrawOrLottery(root)
    strict_reward = WDLReward(1, -0.8, -1)

    standard = PUCTSearch(_evaluate, simulations=1_500).search(game)
    strict = PUCTSearch(_evaluate, simulations=1_500, reward=strict_reward).search(game)

    assert standard.policy[0] > 0.8
    assert strict.policy[1] > 0.9
    assert standard.value == pytest.approx(STANDARD_REWARD.expected(standard.wdl))
    assert strict.value == pytest.approx(strict_reward.expected(strict.wdl))
    assert strict.wdl[2] > strict.wdl[0] > strict.wdl[1]


@pytest.mark.parametrize("root", [0, 1])
def test_opponent_minimizes_the_roots_reward(root):
    game = _DrawOrLottery(root, opponent_choice=True)
    strict_reward = WDLReward(1, -0.8, -1)

    standard = PUCTSearch(_evaluate, simulations=1_500).search(game)
    strict = PUCTSearch(_evaluate, simulations=1_500, reward=strict_reward).search(game)

    assert standard.wdl[1] < 0.2
    assert strict.wdl[1] > 0.9
    assert strict.value == pytest.approx(strict_reward.expected(strict.wdl))


def test_affine_reward_change_preserves_exploration_relative_to_value():
    game = _DrawOrLottery(1)
    standard = PUCTSearch(_evaluate, simulations=300).search(game)
    shifted = PUCTSearch(_evaluate, simulations=300, reward=WDLReward(5, 3, 1)).search(game)

    np.testing.assert_array_equal(standard.policy, shifted.policy)
    np.testing.assert_array_equal(standard.wdl, shifted.wdl)
    assert shifted.value == pytest.approx(2 * standard.value + 3)


@pytest.mark.parametrize("root", [0, 1])
def test_win_tolerance_prefers_a_near_equal_action_and_returns_its_wdl(root):
    game = _DrawOrLottery(root)
    standard = PUCTSearch(_evaluate, simulations=1_500).search(game)
    conservative = PUCTSearch(_evaluate, simulations=1_500, win_tolerance=0.05).search(game)
    preferred = PUCTSearch(_evaluate, simulations=1_500, win_tolerance=0.4).search(game)

    assert np.argmax(standard.policy) == np.argmax(conservative.policy) == 0
    assert np.argmax(preferred.policy) == 1
    draw = np.array([0.0, 1.0, 0.0])
    lottery = (standard.wdl - standard.policy[0] * draw) / standard.policy[1]
    expected = preferred.policy[0] * draw + preferred.policy[1] * lottery
    np.testing.assert_allclose(preferred.wdl, expected)
    assert preferred.value == pytest.approx(expected[0] - expected[2])


def test_win_tolerance_keeps_single_action_search():
    game = _DrawOrLottery(1)
    standard = PUCTSearch(_evaluate, simulations=1).search(game)
    preferred = PUCTSearch(_evaluate, simulations=1, win_tolerance=2.0).search(game)

    np.testing.assert_array_equal(standard.policy, preferred.policy)
    np.testing.assert_array_equal(standard.wdl, preferred.wdl)


@pytest.mark.parametrize("root", [0, 1])
def test_alpha_endpoints_switch_draw_or_lottery(root):
    game = _DrawOrLottery(root)
    win = PUCTSearch(_evaluate, simulations=500, risk_alpha=0).search(game)
    avoid_loss = PUCTSearch(_evaluate, simulations=500, risk_alpha=1).search(game)
    assert win.policy.argmax() == 1
    assert avoid_loss.policy.argmax() == 0
    assert win.value == pytest.approx(win.wdl[0])
    assert avoid_loss.value == pytest.approx(avoid_loss.wdl[0] + avoid_loss.wdl[1])


@pytest.mark.parametrize("alpha", [True, "0.5", -0.01, 1.01, float("nan"), float("inf")])
def test_invalid_risk_alpha_is_rejected(alpha):
    with pytest.raises(ValueError, match="risk alpha"):
        reward_for_alpha(alpha)


def test_legacy_reward_still_rejects_tied_payoffs():
    with pytest.raises(ValueError, match="win > draw > loss"):
        WDLReward(1, 0, 0)


def test_alpha_is_conditioned_from_evaluated_seat_perspective():
    class Conditioned:
        def __init__(self):
            self.queries = []

        def evaluate_with_risk(self, observations, beliefs=None, *, risk_alpha):
            self.queries.extend((row["viewer"], alpha) for row, alpha in zip(observations, risk_alpha, strict=True))
            return _evaluate(observations, beliefs)

    evaluator = Conditioned()
    game = _DrawOrLottery(1, opponent_choice=True)
    PUCTSearch(evaluator, simulations=4, risk_alpha=0.25).search(game)
    assert evaluator.queries == [(1, 0.25), (0, 0.75)]


def test_continued_puct_snapshots_match_uninterrupted_simulations():
    game = _DrawOrLottery(1)
    base_search = PUCTSearch(_evaluate, simulations=24, risk_alpha=0.3)
    base = base_search.search(game, rng=np.random.default_rng(22), add_noise=True)
    initial, expert = base_search.search_continued(game, 72, rng=np.random.default_rng(22), add_noise=True)
    long = PUCTSearch(_evaluate, simulations=96, risk_alpha=0.3).search(
        game, rng=np.random.default_rng(22), add_noise=True,
    )
    np.testing.assert_array_equal(initial.policy, base.policy)
    np.testing.assert_array_equal(initial.wdl, base.wdl)
    np.testing.assert_array_equal(expert.policy, long.policy)
    np.testing.assert_array_equal(expert.wdl, long.wdl)
    assert expert.action_wdls.keys() == {0, 1}
    assert expert.action_wdls[0].tolist() == [0.0, 1.0, 0.0]
