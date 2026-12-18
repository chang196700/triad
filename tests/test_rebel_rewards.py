import numpy as np
import pytest

from triad_ml.belief import PublicBelief, ReBeLSearch, placed_card
from triad_ml.reward import STANDARD_REWARD, WDLReward


WIN_REWARD = WDLReward(1.0, 0.1, 0.0)
STAGES = ("prefix", "choice", "opponent", "chance", "win", "draw", "loss")


class RiskGame:
    """A certain draw or a one-in-four win with an otherwise certain loss."""

    def __init__(self, seat, stage="choice", rank=1, opponent_rank=1):
        self.seat = seat
        self.stage = stage
        self.rank = rank
        self.opponent_rank = opponent_rank

    def clone(self):
        return RiskGame(self.seat, self.stage, self.rank, self.opponent_rank)

    def state_key(self):
        return bytes((self.seat, STAGES.index(self.stage), self.rank, self.opponent_rank))

    def turn(self):
        return 1 - self.seat if self.stage == "opponent" else self.seat

    def observe(self, viewer=None, full=False):
        viewer = self.turn() if viewer is None else viewer
        hands = [[[1, 1, 1, 1, 0] for _ in range(5)] for _ in range(2)]
        hands[self.seat][4][0] = self.rank
        hands[1 - self.seat][4][0] = self.opponent_rank
        if not full:
            hands[1 - viewer] = [None] * 5
        return {
            "viewer": viewer, "board": [None] * 9, "hands": hands,
            "remaining": [31, 31], "revealed": [0, 0], "rules": [],
            "first": self.seat, "turn": self.turn(), "round": STAGES.index(self.stage), "forced": None,
        }

    def scores(self):
        if self.stage == "draw":
            return [5, 5]
        if self.stage in ("win", "loss"):
            win_side = self.seat if self.stage == "win" else 1 - self.seat
            return [6, 4] if win_side == 0 else [4, 6]
        return None

    def legal_actions(self):
        if self.stage == "prefix":
            return [0]
        return [1, 2] if self.stage in ("choice", "opponent") else []

    def step(self, action):
        assert action in self.legal_actions()
        self.stage = ("opponent", "draw", "chance")[action]

    def chance_kind(self):
        return "risk" if self.stage == "chance" else None

    def chance_outcomes(self):
        win = 0.25 if self.opponent_rank == 1 else 0.5
        return [(0, win), (1, 1 - win)] if self.chance_kind() else []

    def apply_chance(self, outcome):
        self.stage = ("win", "loss")[outcome]


def unused_evaluator(*args, **kwargs):
    raise AssertionError("exact terminal paths should never query the neural model")


@pytest.mark.parametrize("seat", [0, 1])
def test_custom_rebel_reward_prefers_more_wins_for_either_seat(seat):
    game = RiskGame(seat)
    belief = PublicBelief.from_games([game])
    default = ReBeLSearch(unused_evaluator, iterations=40).search(belief).decision(game)
    explicit = ReBeLSearch(unused_evaluator, iterations=40, reward=STANDARD_REWARD).search(belief).decision(game)
    custom = ReBeLSearch(unused_evaluator, iterations=40, reward=WIN_REWARD).search(belief).decision(game)
    np.testing.assert_array_equal(explicit.policy, default.policy)
    np.testing.assert_array_equal(explicit.wdl, default.wdl)
    assert default.policy[1] > 0.98
    assert custom.policy[2] > 0.98
    assert default.value == default.wdl[0] - default.wdl[2]
    assert custom.value == pytest.approx(0.25 * custom.policy[2] + 0.1 * custom.policy[1])
    np.testing.assert_allclose(custom.wdl, [0.25 * custom.policy[2], custom.policy[1], 0.75 * custom.policy[2]])


@pytest.mark.parametrize("seat", [0, 1])
def test_custom_rebel_reward_opponent_minimizes_root_utility(seat):
    game = RiskGame(seat, stage="prefix")
    belief = PublicBelief.from_games([game])
    child = game.clone()
    card = placed_card(game, 0)
    child.step(0)
    opponent_history = belief.advance(0, child, card=card).worlds[0].histories[1 - seat]

    default = ReBeLSearch(unused_evaluator, depth=2, iterations=40).search(belief)
    custom = ReBeLSearch(unused_evaluator, depth=2, iterations=40, reward=WIN_REWARD).search(belief)
    assert default.continuation_policy(opponent_history, sampled=False)[2] > 0.98
    assert custom.continuation_policy(opponent_history, sampled=False)[1] > 0.98


@pytest.mark.parametrize("seat", [0, 1])
def test_off_support_rebel_lookahead_uses_custom_reward(seat):
    def neutral(observations, beliefs=None):
        return np.ones((len(observations), 45)), np.tile([0.0, 1.0, 0.0], (len(observations), 1))

    belief = PublicBelief.from_games([RiskGame(seat)])
    actual = RiskGame(seat, rank=3)
    queries = [(actual, 1.0)]
    default = ReBeLSearch(neutral).search(belief).decision(actual, private_games=queries)
    solved = ReBeLSearch(neutral, reward=WIN_REWARD).search(belief)
    custom = solved.decision(actual, private_games=queries)
    assert np.argmax(default.policy) == 1
    assert np.argmax(custom.policy) == 2
    np.testing.assert_allclose(custom.wdl, [0.25, 0.0, 0.75])
    assert custom.value == pytest.approx(0.25)

    fallback = solved.decision(actual, allow_out_of_support=True)
    np.testing.assert_array_equal(fallback.wdl, [0.0, 1.0, 0.0])
    assert fallback.value == pytest.approx(0.1)


@pytest.mark.parametrize("seat", [0, 1])
def test_rebel_win_preference_uses_conditional_world_priors_and_updates_behavior(seat):
    low = RiskGame(seat)
    high = RiskGame(seat, opponent_rank=3)
    other_hand = RiskGame(seat, rank=4)
    belief = PublicBelief.from_games([low, high, other_hand], weights=[1, 3, 8])
    narrow = ReBeLSearch(unused_evaluator, iterations=24, win_tolerance=0.12).search(belief)
    preferred = ReBeLSearch(unused_evaluator, iterations=24, win_tolerance=0.13).search(belief)
    assert narrow.decision(low).policy[1] > 0.95

    for sampled in (False, True):
        decision = preferred.decision(low, sampled=sampled)
        assert decision.policy[2] == 1
        assert preferred.decision(high, sampled=sampled).policy[2] == 1
        assert preferred.decision(other_hand, sampled=sampled).policy[1] > 0.95
        np.testing.assert_allclose(decision.wdl, [0.4375, 0.0, 0.5625])
        assert decision.value == pytest.approx(-0.125)

        child = low.clone()
        child.step(2)
        posterior = belief.advance(2, child, lambda world: preferred.policy_for(world, sampled=sampled),
                                   card=placed_card(low, 2))
        expected = [0.25, 0.75] if sampled else [0.24, 0.72, 0.04]
        assert [world.weight for world in posterior.worlds] == pytest.approx(expected)


def test_rebel_win_preference_changes_only_root_strategy():
    game = RiskGame(0, stage="prefix")
    belief = PublicBelief.from_games([game])
    child = game.clone()
    child.step(0)
    opponent_history = belief.advance(0, child, card=placed_card(game, 0)).worlds[0].histories[1]
    baseline = ReBeLSearch(unused_evaluator, depth=2).search(belief)
    preferred = ReBeLSearch(unused_evaluator, depth=2, win_tolerance=1.0).search(belief)
    for sampled in (False, True):
        np.testing.assert_array_equal(
            preferred.continuation_policy(opponent_history, sampled=sampled),
            baseline.continuation_policy(opponent_history, sampled=sampled),
        )


def test_rebel_zero_tolerance_breaks_equal_score_ties_in_favor_of_wins():
    game = RiskGame(0, opponent_rank=3)
    belief = PublicBelief.from_games([game])
    decision = ReBeLSearch(unused_evaluator, win_tolerance=0.0).search(belief).decision(game)
    assert decision.policy[2] == 1
    assert decision.value == 0.0
    np.testing.assert_array_equal(decision.wdl, [0.5, 0.0, 0.5])


@pytest.mark.parametrize("seat", [0, 1])
def test_rebel_alpha_endpoints_switch_draw_or_lottery(seat):
    game = RiskGame(seat)
    belief = PublicBelief.from_games([game])
    win = ReBeLSearch(unused_evaluator, iterations=40, risk_alpha=0).search(belief).decision(game)
    avoid_loss = ReBeLSearch(unused_evaluator, iterations=40, risk_alpha=1).search(belief).decision(game)
    assert win.policy.argmax() == 2
    assert avoid_loss.policy.argmax() == 1
    assert win.value == pytest.approx(win.wdl[0])
    assert avoid_loss.value == pytest.approx(avoid_loss.wdl[0] + avoid_loss.wdl[1])


def test_rebel_conditions_public_frontier_for_both_viewers():
    class Conditioned:
        def __init__(self):
            self.queries = []

        def evaluate_with_risk(self, observations, beliefs=None, *, risk_alpha):
            self.queries.extend((row["viewer"], alpha) for row, alpha in zip(observations, risk_alpha, strict=True))
            return np.ones((len(observations), 45)), np.tile([0.0, 1.0, 0.0], (len(observations), 1))

    evaluator = Conditioned()
    game = RiskGame(1, stage="prefix")
    ReBeLSearch(evaluator, depth=1, iterations=3, risk_alpha=0.25).search(PublicBelief.from_games([game]))
    assert evaluator.queries == [(0, 0.75), (1, 0.25)]


def test_continued_rebel_snapshots_match_uninterrupted_regret_updates():
    game = RiskGame(1)
    belief = PublicBelief.from_games([game, RiskGame(1, opponent_rank=3)], weights=[3, 1])
    base_search = ReBeLSearch(unused_evaluator, iterations=2, risk_alpha=0.1)
    base = base_search.search(belief, rng=np.random.default_rng(3))
    initial, expert = base_search.search_continued(belief, 14, rng=np.random.default_rng(3))
    long = ReBeLSearch(unused_evaluator, iterations=16, risk_alpha=0.1).search(belief)
    for staged, uninterrupted in ((initial, base), (expert, long)):
        actual, expected = staged.decision(game), uninterrupted.decision(game)
        np.testing.assert_array_equal(actual.policy, expected.policy)
        np.testing.assert_array_equal(actual.wdl, expected.wdl)
        np.testing.assert_array_equal(actual.action_wdls[1], [0.0, 1.0, 0.0])
        np.testing.assert_array_equal(actual.action_wdls[2], [0.3125, 0.0, 0.6875])
    np.testing.assert_array_equal(initial.decision(game, sampled=True).policy,
                                  base.decision(game, sampled=True).policy)
