"""Terminal win, draw and loss payoffs for the player at the search root."""

from dataclasses import InitVar, dataclass, field
from math import isfinite
from numbers import Real

import numpy as np


@dataclass(frozen=True)
class WDLReward:
    win: float
    draw: float
    loss: float
    _allow_ties: InitVar[bool] = field(default=False, kw_only=True)

    def __post_init__(self, _allow_ties):
        ordered = (self.win >= self.draw >= self.loss and self.win > self.loss
                   if _allow_ties else self.win > self.draw > self.loss)
        if (not all(isfinite(value) for value in (self.win, self.draw, self.loss))
                or not ordered or not isfinite(self.spread)):
            raise ValueError("rewards must be finite with win > draw > loss and a finite spread")

    @property
    def spread(self):
        return self.win - self.loss

    def expected(self, wdl):
        return np.asarray(wdl) @ self.for_seat(0, 0)

    def for_seat(self, root: int, viewer: int) -> np.ndarray:
        """Express the root player's utility using viewer-relative W/D/L."""
        if viewer == root:
            return np.array((self.win, self.draw, self.loss), dtype=float)
        return np.array((self.loss, self.draw, self.win), dtype=float)


STANDARD_REWARD = WDLReward(1.0, 0.0, -1.0)


def validate_risk_alpha(alpha):
    if isinstance(alpha, bool) or not isinstance(alpha, Real) or not isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("risk alpha must be a finite number between 0 and 1")


def reward_for_alpha(alpha) -> WDLReward:
    """Use the probability score P(win) + alpha * P(draw)."""
    validate_risk_alpha(alpha)
    return WDLReward(1.0, float(alpha), 0.0, _allow_ties=True)


def search_reward(reward, win_tolerance, risk_alpha):
    validate_win_tolerance(win_tolerance)
    if risk_alpha is None:
        return reward
    if reward != STANDARD_REWARD or win_tolerance is not None:
        raise ValueError("risk alpha cannot be combined with custom rewards or win preference tolerance")
    return reward_for_alpha(risk_alpha)


def reward_from_config(configuration):
    values = configuration.get("rewards")
    return STANDARD_REWARD if values is None else WDLReward(*values)


def validate_win_tolerance(tolerance):
    if tolerance is not None and (not isfinite(tolerance) or tolerance < 0):
        raise ValueError("win preference tolerance must be finite and nonnegative")


def prefer_wins(policy, candidates, tolerance):
    """Favor win probability within a tolerance of the best standard expected score."""
    if tolerance is None or len(candidates) < 2:
        return policy
    scores = {action: float(wdl[0] - wdl[2]) for action, wdl in candidates.items()}
    reference = max(scores, key=lambda action: (scores[action], policy[action], -action))
    eligible = (
        action for action in scores if scores[action] >= scores[reference] - tolerance - 1e-12
    )
    choice = max(eligible, key=lambda action: (candidates[action][0], scores[action], policy[action], -action))
    if candidates[choice][0] <= candidates[reference][0] + 1e-12:
        return policy
    preferred = np.zeros_like(policy)
    preferred[choice] = 1.0
    return preferred
