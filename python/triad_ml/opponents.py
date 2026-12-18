"""Frozen baselines and per-match curriculum sampling."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from .belief import ReBeLSearch
from .search import ACTION_COUNT, action_policy, normalize


class OpponentKind(StrEnum):
    MINIMAX = "minimax"
    SELF_PLAY = "self_play"
    HISTORICAL = "historical"
    EPSILON_MINIMAX = "epsilon_minimax"
    RANDOM = "random"


DEFAULT_WEIGHTS = {
    OpponentKind.MINIMAX: 0.30,
    OpponentKind.SELF_PLAY: 0.30,
    OpponentKind.HISTORICAL: 0.15,
    OpponentKind.EPSILON_MINIMAX: 0.15,
    OpponentKind.RANDOM: 0.10,
}
DEFAULT_EPSILONS = (0.05, 0.15, 0.30, 0.60, 0.95)


@dataclass(frozen=True)
class OpponentSelection:
    kind: OpponentKind
    epsilon: float = 0.0


class OpponentMix:
    def __init__(
        self,
        weights: Mapping[str, float] | None = None,
        epsilons: Sequence[float] = DEFAULT_EPSILONS,
    ):
        weights = DEFAULT_WEIGHTS if weights is None else weights
        unknown = set(weights).difference(OpponentKind)
        if unknown:
            raise ValueError(f"unknown opponent kinds: {sorted(unknown)}")
        self.kinds = tuple(OpponentKind)
        values = np.array([weights.get(kind, 0.0) for kind in self.kinds])
        if not np.any(values > 0):
            raise ValueError("at least one opponent kind needs positive weight")
        self.weights = normalize(values)
        self.epsilons = np.asarray(epsilons, dtype=np.float64)
        if self.epsilons.ndim != 1 or not self.epsilons.size or not np.all(np.isfinite(self.epsilons)):
            raise ValueError("epsilon values must form a nonempty list in [0, 1]")
        if np.any((self.epsilons < 0) | (self.epsilons > 1)):
            raise ValueError("epsilon values must form a nonempty list in [0, 1]")

    def sample(self, rng: np.random.Generator) -> OpponentSelection:
        kind = self.kinds[int(rng.choice(len(self.kinds), p=self.weights))]
        if kind == OpponentKind.EPSILON_MINIMAX:
            return OpponentSelection(kind, float(rng.choice(self.epsilons)))
        return OpponentSelection(kind)


class ExactBudgetError(RuntimeError):
    """The full-information baseline exhausted its exact solver budget."""


def epsilon_policy(policy, actions, epsilon: float) -> np.ndarray:
    if not 0 <= epsilon <= 1:
        raise ValueError("epsilon must be between zero and one")
    return (1 - epsilon) * action_policy(actions, np.asarray(policy)[actions]) + epsilon * action_policy(actions)


def random_policy(game) -> np.ndarray:
    return action_policy(game.legal_actions())


def exact_policy(game, epsilon: float = 0.0, node_limit: int = 25_000_000, cache_limit: int = 262_144) -> np.ndarray:
    """Compute an exact zero-sum policy for a full-information opponent."""
    if not 0 <= epsilon <= 1:
        raise ValueError("epsilon must be between zero and one")
    if epsilon == 1:
        return random_policy(game)
    labels = game.exact(node_limit=node_limit, cache_limit=cache_limit)
    if labels is None:
        raise ExactBudgetError("increase the exact node budget or change the training rule preset")
    return epsilon_policy(action_policy(labels["optimal_actions"]), game.legal_actions(), epsilon)


def _frozen_evaluator(observations, beliefs=None):
    policies = np.ones((len(observations), ACTION_COUNT)) / ACTION_COUNT
    values = []
    for observed in observations:
        viewer = observed["viewer"]
        balance = 0
        empty = 0
        for cell in observed["board"]:
            if cell is None:
                empty += 1
            else:
                balance += 1 if cell["owner"] == viewer else -1
        remaining = observed["remaining"]
        balance += int(remaining[viewer]).bit_count() - int(remaining[1 - viewer]).bit_count()
        scale = 1 + 0.35 * empty
        logits = np.array([balance / scale, 0.0, -balance / scale])
        values.append(normalize(np.exp(logits - logits.max())))
    return policies, np.array(values)


def observed_baseline(depth: int = 1, iterations: int = 16) -> ReBeLSearch:
    """Build a fixed, observation-fair CFR opponent for hidden-information games."""
    return ReBeLSearch(_frozen_evaluator, depth=depth, iterations=iterations)
