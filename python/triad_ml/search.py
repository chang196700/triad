"""Policy improvement for games with full information."""

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from .reward import STANDARD_REWARD, WDLReward, prefer_wins, search_reward


ACTION_COUNT = 45


class Evaluate(Protocol):
    def __call__(self, observations, beliefs=None) -> tuple[np.ndarray, np.ndarray]: ...


@dataclass(frozen=True)
class SearchResult:
    policy: np.ndarray
    value: float
    wdl: np.ndarray
    action_wdls: dict[int, np.ndarray] | None = None


def bind_risk_alpha(evaluate: Evaluate, risk_alpha: float | None, root_seat: int) -> Evaluate:
    conditioned = getattr(evaluate, "evaluate_with_risk", None)
    if risk_alpha is None or conditioned is None:
        return evaluate

    def evaluate_leaf(observations, beliefs=None):
        # Maximizing the other seat's complementary payoff minimizes the root payoff.
        alphas = [risk_alpha if obs["viewer"] == root_seat else 1 - risk_alpha for obs in observations]
        return conditioned(observations, beliefs, risk_alpha=alphas)

    return evaluate_leaf


def normalize(weights: np.ndarray) -> np.ndarray:
    weights = np.asarray(weights, dtype=np.float64)
    if weights.ndim != 1 or not weights.size or not np.all(np.isfinite(weights)) or np.any(weights < 0):
        raise ValueError("probabilities must be a nonempty vector of finite nonnegative weights")
    maximum = weights.max()
    if maximum == 0:
        return np.ones_like(weights) / weights.size
    weights = weights / maximum
    return weights / weights.sum()


def action_policy(actions, weights=None) -> np.ndarray:
    """Place legal-action probabilities into the fixed slot-major action space."""
    result = np.zeros(ACTION_COUNT, dtype=np.float64)
    if len(actions):
        result[list(actions)] = normalize(np.ones(len(actions)) if weights is None else weights)
    return result


def terminal_wdl(scores, viewer: int) -> np.ndarray:
    difference = scores[viewer] - scores[1 - viewer]
    return np.array([difference > 0, difference == 0, difference < 0], dtype=np.float64)


def result(
    policy: np.ndarray, wdl: np.ndarray, reward: WDLReward = STANDARD_REWARD,
    *, action_wdls: dict[int, np.ndarray] | None = None,
) -> SearchResult:
    value = wdl[0] - wdl[2] if reward == STANDARD_REWARD else reward.expected(wdl)
    return SearchResult(policy, float(value), wdl, action_wdls)


def sample_action(policy: np.ndarray, rng: np.random.Generator, temperature: float = 1.0) -> int:
    if not np.isfinite(temperature) or temperature < 0 or not np.any(policy > 0):
        raise ValueError("sampling needs a nonempty policy and a finite nonnegative temperature")
    if temperature == 0:
        return int(np.argmax(policy))
    actions = np.flatnonzero(policy > 0)
    log_prob = np.log(policy[actions])
    weights = np.exp((log_prob - log_prob.max()) / temperature)
    return int(rng.choice(actions, p=normalize(weights)))


@dataclass
class _Node:
    game: object
    children: dict[int, "_Node"] = field(default_factory=dict)
    visits: int = 0
    wdl: np.ndarray = field(default_factory=lambda: np.zeros(3))
    prior: np.ndarray | None = None
    actions: tuple[int, ...] = ()


class PUCTSearch:
    """AlphaZero-style MCTS with real chance nodes and absolute-seat backups."""

    def __init__(
        self,
        evaluate: Evaluate,
        simulations: int = 64,
        exploration: float = 1.5,
        dirichlet_alpha: float = 0.3,
        noise_fraction: float = 0.25,
        *,
        reward: WDLReward = STANDARD_REWARD,
        win_tolerance: float | None = None,
        risk_alpha: float | None = None,
    ):
        if simulations < 1 or not np.isfinite(exploration) or exploration < 0:
            raise ValueError("search requires positive simulations and finite nonnegative PUCT exploration")
        if not np.isfinite(dirichlet_alpha) or dirichlet_alpha <= 0 or not 0 <= noise_fraction <= 1:
            raise ValueError("invalid Dirichlet root noise configuration")
        self.evaluate = evaluate
        self.simulations = simulations
        self.exploration = exploration
        self.dirichlet_alpha = dirichlet_alpha
        self.noise_fraction = noise_fraction
        self.reward = search_reward(reward, win_tolerance, risk_alpha)
        self.win_tolerance = win_tolerance
        self.risk_alpha = risk_alpha

    def search(self, game, rng: np.random.Generator | None = None, add_noise: bool = False) -> SearchResult:
        return self._search(game, rng, add_noise, None)[0]

    def search_continued(
        self, game, extra_steps: int, rng: np.random.Generator | None = None, add_noise: bool = False,
    ) -> tuple[SearchResult, SearchResult]:
        """Take two snapshots while adding simulations to the same PUCT tree."""
        if type(extra_steps) is not int or extra_steps < 1:
            raise ValueError("continued PUCT needs a positive number of extra simulations")
        initial, expert = self._search(game, rng, add_noise, extra_steps)
        return initial, expert

    def _search(self, game, rng, add_noise, extra_steps):
        if rng is None:
            rng = np.random.default_rng(0)
        root = _Node(game.clone())
        viewer = root.game.turn()
        if root.game.scores() is not None:
            terminal = result(action_policy([]), terminal_wdl(root.game.scores(), viewer), self.reward)
            return (terminal,) if extra_steps is None else (terminal, terminal)
        actions = root.game.legal_actions()
        if not actions:
            raise ValueError("resolve root chance events before requesting a placement policy")
        evaluate = bind_risk_alpha(self.evaluate, self.risk_alpha, viewer)
        self._expand(root, actions, evaluate)
        if add_noise and len(actions) > 1:
            noise = rng.dirichlet(np.full(len(actions), self.dirichlet_alpha))
            root.prior[actions] = (1 - self.noise_fraction) * root.prior[actions] + self.noise_fraction * noise
        # Backups use seat 0. Center the unvisited estimate at midpoint utility.
        midpoint = 0.5 * self.reward.win + 0.5 * self.reward.loss
        coefficients = self.reward.for_seat(viewer, 0) - midpoint
        exploration = self.exploration * (self.reward.spread / 2)
        counts = (self.simulations,) if extra_steps is None else (self.simulations, extra_steps)
        snapshots = []
        for count in counts:
            for _ in range(count):
                self._visit(root, rng, viewer, coefficients, exploration, evaluate)
            snapshots.append(self._snapshot(root, viewer, capture_actions=extra_steps is not None))
        return tuple(snapshots)

    def _snapshot(self, root, viewer, *, capture_actions):
        wdl = (root.wdl if viewer == 0 else root.wdl[::-1]) / root.visits
        policy = action_policy(
            root.actions, [root.children[action].visits if action in root.children else 0 for action in root.actions],
        )
        estimates = None
        if capture_actions or (self.win_tolerance is not None and len(root.children) >= 2):
            estimates = {action: (child.wdl if viewer == 0 else child.wdl[::-1]) / child.visits
                         for action, child in root.children.items()}
        if self.win_tolerance is not None and estimates and len(estimates) >= 2:
            candidates = {
                action: estimates[action]
                for action, child in root.children.items()
                if child.visits >= 2
            }
            preferred = prefer_wins(
                policy, candidates if len(candidates) >= 2 else estimates, self.win_tolerance,
            )
            if not np.array_equal(policy, preferred):
                policy = preferred
                wdl = sum(
                    (policy[action] * estimate for action, estimate in estimates.items()),
                    start=np.zeros(3),
                )
        return result(policy, wdl, self.reward, action_wdls=estimates if capture_actions else None)

    def _expand(self, node: _Node, actions: list[int], evaluate: Evaluate) -> np.ndarray:
        viewer = node.game.turn()
        policies, wdls = evaluate([node.game.observe(viewer, full=True)])
        node.actions = tuple(actions)
        node.prior = action_policy(actions, np.asarray(policies[0])[actions])
        wdl = normalize(wdls[0])
        return wdl if viewer == 0 else wdl[::-1]

    def _visit(
        self,
        node: _Node,
        rng: np.random.Generator,
        root_viewer: int,
        coefficients: np.ndarray,
        exploration: float,
        evaluate: Evaluate,
    ) -> np.ndarray:
        game = node.game
        scores = game.scores()
        if scores is not None:
            wdl = terminal_wdl(scores, 0)
        elif chances := game.chance_outcomes():
            outcomes, weights = zip(*chances)
            outcome = int(rng.choice(outcomes, p=normalize(weights)))
            if outcome not in node.children:
                child = game.clone()
                child.apply_chance(outcome)
                node.children[outcome] = _Node(child)
            wdl = self._visit(node.children[outcome], rng, root_viewer, coefficients, exploration, evaluate)
        elif node.prior is None:
            wdl = self._expand(node, game.legal_actions(), evaluate)
        else:
            action = self._select(node, root_viewer, coefficients, exploration)
            if action not in node.children:
                child = game.clone()
                child.step(action)
                node.children[action] = _Node(child)
            wdl = self._visit(node.children[action], rng, root_viewer, coefficients, exploration, evaluate)
        node.visits += 1
        node.wdl += wdl
        return wdl

    def _select(self, node: _Node, root_viewer: int, coefficients: np.ndarray, exploration: float) -> int:
        sign = 1 if node.game.turn() == root_viewer else -1
        scale = exploration * np.sqrt(1 + node.visits)

        def score(action: int) -> float:
            child = node.children.get(action)
            visits = child.visits if child else 0
            value = sign * (coefficients @ child.wdl) / visits if visits else 0.0
            return value + scale * node.prior[action] / (1 + visits)

        return max(node.actions, key=score)
