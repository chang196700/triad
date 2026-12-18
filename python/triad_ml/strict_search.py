"""Strict-win planning against a mixture of uniform and historical play."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from .belief import BeliefExhaustedError, BeliefPolicy, PublicBelief, ReBeLSearch
from .search import Evaluate, PUCTSearch, action_policy, normalize, sample_action


@dataclass(frozen=True)
class StrictDecision:
    """A legal placement and its policy, with a modeled strict-win estimate when computed."""

    action: int
    policy: np.ndarray
    win_probability: float | None = None
    behavior: BeliefPolicy | None = None
    depth: int | None = None
    inferred_full: bool = False
    action_wins: dict[int, float] | None = None


def _transition(game, event: int, chance: bool = False):
    child = game.clone()
    if chance:
        child.apply_chance(event)
    else:
        child.step(event)
    return child


def _chance_frontier(game, weight: float = 1.0):
    outcomes = game.chance_outcomes()
    if not outcomes:
        yield game, weight
        return
    for event, probability in outcomes:
        yield from _chance_frontier(_transition(game, event, chance=True), weight * probability)


class _FullInformationGame:
    """Expose the same complete observations to CFR as full-info PUCT."""

    def __init__(self, game):
        self._game = game

    def __getattr__(self, name):
        return getattr(self._game, name)

    def clone(self):
        return _FullInformationGame(self._game.clone())

    def observe(self, viewer=None, *, full=True):
        return self._game.observe(viewer, full=True)


def _full_information_evaluator(evaluate, observations, beliefs=None):
    # Full-information training labels are from the current mover's view.
    acting_observations = [{**row, "viewer": row["turn"]} for row in observations]
    policy, wdl = evaluate(acting_observations)
    acting = np.array([row["viewer"] == row["turn"] for row in observations])
    return policy, np.where(acting[:, None], wdl, wdl[:, ::-1])


class NetworkPlanner:
    """Select the highest policy logit among the legal actions."""

    def __init__(self, policy_logits):
        self.policy_logits = policy_logits

    @staticmethod
    def _best_action(game, logits):
        return max(game.legal_actions(), key=lambda action: (logits[action], -action))

    def search(self, game) -> StrictDecision:
        logits = self.policy_logits([game.observe(full=True)])[0]
        action = self._best_action(game, logits)
        return StrictDecision(action, action_policy([action]))

    def search_observed(self, belief: PublicBelief, private_history: tuple) -> StrictDecision:
        actor = belief.worlds[0].game.turn()
        representatives = {}
        for world in belief.worlds:
            representatives.setdefault(world.histories[actor], world)
        if private_history not in representatives:
            raise BeliefExhaustedError("the acting player's private history is outside the public support")
        payload = belief.payload()
        observations = [world.observations[actor] for world in representatives.values()]
        logits = self.policy_logits(observations, [payload] * len(observations))
        actions = {
            history: self._best_action(world.game, row)
            for (history, world), row in zip(representatives.items(), logits, strict=True)
        }
        policies = {history: action_policy([action]) for history, action in actions.items()}
        return StrictDecision(actions[private_history], policies[private_history],
                              behavior=lambda world: policies[world.histories[actor]])


class ReBeLPlanner:
    """Run CFR-D on every placement, including singleton public beliefs."""

    def __init__(self, evaluate: Evaluate, *, full_information: bool = False):
        if full_information:
            evaluate_full = lambda observations, beliefs=None: _full_information_evaluator(
                evaluate, observations, beliefs
            )
        else:
            evaluate_full = evaluate
        self._early = ReBeLSearch(evaluate_full, depth=2, iterations=16)
        self._late = ReBeLSearch(evaluate_full, depth=3, iterations=24)
        self._rng = np.random.default_rng(0)

    def search(self, game) -> StrictDecision:
        belief = PublicBelief.from_games([_FullInformationGame(game)])
        return self.search_observed(belief, belief.worlds[0].histories[game.turn()])

    def search_observed(self, belief: PublicBelief, private_history: tuple) -> StrictDecision:
        reference = belief.worlds[0]
        side = reference.game.turn()
        empty = sum(cell is None for cell in reference.observations[side]["board"])
        search = self._late if empty <= 4 else self._early
        solved = search.search(belief, rng=self._rng)
        policy = solved.continuation_policy(private_history, sampled=True)
        if policy is None:
            raise BeliefExhaustedError("the acting player's private history is outside the public support")
        action = sample_action(policy, self._rng)
        return StrictDecision(
            action, policy, behavior=lambda world: solved.policy_for(world, sampled=True), depth=solved.depth,
        )


class StrictWinPlanner:
    """One match's policy, with private randomness separate from the match runner."""

    def __init__(
        self,
        evaluate: Evaluate,
        historical_evaluate: Evaluate,
        historical_simulations: int = 6,
        beam: int = 9,
        exact_tail: int = 3,
    ):
        if beam < 1 or not 0 <= exact_tail <= 9:
            raise ValueError("beam must be positive and exact tail must be between zero and nine")
        self.evaluate = evaluate
        self.beam = beam
        self.exact_tail = exact_tail
        self._historical = PUCTSearch(historical_evaluate, simulations=historical_simulations)
        self._rebel = ReBeLPlanner(evaluate)
        self._opponent_cache: dict[bytes, np.ndarray] = {}
        self._tail_cache: dict[tuple[int, bytes], float] = {}

    def _opponent_probabilities(self, game, actions: list[int]) -> np.ndarray:
        if len(actions) == 1:
            return np.ones(1)
        key = game.state_key()
        if key not in self._opponent_cache:
            historical = normalize(self._historical.search(game).policy[actions])
            self._opponent_cache[key] = 0.5 * historical + 0.5 / len(actions)
        return self._opponent_cache[key]

    def _tail_probability(self, game, side: int) -> float:
        scores = game.scores()
        if scores is not None:
            return float(scores[side] > scores[1 - side])
        key = side, game.state_key()
        if key in self._tail_cache:
            return self._tail_cache[key]
        if outcomes := game.chance_outcomes():
            estimate = sum(
                probability * self._tail_probability(_transition(game, event, chance=True), side)
                for event, probability in outcomes
            )
        else:
            actions = game.legal_actions()
            values = (self._tail_probability(_transition(game, action), side) for action in actions)
            if game.turn() == side:
                estimate = max(values)
            else:
                probabilities = self._opponent_probabilities(game, actions)
                estimate = sum(probability * value for probability, value in zip(probabilities, values, strict=True))
        self._tail_cache[key] = estimate
        return estimate

    def _score(self, branches, side: int) -> np.ndarray:
        scores = np.zeros(len(branches))
        records = {}
        for row, children in enumerate(branches):
            for game, weight in children:
                terminal = game.scores()
                if terminal is not None:
                    scores[row] += weight * (terminal[side] > terminal[1 - side])
                    continue
                observation = game.observe(game.turn(), full=True)
                final_round = "sudden_death" not in observation["rules"] or observation["round"] >= 5
                empty = sum(cell is None for cell in observation["board"])
                if empty <= self.exact_tail and final_round:
                    scores[row] += weight * self._tail_probability(game, side)
                    continue
                key = game.state_key()
                _, weights = records.setdefault(key, (observation, defaultdict(float)))
                weights[row] += weight

        entries = list(records.values())
        for start in range(0, len(entries), 512):
            block = entries[start:start + 512]
            _, predictions = self.evaluate([observation for observation, _ in block])
            for (observation, weights), wdl in zip(block, predictions, strict=True):
                win = float(wdl[0 if side == observation["turn"] else 2])
                for row, weight in weights.items():
                    scores[row] += weight * win
        return scores

    def _followups(self, positions, side: int):
        branches = []
        for game, weight in positions:
            if game.scores() is not None or game.turn() == side:
                branches.append((game, weight))
                continue
            actions = game.legal_actions()
            probabilities = self._opponent_probabilities(game, actions)
            for action, probability in zip(actions, probabilities, strict=True):
                branches.extend(_chance_frontier(_transition(game, action), weight * probability))
        return branches

    def search(self, game, *, compare_actions=()) -> StrictDecision:
        """Choose from a beam using batched leaf values and terminal expectimax."""
        actions = game.legal_actions()
        if not actions:
            raise ValueError("resolve chance before searching for a placement in a live game")
        if len(actions) == 1:
            return StrictDecision(actions[0], action_policy(actions))

        side = game.turn()
        priors, _ = self.evaluate([game.observe(side, full=True)])
        positions = [list(_chance_frontier(_transition(game, action))) for action in actions]
        initial = self._score(positions, side)
        n_best = min(self.beam, len(actions))
        by_value = sorted(range(len(actions)), key=lambda i: (-initial[i], -priors[0, actions[i]], actions[i]))
        by_prior = sorted(range(len(actions)), key=lambda i: (-priors[0, actions[i]], actions[i]))
        action_index = {action: index for index, action in enumerate(actions)}
        selected = list(dict.fromkeys([
            *by_value[:n_best], *by_prior[:min(3, n_best)],
            *(action_index[action] for action in compare_actions),
        ]))
        reply_scores = self._score([self._followups(positions[i], side) for i in selected], side)
        best = max(range(len(selected)), key=lambda i: (
            reply_scores[i], initial[selected[i]], priors[0, actions[selected[i]]], -actions[selected[i]],
        ))
        action = actions[selected[best]]
        action_wins = {
            actions[index]: float(np.clip(score, 0, 1))
            for index, score in zip(selected, reply_scores, strict=True)
        }
        return StrictDecision(action, action_policy([action]), action_wins[action], action_wins=action_wins)

    def search_observed(self, belief: PublicBelief, private_history: tuple) -> StrictDecision:
        """Use inferred full information from singleton public support and CFR-D elsewhere."""
        reference = belief.worlds[0]
        side = reference.game.turn()
        if len(belief.worlds) == 1:
            if reference.histories[side] != private_history:
                raise BeliefExhaustedError("the acting player's private history is outside the public support")
            decision = self.search(reference.game)
            return StrictDecision(
                decision.action, decision.policy, decision.win_probability,
                behavior=lambda world: decision.policy, inferred_full=True,
            )

        return self._rebel.search_observed(belief, private_history)
