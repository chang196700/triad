"""Observation-conditioned strict-win lookahead against a known reply policy."""

from collections import defaultdict

import numpy as np

from .belief import BeliefWorld, PublicBelief, _normalized_worlds, _public_key
from .search import action_policy, normalize, terminal_wdl


class ReplyBudgetExceeded(RuntimeError):
    pass


def _children(belief, events, *, chance):
    groups = defaultdict(list)
    for index, (world, outcomes) in enumerate(zip(belief.worlds, events, strict=True)):
        actor = world.game.turn()
        for event, probability in outcomes:
            if probability <= 0:
                continue
            game = world.game.clone()
            if chance:
                game.apply_chance(event)
                visible = None
            else:
                game.step(event)
                visible = (event, world.hands[actor][event // 9])
            world_after = BeliefWorld.create(game, world.weight * probability, world.histories, visible)
            groups[(visible, _public_key(game, world_after.observations))].append(
                (index, event, probability, world_after)
            )
    for records in groups.values():
        parents, actions, probabilities, worlds = zip(*records, strict=True)
        yield parents, actions, probabilities, PublicBelief(_normalized_worlds(worlds))


def _by_history(belief, side):
    histories = defaultdict(list)
    for index, world in enumerate(belief.worlds):
        histories[world.histories[side]].append(index)
    return histories


class ObservedWinSearch:
    def __init__(
        self, evaluate, historical, student, *, opponent, tail, depth=1, continuation_beam=3,
        opponent_beam=6, node_budget=12_000,
    ):
        if not 1 <= depth <= 3 or min(continuation_beam, opponent_beam, node_budget) < 1:
            raise ValueError("observed reply search needs one to three plies and positive continuation budgets")
        self.evaluate = evaluate
        self.historical = historical
        self.student = student
        self.opponent = opponent
        self.tail = tail
        self.depth = depth
        self.continuation_beam = continuation_beam
        self.opponent_beam = opponent_beam
        self.node_budget = node_budget
        self.last_depth = None
        self.last_exact = False

    def score(self, belief, proposals):
        viewer = belief.worlds[0].game.turn()
        observation = belief.worlds[0].observations[viewer]
        remaining = observation["board"].count(None)
        last_round = "sudden_death" not in observation["rules"] or observation["round"] >= 5
        exact = remaining <= self.tail and last_round
        requested = remaining - 1 if exact else self.depth
        self.last_depth = None
        self.last_exact = False
        for depth in range(requested, -1, -1):
            self._remaining_nodes = self.node_budget
            try:
                scores = self._learner_scores(
                    belief, viewer, depth, proposals, exact=exact and depth == requested,
                )
            except ReplyBudgetExceeded:
                continue
            self.last_depth = depth
            self.last_exact = exact and depth == requested
            return scores
        raise ReplyBudgetExceeded("observed payoff comparison exceeded its per-position world budget")

    def _spend(self, branches):
        self._remaining_nodes -= sum(len(child.worlds) for child in branches)
        if self._remaining_nodes < 0:
            raise ReplyBudgetExceeded

    def _network_values(self, beliefs, viewer):
        # Retain the public support in every model query while merging private types.
        observations, payloads, records, values = [], [], [], []
        for belief in beliefs:
            actor = belief.worlds[0].game.turn()
            public = belief.payload()
            target = np.zeros((len(belief.worlds), 3))
            values.append(target)
            for indices in _by_history(belief, actor).values():
                observations.append(belief.worlds[indices[0]].observations[actor])
                payloads.append(public)
                records.append((target, indices, actor == viewer))
        for start in range(0, len(observations), 256):
            stop = start + 256
            _, predictions = self.evaluate(observations[start:stop], payloads[start:stop])
            for (target, indices, same_seat), prediction in zip(records[start:stop], predictions, strict=True):
                target[indices] = normalize(prediction if same_seat else prediction[::-1])
        return values

    def _value(self, belief, viewer, depth, exact):
        first = belief.worlds[0].game
        if first.scores() is not None:
            return np.stack([terminal_wdl(world.game.scores(), viewer) for world in belief.worlds])
        if first.chance_outcomes():
            events = [world.game.chance_outcomes() for world in belief.worlds]
            return self._weighted_values(belief, viewer, depth, events, chance=True, exact=exact)
        if depth == 0:
            return self._network_values([belief], viewer)[0]
        if first.turn() != viewer:
            if self.opponent == "random":
                policies = [action_policy(world.game.legal_actions()) for world in belief.worlds]
            else:
                solved = self.historical.search(belief)
                policies = [solved.policy_for(world) for world in belief.worlds]
            events = [[(action, policy[action]) for action in world.game.legal_actions()]
                      for world, policy in zip(belief.worlds, policies, strict=True)]
            return self._weighted_values(belief, viewer, depth - 1, events, chance=False, exact=exact)
        histories = _by_history(belief, viewer)
        proposals = {key: belief.worlds[indices[0]].game.legal_actions() for key, indices in histories.items()}
        if depth > 1 and not exact:
            immediate = self._learner_scores(belief, viewer, 0, proposals, exact=False)
            proposals = {
                key: sorted(actions, key=lambda action: (
                    -immediate[key][action][0], -immediate[key][action][1], action,
                ))[:self.continuation_beam]
                for key, actions in proposals.items()
            }
        scores = self._learner_scores(
            belief, viewer, depth - 1, proposals, return_per_world=True, exact=exact,
        )
        values = np.zeros((len(belief.worlds), 3))
        for history, actions in scores.items():
            # One shared continuation action per private history.
            _, conditional = max(
                actions.values(), key=lambda candidate: (round(float(candidate[0][0]), 8), candidate[0][1]),
            )
            values[histories[history]] = conditional
        return values

    def _branch_values(self, branches, viewer, depth, exact):
        self._spend(branches)
        continuations = [None] * len(branches)
        frontier = []
        for index, child in enumerate(branches):
            first = child.worlds[0].game
            if depth == 0 and first.scores() is None and first.chance_kind() is None:
                frontier.append(index)
            else:
                continuations[index] = self._value(child, viewer, depth, exact)
        neural = self._network_values([branches[index] for index in frontier], viewer)
        for index, values in zip(frontier, neural, strict=True):
            continuations[index] = values
        return continuations

    def _weighted_values(self, belief, viewer, depth, events, *, chance, exact):
        values = np.zeros((len(belief.worlds), 3))
        children = list(_children(belief, events, chance=chance))
        if depth == 0 or chance or exact or len(children) <= self.opponent_beam:
            groups = [(children, depth)]
        else:
            # Approximate the tail of the opponent's policy with a batched
            # frontier value, preserving every public event's probability.
            def mass(branch):
                parents, _, weights, _ = branch
                return sum(belief.worlds[index].weight * weight
                           for index, weight in zip(parents, weights, strict=True))

            ranked = sorted(children, key=mass, reverse=True)
            groups = [(ranked[:self.opponent_beam], depth), (ranked[self.opponent_beam:], 0)]
        for group, steps in groups:
            continuations = self._branch_values([child for _, _, _, child in group], viewer, steps, exact)
            for (parents, _, weights, _), continuation in zip(group, continuations, strict=True):
                np.add.at(values, list(parents), continuation * np.asarray(weights)[:, None])
        return values

    def _learner_scores(self, belief, viewer, depth, proposals, *, exact, return_per_world=False):
        histories = _by_history(belief, viewer)
        actions = {action for moves in proposals.values() for action in moves}
        # Use the direct policy plus full-support exploration as the common
        # action-likelihood model. All compatible types stay in rival posteriors.
        prior = self.student.search_observed(belief, next(iter(histories))).behavior
        events = []
        for world in belief.worlds:
            legal = world.game.legal_actions()
            policy = prior(world)
            events.append([(action, 0.9 * policy[action] + 0.1 / len(legal))
                           for action in legal if action in actions])
        outcomes = defaultdict(dict)
        children = list(_children(belief, events, chance=False))
        continuations = self._branch_values([child for _, _, _, child in children], viewer, depth, exact)
        for (parents, moves, _, _), continuation in zip(children, continuations, strict=True):
            for parent, action, wdl in zip(parents, moves, continuation, strict=True):
                outcomes[action][parent] = wdl

        result = {}
        for history, indices in histories.items():
            weights = normalize([belief.worlds[index].weight for index in indices])
            scores = {}
            for action in proposals[history]:
                world_values = np.stack([outcomes[action][index] for index in indices])
                estimate = np.average(world_values, axis=0, weights=weights)
                scores[action] = (estimate, world_values) if return_per_world else estimate
            result[history] = scores
        return result
