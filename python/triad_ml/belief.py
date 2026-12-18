"""Public-belief tracking and depth-limited CFR-D for observed games."""

from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np

from .reward import STANDARD_REWARD, WDLReward, prefer_wins, search_reward
from .search import (ACTION_COUNT, Evaluate, SearchResult, action_policy, bind_risk_alpha, normalize, result,
                     terminal_wdl)


def _freeze(value):
    if isinstance(value, dict):
        return tuple((key, _freeze(item)) for key, item in sorted(value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(map(_freeze, value))
    return value


def _observations(game):
    return game.observe(0), game.observe(1)


def _public_key(game, observations):
    first, second = observations
    public_forced = first["forced"] if first["forced"] == second["forced"] else None
    return _freeze((
        first["board"], second["hands"][0], first["hands"][1],
        first["remaining"], first["revealed"], first["rules"],
        first["first"], first["turn"], first["round"],
        game.chance_kind(), game.scores(), public_forced,
    ))


def placed_card(game, action):
    """Read the acting card that an observed placement will make public."""
    viewer = game.turn()
    return game.observe(viewer)["hands"][viewer][action // 9]


def _histories(observations, previous, event):
    previous = previous if previous is not None else ((), ())
    return tuple(history + ((event, _freeze(obs)),) for history, obs in zip(previous, observations))


def private_histories(game, previous=None, *, action=None, card=None):
    """Add one event's two private observations to tracked game histories."""
    if (action is None) != (card is None):
        raise ValueError("record the action and revealed card together")
    event = None if action is None else (action, _freeze(card))
    return _histories(_observations(game), previous, event)


class BeliefExhaustedError(ValueError):
    """The supplied public prior has no consistent positive-mass world."""


class _StateBudgetError(ValueError):
    pass


@dataclass(frozen=True, eq=False)
class BeliefWorld:
    game: object
    weight: float
    observations: tuple[dict, dict]
    histories: tuple[tuple, tuple]
    hands: tuple
    forced: int | None

    @classmethod
    def create(cls, game, weight, previous=None, event=None):
        observations = _observations(game)
        histories = _histories(observations, previous, event)
        complete = game.observe(game.turn(), full=True)
        return cls(game, float(weight), observations, histories, _freeze(complete["hands"]), complete["forced"])

    def with_weight(self, weight):
        return BeliefWorld(self.game, weight, self.observations, self.histories, self.hands, self.forced)


BeliefPolicy = Callable[[BeliefWorld], np.ndarray]


def _normalized_worlds(worlds: Sequence[BeliefWorld]) -> tuple[BeliefWorld, ...]:
    total = sum(world.weight for world in worlds)
    if total <= 0:
        raise BeliefExhaustedError("no prior world explains the public observation and behavior likelihood")
    return tuple(world.with_weight(world.weight / total) for world in worlds if world.weight > 0)


def _payload(worlds, weights):
    records = defaultdict(float)
    for world, weight in zip(worlds, weights):
        if weight > 0:
            records[(world.hands, world.forced)] += weight
    return [(weight, hands, forced) for (hands, forced), weight in records.items()]


@dataclass(frozen=True)
class PublicBelief:
    worlds: tuple[BeliefWorld, ...]

    @classmethod
    def from_games(cls, games, weights=None, observed=None):
        """Represent an exact finite prior, or the supplied weighted particle support."""
        games = tuple(games)
        weights = np.ones(len(games)) if weights is None else np.asarray(weights, dtype=np.float64)
        if weights.shape != (len(games),) or not np.all(np.isfinite(weights)) or np.any(weights < 0):
            raise ValueError("one finite nonnegative weight is required for each prior world")
        if not np.any(weights > 0):
            raise BeliefExhaustedError("the supplied prior has no positive-mass world")
        weights = normalize(weights)
        observed_key = None if observed is None else _public_key(observed, _observations(observed))
        worlds = []
        for game, weight in zip(games, weights):
            if weight == 0:
                continue
            world = BeliefWorld.create(game.clone(), weight)
            key = _public_key(world.game, world.observations)
            if observed_key is None:
                observed_key = key
                worlds.append(world)
            elif key == observed_key:
                worlds.append(world)
            elif observed is None:
                raise ValueError("prior games must agree on the public state, or provide an observed game to filter them")
        unique = {}
        for world in worlds:
            state_key = world.game.state_key()
            previous = unique.get(state_key)
            unique[state_key] = world if previous is None else previous.with_weight(previous.weight + world.weight)
        return cls(_normalized_worlds(tuple(unique.values())))

    def payload(self):
        return _payload(self.worlds, [world.weight for world in self.worlds])

    def diagnostics(self):
        payload = self.payload()
        return {
            "worlds": len(self.worlds),
            "distinct_worlds": len(payload),
            "effective_worlds": 1 / sum(mass ** 2 for mass, _, _ in payload),
        }

    def advance(
        self, action=None, observed=None, policy: BeliefPolicy | None = None, exploration: float = 0.0, *, card=None,
    ):
        """Condition on one public placement or chance event, preserving private branches."""
        if observed is None:
            raise ValueError("the simulator after the event is required for public conditioning")
        if action is None and card is not None:
            raise ValueError("a publicly placed card requires an action")
        if not 0 <= exploration <= 1:
            raise ValueError("behavior exploration must be between zero and one")
        observed_key = _public_key(observed, _observations(observed))
        played = _freeze(card)
        advanced = []
        for world in self.worlds:
            for event, chance in _events(world.game, action):
                if played is not None and world.hands[world.game.turn()][action // 9] != played:
                    continue
                likelihood = chance
                if action is not None and policy is not None:
                    likelihood *= (
                        (1 - exploration) * float(policy(world)[action])
                        + exploration / len(world.game.legal_actions())
                    )
                if not np.isfinite(likelihood) or not 0 <= likelihood <= 1:
                    raise ValueError("invalid behavior likelihood for the observed action")
                if likelihood == 0:
                    continue
                game = _successor(world.game, event, action is None)
                public_event = None if played is None else (action, played)
                child = BeliefWorld.create(game, world.weight * likelihood, world.histories, public_event)
                if _public_key(game, child.observations) == observed_key:
                    advanced.append(child)
        return PublicBelief(_normalized_worlds(advanced))


def _events(game, action):
    if action is None:
        return game.chance_outcomes()
    return [(action, 1.0)] if action in game.legal_actions() else []


def _successor(game, event, chance):
    child = game.clone()
    if chance:
        child.apply_chance(event)
    else:
        child.step(event)
    return child


@dataclass(frozen=True)
class BeliefExample:
    observation: dict
    belief: list
    policy: np.ndarray
    wdl: np.ndarray
    weight: float
    viewer: int
    legal: tuple[int, ...]


@dataclass(frozen=True)
class BeliefSearchResult:
    belief: PublicBelief
    average_policy: dict[tuple, np.ndarray]
    sampled_policy: dict[tuple, np.ndarray]
    values: dict[tuple, np.ndarray]
    evaluate: Evaluate
    depth: int
    states: int
    reward: WDLReward = STANDARD_REWARD
    root_action_wdls: dict[tuple, dict[int, np.ndarray]] | None = None
    win_tolerance: float | None = None

    def policy_for(self, world: BeliefWorld, sampled: bool = False) -> np.ndarray:
        viewer = world.game.turn()
        policies = self.sampled_policy if sampled else self.average_policy
        return policies[world.histories[viewer]]

    def continuation_policy(self, private_history, sampled: bool = True) -> np.ndarray | None:
        """Read this iteration's policy until its subgame frontier is reached."""
        policies = self.sampled_policy if sampled else self.average_policy
        return policies.get(private_history)

    def decision(
        self, game, private_history=None, sampled: bool = False,
        allow_out_of_support: bool = False, private_games=None,
    ) -> SearchResult:
        viewer = game.turn()
        observed = game.observe(viewer)
        observation = _freeze(observed)
        policies = self.sampled_policy if sampled else self.average_policy
        matching = [
            world for world in self.belief.worlds
            if world.histories[viewer][-1][1] == observation
            and (private_history is None or world.histories[viewer] == private_history)
        ]
        if not matching:
            if private_games is not None:
                return self._private_decision(game, observed, private_games, sampled)
            if allow_out_of_support:
                probabilities, wdls = self.evaluate([observed], [self.belief.payload()])
                actions = game.legal_actions()
                return result(action_policy(actions, np.asarray(probabilities[0])[actions]),
                              normalize(wdls[0]), reward=self.reward)
            raise BeliefExhaustedError("the acting player's information set is outside the public prior support")
        weights = normalize([world.weight for world in matching])
        policy = np.zeros(ACTION_COUNT)
        wdl = np.zeros(3)
        action_wdls = None if self.root_action_wdls is None else defaultdict(lambda: np.zeros(3))
        for world, weight in zip(matching, weights):
            key = world.histories[viewer]
            local_policy = policies[key]
            policy += weight * local_policy
            if self.win_tolerance is None or action_wdls is None:
                wdl += weight * self.values[key]
            if action_wdls is not None:
                for action, distribution in self.root_action_wdls[key].items():
                    action_wdls[action] += weight * distribution
                    if self.win_tolerance is not None:
                        wdl += weight * local_policy[action] * distribution
        return result(policy, wdl, reward=self.reward,
                      action_wdls=None if action_wdls is None else dict(action_wdls))

    def _private_decision(self, game, observed, private_games, sampled):
        """Score an unsupported private hand without changing anyone else's public strategy."""
        viewer = game.turn()
        actions = game.legal_actions()
        queries = _check_private_games(game, observed, private_games)
        queries_by_input = {}
        public_cache = {}
        payload_cache = {}
        totals = np.zeros((ACTION_COUNT, 3))

        def advance(previous, successor, action=None, card=None):
            if previous is None:
                return None
            public = _public_key(successor, _observations(successor))
            key = (id(previous), action, _freeze(card), public)
            if key not in public_cache:
                try:
                    policy = None if action is None else lambda world: self.policy_for(world, sampled)
                    posterior = previous.advance(action, successor, policy, card=card)
                except BeliefExhaustedError:
                    posterior = None
                    if action is not None:
                        # Permit off-policy moves while retaining publicly revealed cards.
                        try:
                            posterior = previous.advance(action, successor, card=card)
                        except BeliefExhaustedError:
                            pass
                public_cache[key] = posterior
            return public_cache[key]

        def collect(successor, previous, action, mass):
            scores = successor.scores()
            if scores is not None:
                totals[action] += mass * terminal_wdl(scores, viewer)
            elif chances := successor.chance_outcomes():
                for outcome, chance in chances:
                    child = _successor(successor, outcome, True)
                    collect(child, advance(previous, child), action, mass * chance)
            else:
                observations = _observations(successor)
                public = _public_key(successor, observations)
                payload_key = (id(previous), public)
                if payload_key not in payload_cache:
                    payload_cache[payload_key] = (
                        previous.payload() if previous is not None
                        else _project_public_prior(self.belief, observations)
                    )
                local = observations[viewer]
                payload = payload_cache[payload_key]
                query = (payload_key, _freeze(local))
                _, _, masses = queries_by_input.setdefault(query, (local, payload, defaultdict(float)))
                masses[action] += mass

        for action in actions:
            card = observed["hands"][viewer][action // 9]
            for candidate, weight in queries:
                child = _successor(candidate, action, False)
                posterior = advance(self.belief, child, action, card)
                collect(child, posterior, action, weight)
        pending = list(queries_by_input.values())
        for offset in range(0, len(pending), 512):
            batch = pending[offset:offset + 512]
            observations, beliefs, masses = zip(*batch)
            _, predictions = self.evaluate(observations, beliefs)
            for wdl, assignments in zip(predictions, masses, strict=True):
                for action, mass in assignments.items():
                    totals[action] += mass * normalize(wdl)

        if self.reward == STANDARD_REWARD:
            scores = totals[actions, 0] - totals[actions, 2]
            tolerance = 1e-8
        else:
            scores = np.array([self.reward.expected(totals[action]) for action in actions])
            tolerance = 1e-8 * self.reward.spread
        tied = np.asarray(actions)[np.isclose(scores, scores.max(), rtol=0, atol=tolerance)]
        priors, _ = self.evaluate([observed], [self.belief.payload()])
        policy = action_policy(tied, np.asarray(priors[0])[tied])
        if self.win_tolerance is not None:
            policy = prefer_wins(policy, {action: totals[action] for action in actions}, self.win_tolerance)
        return result(policy, np.sum(totals * policy[:, None], axis=0), reward=self.reward,
                      action_wdls={action: totals[action] for action in actions})

    def training_examples(self) -> list[BeliefExample]:
        examples = []
        payload = self.belief.payload()
        for viewer in (0, 1):
            groups = defaultdict(list)
            for world in self.belief.worlds:
                groups[world.histories[viewer]].append(world)
            for key, worlds in groups.items():
                representative = worlds[0]
                legal = tuple(representative.game.legal_actions()) if representative.game.turn() == viewer else ()
                examples.append(BeliefExample(
                    representative.observations[viewer], payload,
                    self.average_policy.get(key, np.zeros(ACTION_COUNT)), self.values[key],
                    sum(world.weight for world in worlds), viewer, legal,
                ))
        return examples


def _check_private_games(game, observed, private_games):
    candidates = tuple(private_games)
    if not candidates:
        raise BeliefExhaustedError("private lookahead needs at least one conditional world")
    weights = np.asarray([weight for _, weight in candidates], dtype=np.float64)
    if not np.all(np.isfinite(weights)) or np.any(weights < 0) or not np.any(weights > 0):
        raise ValueError("private query weights must be finite, nonnegative and have positive mass")
    public = _public_key(game, _observations(game))
    checked = []
    for (candidate, _), weight in zip(candidates, normalize(weights)):
        if weight == 0:
            continue
        observations = _observations(candidate)
        if observations[game.turn()] != observed or _public_key(candidate, observations) != public:
            raise ValueError("private query world disagrees with the acting player's information")
        checked.append((candidate, weight))
    return checked


def _project_public_prior(belief, observations):
    # The unsupported hand is never inserted into the public range. Publicly
    # known slots can overwrite old candidate slots, even across a rematch.
    first, second = observations
    public_hands = second["hands"][0], first["hands"][1]
    actor = first["turn"]
    slots = [slot for slot in range(5) if first["remaining"][actor] & (1 << slot)]
    forced_options = slots if "chaos" in first["rules"] else [None]
    projected = defaultdict(float)
    for weight, hands, _ in belief.payload():
        visible = tuple(tuple(_freeze(shown) if shown is not None else hidden for shown, hidden in zip(public, actual))
                        for public, actual in zip(public_hands, hands))
        for forced in forced_options:
            projected[(visible, forced)] += weight / len(forced_options)
    return [(weight, hands, forced) for (hands, forced), weight in projected.items()]


@dataclass(eq=False)
class _Node:
    worlds: tuple[BeliefWorld, ...]
    kind: str = "leaf"
    children: list["_Branch"] = field(default_factory=list)
    reaches: np.ndarray | None = None
    terminal: np.ndarray | None = None
    info: tuple[tuple, ...] = ()
    evaluation_key: bytes | None = None
    evaluation: np.ndarray | None = None
    leaf_observations: tuple[dict, ...] = ()
    leaf_indices: np.ndarray | None = None

    def prepare_leaf(self):
        unique = {}
        indices = []
        for world in self.worlds:
            for observation, history in zip(world.observations, world.histories):
                _, observation_key = history[-1]
                if observation_key not in unique:
                    unique[observation_key] = (len(unique), observation)
                indices.append(unique[observation_key][0])
        self.leaf_observations = tuple(observation for _, observation in unique.values())
        self.leaf_indices = np.asarray(indices).reshape(-1, 2)


@dataclass
class _Branch:
    node: _Node
    parents: np.ndarray
    events: np.ndarray
    chances: np.ndarray


@dataclass
class _Regret:
    actions: list[int]
    totals: np.ndarray = field(default_factory=lambda: np.zeros(ACTION_COUNT))
    average: np.ndarray = field(default_factory=lambda: np.zeros(ACTION_COUNT))
    strategy: np.ndarray = field(default_factory=lambda: np.zeros(ACTION_COUNT))

    def prepare(self):
        self.strategy = action_policy(self.actions, np.maximum(self.totals[self.actions], 0))


class _Subgame:
    def __init__(self, state_budget, root_seat: int, reward: WDLReward):
        self.state_budget = state_budget
        self.root_seat = root_seat
        self.coefficients = None if reward == STANDARD_REWARD else reward.for_seat(root_seat, root_seat)
        self.states = 0
        self.infos: dict[tuple, _Regret] = {}
        self.leaves: list[_Node] = []

    def build(self, worlds, depth):
        self.states += len(worlds)
        if self.states > self.state_budget:
            raise _StateBudgetError("ReBeL subgame exceeded its state budget; reduce public prior support")
        node = _Node(tuple(worlds))
        first = worlds[0].game
        if first.scores() is not None:
            node.kind = "terminal"
            node.terminal = np.array([
                [terminal_wdl(world.game.scores(), viewer) for viewer in (0, 1)] for world in worlds
            ])
            return node
        chance = first.chance_kind() is not None
        if depth == 0 and not chance:
            node.prepare_leaf()
            self.leaves.append(node)
            return node
        node.kind = "chance" if chance else "action"
        actor = first.turn()
        grouped = defaultdict(list)
        info_keys = []
        for index, world in enumerate(worlds):
            if chance:
                events = world.game.chance_outcomes()
            else:
                actions = world.game.legal_actions()
                key = world.histories[actor]
                info_keys.append(key)
                info = self.infos.setdefault(key, _Regret(actions))
                if actions != info.actions:
                    raise ValueError("worlds in a private information set disagree on legal actions")
                events = [(action, 1.0) for action in actions]
            for event, probability in events:
                game = _successor(world.game, event, chance)
                # The selected Chaos slot is private; a played action's slot is public.
                public_event = None if chance else (event, world.hands[actor][event // 9])
                child = BeliefWorld.create(game, world.weight * probability, world.histories, public_event)
                public = _public_key(game, child.observations)
                grouped[(public_event, public)].append((child, index, event, probability))
        node.info = tuple(info_keys)
        for records in grouped.values():
            histories, parents, events, probabilities = zip(*records)
            child = self.build(histories, depth if chance else depth - 1)
            node.children.append(_Branch(child, np.array(parents), np.array(events), np.array(probabilities)))
        return node

    def propagate(self, node, reaches):
        node.reaches = reaches
        actor = node.worlds[0].game.turn()
        if node.kind == "action":
            for key, index in {key: index for index, key in enumerate(node.info)}.items():
                # Perfect recall gives each history in an information set the same own reach.
                info = self.infos[key]
                info.average += reaches[index, actor] * info.strategy
        for branch in node.children:
            child_reaches = reaches[branch.parents].copy()
            if node.kind == "action":
                child_reaches[:, actor] *= [
                    self.infos[node.info[parent]].strategy[action]
                    for parent, action in zip(branch.parents, branch.events)
                ]
            self.propagate(branch.node, child_reaches)

    def evaluate_leaves(self, evaluate: Evaluate):
        observations = []
        beliefs = []
        pending = []
        for node in self.leaves:
            prior = np.array([world.weight for world in node.worlds])
            reach_mass = prior * node.reaches.prod(axis=1)
            weights = normalize(reach_mass if reach_mass.sum() > 0 else prior)
            key = weights.tobytes()
            if key == node.evaluation_key:
                continue
            node.evaluation_key = key
            payload = _payload(node.worlds, weights)
            observations.extend(node.leaf_observations)
            beliefs.extend([payload] * len(node.leaf_observations))
            pending.append(node)
        if not observations:
            return
        # A public frontier can be wide even for a two-move search.
        batches = []
        for offset in range(0, len(observations), 512):
            _, wdl = evaluate(observations[offset:offset + 512], beliefs[offset:offset + 512])
            batches.append(np.array([normalize(row) for row in wdl]))
        predictions = np.concatenate(batches)
        offset = 0
        for node in pending:
            size = len(node.leaf_observations)
            node.evaluation = predictions[offset:offset + size][node.leaf_indices]
            offset += size

    def _utilities(self, wdls: np.ndarray, actor: int) -> np.ndarray:
        if self.coefficients is None:
            return wdls[:, actor, 0] - wdls[:, actor, 2]
        # Reverse the utility sign for the opponent. Applying the same W/D/L
        # coefficients to their own prediction would change the game's payoff.
        root_values = wdls[:, self.root_seat, :] @ self.coefficients
        return root_values if actor == self.root_seat else -root_values

    def backup(self, node, root_action_wdls=None):
        if node.kind == "terminal":
            return node.terminal
        if node.kind == "leaf":
            return node.evaluation
        values = np.zeros((len(node.worlds), 2, 3))
        if node.kind == "chance":
            for branch in node.children:
                child_values = self.backup(branch.node)
                np.add.at(values, branch.parents, child_values * branch.chances[:, None, None])
            return values
        actor = node.worlds[0].game.turn()
        action_values = []
        for branch in node.children:
            child_values = self.backup(branch.node)
            probabilities = [
                self.infos[node.info[parent]].strategy[action]
                for parent, action in zip(branch.parents, branch.events)
            ]
            np.add.at(values, branch.parents, child_values * np.asarray(probabilities)[:, None, None])
            action_values.append((branch, self._utilities(child_values, actor)))
            if root_action_wdls is not None:
                for parent, action, wdl in zip(branch.parents, branch.events, child_values[:, actor, :], strict=True):
                    root_action_wdls[node.info[parent]][action] += node.worlds[parent].weight * wdl
        expected = self._utilities(values, actor)
        for branch, scores in action_values:
            for parent, action, score in zip(branch.parents, branch.events, scores):
                world = node.worlds[parent]
                reach = world.weight * node.reaches[parent, 1 - actor]
                self.infos[node.info[parent]].totals[action] += reach * (score - expected[parent])
        return values


class ReBeLSearch:
    """Simultaneous CFR-D with public-belief-conditioned WDL and root-relative payoffs."""

    def __init__(
        self, evaluate: Evaluate, depth: int = 1, iterations: int = 16, state_budget: int = 80_000,
        *, reward: WDLReward = STANDARD_REWARD, win_tolerance: float | None = None,
        risk_alpha: float | None = None,
    ):
        if depth < 1 or iterations < 1 or state_budget < 1:
            raise ValueError("ReBeL needs positive depth, iterations and state budget")
        self.evaluate = evaluate
        self.depth = depth
        self.iterations = iterations
        self.state_budget = state_budget
        self.reward = search_reward(reward, win_tolerance, risk_alpha)
        self.win_tolerance = win_tolerance
        self.risk_alpha = risk_alpha

    def search(self, belief: PublicBelief, rng: np.random.Generator | None = None) -> BeliefSearchResult:
        return self._search(belief, rng, None)[0]

    def search_continued(
        self, belief: PublicBelief, extra_steps: int, rng: np.random.Generator | None = None,
    ) -> tuple[BeliefSearchResult, BeliefSearchResult]:
        """Take two snapshots while continuing CFR on the same subgame and accumulated regrets."""
        if type(extra_steps) is not int or extra_steps < 1:
            raise ValueError("continued ReBeL needs a positive number of extra iterations")
        initial, expert = self._search(belief, rng, extra_steps)
        return initial, expert

    def _search(self, belief, rng, extra_steps):
        root_game = belief.worlds[0].game
        if root_game.chance_kind() is not None or root_game.scores() is not None:
            raise ValueError("ReBeL requires a nonterminal decision after resolving current chance events")
        if rng is None:
            rng = np.random.default_rng(0)
        stages = (self.iterations,) if extra_steps is None else (self.iterations, self.iterations + extra_steps)
        initial_sample = rng.integers(self.iterations)
        selected_samples = [initial_sample]
        if extra_steps is not None:
            final_sample = rng.integers(stages[-1])
            selected_samples.append(initial_sample if final_sample < self.iterations else final_sample)
        sampled = dict.fromkeys(selected_samples)
        evaluate = bind_risk_alpha(self.evaluate, self.risk_alpha, root_game.turn())
        for depth in range(self.depth, 0, -1):
            subgame = _Subgame(self.state_budget, root_game.turn(), self.reward)
            try:
                root = subgame.build(belief.worlds, depth)
            except _StateBudgetError:
                if depth == 1:
                    raise
            else:
                break
        root_action_sums = None
        if self.win_tolerance is not None or extra_steps is not None:
            root_action_sums = {
                key: {action: np.zeros(3) for action in subgame.infos[key].actions}
                for key in dict.fromkeys(root.info)
            }
        total_values = np.zeros((len(root.worlds), 2, 3))
        snapshots = []
        start = 0
        for stop, selected in zip(stages, selected_samples, strict=True):
            for iteration in range(start, stop):
                for info in subgame.infos.values():
                    info.prepare()
                if iteration in sampled:
                    sampled[iteration] = {key: info.strategy.copy() for key, info in subgame.infos.items()}
                subgame.propagate(root, np.ones((len(root.worlds), 2)))
                subgame.evaluate_leaves(evaluate)
                total_values += subgame.backup(root, root_action_sums)
            snapshots.append(self._snapshot(
                belief, subgame, root, stop, depth, sampled[selected], evaluate, total_values, root_action_sums,
            ))
            start = stop
        return tuple(snapshots)

    def _snapshot(
        self, belief, subgame, root, iterations, depth, sampled_policy, evaluate, total_values, root_action_sums,
    ):
        average_policy = {
            key: action_policy(info.actions, info.average[info.actions]) for key, info in subgame.infos.items()
        }
        root_action_wdls = None
        if root_action_sums is not None:
            masses = defaultdict(float)
            for key, world in zip(root.info, root.worlds, strict=True):
                masses[key] += world.weight
            root_action_wdls = {
                key: {action: wdl / (masses[key] * iterations) for action, wdl in candidates.items()}
                for key, candidates in root_action_sums.items()
            }
            if self.win_tolerance is not None:
                sampled_policy = sampled_policy.copy()
                for key, candidates in root_action_wdls.items():
                    average_policy[key] = prefer_wins(average_policy[key], candidates, self.win_tolerance)
                    sampled_policy[key] = prefer_wins(sampled_policy[key], candidates, self.win_tolerance)
        values = {}
        for viewer in (0, 1):
            grouped = defaultdict(list)
            for index, world in enumerate(root.worlds):
                grouped[world.histories[viewer]].append(index)
            for key, indices in grouped.items():
                weights = normalize([root.worlds[index].weight for index in indices])
                values[key] = np.average(total_values[indices, viewer] / iterations, axis=0, weights=weights)
        return BeliefSearchResult(
            belief, average_policy, sampled_policy, values, evaluate, depth, subgame.states, self.reward,
            root_action_wdls, self.win_tolerance,
        )
