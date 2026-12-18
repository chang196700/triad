"""Paired deck targets estimated from observation-only ReBeL rollouts."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import file_digest
from itertools import product
from multiprocessing import get_context
from pathlib import Path
from random import Random

import numpy as np

from .belief import PublicBelief, ReBeLSearch, private_histories
from .decks import child_seed, validate_deck
from .play import advance_chance, advance_move
from .runtime import game_from_request, opening_features, wdl_from_scores
from .scenarios import RULE_PROFILES, lineup
from .search import sample_action
from .training import TorchEvaluator, load_models


_SETUP_RULES = {"all_open", "random", "draft", "roulette", "swap"}
OBSERVED_RULE_PROFILES = tuple(
    profile for profile in RULE_PROFILES if not _SETUP_RULES.intersection(profile)
)
_worker_teacher = None


def _bank(rng, public_slots, count):
    common = lineup(rng)
    decks = {}
    while len(decks) < count:
        candidate = lineup(rng)
        for slot in public_slots:
            candidate[slot - 1] = common[slot - 1]
        deck = validate_deck(candidate, "generated deck")
        decks.setdefault(deck, candidate)
    return list(decks.values())


def _rollout(game, belief, teacher, seed):
    rng = np.random.default_rng(seed)
    private = private_histories(game)
    while (scores := game.scores()) is None:
        if game.chance_kind() is not None:
            belief, private = advance_chance(game, belief, private)
            # Several rematch reveal outcomes can expose the same already-known cards.
            unique = {}
            for world in belief.worlds:
                key = (world.game.state_key(), world.histories)
                previous = unique.get(key)
                unique[key] = world if previous is None else previous.with_weight(previous.weight + world.weight)
            belief = PublicBelief(tuple(unique.values()))
        answer = teacher.search(belief, rng)
        viewer = game.turn()
        decision = answer.decision(game, private[viewer], sampled=True)
        action = sample_action(decision.policy, rng)
        belief, private = advance_move(
            game, action, belief, private,
            policy=lambda world: answer.policy_for(world, sampled=True),
        )
    return wdl_from_scores(scores, 0)


def _group(task, teacher):
    index, seed, rules, candidates, opponent_types, repeats = task
    family, seat = divmod(index, 2)
    group_seed = child_seed(seed, family)
    rng = Random(group_seed)
    revealed = {
        side: sorted(rng.sample(range(1, 6), 3)) if "three_open" in rules else []
        for side in ("me", "opponent")
    }
    own_decks = _bank(rng, revealed["me"], candidates)
    opponent_decks = _bank(rng, revealed["opponent"], opponent_types)
    opponent = opponent_decks[0]
    repeat_seeds = [child_seed(group_seed, i + 1) for i in range(repeats)]
    setup = {
        "phase": "position", "information": "observed", "rules": list(rules),
        "first": "me" if seat == 0 else "opponent", "revealed": revealed,
    }
    worlds = [
        game_from_request({**setup, "me": mine, "opponent": theirs}, group_seed)
        for mine, theirs in product(own_decks, opponent_decks)
    ]
    prior = PublicBelief.from_games(worlds)
    rows = []
    for candidate, mine in enumerate(own_decks):
        request = {**setup, "me": mine, "opponent": opponent}
        start = worlds[candidate * opponent_types]
        row = opening_features(start, "observed")
        outcomes = [
            _rollout(game_from_request(request, child_seed(draw, 0)), prior, teacher, child_seed(draw, 1))
            for draw in repeat_seeds
        ]
        # Deck inference knows the candidate's own hand while ReBeL uses the joint public prior.
        conditional = [(1 / opponent_types, [mine, theirs], None) for theirs in opponent_decks]
        row.update(candidate=candidate, wdl=np.mean(outcomes, axis=0).tolist(), beliefs=conditional)
        rows.append(row)
    return {
        "index": index,
        "family": family,
        "profile": "+".join(rules) or "standard",
        "rules": list(rules),
        "information": "observed",
        "first": seat == 0,
        "opponent": opponent,
        "rows": rows,
        "attempted": candidates,
        "estimated": len(rows),
        "skipped": 0,
        "solver": "rebel_rollouts",
    }


def _teacher(checkpoint, depth, iterations):
    move, _ = load_models(checkpoint, "cpu")
    return ReBeLSearch(TorchEvaluator(move.eval(), "cpu"), depth=depth, iterations=iterations)


def _initialize_worker(checkpoint, depth, iterations):
    import torch

    global _worker_teacher
    torch.set_num_threads(1)
    _worker_teacher = _teacher(checkpoint, depth, iterations)


def _worker_group(task):
    return _group(task, _worker_teacher)


def generate_observed_groups(
    checkpoint, *, seed, groups, candidates=3, repeats=2, opponent_types=2, depth=1,
    iterations=4, workers=1, start=0, rule_profiles=OBSERVED_RULE_PROFILES, progress=None,
):
    """Use paired starter contexts and report each completion in the caller process."""
    import torch

    if min(seed, start) < 0 or min(groups, depth, iterations, workers) < 1:
        raise ValueError("seeds and starts must be nonnegative; counts and search budgets must be positive")
    if min(candidates, repeats, opponent_types) < 2:
        raise ValueError("observed labels need at least two candidates, opponent types, and rollouts")
    profiles = tuple(tuple(profile) for profile in rule_profiles)
    if not profiles or any(_SETUP_RULES.intersection(profile) for profile in profiles):
        raise ValueError("observed rollout profiles must start from hidden, resolved lineups")

    checkpoint = Path(checkpoint).resolve()
    with checkpoint.open("rb") as source:
        checksum = file_digest(source, "sha256").hexdigest()
    configuration = {
        "schema": 1,
        "teacher": "frozen_rebel_sampled",
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": checksum,
        "seed": seed,
        "start": start,
        "groups": groups,
        "candidates": candidates,
        "opponent_types": opponent_types,
        "rollouts_per_candidate": repeats,
        "public_prior": "uniform_product",
        "row_prior": "conditioned_on_candidate_hand",
        "rules": [list(profile) for profile in profiles],
        "depth": depth,
        "iterations": iterations,
    }
    tasks = (
        (index, seed, profiles[(index // 2) % len(profiles)], candidates, opponent_types, repeats)
        for index in range(start, start + groups)
    )

    def collect(results):
        data = []
        for group in results:
            data.append(group)
            if progress is not None:
                progress(len(data), groups)
        return data

    if workers > 1:
        with ProcessPoolExecutor(
            max_workers=min(workers, groups), mp_context=get_context("spawn"),
            initializer=_initialize_worker, initargs=(checkpoint, depth, iterations),
        ) as pool:
            futures = [pool.submit(_worker_group, task) for task in tasks]
            data = collect(future.result() for future in as_completed(futures))
            data.sort(key=lambda group: group["index"])
    else:
        previous_threads = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            teacher = _teacher(checkpoint, depth, iterations)
            data = collect(_group(task, teacher) for task in tasks)
        finally:
            torch.set_num_threads(previous_threads)

    counts = Counter()
    for group in data:
        counts[group["profile"]] += group["estimated"]
    return {
        "configuration": configuration,
        "groups": data,
        "coverage": {
            "mode": "observed",
            "estimated_rows": sum(counts.values()),
            "rollouts": sum(counts.values()) * repeats,
            "estimated_rows_by_profile": dict(counts),
        },
    }
