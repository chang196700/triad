"""Evaluate the strict-win planner against the frozen reference opponents."""

import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context
from time import perf_counter

import numpy as np

from .belief import ReBeLSearch
from .decks import child_seed
from .experiment import _scenario
from .opponents import random_policy
from .play import advance_chance, advance_move
from .scenarios import synthetic_request
from .search import PUCTSearch, sample_action
from .strict_search import NetworkPlanner, ReBeLPlanner, StrictWinPlanner
from .training import TorchEvaluator, atomic_json, load_models

OUTCOMES = ("win", "draw", "loss")


def _match(index, *, configuration, seed, learner, frozen, learner_search="strict-win"):
    family, seat = divmod(index, 2)
    request = synthetic_request(seed, family, "observed" if family % 2 else "full")
    match_seed = child_seed(seed, family)
    game, belief, private = _scenario(
        request, request["information"] == "observed", match_seed, configuration["particles"],
    )
    information = "full" if belief is None else "observed"
    opponent = "random" if (family // 2) % 2 == 0 else "historical"
    rng = np.random.default_rng(match_seed)
    if learner_search == "network":
        planner = NetworkPlanner(learner.policy_logits)
    elif learner_search == "rebel":
        planner = ReBeLPlanner(learner, full_information=belief is None)
    else:
        planner = StrictWinPlanner(learner, frozen, historical_simulations=configuration["simulations"])
    if belief is None:
        rival = PUCTSearch(frozen, simulations=configuration["simulations"])
    else:
        rival = ReBeLSearch(frozen, depth=configuration["depth"], iterations=configuration["iterations"])
    depths = Counter()
    while game.scores() is None:
        belief, private = advance_chance(game, belief, private)
        actor = game.turn()
        behavior = None
        if actor == seat:
            decision = planner.search(game) if belief is None else planner.search_observed(belief, private[actor])
            action, behavior = decision.action, decision.behavior
            if decision.depth is not None:
                depths[decision.depth] += 1
        elif opponent == "random":
            action = sample_action(random_policy(game), rng)
            behavior = lambda world: random_policy(world.game)
        elif belief is None:
            action = sample_action(rival.search(game, rng=rng).policy, rng)
        else:
            rival_result = rival.search(belief, rng=rng)
            action = sample_action(rival_result.continuation_policy(private[actor], sampled=True), rng)
            behavior = lambda world: rival_result.policy_for(world, sampled=True)
        belief, private = advance_move(game, action, belief, private, behavior)
    score = game.scores()
    difference = score[seat] - score[1 - seat]
    outcome = "win" if difference > 0 else "loss" if difference < 0 else "draw"
    return {"family": family, "seat": seat, "information": information,
            "opponent": opponent, "outcome": outcome, "learner_rebel_depths": dict(depths)}


def _make_runner(run, device, configuration, seed, learner_search):
    import torch

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    move, _ = load_models(run / "final.pt", device)
    supervised, _ = load_models(run / "supervised.pt", device)
    return partial(_match, configuration=configuration, seed=seed,
                   learner=TorchEvaluator(move, device), frozen=TorchEvaluator(supervised, device),
                   learner_search=learner_search)


def _init_worker(*runner_args):
    global _worker_match
    _worker_match = _make_runner(*runner_args)


def _match_in_worker(index):
    return _worker_match(index)


def _matches(count, workers, *runner_args):
    if workers == 1:
        yield from map(_make_runner(*runner_args), range(count))
        return
    # The CFR traversal is CPU-bound Python. Spawn workers so CUDA inference
    # initializes separately instead of inheriting a parent CUDA context.
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"),
                             initializer=_init_worker, initargs=runner_args) as pool:
        yield from pool.map(_match_in_worker, range(count))


def run_strict_evaluation(args):
    config = json.loads((args.run / "configuration.json").read_text())
    seed = args.seed if args.seed is not None else config.get("evaluation_seed", config["seed"] + 3)
    count = args.games if args.games is not None else config["eval_games"]
    if seed < 0:
        raise ValueError("seed must be nonnegative")
    checkpoint = args.run / "final.pt"
    started = perf_counter()
    matches = []
    groups = defaultdict(lambda: dict.fromkeys(OUTCOMES, 0))
    for match in _matches(count, args.workers, args.run, args.device, config, seed, args.learner_search):
        matches.append(match)
        for group in ("overall", match["opponent"], match["information"],
                      f'{match["opponent"]}/{match["information"]}'):
            groups[group][match["outcome"]] += 1
        if len(matches) % 10 == 0 or len(matches) == count:
            print(f"{len(matches)}/{count}: {groups['overall']}", flush=True)
    overall = groups["overall"]
    report = {
        "checkpoint": str(checkpoint),
        "seed": seed, "games": count,
        "learner_search": args.learner_search,
        "strict_win_rate": overall["win"] / count,
        "reached_90_percent": 10 * overall["win"] >= 9 * count,
        "groups": dict(groups), "matches": matches,
        "reference_opponent_search": {
            "puct_simulations": config["simulations"], "rebel_depth": config["depth"],
            "rebel_iterations": config["iterations"], "particles": config["particles"],
        },
        "seconds": perf_counter() - started,
    }
    if args.learner_search == "network":
        report["learner_policy"] = "legal_policy_logit_argmax"
    else:
        report["learner_rebel_budget"] = {
            "early_depth": 2, "early_iterations": 16,
            "late_depth": 3, "late_iterations": 24, "late_empty_cells": 4,
            "state_budget": 80_000, "strategy": "sampled_iteration",
        }
    default_name = {
        "strict-win": "strict-report.json", "rebel": "all-rebel-report.json",
        "network": "network-argmax-report.json",
    }[args.learner_search]
    output = args.report or args.run / default_name
    atomic_json(output, report)
    return {"report": str(output), "win_rate": report["strict_win_rate"], **overall}
