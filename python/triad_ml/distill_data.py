"""Teacher labels from paired games played by the teacher and direct student."""

import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from .belief import ReBeLSearch
from .decks import child_seed
from .experiment import _scenario
from .opponents import random_policy
from .play import advance_chance, advance_move
from .runtime import wdl_from_scores
from .scenarios import RULE_PROFILES, synthetic_request
from .search import PUCTSearch, sample_action
from .strict_search import NetworkPlanner, StrictWinPlanner
from .training import TorchEvaluator, load_models


def _teacher_behavior(family: int, seat: int) -> bool:
    # One game per behavior per pair, with seats reversed on every four-family block.
    return (family // 4 + seat) % 2 == 0


def collect_match(index, *, configuration, seed, teacher, student_logits, frozen):
    """Label each learner turn while playing either search or direct policy for the whole match."""
    family, seat = divmod(index, 2)
    cycle, profile = divmod(family, len(RULE_PROFILES))
    information = "observed" if (profile + cycle) % 2 else "full"
    request = synthetic_request(seed, family, information)
    match_seed = child_seed(seed, family)
    game, belief, private = _scenario(request, information == "observed", match_seed, configuration["particles"])
    information = "full" if belief is None else "observed"
    use_teacher = _teacher_behavior(family, seat)
    opponent = "random" if (family // 2) % 2 == 0 else "historical"
    rng = np.random.default_rng(match_seed)
    search = StrictWinPlanner(teacher, frozen, historical_simulations=configuration["simulations"])
    student = NetworkPlanner(student_logits)
    if belief is None:
        rival = PUCTSearch(frozen, simulations=configuration["simulations"])
    else:
        rival = ReBeLSearch(frozen, depth=configuration["depth"], iterations=configuration["iterations"])

    rows = []
    while game.scores() is None:
        belief, private = advance_chance(game, belief, private)
        actor = game.turn()
        behavior = None
        if actor == seat:
            if belief is None:
                target = search.search(game)
                played = target if use_teacher else student.search(game)
                payload = None
            else:
                history = private[actor]
                target = search.search_observed(belief, history)
                played = target if use_teacher else student.search_observed(belief, history)
                payload = belief.payload()
            action, behavior = played.action, played.behavior
            rows.append({
                "observation": game.observe(actor, full=belief is None), "belief": payload,
                "legal": game.legal_actions(), "pi": target.policy.tolist(),
                "teacher_action": target.action, "played_action": action,
                "teacher_win_probability": target.win_probability, "value": None,
            })
        elif opponent == "random":
            action = sample_action(random_policy(game), rng)
            behavior = lambda world: random_policy(world.game)
        elif belief is None:
            action = sample_action(rival.search(game, rng=rng).policy, rng)
        else:
            rival_result = rival.search(belief, rng=rng)
            policy = rival_result.continuation_policy(private[actor], sampled=True)
            action = sample_action(policy, rng)
            behavior = lambda world: rival_result.policy_for(world, sampled=True)
        belief, private = advance_move(game, action, belief, private, behavior)

    scores = game.scores()
    wdl = wdl_from_scores(scores, seat)
    for row in rows:
        row["wdl"] = wdl
    return {
        "index": index, "family": family, "seat": seat,
        "behavior": "teacher" if use_teacher else "student", "information": information,
        "opponent": opponent, "outcome": ("win", "draw", "loss")[wdl.index(1.0)], "moves": rows,
    }


def _make_runner(run, configuration, seed, device, student_checkpoint):
    import torch

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    teacher_checkpoint = run / "final.pt"
    teacher_model, _ = load_models(teacher_checkpoint, device)
    frozen_model, _ = load_models(run / "supervised.pt", device)
    teacher = TorchEvaluator(teacher_model, device)
    frozen = TorchEvaluator(frozen_model, device)
    if student_checkpoint.resolve() == teacher_checkpoint.resolve():
        student = teacher
    else:
        student_model, _ = load_models(student_checkpoint, device)
        student = TorchEvaluator(student_model, device)
    return partial(collect_match, configuration=configuration, seed=seed, teacher=teacher,
                   student_logits=student.policy_logits, frozen=frozen)


def _init_worker(*runner_args):
    global _worker_match
    _worker_match = _make_runner(*runner_args)


def _run_worker_match(index):
    return _worker_match(index)


def iter_distillation_matches(
    run, *, seed: int, games: int, device: str = "cpu", workers: int = 1,
    start: int = 0, student_checkpoint=None,
):
    """Yield an ordered, deterministic range of new games, with one evaluator per worker."""
    if seed < 0 or start < 0 or games < 1 or workers < 1:
        raise ValueError("seed and start must be nonnegative, and games and workers must be positive")
    run = Path(run)
    configuration = json.loads((run / "configuration.json").read_text())
    if configuration["seed"] <= seed <= configuration["seed"] + 3:
        raise ValueError("distillation seed must differ from the teacher, validation, self-play and evaluation seeds")
    checkpoint = run / "final.pt" if student_checkpoint is None else Path(student_checkpoint)
    runner_args = run, configuration, seed, device, checkpoint
    indices = range(start, start + games)
    if workers == 1:
        yield from map(_make_runner(*runner_args), indices)
        return
    with ProcessPoolExecutor(max_workers=min(workers, games), mp_context=get_context("spawn"),
                             initializer=_init_worker, initargs=runner_args) as pool:
        yield from pool.map(_run_worker_match, indices)


def collect_distillation(run, **options):
    """Return training rows plus per-match provenance for an entire collection."""
    matches = []
    moves = []
    counts = Counter()
    for match in iter_distillation_matches(run, **options):
        rows = match.pop("moves")
        matches.append({**match, "examples": len(rows)})
        moves.extend(rows)
        counts[match["behavior"]] += 1
    return {"moves": moves, "matches": matches, "behavior_counts": dict(counts)}
