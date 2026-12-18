"""Compare legal-logit argmax policies on paired games against a frozen league."""

import json
from collections import defaultdict
from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import file_digest
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

from .reward import validate_risk_alpha
from .strict_evaluation import OUTCOMES, _match
from .training import TorchEvaluator, load_models


def _checkpoint(path):
    path = Path(path)
    return path / "final.pt" if path.is_dir() else path


def _digest(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def _group_keys(match):
    mode, opponent = match["information"], match["opponent"]
    return "overall", mode, opponent, f"{opponent}/{mode}"


def _make_direct_matcher(checkpoints, historical, configuration, seed, alpha, device):
    import torch

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    frozen = TorchEvaluator(load_models(historical, device)[0], device)
    runners = []
    for checkpoint in checkpoints:
        evaluator = TorchEvaluator(load_models(checkpoint, device)[0], device)
        learner = SimpleNamespace(policy_logits=partial(evaluator.policy_logits, risk_alpha=alpha))
        runners.append(partial(_match, configuration=configuration, seed=seed, learner=learner,
                               frozen=frozen, learner_search="network"))
    return lambda index: [runner(index) for runner in runners]


def _init_direct_worker(*options):
    global _direct_matcher
    _direct_matcher = _make_direct_matcher(*options)


def _paired_match(index):
    return _direct_matcher(index)


def _paired_matches(games, workers, options):
    if workers == 1:
        import torch

        threads = torch.get_num_threads()
        precision = torch.get_float32_matmul_precision()
        tf32 = torch.backends.cuda.matmul.allow_tf32
        try:
            yield from map(_make_direct_matcher(*options), range(games))
        finally:
            torch.set_num_threads(threads)
            torch.set_float32_matmul_precision(precision)
            torch.backends.cuda.matmul.allow_tf32 = tf32
        return
    with ProcessPoolExecutor(max_workers=min(workers, games), mp_context=get_context("spawn"),
                             initializer=_init_direct_worker, initargs=options) as pool:
        chunksize = max(1, min(8, games // (4 * workers)))
        yield from pool.map(_paired_match, range(games), chunksize=chunksize)


def evaluate_direct_checkpoints(
    checkpoints: Mapping[str, str | Path], reference: str | Path,
    *, seed: int, games: int, workers: int = 1, alpha: float = 0.5, device: str = "cpu",
) -> dict:
    """Score the same games against frozen random and historical search opponents.

    The first entry of ``checkpoints`` is the paired baseline. Learners always
    select the highest-scoring legal action. Both seats of a family share its
    cards, starter, information and opponent policy.
    """
    if seed < 0 or min(games, workers) < 1 or not checkpoints:
        raise ValueError("a nonnegative seed and positive game, worker, and checkpoint counts are required")
    validate_risk_alpha(alpha)
    device = str(device)
    paths = {name: _checkpoint(path) for name, path in checkpoints.items()}
    reference = Path(reference)
    config = json.loads((reference / "configuration.json").read_text())
    budgets = {key: config[key] for key in ("particles", "simulations", "depth", "iterations")}
    historical = reference / "supervised.pt"
    started = perf_counter()
    matches = {name: [] for name in paths}
    options = tuple(paths.values()), historical, budgets, seed, float(alpha), device
    for index, paired in enumerate(_paired_matches(games, workers, options)):
        for name, row in zip(paths, paired, strict=True):
            matches[name].append({"index": index, **row})

    baseline = next(iter(paths))
    candidates, comparisons = {}, {}
    for name, rows in matches.items():
        groups = defaultdict(lambda: dict.fromkeys(OUTCOMES, 0))
        paired_counts = defaultdict(lambda: {"games": 0, "wins_gained": 0, "wins_lost": 0})
        for row, base in zip(rows, matches[baseline], strict=True):
            keys = _group_keys(row)
            if keys != _group_keys(base) or (row["family"], row["seat"]) != (base["family"], base["seat"]):
                raise RuntimeError("paired argmax evaluations disagree on scenario or opponent")
            won, before = row["outcome"] == "win", base["outcome"] == "win"
            for group in keys:
                groups[group][row["outcome"]] += 1
                paired_counts[group]["games"] += 1
                paired_counts[group]["wins_gained"] += won and not before
                paired_counts[group]["wins_lost"] += before and not won
        candidates[name] = {
            "checkpoint": str(paths[name]), "checkpoint_sha256": _digest(paths[name]),
            "win_rate": groups["overall"]["win"] / games, "groups": dict(groups), "matches": rows,
        }
        if name != baseline:
            comparisons[name] = {
                group: {**counts, "win_rate_delta": (counts["wins_gained"] - counts["wins_lost"]) / counts["games"]}
                for group, counts in paired_counts.items()
            }
    return {
        "seed": seed, "games": games, "alpha": float(alpha), "device": device,
        "learner_policy": "legal_policy_logit_argmax", "baseline": baseline,
        "opponents": {"random": "uniform_legal", "historical": str(historical)},
        "historical_sha256": _digest(historical), "opponent_budgets": budgets,
        "candidates": candidates, "comparisons": comparisons, "seconds": perf_counter() - started,
    }
