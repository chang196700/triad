"""Collect search demonstrations, distill a policy, and rerun the match benchmarks."""

import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from functools import partial
from hashlib import sha256
from shutil import copy2
from time import perf_counter
from types import SimpleNamespace

from .augmentation import augment_move_rows
from .distill_data import iter_distillation_matches
from .distillation import fit_policy_distillation
from .experiment import _check_exports
from .strict_evaluation import run_strict_evaluation
from .training import atomic_json, load_models, save_checkpoint


def _rollout_shard(job, *, source, split, seed):
    device, start, count, workers = job
    rows = []
    for row in iter_distillation_matches(source, seed=seed, games=count, device=device,
                                         workers=workers, start=start):
        rows.append(row)
        if len(rows) % 50 == 0 or len(rows) == count:
            print(f"{split} rollouts on {device}: {len(rows)}/{count}", flush=True)
    return rows


def _collect(args, name, seed, count, hashes):
    path = args.output / f"distill-{name}.json"
    metadata = {"seed": seed, "games": count, **hashes}
    if path.is_file():
        previous = json.loads(path.read_text())
        if previous["metadata"] == metadata:
            return previous["matches"]

    devices = args.rollout_device or [args.device]
    if len(set(devices)) != len(devices):
        raise ValueError("rollout devices must be distinct")
    if len(devices) > min(count, args.workers):
        raise ValueError("each rollout device needs at least one match and one worker")
    jobs = []
    start = 0
    for index, device in enumerate(devices):
        size = count // len(devices) + (index < count % len(devices))
        workers = args.workers // len(devices) + (index < args.workers % len(devices))
        jobs.append((device, start, size, workers))
        start += size

    rollouts = partial(_rollout_shard, source=args.source, split=name, seed=seed)
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        matches = [match for shard in pool.map(rollouts, jobs) for match in shard]
    if len(matches) != count:
        raise RuntimeError(f"{name} rollout returned {len(matches)} of {count} matches")
    atomic_json(path, {"metadata": metadata, "matches": matches})
    return matches


def _evaluate(args, run, filename, *, learner_search="network", seed=None):
    report = args.output / filename
    run_strict_evaluation(SimpleNamespace(
        run=run, device=args.device, workers=min(args.workers, 10), seed=seed, games=None,
        learner_search=learner_search, report=report,
    ))
    return json.loads(report.read_text())


def _counts(matches):
    return {
        "matches": len(matches),
        "behavior": dict(Counter(match["behavior"] for match in matches)),
        "information": dict(Counter(match["information"] for match in matches)),
        "positions": sum(len(match["moves"]) for match in matches),
    }


def _overall(report):
    return {**report["groups"]["overall"], "win_rate": report["strict_win_rate"],
            "seed": report["seed"], "games": report["games"]}


def run_distillation(args):
    import torch

    if args.source.resolve() == args.output.resolve():
        raise ValueError("choose a different output directory for distilled weights")
    configuration = json.loads((args.source / "configuration.json").read_text())
    if args.seed < 0 or configuration["seed"] + 3 in (args.seed, args.seed + 1, args.seed + 2):
        raise ValueError("choose a nonnegative distillation seed disjoint from the reference benchmark")
    if args.lr <= 0 or args.value_weight < 0:
        raise ValueError("learning rate must be positive and value weight nonnegative")

    args.output.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    hashes = {name: sha256((args.source / filename).read_bytes()).hexdigest()
              for name, filename in (("teacher_sha256", "final.pt"), ("opponent_sha256", "supervised.pt"))}
    training = _collect(args, "train", args.seed, args.games, hashes)
    validation = _collect(args, "validation", args.seed + 1, args.validation_games, hashes)
    train_rows = [row for match in training for row in match["moves"]]
    validation_rows = [row for match in validation for row in match["moves"]]
    transformed = list(augment_move_rows(train_rows, samples_per_row=args.augment_moves, seed=args.seed))
    train_rows.extend(transformed)

    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    teacher, deck = load_models(args.source / "final.pt", args.device)
    student = deepcopy(teacher)
    print(f"Distilling {len(train_rows)} training positions with {len(validation_rows)} validation positions",
          flush=True)
    fit = fit_policy_distillation(
        student, teacher, train_rows, validation_rows, args.device, epochs=args.epochs,
        batch_size=args.batch_size, lr=args.lr, seed=args.seed, value_weight=args.value_weight,
    )
    distilled = {**configuration, "distillation": {
        "source": str(args.source), **hashes, "train_seed": args.seed, "validation_seed": args.seed + 1,
        "games": args.games, "validation_games": args.validation_games, "epochs": args.epochs,
        "batch_size": args.batch_size, "lr": args.lr, "value_weight": args.value_weight,
        "augment_moves": args.augment_moves, "best_epoch": fit["best_epoch"],
    }}
    atomic_json(args.output / "configuration.json", distilled)
    checkpoint = save_checkpoint(args.output, "final", student, deck, distilled)
    copy2(args.source / "supervised.pt", args.output / "supervised.pt")
    probe = args.output / "validation-teacher.json"
    copy2(args.source / probe.name, probe)
    eval_rows = json.loads(probe.read_text())
    artifacts, parity = _check_exports(student, deck, args.output, eval_rows, args.device)

    print("Checking direct moves on the reference and a fresh match suite", flush=True)
    before = _evaluate(args, args.source, "baseline-network-report.json")
    after = _evaluate(args, args.output, "network-argmax-report.json")
    fresh_before = _evaluate(args, args.source, "baseline-network-fresh.json", seed=args.seed + 2)
    fresh_after = _evaluate(args, args.output, "network-fresh.json", seed=args.seed + 2)
    search = _evaluate(args, args.output, "strict-report.json", learner_search="strict-win")
    report = {
        "configuration": distilled, "training": _counts(training), "validation": _counts(validation),
        "augmented_positions": len(transformed), "fit": fit,
        "evaluation": {
            "reference_before": _overall(before), "reference_after": _overall(after),
            "fresh_before": _overall(fresh_before), "fresh_after": _overall(fresh_after),
            "strict_search_after": _overall(search),
        },
        "onnx": parity, "models": artifacts, "seconds": perf_counter() - started,
    }
    output = args.output / "distillation-report.json"
    atomic_json(output, report)
    return {"checkpoint": str(checkpoint), "report": str(output), **report["evaluation"]}
