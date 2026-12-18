"""Train the deck evaluator independently of the move policy."""

import json
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from shutil import copy2
from time import perf_counter

from .decks import child_seed
from .training import atomic_json, load_models, save_checkpoint

GROUPS_VERSION = 1


def _exact_data(directory, split, *, seed, groups, candidates, nodes, workers):
    from .deck_training_data import iter_exact_deck_groups

    path = directory / f"{split}-deck-groups.json"
    config = {"version": GROUPS_VERSION, "seed": seed, "groups": groups,
              "candidates": candidates, "node_limit": nodes}
    if path.is_file():
        cached = json.loads(path.read_text())
        if cached["configuration"] == config:
            return cached

    coverage = defaultdict(lambda: {"groups": 0, "usable": 0, "attempted": 0, "exact": 0})
    usable = []
    row_count = 0
    indexed = iter_exact_deck_groups(
        seed=seed, groups=groups, candidates=candidates, node_limit=nodes, workers=workers,
    )
    for index, group in enumerate(indexed, 1):
        group_counts = coverage["+".join(group["rules"]) or "standard"]
        group_counts["groups"] += 1
        group_counts["attempted"] += group["attempted"]
        group_counts["exact"] += group["exact"]
        # Evaluating an incomplete group can credit an inferior deck as the best.
        if len(group["rows"]) == candidates:
            usable.append(group)
            group_counts["usable"] += 1
            row_count += len(group["rows"])
        if index % 200 == 0 or index == groups:
            print(f"{split}: {index}/{groups} contexts, {len(usable)} complete, {row_count} openings",
                  flush=True)
    if not usable:
        raise RuntimeError(f"{split}: no complete exact candidate groups within the node budget")
    result = {"configuration": config, "groups": usable, "coverage": dict(coverage)}
    atomic_json(path, result)
    return result


def _observed_data(directory, split, checkpoint, checksum, *, seed, groups, repeats, workers):
    from .deck_observed_data import OBSERVED_RULE_PROFILES, generate_observed_groups

    path = directory / f"{split}-observed-deck-groups.json"
    config = {
        "version": GROUPS_VERSION, "source_sha256": checksum, "seed": seed, "groups": groups,
        "candidates": 3, "opponent_types": 2, "repeats": repeats, "depth": 1, "iterations": 4,
        "rules": [list(profile) for profile in OBSERVED_RULE_PROFILES],
    }
    if path.is_file():
        cached = json.loads(path.read_text())
        if cached["cache_configuration"] == config:
            return cached

    print(f"{split} observed: generating {groups} contexts with {repeats} ReBeL games per candidate",
          flush=True)

    def progress(completed, total):
        if completed % 20 == 0 or completed == total:
            print(f"{split} observed: {completed}/{total} contexts", flush=True)

    result = generate_observed_groups(
        checkpoint, seed=seed, groups=groups, candidates=config["candidates"],
        opponent_types=config["opponent_types"], repeats=repeats, depth=config["depth"],
        iterations=config["iterations"], workers=workers, progress=progress,
    )
    print(f"{split} observed: {result['coverage']['rollouts']} games complete", flush=True)
    result["cache_configuration"] = config
    atomic_json(path, result)
    return result


def _benchmark(baseline, candidate, groups, device):
    from .deck_training import measure_deck_model

    subsets = defaultdict(list)
    subsets["overall"] = groups
    for group in groups:
        subsets["first" if group["first"] else "second"].append(group)
        subsets["+".join(group["rules"]) or "standard"].append(group)
    return {
        key: {"source": measure_deck_model(baseline, subset, device),
              "optimized": measure_deck_model(candidate, subset, device)}
        for key, subset in subsets.items()
    }


def _export_probe(source, groups, observed_groups):
    from .runtime import game_from_request

    openings = [row for group in groups[:8] for row in group["rows"]][:8]
    if observed_groups:
        observed_openings = [row for group in observed_groups[:4] for row in group["rows"]]
        openings = openings[:4] + observed_openings[:4]
    probe = source / "validation-teacher.json"
    if probe.is_file():
        moves = json.loads(probe.read_text())["moves"][:8]
    else:
        moves = [
            {"observation": game_from_request({
                "me": row["own"], "opponent": row["opponent"], "information": "full",
                "first": "me" if row["first"] else "opponent",
            }, index).observe(full=True)}
            for index, row in enumerate(openings)
        ]
    return {"decks": openings, "moves": moves}


def run_deck_training(args):
    import torch
    from .deck_training import calibrate_deck_model, fit_deck_model
    from .experiment import _check_exports
    from .models import DeckModel
    from .onnx_backend import MOVE_INPUTS, MOVE_RISK_INPUTS

    if args.seed < 0 or not 2 <= args.candidates <= 27:
        raise ValueError("use a nonnegative seed and 2 to 27 candidates per group")
    if args.observed_groups < 0 or (args.observed_groups and args.observed_repeats < 2):
        raise ValueError("observed group count must be nonnegative with at least two games per candidate")
    if args.source.resolve() == args.output.resolve():
        raise ValueError("use a different output directory from the source run")
    device = torch.device(args.device)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("training device must be cpu or cuda")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA training requested but CUDA is unavailable")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(args.seed)

    started = perf_counter()
    checkpoint = args.source / "final.pt"
    cfg = torch.load(checkpoint, map_location="cpu", weights_only=True)["configuration"]
    cfg["deck_model"] = {**cfg["deck_model"], "matchup_features": True}
    split_sizes = {"train": args.train_groups, "validation": args.validation_groups,
                   "calibration": args.calibration_groups, "test": args.test_groups}
    split_seeds = {split: child_seed(args.seed, index) for index, split in enumerate(split_sizes)}
    observed_holdout = 2 * max(1, args.observed_groups // 8)
    observed_sizes = {split: args.observed_groups if split == "train" else observed_holdout
                      for split in split_sizes} if args.observed_groups else {}
    observed_seeds = {split: child_seed(args.seed, index + len(split_sizes))
                      for index, split in enumerate(observed_sizes)}
    if observed_sizes:
        observed_sizes["test"] += 2 * (observed_holdout // 4)
        observed_seeds["test"] = child_seed(args.seed, len(split_sizes) + len(observed_sizes))
        cfg["deck_model"]["observed_calibration"] = True
    checksum = sha256(checkpoint.read_bytes()).hexdigest()
    cfg["deck_training"] = {
        "source": str(args.source), "source_sha256": checksum,
        "groups": split_sizes, "split_seeds": split_seeds, "candidates": args.candidates,
        "exact_nodes": args.exact_nodes, "epochs": args.epochs, "batch_size": args.batch_size,
        "lr": args.lr, "ranking_weight": args.ranking_weight,
        "observed_groups": observed_sizes, "observed_split_seeds": observed_seeds,
        "observed_repeats": args.observed_repeats,
    }
    directory = args.output
    directory.mkdir(parents=True, exist_ok=True)
    settings = directory / "configuration.json"
    if settings.is_file() and cfg != json.loads(settings.read_text()):
        raise ValueError("output has a different run configuration; use a new output directory")
    atomic_json(settings, cfg)

    data = {
        split: _exact_data(directory, split, seed=split_seeds[split], groups=count,
                           candidates=args.candidates, nodes=args.exact_nodes, workers=args.workers)
        for split, count in split_sizes.items()
    }
    observed = {
        split: _observed_data(directory, split, checkpoint, checksum, seed=observed_seeds[split],
                              groups=count, repeats=args.observed_repeats, workers=args.workers)
        for split, count in observed_sizes.items()
    }

    def groups_for(split):
        return data[split]["groups"] + observed.get(split, {}).get("groups", [])

    def progress(metrics):
        validation = metrics["validation"]
        print(f"Deck epoch {metrics['epoch']}/{args.epochs} "
              f"validation WDL NLL {validation['wdl_log_loss']:.4f}, "
              f"pairwise accuracy {validation['pairwise_accuracy']}", flush=True)

    move, baseline = load_models(checkpoint, device)
    candidate = DeckModel(**cfg["deck_model"]).to(device)
    missing, unexpected = candidate.load_state_dict(baseline.state_dict(), strict=False)
    if unexpected or set(missing) - {"matchup_projection.weight", "observed_wdl_calibration"}:
        raise ValueError(f"incompatible source deck model with missing {missing} and unexpected {unexpected}")
    print(f"Training deck model on {device}", flush=True)
    fit = fit_deck_model(
        candidate, groups_for("train"), groups_for("validation"), device,
        epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, seed=args.seed,
        ranking_weight=args.ranking_weight, progress=progress,
    )
    calibration = calibrate_deck_model(candidate, groups_for("calibration"), device)
    observed_calibration = (
        calibrate_deck_model(candidate, observed["calibration"]["groups"], device, observed_only=True)
        if observed else None
    )
    test = _benchmark(baseline, candidate, data["test"]["groups"], device)
    observed_test = (_benchmark(baseline, candidate, observed["test"]["groups"], device)
                     if observed else None)
    for mode, results in (("exact", test), ("observed", observed_test)):
        if results:
            scores = results["overall"]
            old, new = scores["source"], scores["optimized"]
            print(f"Held-out {mode}: WDL NLL {old['wdl_log_loss']:.4f} → {new['wdl_log_loss']:.4f}, "
                  f"pairwise accuracy {old['pairwise_accuracy']} → {new['pairwise_accuracy']}", flush=True)

    probe = _export_probe(args.source, data["test"]["groups"], observed.get("test", {}).get("groups", []))
    artifacts, parity = _check_exports(move, candidate, directory, probe, str(device))
    saved = save_checkpoint(directory, "final", move, candidate, cfg)
    supervised = args.source / "supervised.pt"
    if supervised.is_file():
        copy2(supervised, directory / supervised.name)
    atomic_json(directory / "manifest.json", {
        "checkpoint": saved.name, "models": [Path(path).name for path in artifacts],
        "inputs": {"move": list(MOVE_RISK_INPUTS if move.risk_conditioned else MOVE_INPUTS),
                   "deck": ["own_cards", "opponent_cards", "context"]},
        "outputs": {"move": ["policy_logits", "wdl_logits"], "deck": ["wdl_logits"]},
        "wdl_order": ["win", "draw", "loss"], "action_index": "(slot - 1) * 9 + (cell - 1)",
        "configuration": settings.name,
    })
    report = directory / "deck-training-report.json"
    atomic_json(report, {
        "configuration": cfg["deck_training"],
        "exact_coverage": {split: dataset["coverage"] for split, dataset in data.items()},
        "observed_coverage": {split: {"configuration": dataset["configuration"],
                                     **dataset["coverage"]} for split, dataset in observed.items()},
        "training": fit, "calibration": calibration, "observed_calibration": observed_calibration,
        "heldout_exact": test,
        "heldout_observed": observed_test, "onnx": parity,
        "device": str(device), "torch_version": torch.__version__,
        "seconds_this_run": perf_counter() - started,
    })
    return {"checkpoint": str(saved), "models": artifacts, "report": str(report)}
