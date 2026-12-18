"""Train a risk-conditioned move policy from successively continued searches."""

import json
from collections import Counter
from hashlib import file_digest
from pathlib import Path
from shutil import copy2
from time import perf_counter

from .decks import child_seed
from .training import atomic_json, load_models, save_checkpoint


def _checksum(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def _collect(args, split, seed, count, teacher_checkpoint, options, frozen_checksum):
    from .risk_training import iter_risk_expert_matches

    path = args.output / f"expert-{split}.json"
    config = {
        "version": 2, "seed": seed, "games": count, "teacher_sha256": _checksum(teacher_checkpoint),
        "frozen_sha256": frozen_checksum, **options,
    }
    if path.is_file():
        cached = json.loads(path.read_text())
        if cached["configuration"] == config:
            return cached

    matches = []
    for match in iter_risk_expert_matches(
        args.source, seed=seed, games=count, teacher_checkpoint=teacher_checkpoint,
        device=args.rollout_device, workers=args.workers, **options,
    ):
        matches.append(match)
        if len(matches) % 20 == 0 or len(matches) == count:
            print(f"{split}: {len(matches)}/{count} expert games", flush=True)
    if len(matches) != count:
        raise RuntimeError(f"{split} returned {len(matches)} of {count} expert games")
    data = {"configuration": config, "matches": matches}
    atomic_json(path, data)
    return data


def _rows(dataset):
    return [row for match in dataset["matches"] for row in match["moves"]]


def _coverage(dataset):
    return {
        "games": len(dataset["matches"]), "examples": len(_rows(dataset)),
        "information": dict(Counter(match["information"] for match in dataset["matches"])),
    }


def _export_probe(rows, seed):
    from .runtime import game_from_request, opening_features
    from .scenarios import synthetic_request

    openers = []
    for index in range(8):
        game = game_from_request(synthetic_request(seed, index), child_seed(seed, index))
        openers.append(opening_features(game, "full"))
    return {"moves": rows[:8], "decks": openers}


def run_risk_training(args):
    from math import isfinite

    import torch

    from .experiment import _check_exports
    from .models import MoveModel
    from .reward import validate_risk_alpha
    from .risk_training import fit_risk_distillation, measure_risk_distillation, risk_validation_loss

    alphas = sorted(set(args.alphas))
    for alpha in alphas:
        validate_risk_alpha(alpha)
    if len(alphas) < 2 or args.seed < 0:
        raise ValueError("risk training needs at least two different alpha values and a nonnegative seed")
    if (not isfinite(args.lr) or args.lr <= 0
            or any(not isfinite(value) or value < 0
                   for value in (args.value_weight, args.anchor_weight, args.action_weight))):
        raise ValueError("learning rate must be positive and loss weights finite and nonnegative")
    if args.source.resolve() == args.output.resolve():
        raise ValueError("use a different output directory from the source run")

    device = torch.device(args.device)
    rollout_device = torch.device(args.rollout_device)
    if any(target.type not in ("cpu", "cuda") for target in (device, rollout_device)):
        raise ValueError("training and rollout devices must be CPU or CUDA")
    if not torch.cuda.is_available() and any(target.type == "cuda" for target in (device, rollout_device)):
        raise RuntimeError("CUDA requested but CUDA is unavailable")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(args.seed)

    started = perf_counter()
    source_checkpoint = args.source / "final.pt"
    supervised = args.source / "supervised.pt"
    frozen_checksum = _checksum(supervised)
    cfg = torch.load(source_checkpoint, map_location="cpu", weights_only=True)["configuration"]
    cfg["move_model"] = {**cfg["move_model"], "risk_conditioned": True, "risk_action_wdl": True}
    cfg.pop("rewards", None)
    cfg.pop("win_preference", None)
    options = {
        "risk_alphas": alphas, "base_simulations": args.base_simulations,
        "extra_simulations": args.extra_simulations, "depth": args.depth,
        "base_iterations": args.base_iterations, "extra_iterations": args.extra_iterations,
        "positions_per_match": args.positions_per_match,
    }
    splits = {"validation": args.validation_games, "test": args.test_games,
              **{f"round-{index + 1}": args.games for index in range(args.rounds)}}
    split_seeds = {split: child_seed(args.seed, index) for index, split in enumerate(splits)}
    cfg["risk_training"] = {
        "source": str(args.source), "source_sha256": _checksum(source_checkpoint),
        "frozen_sha256": frozen_checksum, "default_alpha": max(alphas[0], min(0.5, alphas[-1])),
        "expert": options, "games": splits, "split_seeds": split_seeds,
        "epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr,
        "value_weight": args.value_weight, "anchor_weight": args.anchor_weight,
        "action_weight": args.action_weight, "seed": args.seed,
    }
    directory = args.output
    directory.mkdir(parents=True, exist_ok=True)
    settings = directory / "configuration.json"
    if settings.is_file() and cfg != json.loads(settings.read_text()):
        raise ValueError("output has a different run configuration; use a new output directory")
    atomic_json(settings, cfg)

    def collect(split, teacher):
        return _collect(args, split, split_seeds[split], splits[split], teacher, options, frozen_checksum)

    def log_epoch(metrics):
        print(f"Risk epoch {metrics['epoch']}/{args.epochs} "
              f"validation policy CE {metrics['validation']['policy_cross_entropy']:.4f}", flush=True)

    validation = collect("validation", source_checkpoint)
    validation_rows = _rows(validation)
    reference, deck = load_models(source_checkpoint, device)
    student = MoveModel(**cfg["move_model"]).to(device)
    missing, unexpected = student.load_state_dict(reference.state_dict(), strict=False)
    added = {"risk_projection.weight", "action_wdl_head.weight", "action_wdl_head.bias"}
    if unexpected or set(missing) - added:
        raise ValueError(f"incompatible source move model with missing {missing} and unexpected {unexpected}")

    progress_file = directory / "risk-progress.json"
    completed = json.loads(progress_file.read_text()) if progress_file.is_file() else {}
    previous = source_checkpoint
    replay = []
    for index in range(args.rounds):
        split = f"round-{index + 1}"
        data = collect(split, previous)
        examples = _rows(data)
        checkpoint = directory / f"{split}.pt"
        if split in completed:
            student, _ = load_models(checkpoint, device)
        else:
            print(f"{split}: fitting {len(examples)} new and {len(replay)} replayed expert examples on {device}",
                  flush=True)
            fit = fit_risk_distillation(
                student, reference, [*replay, *examples], validation_rows, device,
                epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, seed=split_seeds[split],
                value_weight=args.value_weight, anchor_weight=args.anchor_weight,
                action_weight=args.action_weight, progress=log_epoch,
            )
            save_checkpoint(directory, split, student, deck, cfg)
            completed[split] = {"coverage": _coverage(data), "fit": fit, "teacher": str(previous)}
            atomic_json(progress_file, completed)
        replay.extend(examples)
        previous = checkpoint

    def validation_loss(split):
        return risk_validation_loss(
            completed[split]["fit"]["after"], args.value_weight, args.anchor_weight, args.action_weight,
        )

    selected = min(completed, key=validation_loss)
    student, _ = load_models(directory / f"{selected}.pt", device)
    test = collect("test", source_checkpoint)
    test_rows = _rows(test)
    scores = {
        "source": measure_risk_distillation(reference, reference, test_rows, device),
        "trained": measure_risk_distillation(student, reference, test_rows, device),
    }
    print("Held-out expert imitation evaluated; verifying CPU and CUDA ONNX exports", flush=True)
    artifacts, parity = _check_exports(
        student, deck, directory, _export_probe(test_rows, args.seed), str(device)
    )
    final = save_checkpoint(directory, "final", student, deck, cfg)
    copy2(supervised, directory / supervised.name)
    atomic_json(directory / "manifest.json", {
        "checkpoint": final.name, "models": [Path(path).name for path in artifacts],
        "inputs": {"move": ["features", "risk_alpha"], "deck": ["own_cards", "opponent_cards", "context"]},
        "outputs": {"move": ["policy_logits", "wdl_logits"], "deck": ["wdl_logits"]},
        "wdl_order": ["win", "draw", "loss"], "action_index": "(slot - 1) * 9 + (cell - 1)",
        "risk_alpha": {"range": [0, 1], "default": cfg["risk_training"]["default_alpha"],
                       "shape": ["batch", 1], "utility": "P(win) + risk_alpha * P(draw)"},
        "configuration": settings.name,
    })
    report = directory / "risk-training-report.json"
    atomic_json(report, {
        "configuration": cfg["risk_training"], "rounds": completed, "selected_round": selected,
        "validation": _coverage(validation), "test": {"coverage": _coverage(test), **scores},
        "onnx": parity, "device": str(device), "rollout_device": str(rollout_device),
        "seconds_this_run": perf_counter() - started,
    })
    return {"checkpoint": str(final), "models": artifacts, "report": str(report)}
