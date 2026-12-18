"""Select move checkpoints on actual legal-argmax wins against fixed opponents."""

import json
from collections import Counter
from pathlib import Path
from random import Random
from shutil import copy2

from .augmentation import augment_move_rows
from .risk_experiment import _checksum, _export_probe
from .training import atomic_json, load_models, save_checkpoint

FOCUSED_EXPERT = {
    "mode": "observed", "opponent": "historical", "observed_planner": "best_response",
    "observed_reply_beam": 4, "observed_tail": 3,
    "observed_iterations": 6, "observed_extra_iterations": 4,
}


def _focused_expert(opponent, depth):
    options = {**FOCUSED_EXPERT, "opponent": opponent}
    if depth > 1:
        from .scenarios import RULE_PROFILES

        # The mixed batch covers chance-heavy profiles. Reserve the deeper
        # batch for situations where we can afford more complete comparisons.
        profiles = [list(rules) for rules in RULE_PROFILES if not {"chaos", "sudden_death"}.intersection(rules)]
        options.update(observed_reply_depth=depth, observed_reply_beam=3, observed_reply_nodes=6000,
                       observed_opponent_beam=4, rule_profiles=profiles)
    return options


def _dataset_config(seed, games, source, student, alpha):
    return {
        "version": 1, "seed": seed, "games": games, "alpha": alpha,
        "source_sha256": _checksum(source / "final.pt"),
        "student_sha256": _checksum(student),
        "historical_sha256": _checksum(source / "supervised.pt"),
    }


def _collect(args, split, seed, games, student, **options):
    from .win_expert_data import iter_win_expert_matches

    path = args.output / f"expert-{split}.json"
    config = _dataset_config(seed, games, args.source, student, args.alpha)
    if options:
        config["expert_options"] = options
    if path.is_file():
        cached = json.loads(path.read_text())
        if cached.get("configuration") == config:
            return cached["matches"]
    matches = []
    for match in iter_win_expert_matches(
        args.source, seed=seed, games=games, workers=args.workers, student_checkpoint=student,
        alpha=args.alpha, **options,
    ):
        matches.append(match)
        if len(matches) % 50 == 0 or len(matches) == games:
            print(f"{split}: {len(matches)}/{games} expert games", flush=True)
    atomic_json(path, {"configuration": config, "matches": matches})
    return matches


def _moves(matches):
    return [row for match in matches for row in match["moves"]]


def _replay(source, seed):
    visited = set()
    while source.resolve() not in visited:
        visited.add(source.resolve())
        config = json.loads((source / "configuration.json").read_text())
        parent = config.get("direct_win_training", {}).get("source")
        if parent is None:
            break
        source = Path(parent)
        if not (source / "configuration.json").is_file():
            return []
    path = source / "expert-round-1.json"
    if not path.is_file():
        return []
    data = json.loads(path.read_text())
    if len(set(data["configuration"].get("risk_alphas", ()))) < 2:
        return []
    matches = data["matches"]
    return _moves(Random(seed).sample(matches, min(120, len(matches))))


def _prior_expert_rows(source, seed, count):
    if not count or "direct_win_training" not in json.loads((source / "configuration.json").read_text()):
        return []
    matches = []
    for path in sorted([*source.glob("expert-round-*.json"), *source.glob("expert-focus-*.json")]):
        matches.extend(json.loads(path.read_text())["matches"])
    sampled = Random(seed).sample(matches, min(count, len(matches)))
    return [{**row, "weight": 0.6 * row.get("weight", 1.0)} for row in _moves(sampled)]


def _summary(matches):
    return {
        "games": len(matches), "rows": sum(len(match["moves"]) for match in matches),
        "information": dict(Counter(match["information"] for match in matches)),
        "behavior": dict(Counter(match["behavior"] for match in matches)),
        "opponents": dict(Counter(match["opponent"] for match in matches)),
    }


def run_direct_win(args):
    from math import isfinite

    import torch

    from .direct_win_evaluation import evaluate_direct_checkpoints
    from .direct_win_training import fit_direct_win
    from .experiment import _check_exports
    from .models import MoveModel
    from .onnx_backend import MOVE_INPUTS, MOVE_RISK_INPUTS
    from .reward import validate_risk_alpha

    validate_risk_alpha(args.alpha)
    if args.seed < 0 or not isfinite(args.lr) or args.lr <= 0:
        raise ValueError("a nonnegative seed and positive finite learning rate are required")
    if min(args.focus_games, args.focus_random_games, args.replay_games) < 0:
        raise ValueError("focused and replay game counts must be nonnegative")
    if not isfinite(args.score_weight) or args.score_weight < 0 or not 0 <= args.score_tolerance <= 1:
        raise ValueError("expert score weight and tolerance are out of range")
    if any(not isfinite(weight) or weight < 0 for weight in (args.policy_anchor_weight, args.action_weight)):
        raise ValueError("policy anchor and action WDL weights must be finite and nonnegative")
    if args.source.resolve() == args.output.resolve():
        raise ValueError("use a different output directory from the source run")
    device = torch.device(args.device)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("training requires a CPU or CUDA device")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA training requested but CUDA is unavailable")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(args.seed)

    directory = args.output
    directory.mkdir(parents=True, exist_ok=True)
    source = args.source / "final.pt"
    settings = directory / "configuration.json"
    cfg = torch.load(source, map_location="cpu", weights_only=True)["configuration"]
    cfg["move_model"] = {**cfg["move_model"], "tactical_policy": True}
    if args.reply_features:
        cfg["move_model"]["reply_features"] = True
    if args.tactical_action_wdl:
        cfg["move_model"]["tactical_action_wdl"] = True
    if cfg["move_model"].get("risk_conditioned"):
        cfg["risk_training"] = {**cfg.get("risk_training", {}), "default_alpha": args.alpha}
    if args.alpha != 0.5 and not cfg["move_model"].get("risk_conditioned"):
        raise ValueError("a nondefault alpha requires a risk-conditioned source checkpoint")
    selection_seed, test_seed = args.seed + 501, args.seed + 502
    cfg["direct_win_training"] = {
        "source": str(args.source), "source_sha256": _checksum(source),
        "historical_sha256": _checksum(args.source / "supervised.pt"),
        "seed": args.seed, "alpha": args.alpha, "rounds": args.rounds,
        "games_per_round": args.games, "validation_games": args.validation_games,
        "selection_games": args.selection_games, "selection_seed": selection_seed,
        "test_games": args.test_games, "test_seed": test_seed, "epochs": args.epochs,
        "lr": args.lr, "rotation_samples": args.augment_moves,
    }
    if (args.focus_games or args.replay_games or args.reply_features
            or args.score_weight or args.score_tolerance != 1e-5):
        cfg["direct_win_training"]["refinement"] = {
            "focus_games": args.focus_games, "replay_games": args.replay_games,
            "reply_features": args.reply_features, "score_weight": args.score_weight,
            "score_tolerance": args.score_tolerance,
        }
    if args.focus_depth != 1 or args.focus_random_games or args.policy_anchor_weight or args.detach_action_score:
        cfg["direct_win_training"]["recovery"] = {
            "historical_focus_depth": args.focus_depth, "random_focus_games": args.focus_random_games,
            "policy_anchor_weight": args.policy_anchor_weight, "detach_action_score": args.detach_action_score,
        }
    if args.tactical_action_wdl or args.action_weight != 0.35:
        cfg["direct_win_training"].setdefault("recovery", {}).update(
            tactical_action_wdl=args.tactical_action_wdl, action_weight=args.action_weight,
        )
    if settings.is_file():
        previous_settings = json.loads(settings.read_text())
        if previous_settings.get("direct_win_training") != cfg["direct_win_training"]:
            raise ValueError("output has a different run configuration; use a new output directory")
    atomic_json(settings, cfg)

    reference, deck = load_models(source, device)
    validation = _collect(args, "validation", args.seed + 1, args.validation_games, source)
    validation_rows = _moves(validation)
    risk_replay = _replay(args.source, args.seed)
    archived_rows = _prior_expert_rows(args.source, args.seed, args.replay_games)
    previous, previous_rows = source, archived_rows
    stages_file = directory / "training-progress.json"
    stages = json.loads(stages_file.read_text()) if stages_file.is_file() else {}

    def evaluate(checkpoints, seed, games):
        return evaluate_direct_checkpoints(
            checkpoints, args.source, seed=seed, games=games, workers=min(args.workers, 20), alpha=args.alpha,
        )

    for index in range(args.rounds):
        split = f"round-{index + 1}"
        seed = args.seed if index == 0 else args.seed + index + 1
        matches = _collect(args, split, seed, args.games, previous)
        focus = (_collect(args, f"focus-{split}", seed + 75, args.focus_games, previous,
                          **_focused_expert("historical", args.focus_depth))
                 if args.focus_games else [])
        focus_random = (_collect(args, f"focus-random-{split}", seed + 151, args.focus_random_games, previous,
                                 **_focused_expert("random", 1))
                        if args.focus_random_games else [])
        new_rows = _moves(matches + focus + focus_random)
        train_rows = [*previous_rows, *new_rows]
        previous_rows = train_rows
        if split in stages:
            previous = Path(stages[split]["selected_checkpoint"])
            continue

        warm, _ = load_models(previous, device)
        model = MoveModel(**cfg["move_model"]).to(device)
        missing, unexpected = model.load_state_dict(warm.state_dict(), strict=False)
        if unexpected or any(not key.startswith("tactical_policy.") for key in missing):
            raise ValueError(f"incompatible move model with missing {missing} and unexpected {unexpected}")
        if args.augment_moves:
            train_rows = [*train_rows, *augment_move_rows(
                train_rows, samples_per_row=args.augment_moves, seed=seed,
            )]
        print(f"{split}: fitting {len(train_rows)} move examples on {device}", flush=True)
        checkpoints = {"source": source}
        if previous != source:
            checkpoints["previous"] = previous

        def checkpoint_epoch(epoch, fitted, metrics):
            if epoch in (1, 2, 4, 8, args.epochs):
                name = f"{split}-epoch-{epoch}"
                checkpoints[name] = save_checkpoint(directory, name, fitted, deck, cfg)

        def progress(row):
            metric = row["validation"]["teacher_agreement"]
            print(f"{split} epoch {row['epoch']}/{args.epochs}: expert action agreement {metric:.2%}", flush=True)

        fit = fit_direct_win(
            model, reference, train_rows, validation_rows, device, epochs=args.epochs,
            batch_size=192, lr=args.lr, seed=seed, default_alpha=args.alpha,
            risk_replay_rows=risk_replay, progress=progress, on_epoch=checkpoint_epoch,
            score_weight=args.score_weight, score_tolerance=args.score_tolerance,
            policy_anchor_weight=args.policy_anchor_weight, detach_action_score=args.detach_action_score,
            action_weight=args.action_weight,
        )
        best = f"{split}-expert-validation"
        checkpoints[best] = save_checkpoint(directory, best, model, deck, cfg)
        selected_report = evaluate(checkpoints, selection_seed, args.selection_games)
        candidates = selected_report["candidates"]
        selected = max(candidates, key=lambda name: (
            candidates[name]["groups"]["overall"]["win"],
            candidates[name]["groups"].get("historical/observed", {}).get("win", 0),
            -candidates[name]["groups"]["overall"]["loss"],
        ))
        previous = checkpoints[selected]
        report_path = directory / f"selection-{split}.json"
        atomic_json(report_path, selected_report)
        stages[split] = {
            "coverage": _summary(matches), "focused_coverage": _summary(focus), "fit": fit, "selected": selected,
            "random_focused_coverage": _summary(focus_random),
            "selected_checkpoint": str(previous), "selection_report": report_path.name,
            "selection_wdl": {name: scores["groups"]["overall"] for name, scores in candidates.items()},
        }
        atomic_json(stages_file, stages)
        print(f"{split}: selected {selected} with {candidates[selected]['win_rate']:.2%} wins", flush=True)

    test = evaluate({"source": source, "trained": previous}, test_seed, args.test_games)
    print(f"Independent test: {test['candidates']['source']['win_rate']:.2%} → "
          f"{test['candidates']['trained']['win_rate']:.2%} wins", flush=True)
    move, _ = load_models(previous, device)
    actual_cfg = torch.load(previous, map_location="cpu", weights_only=True)["configuration"]
    cfg["move_model"] = actual_cfg["move_model"]
    files, parity = _check_exports(move, deck, directory, _export_probe(validation_rows, args.seed), str(device))
    final = save_checkpoint(directory, "final", move, deck, cfg)
    atomic_json(settings, cfg)
    copy2(args.source / "supervised.pt", directory / "supervised.pt")
    move_inputs = list(MOVE_RISK_INPUTS if move.risk_conditioned else MOVE_INPUTS)
    atomic_json(directory / "manifest.json", {
        "checkpoint": final.name, "models": [Path(path).name for path in files],
        "inputs": {"move": move_inputs, "deck": ["own_cards", "opponent_cards", "context"]},
        "outputs": {"move": ["policy_logits", "wdl_logits"], "deck": ["wdl_logits"]},
        "wdl_order": ["win", "draw", "loss"], "action_index": "(slot - 1) * 9 + (cell - 1)",
        "configuration": settings.name,
    })
    report = directory / "direct-win-report.json"
    atomic_json(report, {
        "configuration": cfg["direct_win_training"], "rounds": stages, "validation": _summary(validation),
        "risk_replay_rows": len(risk_replay), "archived_expert_rows": len(archived_rows),
        "selected_checkpoint": str(previous), "test": test, "onnx": parity,
    })
    return {"checkpoint": str(final), "models": files, "report": str(report)}
