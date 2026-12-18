"""Time-bounded, move-only self-play with a direct-policy promotion gate."""

import gzip
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from multiprocessing import get_context
from pathlib import Path
from random import Random
from shutil import copy2
from time import time

from .decks import child_seed
from .direct_win_experiment import _moves, _replay
from .direct_win_training import fit_direct_win
from .experiment import _check_exports
from .risk_experiment import _checksum, _export_probe
from .scenarios import synthetic_request
from .selfplay_readiness import assess_promotion, assess_readiness
from .selfplay_replay import expert_replay
from .selfplay_targets import collect_selfplay_game
from .training import TorchEvaluator, atomic_json, load_models, save_checkpoint


def _stamp(seconds):
    return datetime.fromtimestamp(seconds).astimezone().isoformat(timespec="seconds")


def _init_worker(checkpoint, configuration):
    import torch

    global _player, _settings
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    _player = TorchEvaluator(load_models(checkpoint, "cpu")[0], "cpu")
    _settings = configuration


def _selfplay_game(task):
    seed, index, observed_share = task
    game_seed = child_seed(seed, index)
    mode = "observed" if Random(game_seed).random() < observed_share else "full"
    request = synthetic_request(seed, index, mode)
    return collect_selfplay_game(request, _player, _settings, game_seed)


def _archive(path, games):
    temporary = path.with_suffix(".tmp")
    with gzip.open(temporary, "wt", compresslevel=2, encoding="utf-8") as stream:
        json.dump(games, stream, separators=(",", ":"), allow_nan=False)
    temporary.replace(path)


def _arena_checkpoints(initial, champion, challenger):
    checkpoints = {"champion": champion, "challenger": challenger}
    source_name = "champion"
    if initial.resolve() != champion.resolve():
        checkpoints["source"] = initial
        source_name = "source"
    return checkpoints, source_name


def _read_archive(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def _development_rows(games, validation):
    if validation:
        return _moves(games), validation
    count = max(1, len(games) // 8)
    return _moves(games[:-count]), _moves(games[-count:])


def _best_challenger(rounds, output):
    scored = [item for item in rounds if item["promotion_gate"] is not None]
    if not scored:
        return None

    def score(item):
        comparison = item["promotion_gate"]["comparisons"]["versus_source"]
        observed = comparison["observed"]["win_rate_delta"]
        return comparison["overall"]["win_rate_delta"], -1 if observed is None else observed

    return output / max(scored, key=score)["checkpoint"]


def _fit_value_heads(move):
    move.requires_grad_(False)
    move.wdl_head.requires_grad_(True)
    if move.action_wdl_head is not None:
        move.action_wdl_head.requires_grad_(True)
    if move.tactical_policy is not None and move.tactical_policy.wdl is not None:
        move.tactical_policy.wdl.requires_grad_(True)


def run_selfplay(args):
    from math import isfinite

    import torch

    from .direct_win_evaluation import evaluate_direct_checkpoints

    source, output = args.source.resolve(), args.output.resolve()
    if source == output or args.seed < 0 or not 0 <= args.observed_share <= 1:
        raise ValueError("use a separate output, a nonnegative seed and an observed share in [0, 1]")
    if not isfinite(args.lr) or args.lr <= 0:
        raise ValueError("learning rate must be positive and finite")
    if args.readiness_games < 0 or args.readiness_games % 4:
        raise ValueError("readiness games must be zero or a positive multiple of four")
    device = torch.device(args.device)
    if device.type not in ("cpu", "cuda") or (device.type == "cuda" and not torch.cuda.is_available()):
        raise ValueError("training requires an available CPU or CUDA device")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(args.seed)

    output.mkdir(parents=True, exist_ok=True)
    initial = source / "final.pt"
    cfg = torch.load(initial, map_location="cpu", weights_only=True)["configuration"]
    search = {
        "simulations": (args.simulations + 1) // 2, "extra_simulations": max(1, args.simulations // 2),
        "iterations": (args.iterations + 1) // 2, "extra_iterations": max(1, args.iterations // 2),
        "particles": cfg.get("particles", 6), "late_depth": 2, "late_cells": 4,
        "risk_alpha": 0.5, "min_win_gain": 0.035, "min_puct_visits": 3, "exploration": 0.08,
    }
    fit_options = {
        "epochs": 2, "batch_size": 192, "lr": args.lr, "value_weight": 0.17, "anchor_weight": 0.9,
        "action_weight": 0.82, "risk_weight": 0.6, "score_weight": 0.65, "score_tolerance": 0.012,
        "policy_anchor_weight": 0.7, "detach_action_score": True,
    }
    cfg["selfplay_training"] = {
        "source": str(source), "source_sha256": _checksum(initial), "seconds": args.seconds, "seed": args.seed,
        "games_per_round": args.games, "observed_share": args.observed_share, "round_limit": args.rounds,
        "arena_games": args.arena_games, "readiness_games": args.readiness_games, "search": search,
        "fit": fit_options, "value_only": args.value_only,
    }
    configuration = output / "configuration.json"
    if configuration.is_file() and json.loads(configuration.read_text()) != cfg:
        raise ValueError("output has a different self-play configuration")
    atomic_json(configuration, cfg)
    if not (output / "supervised.pt").is_file():
        copy2(source / "supervised.pt", output / "supervised.pt")
    progress = output / "progress.json"
    if progress.is_file():
        state = json.loads(progress.read_text())
    else:
        started = time()
        state = {
            "started_at": _stamp(started), "deadline_at": _stamp(started + args.seconds),
            "deadline_unix": started + args.seconds, "completed_rounds": 0, "completed_games": 0,
            "promotions": 0, "champion_checkpoint": str(initial), "latest_checkpoint": str(initial),
            "rounds": [],
        }
    def result():
        files = {"checkpoint": str(output / "final.pt"), "progress": str(progress)}
        if "readiness" in state:
            files.update(readiness=str(output / "readiness.json"), ready=state["readiness"]["ready"])
        return files

    if state.get("status") == "complete":
        return result()

    def publish(status, **details):
        state.update(details, status=status, updated_at=_stamp(time()),
                     seconds_remaining=max(0, round(state["deadline_unix"] - time())))
        atomic_json(progress, state)

    def remaining():
        return state["deadline_unix"] - time()

    state.pop("error", None)
    publish("initializing", current_round=state["completed_rounds"] + 1, round_games=0, round_rows=0)
    print(f"Self-play on {device}, {args.workers} CPU workers, until {state['deadline_at']}", flush=True)
    try:
        reference, deck = load_models(initial, device)
        expert, validation, replay_details = expert_replay(source, cfg, args.seed)
        risk = _replay(source, args.seed)
        state["expert_replay"] = replay_details
        state["risk_replay_rows"] = len(risk)
        games_per_round = args.games if validation else max(2, args.games)
        last_rows = []
        if state["completed_rounds"]:
            previous = output / f"games-{state['completed_rounds']:04d}.json.gz"
            if previous.is_file():
                last_rows, _ = _development_rows(_read_archive(previous), validation)

        while ((args.rounds is None or state["completed_rounds"] < args.rounds)
               and remaining() >= (1 if not state["completed_rounds"] else 35)):
            index = state["completed_rounds"] + 1
            seed = child_seed(args.seed, index)
            champion = Path(state["champion_checkpoint"])
            archive = output / f"games-{index:04d}.json.gz"
            round_games = []
            if archive.is_file():
                round_games = _read_archive(archive)
            else:
                publish("self_play", current_round=index, round_games=0, round_rows=0)
                print(f"Round {index}: self-play from {champion.name}", flush=True)
                row_count = 0
                with ProcessPoolExecutor(
                    max_workers=min(args.workers, games_per_round), mp_context=get_context("spawn"),
                    initializer=_init_worker, initargs=(champion, search),
                ) as pool:
                    for start in range(0, games_per_round, args.workers):
                        if remaining() < 28 and len(round_games) >= (1 if validation else 2):
                            break
                        stop = min(games_per_round, start + args.workers)
                        tasks = ((seed, game, args.observed_share) for game in range(start, stop))
                        for played in pool.map(_selfplay_game, tasks):
                            round_games.append(played)
                            row_count += len(played["moves"])
                            if len(round_games) % 8 == 0 or len(round_games) == games_per_round:
                                publish("self_play", round_games=len(round_games), round_rows=row_count)
                                print(f"Round {index}: {len(round_games)}/{games_per_round} games, {row_count} rows",
                                      flush=True)
                _archive(archive, round_games)

            rows, dev = _development_rows(round_games, validation)
            if not rows or not dev:
                raise RuntimeError("self-play requires move examples for fitting and development")
            search_counts = Counter()
            for game in round_games:
                search_counts.update(game["search"])
            publish("training", current_round=index, round_games=len(round_games), round_rows=len(rows),
                    round_search=dict(search_counts))
            move, _ = load_models(champion, device)
            if args.value_only:
                _fit_value_heads(move)
            sampler = Random(seed)
            previous = sampler.sample(last_rows, min(len(last_rows), len(rows) // 5))
            selfplay = [{**row, "weight": row["weight"] * 0.5} for row in rows]
            replay = [{**row, "weight": row["weight"] * 0.25} for row in previous]
            candidate = f"round-{index:04d}"

            provisional_epoch = fit_options["epochs"] if args.value_only else 1

            def snapshot(epoch, model, _metrics):
                if epoch == provisional_epoch:
                    save_checkpoint(output, candidate, model, deck, cfg)

            fit = fit_direct_win(
                move, reference, [*expert, *selfplay, *replay], dev, device,
                seed=seed, risk_replay_rows=risk, on_epoch=snapshot, **fit_options,
            )
            checkpoint = output / f"{candidate}.pt"
            if not args.value_only and fit["best_epoch"] > 1:
                save_checkpoint(output, candidate, move, deck, cfg)
            fit["challenger_epoch"] = max(provisional_epoch, fit["best_epoch"])
            fit["challenger_validation"] = fit["epochs"][fit["challenger_epoch"] - 1]["validation"]
            state["latest_checkpoint"] = str(checkpoint)
            print(f"Round {index}: saved {checkpoint.name}, search corrected "
                  f"{search_counts['corrections']} moves, labelled {search_counts['supported_actions']} actions",
                  flush=True)

            arena_counts = promotion = None
            if remaining() >= 18:
                publish("arena")
                checkpoints, source_name = _arena_checkpoints(initial, champion, checkpoint)
                arena = evaluate_direct_checkpoints(
                    checkpoints, source,
                    seed=child_seed(args.seed, index + 1_000_000), games=args.arena_games,
                    workers=args.workers, alpha=0.5,
                )
                promotion = assess_promotion(arena, source=source_name)
                arena["promotion"] = promotion
                atomic_json(output / f"arena-{index:04d}.json", arena)
                arena_counts = {name: values["groups"]["overall"] for name, values in arena["candidates"].items()}
                if promotion["promoted"]:
                    state["champion_checkpoint"] = str(checkpoint)
                    state["promotions"] += 1
                print(f"Round {index} arena wins {arena_counts['champion']['win']} → "
                      f"{arena_counts['challenger']['win']} against source {arena_counts[source_name]['win']}, "
                      f"paired p={promotion['comparisons']['versus_champion']['overall']['p_value_one_sided']:.4f}, "
                      f"champion {Path(state['champion_checkpoint']).name}", flush=True)

            state["completed_rounds"] += 1
            state["completed_games"] += len(round_games)
            state["rounds"].append({
                "round": index, "games": len(round_games), "positions": len(rows),
                "information": dict(Counter(game["information"] for game in round_games)),
                "draw_games": sum(game["draw"] for game in round_games), "fit": fit,
                "search": dict(search_counts), "expert_rows": len(expert), "previous_selfplay_rows": len(replay),
                "checkpoint": checkpoint.name, "arena_wdl": arena_counts, "promotion_gate": promotion,
            })
            last_rows = rows
            publish("checkpointed", round_games=0, round_rows=0)

        selected = Path(state["champion_checkpoint"])
        if args.readiness_games:
            challenger = _best_challenger(state["rounds"], output)
            decision = {"ready": False, "candidate": None, "reason": "no evaluated challenger"}
            selected = initial
            if challenger is not None:
                publish("readiness", readiness_candidate=str(challenger))
                development_seeds = [item["promotion_gate"]["seeds"][0] for item in state["rounds"]
                                     if item["promotion_gate"] is not None]
                reports = []
                for fold in range(2):
                    evaluation = evaluate_direct_checkpoints(
                        {"source": initial, "trained": challenger}, source,
                        seed=child_seed(args.seed, 2_000_000 + fold), games=args.readiness_games // 2,
                        workers=args.workers, alpha=0.5,
                    )
                    reports.append(evaluation)
                    atomic_json(output / f"readiness-fold-{fold + 1}.json", evaluation)
                    print(f"Readiness fold {fold + 1}: "
                          f"{evaluation['candidates']['source']['win_rate']:.2%} → "
                          f"{evaluation['candidates']['trained']['win_rate']:.2%}", flush=True)
                decision = assess_readiness(reports, development_seeds=development_seeds)
                decision["candidate"] = str(challenger)
                if decision["ready"]:
                    selected = challenger
            atomic_json(output / "readiness.json", decision)
            state["readiness"] = decision
        publish("exporting", selected_checkpoint=str(selected))
        winner, _ = load_models(selected, device)
        final = save_checkpoint(output, "final", winner, deck, cfg)
        probes = last_rows[:8] or expert[:8] or risk[:8]
        if probes:
            models, parity = _check_exports(winner, deck, output, _export_probe(probes, args.seed), str(device))
            state.update(onnx=models, onnx_parity=parity)
        publish("complete", finished_at=_stamp(time()), final_checkpoint=str(final))
        print(f"Self-play ended after {state['completed_games']} games and "
              f"{state['completed_rounds']} updates. Selected {selected}", flush=True)
        return result()
    except Exception as error:
        publish("failed", error=f"{type(error).__name__}: {error}")
        raise
