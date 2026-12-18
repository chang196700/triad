"""End-to-end reproducible experiment and evaluation report."""

import json
from collections import Counter, defaultdict
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from random import Random
from shutil import copy2
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from .belief import PublicBelief, ReBeLSearch, private_histories
from .decks import child_seed
from .opponents import (ExactBudgetError, OpponentMix, epsilon_policy, exact_policy,
                        observed_baseline, random_policy)
from .play import advance_chance, advance_move
from .reward import STANDARD_REWARD, WDLReward, reward_from_config, validate_win_tolerance
from .runtime import encode_openings, game_from_request, opening_features, wdl_from_scores
from .scenarios import synthetic_request, training_prior
from .search import PUCTSearch, sample_action
from .training import (TorchEvaluator, atomic_json, generate_supervision, load_models,
                       save_checkpoint, train_decks, train_moves)

KINDS = ("minimax", "self_play", "historical", "epsilon_minimax", "random")
WEIGHTS = (0.30, 0.30, 0.15, 0.15, 0.10)
PRESETS = {
    "reference": {
        "move_labels": 4096, "deck_labels": 256, "rounds": 3, "games": 200,
        "exact_nodes": 2_000_000, "simulations": 6, "depth": 1, "iterations": 4,
        "eval_games": 80, "supervised_epochs": 8, "reinforcement_epochs": 2, "particles": 6,
    },
    "smoke": {
        "move_labels": 96, "deck_labels": 16, "rounds": 1, "games": 12,
        "exact_nodes": 60_000, "simulations": 2, "depth": 1, "iterations": 2,
        "eval_games": 8, "supervised_epochs": 2, "reinforcement_epochs": 1, "particles": 3,
    },
}


def _scenario(request, hidden, seed, particles):
    if not hidden:
        return game_from_request(request, seed), None, None
    rng = Random(seed)
    public_sample = game_from_request(request, seed).observe()
    same_public_events = not {"random", "draft"}.intersection(public_sample["rules"])
    revealed = public_sample["revealed"] if same_public_events else (0, 0)
    worlds = [
        game_from_request({**request, **decks}, seed if same_public_events else child_seed(seed, index))
        for index, decks in enumerate(training_prior(request, seed, particles, revealed))
    ]
    actual = rng.choice(worlds).clone()
    belief = PublicBelief.from_games(worlds, observed=actual)
    if "all_open" in actual.observe()["rules"]:
        return actual, None, None
    return actual, belief, private_histories(actual)


def _play(request, learner, rival, frozen, kind, epsilon, configuration, seed, learner_side,
          *, train=False):
    rng = np.random.default_rng(seed)
    reward = reward_from_config(configuration)
    win_tolerance = configuration.get("win_preference")
    learner_options = {"reward": reward, "win_tolerance": win_tolerance}
    hidden = request["information"] == "observed"
    game, belief, private = _scenario(request, hidden, seed, configuration["particles"])
    opening = opening_features(game, "observed" if belief is not None else "full")
    rules = opening["rules"]
    if belief is not None:
        opening["beliefs"] = belief.payload()
    teachers = {
        "learner": PUCTSearch(learner, simulations=configuration["simulations"], **learner_options),
        "history": PUCTSearch(rival, simulations=configuration["simulations"]),
        "substitute": PUCTSearch(frozen, simulations=configuration["simulations"]),
    }
    if belief is not None:
        strategy = {
            "learner": ReBeLSearch(learner, depth=configuration["depth"], iterations=configuration["iterations"],
                                   **learner_options),
            "history": ReBeLSearch(rival, depth=configuration["depth"], iterations=configuration["iterations"]),
            "baseline": observed_baseline(depth=configuration["depth"],
                                          iterations=max(4, configuration["iterations"] * 2)),
        }
    move_rows, pending = [], []
    declared = "observed" if belief is not None else "full"
    stats = Counter()
    if belief is not None:
        stats["initial_public_worlds"] = len(belief.worlds)
        stats["initial_public_singletons"] = int(len(belief.worlds) == 1)
    while game.scores() is None:
        belief, private = advance_chance(game, belief, private)
        actor = game.turn()
        legal = game.legal_actions()
        learning = actor == learner_side or kind == "self_play"
        belief_policy, variation = None, 0.0
        if belief is None:
            if learning or kind == "historical":
                search = teachers["learner" if learning else "history"]
                answer = search.search(game, rng=rng, add_noise=train and learning)
                policy = answer.policy
            elif kind == "random":
                policy = random_policy(game)
            else:
                try:
                    policy = exact_policy(game, epsilon=epsilon, node_limit=configuration["exact_nodes"])
                    stats["exact_actions"] += 1
                except ExactBudgetError:
                    policy = teachers["substitute"].search(game, rng=rng).policy
                    policy = epsilon_policy(policy, legal, epsilon)
                    stats["substitute_actions"] += 1
            if train and learning:
                if reward != STANDARD_REWARD:
                    stats["weighted_puct_actions"] += 1
                if win_tolerance is not None:
                    stats["win_preference_puct_actions"] += 1
                pending.append((actor, {
                    "observation": game.observe(actor, full=True), "legal": legal,
                    "pi": policy.tolist(), "belief": None, "value": None,
                }))
            temperature = 1.0 if train and learning and len(pending) <= 5 else float(not learning)
        else:
            if not learning and kind == "random":
                policy = random_policy(game)
                belief_policy = lambda world: random_policy(world.game)
            else:
                chooser = "learner" if learning else "history" if kind == "historical" else "baseline"
                answer = strategy[chooser].search(belief, rng=rng)
                if chooser == "baseline":
                    stats["approximate_baseline_actions"] += 1
                decision = answer.decision(game, private_history=private[actor], sampled=True)
                variation = 0.08 if train and learning else epsilon if kind == "epsilon_minimax" else 0.0
                policy = epsilon_policy(decision.policy, legal, variation)
                belief_policy = lambda world: answer.policy_for(world, sampled=True)
                if train and learning:
                    if reward != STANDARD_REWARD:
                        stats["weighted_rebel_actions"] += 1
                    if win_tolerance is not None:
                        stats["win_preference_rebel_actions"] += 1
                    for example in answer.training_examples():
                        target = example.policy.tolist() if example.viewer == actor else None
                        move_rows.append({
                            "observation": example.observation, "belief": example.belief,
                            "legal": example.legal,
                            "pi": target, "wdl": example.wdl.tolist(), "value": None,
                            "weight": example.weight,
                        })
            temperature = 1.0
        action = sample_action(policy, rng, temperature)
        belief, private = advance_move(game, action, belief, private, belief_policy, variation)

    scores = game.scores()
    for actor, row in pending:
        row["wdl"] = wdl_from_scores(scores, actor)
        move_rows.append(row)
    opening["wdl"] = wdl_from_scores(scores, 0)
    return {
        "moves": move_rows, "opening": opening, "outcome": wdl_from_scores(scores, learner_side),
        "search": dict(stats), "information": declared, "rules": rules,
        "starter": "going_first" if opening["first"] == (learner_side == 0) else "going_second",
    }


def _measure_labels(move, deck, dataset, device):
    import torch

    evaluator = TorchEvaluator(move, device)
    examples = dataset["moves"]
    policy, wdl = evaluator([row["observation"] for row in examples])
    policy_mass = 0.0
    for i, row in enumerate(examples):
        legal = row["legal"]
        action = max(legal, key=lambda a: policy[i, a])
        policy_mass += row["pi"][action] > 0
    target = np.array([row["wdl"] for row in examples])
    with torch.inference_mode():
        predicted = deck(*(tensor.to(device) for tensor in encode_openings(dataset["decks"]))).softmax(-1).cpu().numpy()
    expected = np.array([row["wdl"] for row in dataset["decks"]])
    return {
        "exact_move_top1": policy_mass / len(examples),
        "move_wdl_log_loss": float(-(target * np.log(wdl.clip(1e-9))).sum(-1).mean()),
        "deck_wdl_log_loss": float(-(expected * np.log(predicted.clip(1e-9))).sum(-1).mean()),
        "deck_multiclass_brier": float(np.square(expected - predicted).sum(-1).mean()),
        "deck_win_calibration": _calibration(predicted[:, 0], expected[:, 0]),
    }


def _calibration(predictions, outcomes, bins=5):
    result = []
    indices = np.minimum((predictions * bins).astype(int), bins - 1)
    for index in range(bins):
        mask = indices == index
        if mask.any():
            result.append({
                "range": [index / bins, (index + 1) / bins], "samples": int(mask.sum()),
                "predicted": float(predictions[mask].mean()), "observed": float(outcomes[mask].mean()),
            })
    return result


def _evaluate(learner, previous, configuration, seed):
    totals = defaultdict(lambda: np.zeros(3, dtype=int))
    elapsed = []
    for index in range(configuration["eval_games"]):
        # Pair every match with seats interchanged on the same rule configuration.
        family, role = divmod(index, 2)
        information = "full" if family % 2 == 0 else "observed"
        request = synthetic_request(seed, family, information)
        opponent = "random" if (family // 2) % 2 == 0 else "historical"
        start = perf_counter()
        game = _play(request, learner, previous, previous, opponent, 0, configuration,
                     child_seed(seed, family), role)
        elapsed.append(perf_counter() - start)
        outcome = np.asarray(game["outcome"], dtype=int)
        group = f"{opponent}/{game['information']}/{'+'.join(game['rules']) or 'standard'}/{game['starter']}"
        totals[group] += outcome
        totals[f"{opponent}/{game['information']}"] += outcome
    return {
        "groups": {key: dict(zip(("win", "draw", "loss"), value.tolist())) for key, value in totals.items()},
        "seconds_per_match": {"mean": float(np.mean(elapsed)), "p95": float(np.quantile(elapsed, .95))},
    }


def _check_exports(move, deck, directory, dataset, device):
    import torch
    from .encoding import encode_positions
    from .onnx_backend import OnnxModels, export_models

    files = export_models(move, deck, directory)
    providers = ["cpu"] + ([device] if str(device).startswith("cuda") else [])
    comparisons = {}
    for provider in providers:
        runner = OnnxModels(directory, provider)
        comparators = []
        timings = {}
        for count in (1, min(8, len(dataset["decks"]))):
            opening = encode_openings(dataset["decks"][:count])
            move_rows = dataset["moves"][:count]
            position = encode_positions([row["observation"] for row in move_rows],
                                        [row.get("belief") for row in move_rows])
            alpha = (torch.linspace(0, 1, len(move_rows)).unsqueeze(1)
                     if move.risk_conditioned else None)
            with torch.inference_mode():
                arguments = (position.to(device),) if alpha is None else (position.to(device), alpha.to(device))
                p, v = move(*arguments)
                wdl = deck(*(value.to(device) for value in opening))
            actual = (*runner.move(position, alpha), runner.deck(*opening))
            for given, expected in zip(actual, (p, v, wdl)):
                values = expected.detach().cpu().numpy()
                np.testing.assert_allclose(given, values, atol=1e-5, rtol=1e-4)
                comparators.append(float(np.max(np.abs(given - values))))
            start = perf_counter()
            for _ in range(10):
                runner.move(position, alpha)
                runner.deck(*opening)
            timings[str(count)] = (perf_counter() - start) * 100
        comparisons[provider] = {"max_absolute_error": max(comparators),
                                 "milliseconds_per_move_and_deck_batch": timings}
        if provider.startswith("cuda"):
            comparisons[provider]["cuda_kernel_events"] = _profile_cuda(
                files, (runner.move_inputs(position, alpha),
                        dict(zip(("own_cards", "opponent_cards", "context"), opening))),
                torch.device(provider).index or 0,
            )
    return [str(path) for path in files], comparisons


def _profile_cuda(files, inputs, device_index):
    """Verify that a run placed model kernels on CUDA, using ORT's profiling trace."""
    import onnxruntime as ort

    report = {}
    with TemporaryDirectory(prefix="triad-ort-") as directory:
        for file, values in zip(files, inputs, strict=True):
            options = ort.SessionOptions()
            options.enable_profiling = True
            options.profile_file_prefix = str(Path(directory) / file.stem)
            options.intra_op_num_threads = 1
            options.inter_op_num_threads = 1
            providers = [
                ("CUDAExecutionProvider", {"device_id": device_index, "use_tf32": "0"}),
                "CPUExecutionProvider",
            ]
            session = ort.InferenceSession(file, sess_options=options, providers=providers)
            session.disable_fallback()
            session.run(None, {name: np.asarray(value) for name, value in values.items()})
            events = json.loads(Path(session.end_profiling()).read_text())
            count = sum(event.get("cat") == "Node" and
                        event.get("args", {}).get("provider") == "CUDAExecutionProvider"
                        for event in events)
            if not count:
                raise RuntimeError(f"ONNX GPU verification found no CUDA kernel events for {file}")
            report[file.stem] = count
    return report


def _league_schedule(games, mix, rng):
    counts = np.floor(games * mix.weights).astype(int)
    remainder = games - counts.sum()
    fractional = games * mix.weights - counts
    for index in np.argsort(-fractional, kind="stable")[:remainder]:
        counts[index] += 1
    selection = [kind.value for kind, count in zip(mix.kinds, counts) for _ in range(count)]
    rng.shuffle(selection)
    return selection


def _reinforcement_round(move, deck, history, train, cfg, iteration, device):
    seed = cfg["seed"]
    lo, hi = cfg["epsilon_range"]
    mix = OpponentMix(cfg["mix"])
    rng = np.random.default_rng(child_seed(seed, iteration))
    selection = _league_schedule(cfg["games"], mix, rng)
    learning_rows, deck_rows = [], []
    played, search_stats = Counter(), Counter()
    evaluator = TorchEvaluator(move.eval(), device)
    multiplier = cfg.get("rollout_search_multiplier", 1)
    rollout_cfg = {
        **cfg, "simulations": cfg["simulations"] * multiplier,
        "iterations": cfg["iterations"] * multiplier,
    }
    for j, kind in enumerate(selection):
        index = iteration * cfg["games"] + j
        scenario_seed = child_seed(seed, index + 10_000)
        mode = "observed" if j % 2 else "full"
        request = synthetic_request(seed + 2, index, mode)
        epsilon = float(rng.uniform(lo, hi)) if kind == "epsilon_minimax" else 0.0
        opponent = history[int(rng.integers(len(history)))]
        match = _play(request, evaluator, opponent, history[0], kind, epsilon, rollout_cfg, scenario_seed,
                      int(rng.integers(2)), train=True)
        played[kind] += 1
        played[f"{kind}/{match['information']}"] += 1
        search_stats.update(match["search"])
        learning_rows.extend(match["moves"])
        if kind == "self_play":
            deck_rows.append(match["opening"])
        if (j + 1) % 20 == 0 or j + 1 == len(selection):
            print(f"Round {iteration + 1}: {j + 1}/{len(selection)} matches, {len(learning_rows)} move examples",
                  flush=True)

    if not learning_rows:
        raise RuntimeError("self-play produced no learning rows")
    sampler = Random(child_seed(seed, 20_000 + iteration))
    replay = sampler.sample(train["moves"], min(len(train["moves"]), len(learning_rows) // 3))
    if "initial_run" in cfg or reward_from_config(cfg) != STANDARD_REWARD:
        # Keep exact WDL calibration while the current searches teach the policy.
        replay = [{**row, "pi": None} for row in replay]
    learning_rows.extend(replay)
    old_decks = sampler.sample(train["decks"], min(len(train["decks"]), len(deck_rows)))
    stats = {"opponents": dict(played), "search": dict(search_stats), "deck_examples": len(deck_rows)}
    if cfg.get("augment_moves", 0):
        from .augmentation import augment_move_rows

        extra = list(augment_move_rows(
            learning_rows, samples_per_row=cfg["augment_moves"], seed=child_seed(seed, iteration + 30_000),
        ))
        learning_rows.extend(extra)
        stats["augmented_move_examples"] = len(extra)
    stats["policy_loss"] = train_moves(
        move, learning_rows, device, epochs=cfg["reinforcement_epochs"], batch_size=128, lr=3e-4,
        seed=seed + iteration + 1,
    )
    stats["deck_loss"] = train_decks(
        deck, [*deck_rows, *old_decks], device, epochs=cfg["reinforcement_epochs"], batch_size=64, lr=3e-4,
        seed=seed + iteration + 1,
    ) if deck_rows else []
    return stats


def _supervision(directory, cfg, workers, initial_run, initial_config):
    if initial_run is not None:
        candidates = [initial_run]
        distillation_source = initial_config.get("distillation", {}).get("source")
        if distillation_source:
            candidates.append(Path(distillation_source))
        for candidate in candidates:
            paths = [candidate / f"{split}-teacher.json" for split in ("train", "validation")]
            if not all(path.is_file() for path in paths):
                continue
            train, validation = [json.loads(path.read_text()) for path in paths]
            if (len(train["moves"]) == cfg["move_labels"] and len(train["decks"]) == cfg["deck_labels"]
                    and len(validation["moves"]) == max(32, cfg["move_labels"] // 8)
                    and len(validation["decks"]) == max(12, cfg["deck_labels"] // 8)):
                for path in paths:
                    copy2(path, directory / path.name)
                return train, validation

    seed = cfg["seed"]
    train = generate_supervision(directory, seed, cfg["move_labels"], cfg["deck_labels"],
                                 cfg["exact_nodes"], workers, "train")
    validation = generate_supervision(
        directory, seed + 1, max(32, cfg["move_labels"] // 8), max(12, cfg["deck_labels"] // 8),
        cfg["exact_nodes"], workers, "validation",
    )
    return train, validation


def run_experiment(args):
    import torch
    from .models import DeckModel, MoveModel
    from .onnx_backend import MOVE_INPUTS, MOVE_RISK_INPUTS

    if args.seed < 0:
        raise ValueError("seed must be nonnegative")
    cfg = dict(PRESETS[args.preset])
    for key in ("move_labels", "deck_labels", "rounds", "games", "exact_nodes",
                "simulations", "depth", "iterations", "eval_games"):
        value = getattr(args, key)
        if value is not None:
            cfg[key] = value
    lo, hi = args.epsilon_range
    if not 0 <= lo <= hi <= 1:
        raise ValueError("epsilon range must satisfy 0 <= MIN <= MAX <= 1")
    weights = args.mix if args.mix is not None else WEIGHTS
    mix = OpponentMix(dict(zip(KINDS, weights)))
    cfg.update({
        "seed": args.seed, "mix": dict(zip(KINDS, mix.weights.tolist())), "epsilon_range": [lo, hi],
        "architecture": "resmlp-token-mixing-v1",
        "move_model": {"width": 64, "blocks": 3}, "deck_model": {"width": 64, "blocks": 2},
    })
    if args.augment_moves:
        cfg["augment_moves"] = args.augment_moves
    if args.rollout_search_multiplier != 1:
        cfg["rollout_search_multiplier"] = args.rollout_search_multiplier
    if args.rewards is not None:
        WDLReward(*args.rewards)
        cfg["rewards"] = args.rewards
    if args.win_preference is not None:
        validate_win_tolerance(args.win_preference)
        cfg["win_preference"] = args.win_preference

    initial_run = args.initialize_from
    initial_config = None
    if initial_run is not None:
        if initial_run.resolve() == args.output.resolve():
            raise ValueError("initialize a different run directory")
        initial_config = json.loads((initial_run / "configuration.json").read_text())
        for key in ("architecture", "move_model", "deck_model"):
            cfg[key] = initial_config[key]
        cfg["initial_run"] = str(initial_run)
        cfg["initial_sha256"] = sha256((initial_run / "final.pt").read_bytes()).hexdigest()
        cfg["evaluation_seed"] = initial_config.get("evaluation_seed", initial_config["seed"] + 3)

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA training requested but CUDA is unavailable")
    if device.type not in ("cuda", "cpu"):
        raise ValueError("training device must be cpu or cuda")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(args.seed)
    directory = Path(args.output)
    directory.mkdir(parents=True, exist_ok=True)
    settings = directory / "configuration.json"
    if settings.exists() and cfg != json.loads(settings.read_text()):
        raise ValueError("output has a different run configuration; use a new output directory")
    atomic_json(settings, cfg)
    resume_file = directory / "progress.json"
    stages = json.loads(resume_file.read_text()) if resume_file.exists() else {}
    seed = args.seed
    started = perf_counter()
    train, validation = _supervision(directory, cfg, args.workers, initial_run, initial_config)
    if initial_run is not None:
        if "initial" in stages:
            move, deck = load_models(directory / "initial.pt", device)
        else:
            move, deck = load_models(initial_run / "final.pt", device)
            save_checkpoint(directory, "initial", move, deck, cfg)
            copy2(initial_run / "supervised.pt", directory / "supervised.pt")
            stages["initial"] = {"checkpoint": cfg["initial_run"], "sha256": cfg["initial_sha256"]}
            atomic_json(resume_file, stages)
    elif "supervised" in stages:
        move, deck = load_models(directory / "supervised.pt", device)
    else:
        move = MoveModel(**cfg["move_model"]).to(device)
        deck = DeckModel(**cfg["deck_model"]).to(device)
        print(f"Supervised training on {device}: {len(train['moves'])} moves and {len(train['decks'])} openings",
              flush=True)
        stages["supervised"] = {
            "policy_loss": train_moves(move, train["moves"], device, epochs=cfg["supervised_epochs"],
                                       batch_size=128, lr=1e-3, seed=seed),
            "deck_loss": train_decks(deck, train["decks"], device, epochs=cfg["supervised_epochs"],
                                     batch_size=64, lr=1e-3, seed=seed),
        }
        stages["supervised"]["validation"] = _measure_labels(move, deck, validation, device)
        save_checkpoint(directory, "supervised", move, deck, cfg)
        atomic_json(resume_file, stages)

    frozen_move = (load_models(directory / "supervised.pt", device)[0] if initial_run is not None
                   else deepcopy(move).eval())
    frozen = TorchEvaluator(frozen_move, device)
    history = [frozen]
    if initial_run is not None:
        history.append(TorchEvaluator(deepcopy(move).eval(), device))
    for iteration in range(cfg["rounds"]):
        name = f"round-{iteration + 1}"
        if name in stages:
            move, deck = load_models(directory / f"{name}.pt", device)
        else:
            scores = _reinforcement_round(move, deck, history, train, cfg, iteration, device)
            save_checkpoint(directory, name, move, deck, cfg)
            stages[name] = scores
            atomic_json(resume_file, stages)
        history.append(TorchEvaluator(deepcopy(move).eval(), device))

    print("Evaluating held-out matches and checking ONNX exports", flush=True)
    evaluation_seed = cfg.get("evaluation_seed", seed + 3)
    heldout = _evaluate(TorchEvaluator(move, device), frozen, cfg, evaluation_seed)
    final_checkpoint = save_checkpoint(directory, "final", move, deck, cfg)
    artifacts, parity = _check_exports(move, deck, directory, validation, str(device))
    manifest = {
        "checkpoint": final_checkpoint.name, "models": [Path(path).name for path in artifacts],
        "inputs": {"move": list(MOVE_RISK_INPUTS if move.risk_conditioned else MOVE_INPUTS),
                   "deck": ["own_cards", "opponent_cards", "context"]},
        "outputs": {"move": ["policy_logits", "wdl_logits"], "deck": ["wdl_logits"]},
        "wdl_order": ["win", "draw", "loss"], "action_index": "(slot - 1) * 9 + (cell - 1)",
        "configuration": settings.name, "seed": seed, "architecture": cfg["architecture"],
    }
    atomic_json(directory / "manifest.json", manifest)
    report = {
        "configuration": cfg,
        "split_seeds": {"teacher": train["config"]["seed"], "validation": validation["config"]["seed"],
                        "self_play": seed + 2, "evaluation": evaluation_seed},
        "teacher_coverage": {"train": train["coverage"], "validation": validation["coverage"]},
        "stages": stages, "validation": _measure_labels(move, deck, validation, device),
        "heldout": heldout, "onnx": parity,
        "terminal_rewards": vars(reward_from_config(cfg)),
        "device": str(device), "torch_version": torch.__version__,
        "seconds_this_run": perf_counter() - started,
    }
    atomic_json(directory / "report.json", report)
    return {"checkpoint": str(final_checkpoint), "models": artifacts, "report": str(directory / "report.json")}
