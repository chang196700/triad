"""Collect strict-win expert corrections on direct network trajectories."""

import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from math import isfinite
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from .belief import ReBeLSearch
from .decks import child_seed
from .encoding import ACTION_COUNT
from .experiment import _scenario
from .observed_win_search import ObservedWinSearch, ReplyBudgetExceeded
from .play import advance_chance, advance_move
from .reward import validate_risk_alpha
from .runtime import wdl_from_scores
from .scenarios import RULE_PROFILES, synthetic_request
from .search import PUCTSearch, action_policy, sample_action
from .strict_search import NetworkPlanner, StrictWinPlanner
from .training import TorchEvaluator, load_models


def _action_order(action, distributions, policy):
    return round(float(distributions[action][0]), 8), distributions[action][1], policy[action], -action


def _crisp_choice(distributions, policy):
    """Choose strict wins first, then use draws and strategy mass as tie breakers."""
    return max(distributions, key=lambda action: _action_order(action, distributions, policy))


class _Expert:
    def __init__(
        self, evaluate, frozen, *, simulations, beam, observed_depth,
        observed_iterations, observed_extra_iterations,
    ):
        self.full = StrictWinPlanner(evaluate, frozen, historical_simulations=simulations, beam=beam)
        self.early = ReBeLSearch(evaluate, depth=1, iterations=observed_iterations, risk_alpha=0.0)
        self.late = ReBeLSearch(evaluate, depth=observed_depth, iterations=observed_iterations,
                               risk_alpha=0.0, state_budget=16_000)
        self.extra_iterations = observed_extra_iterations

    def choose(self, game, belief, history, student_action, *, reply=None, reply_beam=5):
        if belief is None:
            answer = self.full.search(game, compare_actions=(student_action,))
            return answer.action, answer.behavior, answer.action_wins, None
        if len(belief.worlds) == 1 and reply is None:
            reference = belief.worlds[0]
            if reference.histories[game.turn()] != history:
                raise ValueError("the acting player's private history is outside the public support")
            answer = self.full.search(reference.game, compare_actions=(student_action,))
            return answer.action, (lambda world: answer.policy), answer.action_wins, None

        side = game.turn()
        observation = game.observe(side)
        open_cells = sum(cell is None for cell in observation["board"])
        search = self.late if open_cells <= 5 else self.early
        _, solved = search.search_continued(belief, self.extra_iterations)
        values = solved.root_action_wdls
        if reply is not None:
            direct = reply.student.search_observed(belief, history).behavior
            direct_actions = {world.histories[side]: int(direct(world).argmax()) for world in belief.worlds}
            proposals = {}
            for key, wdls in values.items():
                ranked = sorted(wdls, key=lambda move: _action_order(move, wdls, solved.average_policy[key]),
                                reverse=True)
                candidates = ranked if open_cells <= reply.tail else ranked[:reply_beam]
                proposals[key] = list(dict.fromkeys([*candidates, direct_actions[key]]))
            try:
                values = reply.score(belief, proposals)
            except ReplyBudgetExceeded:
                pass
        scores = values[history]
        action = _crisp_choice(scores, solved.average_policy[history])
        wins = {move: float(wdl[0]) for move, wdl in scores.items()}
        policies = {
            key: action_policy([_crisp_choice(values, solved.average_policy[key])])
            for key, values in values.items()
        }
        return action, (lambda world: policies[world.histories[side]]), wins, scores


def _dense_actions(values):
    if values is None:
        return None
    dense = [None] * ACTION_COUNT
    for action, value in values.items():
        dense[action] = value.tolist() if isinstance(value, np.ndarray) else float(value)
    return dense


def _collect_match(
    index, *, configuration, seed, teacher, student, frozen, alpha, teacher_fraction, expert_options,
    mode="mixed", opponent="mixed", observed_planner="cfr", observed_reply_beam=5,
    observed_tail=3, observed_reply_depth=1, observed_continuation_beam=3,
    observed_opponent_beam=6, observed_reply_nodes=12_000, rule_profiles=None,
):
    family, seat = divmod(index, 2)
    profiles = RULE_PROFILES if rule_profiles is None else rule_profiles
    if mode == "observed":
        profiles = tuple(rules for rules in profiles if "all_open" not in rules)
    cycle, profile = divmod(family, len(profiles))
    information = ("observed" if (cycle + profile) % 2 else "full") if mode == "mixed" else mode
    scenario = cycle * len(RULE_PROFILES) + RULE_PROFILES.index(profiles[profile])
    request = synthetic_request(seed, scenario, information)
    match_seed = child_seed(seed, family)
    game, belief, private = _scenario(request, information == "observed", match_seed, configuration["particles"])
    information = "full" if belief is None else "observed"
    rival = ("random" if (family // 2) % 2 == 0 else "historical") if opponent == "mixed" else opponent
    rng = np.random.default_rng(match_seed)
    run_teacher = np.random.default_rng(child_seed(match_seed, seat)).random() < teacher_fraction
    expert = _Expert(teacher, frozen, simulations=configuration["simulations"], **expert_options)
    planner = NetworkPlanner(partial(student.policy_logits, risk_alpha=alpha))
    if belief is None:
        historical = PUCTSearch(frozen, simulations=configuration["simulations"])
    else:
        historical = ReBeLSearch(frozen, depth=configuration["depth"], iterations=configuration["iterations"])
    reply = (
        ObservedWinSearch(
            teacher, historical, planner, opponent=rival, tail=observed_tail, depth=observed_reply_depth,
            continuation_beam=observed_continuation_beam, opponent_beam=observed_opponent_beam,
            node_budget=observed_reply_nodes,
        )
        if belief is not None and observed_planner == "best_response" else None
    )

    rows = []
    while game.scores() is None:
        belief, private = advance_chance(game, belief, private)
        actor = game.turn()
        if actor == seat:
            observation = game.observe(actor, full=belief is None)
            history = None if private is None else private[actor]
            direct = planner.search(game) if belief is None else planner.search_observed(belief, history)
            legal = game.legal_actions()
            target, teacher_behavior, wins, action_wdl = expert.choose(
                game, belief, history, direct.action, reply=reply, reply_beam=observed_reply_beam,
            )
            action, behavior = (target, teacher_behavior) if run_teacher else (direct.action, direct.behavior)
            rows.append({
                "observation": observation, "belief": None if belief is None else belief.payload(),
                "legal": legal, "pi": action_policy([target]).tolist(), "alpha": alpha,
                "teacher_action": target, "student_action": direct.action, "played_action": action,
                "teacher_win_probability": None if wins is None else wins[target],
                "expert_scores": _dense_actions(wins), "action_wdl": _dense_actions(action_wdl),
                "teacher_gap": None if wins is None else max(0.0, wins[target] - wins[direct.action]),
                "position": f"{seed}/{index}/{len(rows)}", "information": information,
                "ply": 9 - observation["board"].count(None),
                "observed_reply_depth": None if reply is None else reply.last_depth,
                "observed_reply_exact": reply is not None and reply.last_exact,
            })
        elif rival == "random":
            action = sample_action(action_policy(game.legal_actions()), rng)
            behavior = lambda world: action_policy(world.game.legal_actions())
        elif belief is None:
            action = sample_action(historical.search(game, rng=rng).policy, rng)
            behavior = None
        else:
            answer = historical.search(belief, rng=rng)
            action = sample_action(answer.continuation_policy(private[actor], sampled=True), rng)
            behavior = lambda world: answer.policy_for(world, sampled=True)
        belief, private = advance_move(game, action, belief, private, behavior)

    wdl = wdl_from_scores(game.scores(), seat)
    for row in rows:
        row["wdl"] = wdl
    return {
        "index": index, "family": family, "seat": seat, "information": information,
        "opponent": rival, "behavior": "teacher" if run_teacher else "student",
        "observed_planner": observed_planner if belief is not None else None,
        "outcome": ("win", "draw", "loss")[wdl.index(1.0)],
        "rules": request["rules"], "moves": rows,
    }


def _runner(teacher_checkpoint, student_checkpoint, frozen_checkpoint, device, options):
    import torch

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    teacher, _ = load_models(teacher_checkpoint, device)
    frozen, _ = load_models(frozen_checkpoint, device)
    if student_checkpoint.resolve() == teacher_checkpoint.resolve():
        student = teacher
    else:
        student, _ = load_models(student_checkpoint, device)
    return partial(_collect_match, teacher=TorchEvaluator(teacher, device),
                   student=TorchEvaluator(student, device), frozen=TorchEvaluator(frozen, device),
                   **options)


def _init_worker(*args):
    global _worker
    _worker = _runner(*args)


def _worker_match(index):
    return _worker(index)


def iter_win_expert_matches(
    source, *, seed, games, device="cpu", workers=1, start=0,
    student_checkpoint=None, teacher_checkpoint=None, alpha=0.5, teacher_fraction=0.25,
    beam=9, observed_depth=2, observed_iterations=12, observed_extra_iterations=8,
    mode="mixed", opponent="mixed", observed_planner="cfr", observed_reply_beam=5,
    observed_tail=3, observed_reply_depth=1, observed_continuation_beam=3,
    observed_opponent_beam=6, observed_reply_nodes=12_000, rule_profiles=None,
):
    """Label learner turns with one-hot strict-win experts on mostly direct-policy games."""
    if min(seed, start) < 0 or min(games, workers, beam, observed_depth, observed_iterations,
                                  observed_extra_iterations) < 1:
        raise ValueError("seeds and offsets must be nonnegative and match and search budgets must be positive")
    if not isfinite(teacher_fraction) or not 0 <= teacher_fraction <= 1:
        raise ValueError("the teacher trajectory fraction must be finite and in [0, 1]")
    if mode not in ("mixed", "full", "observed") or opponent not in ("mixed", "random", "historical"):
        raise ValueError("unknown information mode or opponent selection")
    if (observed_planner not in ("cfr", "best_response")
            or min(observed_reply_beam, observed_continuation_beam, observed_opponent_beam, observed_reply_nodes) < 1
            or not 0 <= observed_tail <= 4 or not 1 <= observed_reply_depth <= 3):
        raise ValueError("invalid observed planner or reply and endgame budgets")
    if rule_profiles is not None:
        rule_profiles = tuple(tuple(profile) for profile in rule_profiles)
        if (not rule_profiles or any(profile not in RULE_PROFILES for profile in rule_profiles)
                or (mode == "observed" and all("all_open" in profile for profile in rule_profiles))):
            raise ValueError("choose at least one compatible synthetic rule profile")
    validate_risk_alpha(alpha)
    source = Path(source)
    config = json.loads((source / "configuration.json").read_text())
    teacher = source / "final.pt" if teacher_checkpoint is None else Path(teacher_checkpoint)
    student = source / "final.pt" if student_checkpoint is None else Path(student_checkpoint)
    options = {
        "configuration": config, "seed": seed, "alpha": float(alpha), "teacher_fraction": teacher_fraction,
        "mode": mode, "opponent": opponent, "observed_planner": observed_planner,
        "observed_reply_beam": observed_reply_beam, "observed_tail": observed_tail,
        "observed_reply_depth": observed_reply_depth, "observed_continuation_beam": observed_continuation_beam,
        "observed_opponent_beam": observed_opponent_beam, "observed_reply_nodes": observed_reply_nodes,
        "rule_profiles": rule_profiles,
        "expert_options": {"beam": beam, "observed_depth": observed_depth,
                           "observed_iterations": observed_iterations,
                           "observed_extra_iterations": observed_extra_iterations},
    }
    args = teacher, student, source / "supervised.pt", device, options
    indices = range(start, start + games)
    if workers == 1:
        yield from map(_runner(*args), indices)
        return
    with ProcessPoolExecutor(
        max_workers=min(games, workers), mp_context=get_context("spawn"),
        initializer=_init_worker, initargs=args,
    ) as pool:
        yield from pool.map(_worker_match, indices)
