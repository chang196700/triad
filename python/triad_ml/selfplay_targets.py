"""Collect strict-win corrections on complete current-champion self-play games."""

from collections import Counter
from functools import partial

import numpy as np

from .belief import ReBeLSearch
from .encoding import ACTION_COUNT
from .experiment import _scenario
from .play import advance_chance, advance_move
from .reward import validate_risk_alpha
from .runtime import wdl_from_scores
from .search import PUCTSearch, action_policy, normalize, sample_action
from .strict_search import NetworkPlanner


def _supported_wdls(initial, continued, *, visits=None, min_visits=3):
    """Keep actions that survived more search without a large outcome swing."""
    supported = {}
    for action, final in continued.items():
        if action not in initial or (visits is not None and visits[action] < min_visits):
            continue
        early, late = normalize(initial[action]), normalize(final)
        if np.abs(early - late).sum() <= 0.30:
            supported[action] = late
    return supported


def _prefer_strict_win(direct, supported, initial, min_gain):
    if direct not in supported:
        return direct, 0.0
    proposed = max(supported, key=lambda action: (supported[action][0], supported[action][1], -action))
    gain = float(supported[proposed][0] - supported[direct][0])
    if gain < min_gain or (initial is not None and initial[proposed][0] <= initial[direct][0]):
        return direct, 0.0
    return proposed, gain


def _terminal_actions(game, actor, legal):
    outcomes = {}
    for action in legal:
        child = game.clone()
        child.step(action)
        scores = child.scores()
        if scores is None:
            return {}
        outcomes[action] = np.asarray(wdl_from_scores(scores, actor))
    return outcomes


def _dense_wdls(outcomes):
    if not outcomes:
        return None, None
    wdls, wins = [None] * ACTION_COUNT, [None] * ACTION_COUNT
    for action, distribution in outcomes.items():
        wdls[action] = distribution.tolist()
        wins[action] = float(distribution[0])
    return wdls, wins


def _hidden_targets(belief, history, direct, search, extra, rng, min_gain, exact):
    initial, continued = search.search_continued(belief, extra, rng=rng)
    actor = belief.worlds[0].game.turn()
    representatives = {world.histories[actor]: world for world in belief.worlds}
    policies, selected = {}, {}
    for key, outcomes in continued.root_action_wdls.items():
        incumbent = int(direct.behavior(representatives[key]).argmax())
        previous = initial.root_action_wdls[key]
        supported = {}
        if exact:
            supported = {action: normalize(wdl) for action, wdl in outcomes.items()}
        elif continued.depth > 1:
            supported = _supported_wdls(previous, outcomes)
        action, gain = _prefer_strict_win(incumbent, supported, None if exact else previous, min_gain)
        policies[key] = action_policy([action])
        selected[key] = action, gain, supported
    return (*selected[history], lambda world: policies[world.histories[actor]])


def collect_selfplay_game(request, evaluate, configuration, seed):
    """Play with one frozen model and return actual moves plus supported action estimates.

    WDL on a row is the completed game's outcome for the acting player.
    Per-action WDL is estimated separately for the acting information set.
    """
    simulations = configuration.get("simulations", 16)
    extra_simulations = configuration.get("extra_simulations", 16)
    iterations = configuration.get("iterations", 4)
    extra_iterations = configuration.get("extra_iterations", 6)
    late_depth = configuration.get("late_depth", 2)
    late_cells = configuration.get("late_cells", 4)
    min_visits = configuration.get("min_puct_visits", 3)
    min_gain = configuration.get("min_win_gain", 0.035)
    alpha = configuration.get("risk_alpha", 0.5)
    exploration = configuration.get("exploration", 0.08)
    validate_risk_alpha(alpha)
    if not 0 <= exploration <= 1 or not 0 < min_gain <= 1 or min_visits < 1:
        raise ValueError("self-play requires valid exploration, strict-win gain, and visit limits")

    rng = np.random.default_rng(seed)
    game, belief, private = _scenario(
        request, request["information"] == "observed", seed, configuration.get("particles", 6),
    )
    mode = "full" if belief is None else "observed"
    rules = game.observe()["rules"]
    puct = PUCTSearch(evaluate, simulations=simulations, risk_alpha=0.0) if belief is None else None
    rebel = (ReBeLSearch(evaluate, depth=late_depth, iterations=iterations, risk_alpha=0.0, state_budget=16_000)
             if belief is not None else None)
    planner = NetworkPlanner(partial(evaluate.policy_logits, risk_alpha=alpha))
    rows = []
    counts = Counter()

    while game.scores() is None:
        belief, private = advance_chance(game, belief, private)
        actor = game.turn()
        observation = game.observe(actor, full=belief is None)
        legal = game.legal_actions()
        empty = observation["board"].count(None)
        direct = planner.search(game) if belief is None else planner.search_observed(belief, private[actor])
        target, gain, supported, behavior = direct.action, 0.0, {}, direct.behavior
        source = "champion"
        terminal_placement = empty == 1 and ("sudden_death" not in rules or observation["round"] >= 5)
        if belief is None and (len(legal) > 1 or terminal_placement):
            supported = _terminal_actions(game, actor, legal) if empty == 1 else {}
            earlier = None
            source = "terminal" if supported else "puct"
            if not supported and len(legal) > 1:
                initial, continued = puct.search_continued(game, extra_simulations, rng=rng)
                visits = np.rint(continued.policy * (simulations + extra_simulations)).astype(int)
                earlier = initial.action_wdls
                supported = _supported_wdls(earlier, continued.action_wdls, visits=visits, min_visits=min_visits)
            target, gain = _prefer_strict_win(direct.action, supported, earlier, min_gain)
        elif belief is not None and empty <= late_cells and (len(legal) > 1 or terminal_placement):
            target, gain, supported, behavior = _hidden_targets(
                belief, private[actor], direct, rebel, extra_iterations, rng, min_gain, terminal_placement,
            )
            source = "terminal" if terminal_placement else "rebel"

        policy = action_policy([target])
        action_distribution = (1 - exploration) * policy + exploration * action_policy(legal)
        action = sample_action(action_distribution, rng)
        action_wdl, expert_scores = _dense_wdls(supported)
        if action_wdl is None:
            source = "champion"
        counts[source] += 1
        counts["supported_actions"] += len(supported)
        counts["corrections"] += gain > 0
        rows.append({
            "observation": observation, "belief": None if belief is None else belief.payload(),
            "legal": legal, "pi": policy.tolist(), "alpha": alpha, "teacher_action": target,
            "student_action": direct.action, "played_action": action, "action_wdl": action_wdl,
            "expert_scores": expert_scores, "teacher_gap": gain, "target_source": source,
            "search_correction": gain > 0, "information": mode, "position": f"{seed}/{len(rows)}",
            "ply": 9 - empty, "weight": 1.0 if gain > 0 else 0.2,
        })
        belief, private = advance_move(game, action, belief, private, behavior, exploration)

    scores = game.scores()
    for row in rows:
        row["wdl"] = wdl_from_scores(scores, row["observation"]["viewer"])
    return {
        "information": mode, "rules": rules, "seed": seed, "draw": scores[0] == scores[1],
        "scores": list(scores), "search": dict(counts), "moves": rows,
    }
