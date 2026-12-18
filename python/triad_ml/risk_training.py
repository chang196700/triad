"""Collect continued-search targets and distill a risk-conditioned move policy."""

import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from itertools import combinations
from math import isfinite
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from .belief import ReBeLSearch
from .decks import child_seed
from .distillation import _kl, _masked_logits, _snapshot
from .encoding import ACTION_COUNT, encode_positions
from .experiment import _scenario
from .play import advance_chance, advance_move
from .scenarios import RULE_PROFILES, synthetic_request
from .search import PUCTSearch, action_policy, sample_action
from .training import TorchEvaluator, load_models

DEFAULT_ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
_PREFERENCE_LOSS_WEIGHT = 0.3
_TRADEOFF_GAP = 0.01


def _alphas(values):
    alphas = tuple(float(value) for value in values)
    if len(alphas) < 2 or len(set(alphas)) != len(alphas):
        raise ValueError("risk training needs at least two distinct draw weights")
    if any(not isfinite(alpha) or not 0 <= alpha <= 1 for alpha in alphas):
        raise ValueError("draw weights must be finite and in the interval [0, 1]")
    return alphas


def _search_targets(game, belief, private, search, extra_steps, seed):
    rng = np.random.default_rng(seed)
    if belief is None:
        base, expert = search.search_continued(game, extra_steps, rng=rng)
        return base, expert, None
    base, expert = search.search_continued(belief, extra_steps, rng=rng)
    history = private[game.turn()]
    return base.decision(game, history), expert.decision(game, history), expert.policy_for


def _action_targets(answer, alpha):
    if answer.action_wdls is None:
        return None, None
    scores = [None] * len(answer.policy)
    outcomes = [None] * len(answer.policy)
    for action, wdl in answer.action_wdls.items():
        scores[action] = float(wdl[0] + alpha * wdl[1])
        outcomes[action] = wdl.tolist()
    return scores, outcomes


def _policy_response(game, belief, evaluate, alpha):
    actor = game.turn()
    if belief is None:
        probabilities, _ = evaluate.evaluate_with_risk(
            [game.observe(actor, full=True)], risk_alpha=[alpha],
        )
        actions = game.legal_actions()
        return action_policy(actions, probabilities[0][actions]), None

    public = belief.payload()
    representatives = {world.histories[actor]: world for world in belief.worlds}
    probabilities, _ = evaluate.evaluate_with_risk(
        [world.observations[actor] for world in representatives.values()],
        [public] * len(representatives), risk_alpha=[alpha] * len(representatives),
    )
    policies = {}
    for (history, world), policy in zip(representatives.items(), probabilities, strict=True):
        actions = world.game.legal_actions()
        policies[history] = action_policy(actions, policy[actions])
    return policies, lambda world: policies[world.histories[actor]]


def _collect_match(
    index, *, seed, evaluate, alphas, positions_per_match, particles, base_simulations,
    extra_simulations, depth, base_iterations, extra_iterations,
):
    family, role = divmod(index, 2)
    cycle, profile = divmod(family, len(RULE_PROFILES))
    information = "observed" if (cycle + profile) % 2 else "full"
    request = synthetic_request(seed, family, information)
    match_seed = child_seed(seed, family)
    game, belief, private = _scenario(request, information == "observed", match_seed, particles)
    information = "full" if belief is None else "observed"
    rng = np.random.default_rng(child_seed(match_seed, role))
    positions = set(rng.choice(8, size=positions_per_match, replace=False))
    rollout_alpha = float(rng.choice(alphas))
    behavior = ("expert", "network", "random")[(family + role) % 3]
    if belief is None:
        searches = {alpha: PUCTSearch(evaluate, simulations=base_simulations, risk_alpha=alpha)
                    for alpha in alphas}
        extra_steps = extra_simulations
    else:
        searches = {
            alpha: ReBeLSearch(evaluate, depth=depth, iterations=base_iterations, risk_alpha=alpha)
            for alpha in alphas
        }
        extra_steps = extra_iterations

    rows = []
    for ply in range(max(positions) + 1):
        if game.scores() is not None:
            break
        belief, private = advance_chance(game, belief, private)
        actor = game.turn()
        legal = game.legal_actions()
        chosen = None
        if ply in positions:
            observation = game.observe(actor, full=belief is None)
            payload = None if belief is None else belief.payload()
            search_seed = child_seed(match_seed, ply)
            for alpha, search in searches.items():
                base, expert, policy_for = _search_targets(
                    game, belief, private, search, extra_steps, search_seed,
                )
                scores, action_wdl = _action_targets(expert, alpha)
                rows.append({
                    "observation": observation, "belief": payload, "legal": legal,
                    "alpha": alpha, "position": f"{seed}/{index}/{ply}", "information": information,
                    "base_pi": base.policy.tolist(), "base_wdl": base.wdl.tolist(),
                    "pi": expert.policy.tolist(), "wdl": expert.wdl.tolist(),
                    "expert_scores": scores, "action_wdl": action_wdl,
                })
                if alpha == rollout_alpha:
                    chosen = expert.policy, policy_for
        if ply == max(positions):
            break

        if chosen is not None and behavior == "expert":
            policy, belief_policy = chosen
        elif behavior == "random":
            policy = action_policy(legal)
            belief_policy = lambda world: action_policy(world.game.legal_actions())
        else:
            policy, belief_policy = _policy_response(game, belief, evaluate, rollout_alpha)
            if belief is not None:
                policy = policy[private[actor]]
        # Match the actual exploratory placements in the public likelihood.
        exploration = 0.12
        action = sample_action((1 - exploration) * policy + exploration * action_policy(legal), rng)
        belief, private = advance_move(game, action, belief, private, belief_policy, exploration)

    return {
        "index": index, "family": family, "information": information, "behavior": behavior,
        "rules": request["rules"], "moves": rows,
    }


def _make_runner(checkpoint, device, options):
    import torch

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    model, _ = load_models(checkpoint, device)
    return partial(_collect_match, evaluate=TorchEvaluator(model, device), **options)


def _init_worker(checkpoint, device, options):
    global _worker_match
    _worker_match = _make_runner(checkpoint, device, options)


def _run_worker_match(index):
    return _worker_match(index)


def iter_risk_expert_matches(
    source, *, seed, games, risk_alphas=DEFAULT_ALPHAS, base_simulations=12, extra_simulations=60,
    depth=1, base_iterations=4, extra_iterations=12, positions_per_match=4, device="cpu",
    workers=1, start=0, teacher_checkpoint=None,
):
    """Yield search-labeled matches in index order, keeping paired alphas on the same state."""
    if min(seed, start) < 0 or min(games, workers, depth, base_iterations, base_simulations,
                                   extra_simulations, extra_iterations) < 1:
        raise ValueError("risk teacher seeds and starts must be nonnegative and budgets positive")
    if not 1 <= positions_per_match <= 8:
        raise ValueError("risk teacher needs one to eight labeled positions per match")
    source = Path(source)
    config = json.loads((source / "configuration.json").read_text())
    options = {
        "seed": seed, "alphas": _alphas(risk_alphas), "particles": config.get("particles", 6),
        "positions_per_match": positions_per_match, "base_simulations": base_simulations,
        "extra_simulations": extra_simulations, "depth": depth, "base_iterations": base_iterations,
        "extra_iterations": extra_iterations,
    }
    checkpoint = source / "final.pt" if teacher_checkpoint is None else Path(teacher_checkpoint)
    indices = range(start, start + games)
    runner_args = checkpoint, device, options
    if workers == 1:
        yield from map(_make_runner(*runner_args), indices)
        return
    with ProcessPoolExecutor(
        max_workers=min(workers, games), mp_context=get_context("spawn"),
        initializer=_init_worker, initargs=runner_args,
    ) as pool:
        yield from pool.map(_run_worker_match, indices)


def _decisive_targets(policy, legal):
    """Treat exact or near policy ties as having no unique preferred action."""
    values, actions = policy.masked_fill(~legal, -1).topk(2, dim=-1)
    return torch.where(values[:, 0] - values[:, 1] > 1e-3, actions[:, 0], -1)


def _switched(indices, preferred):
    return len({int(preferred[index]) for index in indices if preferred[index] >= 0}) > 1


def _counter_actions(indices, preferred, action_scores, alphas):
    choices = {}
    for a, b in combinations(indices, 2):
        preferred_a, preferred_b = int(preferred[a]), int(preferred[b])
        if min(preferred_a, preferred_b) < 0 or preferred_a == preferred_b or alphas[a] == alphas[b]:
            continue
        gain_a = float(action_scores[a, preferred_a] - action_scores[a, preferred_b])
        gain_b = float(action_scores[b, preferred_b] - action_scores[b, preferred_a])
        if not isfinite(gain_a) or not isfinite(gain_b) or min(gain_a, gain_b) < _TRADEOFF_GAP:
            continue
        if a not in choices or gain_a > choices[a][0]:
            choices[a] = (gain_a, preferred_b)
        if b not in choices or gain_b > choices[b][0]:
            choices[b] = (gain_b, preferred_a)
    return choices


@dataclass(frozen=True)
class _Examples:
    features: torch.Tensor
    alphas: torch.Tensor
    legal: torch.Tensor
    policies: torch.Tensor
    wdls: torch.Tensor
    anchor_wdls: torch.Tensor
    weights: torch.Tensor
    action_scores: torch.Tensor
    action_wdls: torch.Tensor
    base_actions: torch.Tensor
    preferred_actions: torch.Tensor
    counter_actions: torch.Tensor
    positions: dict
    modes: tuple

    def __len__(self):
        return len(self.features)

    def batch(self, indices, device):
        return tuple(tensor[indices].to(device) for tensor in (
            self.features, self.alphas, self.legal, self.policies, self.wdls, self.anchor_wdls,
            self.weights, self.preferred_actions, self.counter_actions, self.action_wdls,
        ))


def _distribution(rows, key, width):
    target = torch.tensor([row[key] for row in rows], dtype=torch.float32)
    if target.shape != (len(rows), width) or not torch.isfinite(target).all() or (target < 0).any():
        raise ValueError(f"the {key} target needs {width} finite nonnegative probabilities")
    totals = target.sum(-1, keepdim=True)
    if (totals <= 0).any():
        raise ValueError(f"the {key} target needs positive total probability")
    return target / totals


@torch.no_grad()
def _prepare(rows, reference, device, batch_size):
    if not rows:
        raise ValueError("risk distillation needs at least one labeled search position")
    rows = list(rows)
    alphas = torch.tensor([row["alpha"] for row in rows], dtype=torch.float32).unsqueeze(1)
    if not torch.isfinite(alphas).all() or (alphas < 0).any() or (alphas > 1).any():
        raise ValueError("draw weights must be finite and in the interval [0, 1]")
    legal = torch.zeros((len(rows), ACTION_COUNT), dtype=torch.bool)
    positions = defaultdict(list)
    action_scores = torch.full(legal.shape, float("nan"))
    action_wdls = torch.zeros((*legal.shape, 3))
    for index, row in enumerate(rows):
        actions = row["legal"]
        if not actions or any(not 0 <= action < ACTION_COUNT for action in actions):
            raise ValueError("every risk-distillation position needs valid legal actions")
        legal[index, actions] = True
        positions[row["position"]].append(index)
        scores = row.get("expert_scores")
        if scores is not None:
            if len(scores) != ACTION_COUNT:
                raise ValueError("expert action scores must follow slot-major action indexing")
            action_scores[index] = torch.tensor([float("nan") if score is None else score for score in scores])
        wdls = row.get("action_wdl")
        if wdls is not None:
            if len(wdls) != ACTION_COUNT:
                raise ValueError("expert action WDL must follow slot-major action indexing")
            observed = [action for action, wdl in enumerate(wdls) if wdl is not None]
            if observed:
                target = torch.as_tensor([wdls[action] for action in observed])
                sums = target.sum(-1, keepdim=True)
                if (target.shape != (len(observed), 3) or not torch.isfinite(target).all()
                        or (target < 0).any() or (sums <= 0).any() or not legal[index, observed].all()):
                    raise ValueError("expert action WDL must be finite, nonnegative and restricted to legal actions")
                action_wdls[index, observed] = target / sums

    policies = _distribution(rows, "pi", ACTION_COUNT)
    base_policies = _distribution(rows, "base_pi", ACTION_COUNT)
    if (policies[~legal] > 0).any() or (base_policies[~legal] > 0).any():
        raise ValueError("continued-search policies may assign mass only to legal actions")
    wdls = _distribution(rows, "wdl", 3)
    features = encode_positions([row["observation"] for row in rows], [row.get("belief") for row in rows])
    preferred = _decisive_targets(policies, legal)
    weights = torch.ones(len(rows))
    counters = torch.full_like(preferred, -1)
    for indices in positions.values():
        choices = _counter_actions(indices, preferred, action_scores, alphas[:, 0])
        if choices:
            weights[indices] *= 2.5
            for index, (_, action) in choices.items():
                counters[index] = action
    anchor_wdls = []
    for start in range(0, len(rows), batch_size):
        block = slice(start, start + batch_size)
        _, wdl = reference(features[block].to(device), alphas[block].to(device))
        anchor_wdls.append(wdl.softmax(-1).cpu())
    modes = tuple(row.get("information", "observed" if row.get("belief") is not None else "full") for row in rows)
    return _Examples(
        features, alphas, legal, policies, wdls, torch.cat(anchor_wdls), weights / weights.mean(),
        action_scores, action_wdls, base_policies.argmax(-1), preferred, counters, dict(positions), modes,
    )


def _preference_response(examples, actions):
    preferred = examples.preferred_actions
    alphas = examples.alphas[:, 0]
    distinct = {position: indices for position, indices in examples.positions.items()
                if len(set(alphas[indices].tolist())) > 1}
    teacher_sensitive = 0
    model_sensitive = 0
    model_sensitive_agreement = 0
    model_matches_teacher_switch = 0
    teacher_tradeoff = 0
    model_tradeoff = 0
    for indices in distinct.values():
        teacher_changes = _switched(indices, preferred)
        model_changes = _switched(indices, actions)
        teacher_sensitive += teacher_changes
        model_sensitive += model_changes
        if teacher_changes:
            model_sensitive_agreement += model_changes
            matches = {int(actions[index]) for index in indices if actions[index] == preferred[index]}
            model_matches_teacher_switch += len(matches) > 1
        supported = [index for index in indices if examples.counter_actions[index] >= 0]
        if supported:
            teacher_tradeoff += 1
            matches = {int(actions[index]) for index in supported if actions[index] == preferred[index]}
            model_tradeoff += len(matches) > 1
    return {
        "matched_positions": len(distinct), "expert_alpha_sensitive_positions": teacher_sensitive,
        "model_alpha_sensitive_positions": model_sensitive,
        "model_changes_on_expert_sensitive_positions": model_sensitive_agreement,
        "model_matches_distinct_expert_actions": model_matches_teacher_switch,
        "expert_score_tradeoff_positions": teacher_tradeoff,
        "model_matches_distinct_expert_tradeoff_actions": model_tradeoff,
    }


def _preference_loss(logits, preferred, counters):
    eligible = counters >= 0
    chosen = logits.gather(1, preferred.clamp_min(0)[:, None])[:, 0]
    alternative = logits.gather(1, counters.clamp_min(0)[:, None])[:, 0]
    gaps = torch.where(eligible, alternative - chosen, 0)
    return (torch.nn.functional.softplus(gaps) * eligible).sum() / eligible.sum().clamp_min(1)


def _conditional_metrics(examples, log_policy, log_wdl, log_action_wdl):
    policies = examples.policies
    actions = log_policy.argmax(-1)
    selected = policies.gather(1, actions[:, None])[:, 0]
    baseline_selected = policies.gather(1, examples.base_actions[:, None])[:, 0]
    best = policies.max(-1).values
    hit = (selected >= best - 1e-6).float()
    policy_ce = -(policies * log_policy).sum(-1)
    wdl_l1 = (log_wdl.exp() - examples.wdls).abs().sum(-1)
    reference = examples.anchor_wdls
    wdl_kl = _kl(log_wdl, examples.wdls)
    anchor_kl = _kl(log_wdl, reference)
    by_action = examples.action_scores
    estimates = by_action.gather(1, actions[:, None])[:, 0]
    supported = torch.isfinite(estimates)
    regret = by_action.nan_to_num(nan=-1).max(-1).values - estimates
    alphas = examples.alphas[:, 0]
    action_known = examples.action_wdls.sum(-1) > 0
    action_kl = _kl(log_action_wdl, examples.action_wdls) if log_action_wdl is not None else None

    def measures(indices):
        known = supported[indices]
        known_outcomes = action_known[indices]
        return {
            "rows": len(indices),
            "teacher_agreement": float(hit[indices].mean()),
            "teacher_mass_at_argmax": float(selected[indices].mean()),
            "base_search_teacher_agreement": float((baseline_selected[indices] >= best[indices] - 1e-6).float().mean()),
            "policy_cross_entropy": float(policy_ce[indices].mean()),
            "wdl_kl": float(wdl_kl[indices].mean()),
            "wdl_mean_l1": float(wdl_l1[indices].mean()),
            "reference_wdl_kl": float(anchor_kl[indices].mean()),
            "action_score_supported_rows": int(known.sum()),
            "expert_score_mean_regret": float(regret[indices][known].mean()) if known.any() else None,
            "action_wdl_labeled_actions": int(known_outcomes.sum()),
            "action_wdl_kl": (float(action_kl[indices][known_outcomes].mean())
                              if action_kl is not None and known_outcomes.any() else None),
        }

    result = measures(torch.arange(len(examples)))
    result["weighted_policy_cross_entropy"] = float((policy_ce * examples.weights).mean())
    result["preference_loss"] = float(_preference_loss(
        log_policy, examples.preferred_actions, examples.counter_actions,
    ))
    result["by_alpha"] = {
        str(float(alpha)): measures(torch.nonzero(alphas == alpha, as_tuple=True)[0])
        for alpha in alphas.unique(sorted=True)
    }
    result["by_information"] = {
        mode: measures(torch.as_tensor([index for index, value in enumerate(examples.modes) if value == mode]))
        for mode in sorted(set(examples.modes))
    }
    result["preference_response"] = _preference_response(examples, actions)
    return result


def _predictions(model, features, alphas):
    if getattr(model, "risk_action_wdl", False):
        return model.forward_with_action_wdl(features, alphas)
    policy, wdl = model(features, alphas)
    return policy, wdl, None


def _action_wdl_loss(logits, target):
    if logits is None:
        return target.new_zeros(())
    observed = target.sum(-1) > 0
    losses = _kl(logits.log_softmax(-1), target)
    return (losses * observed).sum() / observed.sum().clamp_min(1)


@torch.no_grad()
def _measure(model, examples, device, batch_size):
    model.eval()
    policies, values, action_values = [], [], []
    for start in range(0, len(examples), batch_size):
        features, alpha, legal, *_ = examples.batch(slice(start, start + batch_size), device)
        logits, wdl, action_wdl = _predictions(model, features, alpha)
        policies.append(_masked_logits(logits, legal).log_softmax(-1).cpu())
        values.append(wdl.log_softmax(-1).cpu())
        if action_wdl is not None:
            action_values.append(action_wdl.log_softmax(-1).cpu())
    action_log_wdl = torch.cat(action_values) if action_values else None
    return _conditional_metrics(examples, torch.cat(policies), torch.cat(values), action_log_wdl)


def measure_risk_distillation(model, reference, rows, device, *, batch_size=256):
    """Measure imitation, WDL fidelity and action changes on paired risk probes."""
    examples = _prepare(rows, reference.to(device).eval(), device, batch_size)
    return _measure(model.to(device), examples, device, batch_size)


def risk_validation_loss(metrics, value_weight, anchor_weight, action_weight):
    return (metrics["weighted_policy_cross_entropy"] + value_weight * metrics["wdl_kl"]
            + anchor_weight * metrics["reference_wdl_kl"]
            + _PREFERENCE_LOSS_WEIGHT * metrics["preference_loss"]
            + action_weight * (metrics["action_wdl_kl"] or 0.0))


def fit_risk_distillation(
    student, reference, train_rows, validation_rows, device,
    *, epochs, batch_size, lr, seed, value_weight=1.0, anchor_weight=0.25, progress=None,
    action_weight=0.5,
):
    """Restore the best validation epoch after distilling joint policy and WDL distributions."""
    if epochs < 0 or batch_size < 1 or not isfinite(lr) or lr <= 0:
        raise ValueError("risk distillation needs nonnegative epochs and positive batch size and learning rate")
    if any(not isfinite(value) or value < 0 for value in (value_weight, anchor_weight, action_weight)):
        raise ValueError("risk distillation loss weights must be finite and nonnegative")
    if not student.risk_conditioned:
        raise ValueError("risk distillation needs a risk-conditioned move model")

    reference.to(device).eval()
    train = _prepare(train_rows, reference, device, batch_size)
    validation = _prepare(validation_rows, reference, device, batch_size)
    student.to(device).eval()
    before = _measure(student, validation, device, batch_size)
    best, weights, best_epoch = before, _snapshot(student), 0
    optimizer = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=1e-4)
    rng = torch.Generator().manual_seed(seed)
    history = []

    def objective(metrics):
        return risk_validation_loss(metrics, value_weight, anchor_weight, action_weight)

    for epoch in range(1, epochs + 1):
        student.train()
        totals = torch.zeros(6, dtype=torch.float64, device=device)
        for indices in torch.randperm(len(train), generator=rng).split(batch_size):
            features, alpha, legal, target, wdl_target, anchor, weight, preferred, counter, action_target = (
                train.batch(indices, device)
            )
            logits, wdl_logits, action_logits = _predictions(student, features, alpha)
            log_policy = _masked_logits(logits, legal).log_softmax(-1)
            log_wdl = wdl_logits.log_softmax(-1)
            policy_loss = (-(target * log_policy).sum(-1) * weight).mean()
            wdl_loss = _kl(log_wdl, wdl_target).mean()
            anchor_loss = _kl(log_wdl, anchor).mean()
            preference_loss = _preference_loss(logits, preferred, counter)
            action_loss = _action_wdl_loss(action_logits, action_target)
            loss = (policy_loss + value_weight * wdl_loss + anchor_weight * anchor_loss
                    + _PREFERENCE_LOSS_WEIGHT * preference_loss + action_weight * action_loss)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            optimizer.step()
            totals += torch.stack(
                (loss, policy_loss, wdl_loss, anchor_loss, preference_loss, action_loss)
            ).detach() * len(indices)

        metrics = _measure(student, validation, device, batch_size)
        names = ("loss", "weighted_policy_cross_entropy", "wdl_kl", "reference_wdl_kl",
                 "preference_loss", "action_wdl_kl")
        history.append({"epoch": epoch, "train": dict(zip(names, (totals / len(train)).tolist(), strict=True)),
                        "validation": metrics})
        if objective(metrics) < objective(best):
            best, weights, best_epoch = metrics, _snapshot(student), epoch
        if progress is not None and (epoch % 5 == 0 or epoch == epochs):
            progress(history[-1])

    student.load_state_dict(weights)
    return {
        "before": before, "after": best, "epochs": history, "best_epoch": best_epoch,
        "training_rows": len(train), "validation_rows": len(validation),
    }
