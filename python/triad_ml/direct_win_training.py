"""Train legal argmax moves on strict-win demonstrations."""

from copy import deepcopy
from dataclasses import dataclass
from math import isfinite

import torch
from torch.nn import functional as F

from .distillation import _kl, _masked_logits, _snapshot
from .encoding import ACTION_COUNT, encode_positions
from .reward import validate_risk_alpha
from .risk_training import _action_wdl_loss, _predictions


@dataclass(frozen=True)
class _Positions:
    features: torch.Tensor
    alpha: torch.Tensor
    legal: torch.Tensor
    reference_policy: torch.Tensor
    reference_wdl: torch.Tensor

    def __len__(self):
        return len(self.features)

    def batch(self, indices, device):
        return tuple(value[indices].to(device) for value in (
            self.features, self.alpha, self.legal, self.reference_policy, self.reference_wdl,
        ))


@dataclass(frozen=True)
class _Examples:
    positions: _Positions
    target: torch.Tensor
    good: torch.Tensor
    scores: torch.Tensor
    wdl: torch.Tensor
    action_wdl: torch.Tensor
    weights: torch.Tensor

    def __len__(self):
        return len(self.positions)

    def batch(self, indices, device):
        return self.positions.batch(indices, device) + tuple(value[indices].to(device) for value in (
            self.target, self.good, self.scores, self.wdl, self.action_wdl, self.weights,
        ))


def _forward(model, features, alpha, *, detach_action_score=False):
    if detach_action_score and getattr(model, "risk_action_wdl", False):
        return model.forward_with_action_wdl(features, alpha, detach_action_score=True)
    if getattr(model, "risk_conditioned", False):
        return _predictions(model, features, alpha)
    policy, wdl = model(features)
    return policy, wdl, None


@torch.no_grad()
def _positions(rows, reference, device, batch_size, default_alpha):
    if not rows:
        raise ValueError("direct-win training requires at least one legal position")
    legal = torch.zeros((len(rows), ACTION_COUNT), dtype=torch.bool)
    alphas = []
    for index, row in enumerate(rows):
        actions = list(row["legal"])
        if not actions or any(not 0 <= action < ACTION_COUNT for action in actions):
            raise ValueError("each direct-win position requires valid legal actions")
        legal[index, actions] = True
        alpha = row.get("alpha", default_alpha)
        validate_risk_alpha(alpha)
        alphas.append(alpha)
    alpha = torch.tensor(alphas, dtype=torch.float32).unsqueeze(1)
    features = encode_positions([row["observation"] for row in rows], [row.get("belief") for row in rows])
    policies, values = [], []
    for start in range(0, len(rows), batch_size):
        block = slice(start, start + batch_size)
        logits, wdl, _ = _forward(reference, features[block].to(device), alpha[block].to(device))
        policies.append(_masked_logits(logits, legal[block].to(device)).softmax(-1).cpu())
        values.append(wdl.softmax(-1).cpu())
    return _Positions(features, alpha, legal, torch.cat(policies), torch.cat(values))


def _outcomes(value):
    wdl = torch.as_tensor(value, dtype=torch.float32)
    if wdl.ndim < 1 or wdl.shape[-1] != 3 or not torch.isfinite(wdl).all() or (wdl < 0).any():
        raise ValueError("outcomes require three finite, nonnegative probabilities")
    mass = wdl.sum(-1, keepdim=True)
    if (mass <= 0).any():
        raise ValueError("outcomes require positive probability mass")
    return wdl / mass


def _examples(rows, reference, device, batch_size, default_alpha, score_tolerance=1e-5):
    rows = list(rows)
    positions = _positions(rows, reference, device, batch_size, default_alpha)
    legal = positions.legal
    targets = torch.zeros_like(positions.reference_policy)
    good = torch.zeros_like(legal)
    scores = torch.full_like(targets, float("nan"))
    state_wdl = torch.zeros_like(positions.reference_wdl)
    action_wdl = torch.zeros((*legal.shape, 3), dtype=torch.float32)
    weights = torch.ones(len(rows))
    on_policy_regrets = torch.zeros(len(rows))
    for index, row in enumerate(rows):
        teacher = row.get("teacher_action")
        if teacher is not None and (not 0 <= teacher < ACTION_COUNT or not legal[index, teacher]):
            raise ValueError("teacher_action must be legal")
        target = row.get("pi")
        if target is None and teacher is not None:
            targets[index, teacher] = 1.0
        elif target is not None:
            policy = torch.as_tensor(target, dtype=torch.float32)
            if (policy.shape != (ACTION_COUNT,) or not torch.isfinite(policy).all()
                    or (policy < 0).any() or (policy[~legal[index]] > 0).any() or policy.sum() <= 0):
                raise ValueError("teacher policy must contain 45 finite probabilities supported on legal moves")
            targets[index] = policy / policy.sum()
        else:
            raise ValueError("each direct-win example needs a teacher policy or teacher action")

        winner = int(targets[index].argmax()) if teacher is None else teacher
        threshold = max(float(targets[index, winner]), float(targets[index].max())) - 1e-6
        good[index] = legal[index] & (targets[index] >= threshold)
        good[index, winner] = True
        forecasts = row.get("action_wdl")
        if forecasts is not None:
            if len(forecasts) != ACTION_COUNT:
                raise ValueError("per-action WDL must contain 45 entries")
            actions = [action for action, forecast in enumerate(forecasts) if forecast is not None]
            if actions:
                if not legal[index, actions].all():
                    raise ValueError("per-action WDL can only label legal moves")
                action_wdl[index, actions] = _outcomes([forecasts[action] for action in actions])

        utilities = row.get("expert_scores")
        if utilities is None:
            utilities = row.get("action_wins")
        if utilities is None and forecasts is not None:
            utilities = [float(action_wdl[index, i, 0]) if x is not None else None
                         for i, x in enumerate(forecasts)]
        if utilities is not None:
            if len(utilities) != ACTION_COUNT:
                raise ValueError("expert scores must contain 45 entries")
            recorded = [action for action, score in enumerate(utilities) if score is not None]
            values = torch.as_tensor([utilities[action] for action in recorded], dtype=torch.float32)
            if (not legal[index, recorded].all() or not torch.isfinite(values).all()
                    or (values < 0).any() or (values > 1.000001).any()):
                raise ValueError("expert scores must be finite win probabilities for legal moves")
            scores[index, recorded] = values.clamp_max(1)
            if recorded and torch.isfinite(scores[index, winner]):
                best = values.max()
                if scores[index, winner] >= best - score_tolerance:
                    known = torch.isfinite(scores[index])
                    good[index] = (good[index] & ~known) | (known & (scores[index] >= best - score_tolerance))

        if row.get("wdl") is not None:
            state_wdl[index] = _outcomes(row["wdl"])
        weight = row.get("weight", 1.0)
        if not isfinite(weight) or weight < 0:
            raise ValueError("training weights must be finite and nonnegative")
        weights[index] = weight
        if (regret := row.get("teacher_gap")) is not None:
            if not isfinite(regret) or not 0 <= regret <= 1.000001:
                raise ValueError("teacher_gap must be a finite difference between win probabilities")
            on_policy_regrets[index] = min(regret, 1.0)

    if not (weights > 0).any():
        raise ValueError("direct-win training needs positive example weight")
    reference_choices = positions.reference_policy.argmax(-1, keepdim=True)
    reference_good = good.gather(1, reference_choices)[:, 0]
    reference_score = scores.gather(1, reference_choices)[:, 0]
    best_score = scores.nan_to_num(nan=-1).max(-1).values
    reference_regret = (best_score - reference_score).nan_to_num(nan=0).clamp_min(0)
    largest_regret = torch.maximum(reference_regret, on_policy_regrets)
    weights *= 1 + (~reference_good).float() * 0.5 + largest_regret * 2
    return _Examples(positions, targets, good, scores, state_wdl, action_wdl, weights / weights.mean())


def _policy_losses(logits, legal, good):
    masked = _masked_logits(logits, legal)
    accepted = _masked_logits(logits, good)
    set_ce = (masked.logsumexp(-1) - accepted.logsumexp(-1)).clamp_min(0)
    bad = legal & ~good
    # Use the strongest competing logit, since one bad logit can change argmax.
    best_bad = _masked_logits(logits, bad).amax(-1)
    best_good = accepted.amax(-1)
    gap = torch.where(bad.any(-1), best_bad - best_good + 0.2, 0.0)
    ranking = F.softplus(gap) * bad.any(-1)
    return set_ce, ranking


def _score_regret(logits, scores):
    known = torch.isfinite(scores)
    utility = scores.nan_to_num(nan=0)
    best = utility.amax(-1, keepdim=True)
    probabilities = _masked_logits(logits, known).softmax(-1)
    return (probabilities * (best - utility) * known).sum(-1)


def _policy_anchor(logits, legal, reference, scores):
    preferred = reference.argmax(-1, keepdim=True)
    baseline = scores.gather(1, preferred).squeeze(1)
    best = scores.nan_to_num(nan=0).amax(-1)
    known_gap = (best - baseline).nan_to_num(nan=0).clamp(0, 0.10)
    strength = 1 - 8.5 * known_gap
    divergence = _kl(_masked_logits(logits, legal).log_softmax(-1), reference)
    return (strength * divergence).mean()


@torch.no_grad()
def _measure(model, examples, device, batch_size):
    model.eval()
    records = []
    for start in range(0, len(examples), batch_size):
        features, alpha, legal, _, reference_wdl, targets, good, scores, wdl, *_ = examples.batch(
            slice(start, start + batch_size), device,
        )
        logits, values, _ = _forward(model, features, alpha)
        log_policy = _masked_logits(logits, legal).log_softmax(-1)
        log_wdl = values.log_softmax(-1)
        chosen = log_policy.argmax(-1, keepdim=True)
        known = scores.gather(1, chosen)[:, 0]
        best_score = scores.nan_to_num(nan=-1).amax(-1)
        agreement = good.gather(1, chosen)[:, 0]
        informed = (legal & ~good).any(-1)
        regret = (best_score - known).clamp_min(0)
        set_ce, ranking = _policy_losses(logits, legal, good)
        records.append(torch.stack((
            agreement, informed, -(targets * log_policy).sum(-1), set_ce, ranking,
            _kl(log_wdl, reference_wdl), _kl(log_wdl, wdl), wdl.sum(-1) > 0, regret,
        )).cpu())
    agreement, informed, policy_ce, set_ce, ranking, anchor, wdl_loss, has_wdl, regret = (
        torch.cat(records, dim=1)
    )
    informative = informed.bool()
    known = torch.isfinite(regret)
    return {
        "rows": len(examples),
        "teacher_agreement": float(agreement.mean()),
        "informative_rows": int(informative.sum()),
        "informative_agreement": float(agreement[informative].mean()) if informative.any() else None,
        "policy_cross_entropy": float(policy_ce.mean()),
        "top_set_cross_entropy": float(set_ce.mean()),
        "ranking_loss": float(ranking.mean()),
        "reference_wdl_kl": float(anchor.mean()),
        "wdl_kl": float(wdl_loss[has_wdl.bool()].mean()) if has_wdl.any() else None,
        "expert_score_supported_rows": int(known.sum()),
        "expert_score_mean_regret": float(regret[known].mean()) if known.any() else None,
    }


def measure_direct_win(model, reference, rows, device, *, default_alpha=0.5, batch_size=256):
    """Measure expert-argmax imitation, strict-win regret and value drift."""
    validate_risk_alpha(default_alpha)
    if batch_size < 1:
        raise ValueError("measurement batch size must be positive")
    reference = reference.to(device).eval()
    examples = _examples(rows, reference, device, batch_size, default_alpha)
    return _measure(model.to(device), examples, device, batch_size)


def _batches(count, batch_size, generator):
    while True:
        yield from torch.randperm(count, generator=generator).split(batch_size)


def fit_direct_win(
    model, reference, train_rows, validation_rows, device, *, epochs, batch_size, lr, seed,
    default_alpha=0.5, rank_weight=0.5, value_weight=0.25, anchor_weight=0.7,
    action_weight=0.35, risk_weight=0.35, score_weight=0.0, score_tolerance=1e-5,
    policy_anchor_weight=0.0, detach_action_score=False, risk_replay_rows=(), progress=None, on_epoch=None,
):
    """Fit expert choices and restore the highest validation legal-argmax agreement."""
    validate_risk_alpha(default_alpha)
    if epochs < 0 or batch_size < 1 or not isfinite(lr) or lr <= 0:
        raise ValueError("training requires nonnegative epochs, positive batch size and learning rate")
    if any(not isfinite(value) or value < 0 for value in (
        rank_weight, value_weight, anchor_weight, action_weight, risk_weight, score_weight,
        policy_anchor_weight,
    )):
        raise ValueError("training loss weights must be finite and nonnegative")
    if not 0 <= score_tolerance <= 1:
        raise ValueError("expert score tolerance must be between zero and one")

    reference = deepcopy(reference).to(device).eval().requires_grad_(False)
    train = _examples(train_rows, reference, device, batch_size, default_alpha, score_tolerance)
    validation = _examples(validation_rows, reference, device, batch_size, default_alpha, score_tolerance)
    replay_rows = list(risk_replay_rows) if risk_weight else []
    replay = _positions(replay_rows, reference, device, batch_size, 0.5) if replay_rows else None
    optimizer = torch.optim.AdamW(model.to(device).parameters(), lr=lr, weight_decay=1e-4)
    generator = torch.Generator().manual_seed(seed)
    replay_generator = torch.Generator().manual_seed(seed)
    replay_batches = _batches(len(replay), batch_size, replay_generator) if replay is not None else None
    before = _measure(model, validation, device, batch_size)
    best, best_epoch, snapshot = before, 0, _snapshot(model)
    history = []

    def key(metrics):
        return (metrics["teacher_agreement"],
                -metrics["top_set_cross_entropy"], -metrics["reference_wdl_kl"])

    if on_epoch is not None:
        on_epoch(0, model, before)
    for epoch in range(1, epochs + 1):
        model.train()
        totals = torch.zeros(9, dtype=torch.float64, device=device)
        for indices in torch.randperm(len(train), generator=generator).split(batch_size):
            features, alpha, legal, reference_policy, reference_wdl, _, good, scores, wdl, action_wdl, weights = (
                train.batch(indices, device)
            )
            logits, values, by_action = _forward(model, features, alpha, detach_action_score=detach_action_score)
            set_ce, ranking = _policy_losses(logits, legal, good)
            set_loss = (set_ce * weights).mean()
            rank_loss = (ranking * weights).mean()
            score_loss = ((_score_regret(logits, scores) * weights).mean()
                          if score_weight else logits.new_zeros(()))
            policy_anchor = (_policy_anchor(logits, legal, reference_policy, scores)
                             if policy_anchor_weight else logits.new_zeros(()))
            log_wdl = values.log_softmax(-1)
            anchored_value = _kl(log_wdl, reference_wdl).mean()
            labels = wdl.sum(-1) > 0
            teacher_value = _kl(log_wdl, wdl).sum() / labels.sum().clamp_min(1)
            action_loss = _action_wdl_loss(by_action, action_wdl)
            risk_anchor = logits.new_zeros(())
            if replay_batches is not None:
                samples = replay.batch(next(replay_batches), device)
                replay_features, replay_alpha, replay_legal, replay_policy, replay_wdl = samples
                policy, value, _ = _forward(
                    model, replay_features, replay_alpha, detach_action_score=detach_action_score,
                )
                risk_anchor = (_kl(_masked_logits(policy, replay_legal).log_softmax(-1), replay_policy).mean()
                               + _kl(value.log_softmax(-1), replay_wdl).mean())
            loss = (set_loss + rank_weight * rank_loss + anchor_weight * anchored_value
                    + value_weight * teacher_value + action_weight * action_loss + risk_weight * risk_anchor
                    + score_weight * score_loss + policy_anchor_weight * policy_anchor)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            totals += torch.stack((
                loss, set_loss, rank_loss, anchored_value, teacher_value, action_loss, risk_anchor,
                score_loss, policy_anchor,
            )).detach() * len(indices)

        metrics = _measure(model, validation, device, batch_size)
        names = ("loss", "top_set_cross_entropy", "ranking_loss", "reference_wdl_kl",
                 "wdl_kl", "action_wdl_kl", "risk_replay_kl", "expert_score_regret", "policy_anchor_kl")
        record = {"epoch": epoch, "train": dict(zip(names, (totals / len(train)).tolist(), strict=True)),
                  "validation": metrics}
        history.append(record)
        if key(metrics) > key(best):
            best, best_epoch, snapshot = metrics, epoch, _snapshot(model)
        if on_epoch is not None:
            on_epoch(epoch, model, metrics)
        if progress is not None and (epoch in (1, 2, 4, 8, epochs) or epoch % 5 == 0):
            progress(record)

    model.load_state_dict(snapshot)
    return {"before": before, "after": best, "epochs": history, "best_epoch": best_epoch,
            "training_rows": len(train), "validation_rows": len(validation), "risk_replay_rows": len(replay_rows)}
