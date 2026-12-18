"""Distill a legal move policy while retaining the initial WDL predictions."""

from copy import deepcopy
from dataclasses import dataclass
from math import isfinite

import torch
from torch import nn
from torch.nn import functional as F

from .encoding import ACTION_COUNT, encode_positions


@dataclass(frozen=True)
class _Examples:
    features: torch.Tensor
    legal: torch.Tensor
    policy: torch.Tensor
    reference_wdl: torch.Tensor
    weights: torch.Tensor

    def __len__(self):
        return len(self.features)

    def batch(self, indices, device):
        return tuple(tensor[indices].to(device) for tensor in (
            self.features, self.legal, self.policy, self.reference_wdl, self.weights,
        ))


def _masked_logits(logits, legal):
    return logits.masked_fill(~legal, torch.finfo(logits.dtype).min)


@torch.no_grad()
def _prepare(rows, reference, device, batch_size):
    rows = [row for row in rows if row.get("pi") is not None]
    if not rows:
        raise ValueError("policy distillation requires examples with teacher policies")

    policy = torch.tensor([row["pi"] for row in rows], dtype=torch.float32)
    legal = torch.zeros((len(rows), ACTION_COUNT), dtype=torch.bool)
    for index, row in enumerate(rows):
        actions = list(row["legal"])
        if not actions or any(not 0 <= action < ACTION_COUNT for action in actions):
            raise ValueError("each policy example requires valid legal actions")
        legal[index, actions] = True
    if policy.shape != legal.shape or not torch.isfinite(policy).all() or (policy < 0).any():
        raise ValueError("teacher policies must have 45 finite, nonnegative entries")
    mass = policy.sum(-1, keepdim=True)
    if (mass <= 0).any() or (policy[~legal] != 0).any():
        raise ValueError("teacher policies must put positive total mass on legal actions only")
    policy = policy / mass

    features = encode_positions([row["observation"] for row in rows], [row.get("belief") for row in rows])
    reference_wdl, original_actions = [], []
    for start in range(0, len(rows), batch_size):
        block = slice(start, start + batch_size)
        logits, wdl = reference(features[block].to(device))
        original_actions.append(_masked_logits(logits, legal[block].to(device)).argmax(-1).cpu())
        reference_wdl.append(wdl.softmax(-1).cpu())
    original_mass = policy.gather(1, torch.cat(original_actions).unsqueeze(1)).squeeze(1)
    weights = torch.tensor([row.get("weight", 1.0) for row in rows], dtype=torch.float32)
    if not torch.isfinite(weights).all() or (weights < 0).any() or not (weights > 0).any():
        raise ValueError("example weights must be finite, nonnegative and include positive mass")
    weights = weights * (1 + 2 * (1 - original_mass))
    return _Examples(features, legal, policy, torch.cat(reference_wdl), weights / weights.mean())


def _predictions(model, features, legal):
    policy, wdl = model(features)
    return _masked_logits(policy, legal).log_softmax(-1), wdl.log_softmax(-1)


def _kl(log_probabilities, target):
    return F.kl_div(log_probabilities, target, reduction="none").sum(-1).clamp_min(0)


@torch.no_grad()
def _measure(model, examples, device, batch_size):
    names = (
        "policy_cross_entropy", "policy_kl", "teacher_agreement", "teacher_mass_at_argmax",
        "wdl_kl", "wdl_mean_l1", "wdl_value_mae",
    )
    totals = torch.zeros(len(names), dtype=torch.float64, device=device)
    for start in range(0, len(examples), batch_size):
        features, legal, target, reference_wdl, _ = examples.batch(slice(start, start + batch_size), device)
        log_policy, log_wdl = _predictions(model, features, legal)
        chosen = target.gather(1, log_policy.argmax(-1, keepdim=True)).squeeze(1)
        drift = log_wdl.exp() - reference_wdl
        totals += torch.stack((
            -(target * log_policy).sum(-1), _kl(log_policy, target),
            (chosen == target.max(-1).values).float(), chosen,
            _kl(log_wdl, reference_wdl), drift.abs().sum(-1), (drift[:, 0] - drift[:, 2]).abs(),
        )).sum(-1, dtype=torch.float64)
    return dict(zip(names, (totals / len(examples)).tolist(), strict=True))


def _snapshot(model):
    return {name: tensor.detach().to("cpu", copy=True) for name, tensor in model.state_dict().items()}


def fit_policy_distillation(
    model: nn.Module, teacher_model: nn.Module, train_rows, validation_rows, device,
    *, epochs: int, batch_size: int, lr: float, seed: int, value_weight: float = 1.0,
) -> dict:
    """Fit the move model in place and restore the lowest validation policy cross-entropy."""
    if epochs < 0 or batch_size < 1 or not isfinite(lr) or lr <= 0:
        raise ValueError("distillation requires nonnegative epochs and positive batch size and learning rate")
    if not isfinite(value_weight) or value_weight < 0:
        raise ValueError("value_weight must be finite and nonnegative")

    reference = deepcopy(teacher_model).to(device).eval().requires_grad_(False)
    train = _prepare(train_rows, reference, device, batch_size)
    validation = _prepare(validation_rows, reference, device, batch_size)
    model.to(device).eval()
    before = _measure(model, validation, device, batch_size)
    best_epoch, best_metrics, best_weights = 0, before, _snapshot(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    generator = torch.Generator().manual_seed(seed)
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        totals = torch.zeros(3, dtype=torch.float64, device=device)
        for indices in torch.randperm(len(train), generator=generator).split(batch_size):
            features, legal, target, reference_wdl, weights = train.batch(indices, device)
            optimizer.zero_grad(set_to_none=True)
            log_policy, log_wdl = _predictions(model, features, legal)
            policy_loss = (-(target * log_policy).sum(-1) * weights).mean()
            value_loss = _kl(log_wdl, reference_wdl).mean()
            loss = policy_loss + value_weight * value_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            totals += torch.stack((loss, policy_loss, value_loss)).detach() * len(indices)

        model.eval()
        metrics = _measure(model, validation, device, batch_size)
        train_metrics = dict(zip(("loss", "weighted_policy_cross_entropy", "wdl_kl"),
                                 (totals / len(train)).tolist(), strict=True))
        history.append({"epoch": epoch, "train": train_metrics, "validation": metrics})
        keys = ("policy_cross_entropy", "wdl_kl")
        if tuple(metrics[key] for key in keys) < tuple(best_metrics[key] for key in keys):
            best_epoch, best_metrics, best_weights = epoch, metrics, _snapshot(model)

    model.load_state_dict(best_weights)
    return {
        "before": before, "after": best_metrics, "epochs": history, "best_epoch": best_epoch,
        "training_rows": len(train), "validation_rows": len(validation),
    }
