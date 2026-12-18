"""Grouped ranking training and post-training calibration for the deck model."""

from collections import defaultdict
from dataclasses import dataclass
from math import isfinite, log

import torch
from torch import nn
from torch.nn import functional as F

from .runtime import encode_openings

_TIE_TOLERANCE = 1e-8
_RANKING_SCALE = 0.2
_OUTCOMES = ("win", "draw", "loss")


def _expected_score(wdl):
    return wdl[..., 0] + 0.5 * wdl[..., 1]


@dataclass(frozen=True)
class _Group:
    start: int
    stop: int
    better: torch.Tensor
    worse: torch.Tensor
    family: int

    @property
    def size(self):
        return self.stop - self.start


@dataclass(frozen=True)
class _Data:
    features: tuple[torch.Tensor, ...]
    labels: torch.Tensor
    groups: tuple[_Group, ...]


def _prepare(groups):
    rows = []
    boundaries = []
    for index, group in enumerate(groups):
        if group["rows"]:
            start = len(rows)
            rows.extend(group["rows"])
            boundaries.append((start, len(rows), group.get("family", index)))
    if not rows:
        raise ValueError("deck training and measurement need at least one labeled opening")
    labels = torch.tensor([row["wdl"] for row in rows], dtype=torch.float64)
    if labels.shape != (len(rows), 3) or not torch.isfinite(labels).all() or (labels < 0).any():
        raise ValueError("deck labels must contain three finite, nonnegative WDL entries per row")
    mass = labels.sum(-1, keepdim=True)
    if not torch.isfinite(mass).all() or (mass <= 0).any():
        raise ValueError("each deck label must have positive finite total mass")
    labels = labels / mass
    target = _expected_score(labels)
    contexts = []
    for start, stop, family in boundaries:
        left, right = torch.triu_indices(stop - start, stop - start, offset=1)
        gap = target[start + left] - target[start + right]
        distinct = gap.abs() > _TIE_TOLERANCE
        better = torch.where(gap > 0, left, right)[distinct]
        worse = torch.where(gap > 0, right, left)[distinct]
        contexts.append(_Group(start, stop, better, worse, family))
    return _Data(encode_openings(rows), labels, tuple(contexts))


def _rank_loss(gaps):
    return F.softplus(-gaps / _RANKING_SCALE)


def _calibration_bins(probabilities, labels):
    assignments = (probabilities * 5).long().clamp(max=4)
    return [
        {"range": [i / 5, (i + 1) / 5], "samples": int(mask.sum()),
         "predicted": float(probabilities[mask].mean()), "observed": float(labels[mask].mean())}
        for i in range(5) if (mask := assignments == i).any()
    ]


def _metrics(logits, labels, groups):
    if logits.shape != labels.shape or not torch.isfinite(logits).all():
        raise ValueError("the deck model must produce three finite WDL logits per row")
    log_probabilities = logits.double().log_softmax(-1)
    probabilities = log_probabilities.exp()
    expected = _expected_score(labels)
    predicted = _expected_score(probabilities)
    rank_loss, pair_hits, top1, random_top1, regret = [], [], [], [], []
    for group in groups:
        if group.better.numel() == 0:
            continue
        values = predicted[group.start:group.stop]
        target = expected[group.start:group.stop]
        differences = values[group.better] - values[group.worse]
        rank_loss.append(float(_rank_loss(differences).mean()))
        pair_hits.append((differences > _TIE_TOLERANCE).double() + 0.5 * (differences.abs() <= _TIE_TOLERANCE))
        best_targets = target.max() - target <= _TIE_TOLERANCE
        choice = values.argmax()
        top1.append(float(best_targets[choice]))
        random_top1.append(float(best_targets.double().mean()))
        regret.append(float(target.max() - target[choice]))

    count = sum(len(hits) for hits in pair_hits)
    count_groups = len(top1)
    return {
        "rows": len(labels), "groups": len(groups), "ranking_groups": count_groups,
        "non_tied_pairs": count,
        "wdl_log_loss": float(-(labels * log_probabilities).sum(-1).mean()),
        "brier": float((labels - probabilities).square().sum(-1).mean()),
        "uniform_wdl_log_loss": log(3),
        "uniform_brier": float((labels - 1 / 3).square().sum(-1).mean()),
        "predicted_wdl": dict(zip(_OUTCOMES, probabilities.mean(0).tolist(), strict=True)),
        "target_wdl": dict(zip(_OUTCOMES, labels.mean(0).tolist(), strict=True)),
        "win_calibration": _calibration_bins(probabilities[:, 0], labels[:, 0]),
        "ranking_loss": sum(rank_loss) / count_groups if count_groups else None,
        "pairwise_accuracy": float(torch.cat(pair_hits).mean()) if count else None,
        "top1_accuracy": sum(top1) / count_groups if count_groups else None,
        "random_top1_accuracy": sum(random_top1) / count_groups if count_groups else None,
        "top1_mean_regret": sum(regret) / count_groups if count_groups else None,
    }


@torch.no_grad()
def _predict(model, data, device, batch_size):
    model.to(device).eval()
    return torch.cat([
        model(*(tensor[start:start + batch_size].to(device) for tensor in data.features)).cpu()
        for start in range(0, len(data.labels), batch_size)
    ])


def measure_deck_model(model, groups, device, *, batch_size=256):
    """Measure WDL accuracy and candidate ranking within each labeled context."""
    if batch_size < 1:
        raise ValueError("batch size must be positive")
    data = _prepare(groups)
    return _metrics(_predict(model, data, device, batch_size), data.labels, data.groups)


def _group_batches(groups, order, batch_size):
    batch, rows = [], 0
    for index in order:
        group = groups[index]
        if batch and rows + group.size > batch_size:
            yield batch
            batch, rows = [], 0
        batch.append(group)
        rows += group.size
    if batch:
        yield batch


def _train_epoch(model, data, optimizer, device, batch_size, ranking_weight, generator):
    model.train()
    wdl_sum, ranking_sum, rank_groups = 0.0, 0.0, 0
    order = torch.randperm(len(data.groups), generator=generator).tolist()
    for groups in _group_batches(data.groups, order, batch_size):
        indices = torch.cat([torch.arange(group.start, group.stop) for group in groups])
        inputs = [tensor[indices].to(device) for tensor in data.features]
        logits = model(*inputs)
        labels = data.labels[indices].to(device, dtype=logits.dtype)
        cross_entropy = -(labels * logits.log_softmax(-1)).sum(-1).mean()
        scores = _expected_score(logits.softmax(-1))
        pair_indices, pair_weights, offset = [], [], 0
        for group in groups:
            pairs = group.better.numel()
            if pairs:
                pair_indices.append(torch.stack((group.better, group.worse)) + offset)
                pair_weights.append(torch.full((pairs,), 1.0 / pairs, dtype=scores.dtype))
            offset += group.size
        count_groups = len(pair_indices)
        ranking_loss = logits.new_zeros(())
        if count_groups:
            better, worse = torch.cat(pair_indices, dim=1).to(device)
            weights = torch.cat(pair_weights).to(device)
            ranking_loss = (_rank_loss(scores[better] - scores[worse]) * weights).sum() / count_groups
        loss = cross_entropy + ranking_weight * ranking_loss
        if not torch.isfinite(loss):
            raise ValueError("nonfinite deck training loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        wdl_sum += cross_entropy.item() * len(indices)
        ranking_sum += ranking_loss.item() * count_groups
        rank_groups += count_groups
    ce = wdl_sum / len(data.labels)
    rank = ranking_sum / rank_groups if rank_groups else None
    return {"loss": ce + ranking_weight * (rank or 0.0), "wdl_log_loss": ce, "ranking_loss": rank}


def _snapshot(model):
    return {name: tensor.detach().to("cpu", copy=True) for name, tensor in model.state_dict().items()}


def fit_deck_model(
    model, train_groups, validation_groups, device,
    *, epochs, batch_size, lr, seed, ranking_weight=0.5, progress=None,
) -> dict:
    """Fit both objectives and restore the best epoch, reporting every fifth and final epoch if requested."""
    if epochs < 0 or batch_size < 1 or not isfinite(lr) or lr <= 0:
        raise ValueError("deck training requires nonnegative epochs and positive batch size and learning rate")
    if not isfinite(ranking_weight) or ranking_weight < 0:
        raise ValueError("ranking weight must be finite and nonnegative")

    def validation_objective(metrics):
        return metrics["wdl_log_loss"] + ranking_weight * (metrics["ranking_loss"] or 0.0)

    train, validation = _prepare(train_groups), _prepare(validation_groups)
    before = _metrics(_predict(model, validation, device, batch_size), validation.labels, validation.groups)
    best_epoch, best, weights = 0, before, _snapshot(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    generator = torch.Generator().manual_seed(seed)
    history = []
    for epoch in range(1, epochs + 1):
        trained = _train_epoch(model, train, optimizer, device, batch_size, ranking_weight, generator)
        assessed = _metrics(_predict(model, validation, device, batch_size), validation.labels, validation.groups)
        history.append({"epoch": epoch, "train": trained, "validation": assessed})
        if validation_objective(assessed) < validation_objective(best):
            best_epoch, best, weights = epoch, assessed, _snapshot(model)
        if progress is not None and (epoch % 5 == 0 or epoch == epochs):
            progress(history[-1])
    model.load_state_dict(weights)
    return {
        "before": before, "after": best, "epochs": history, "best_epoch": best_epoch,
        "training_rows": len(train.labels), "validation_rows": len(validation.labels),
        "training_groups": len(train.groups), "validation_groups": len(validation.groups),
    }


def _calibration_parameters(logits, labels):
    temperature_input = torch.tensor(-log(6), dtype=torch.float64, requires_grad=True)
    bias_input = torch.zeros(3, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([temperature_input, bias_input], max_iter=40, line_search_fn="strong_wolfe")

    def parameters():
        temperature = 0.5 + 3.5 * temperature_input.sigmoid()
        bias = 0.5 * bias_input.tanh()
        return temperature, bias - bias.mean()

    def closure():
        optimizer.zero_grad(set_to_none=True)
        temperature, bias = parameters()
        nll = -(labels * (logits / temperature + bias).log_softmax(-1)).sum(-1).mean()
        loss = nll + 0.01 * bias.square().sum() + 0.001 * temperature.log().square()
        loss.backward()
        return loss

    optimizer.step(closure)
    with torch.no_grad():
        return parameters()


def calibrate_deck_model(
    model, calibration_groups, device, *, batch_size=256, min_rows=96, min_groups=12, observed_only=False,
):
    """Fit bounded calibration on all logits or only observed-information logits.

    The supplied data must be separate from the final test fold. Group families
    stay together in an internal fit/guard split.
    """
    if batch_size < 1 or min_rows < 1 or min_groups < 1:
        raise ValueError("batch size and calibration minimums must be positive")
    groups = [group for group in calibration_groups if group["rows"]]
    if observed_only and any(row.get("information") != "observed" for group in groups for row in group["rows"]):
        raise ValueError("observed-only calibration requires every supplied row to use observed information")
    rows = sum(len(group["rows"]) for group in groups)
    outcome = {"applied": False, "calibration_rows": rows, "calibration_groups": len(groups)}
    if observed_only:
        outcome["information"] = "observed"
    if rows < min_rows or len(groups) < min_groups:
        return {**outcome, "reason": "insufficient_calibration_examples"}

    data = _prepare(groups)
    by_family = defaultdict(list)
    for group in data.groups:
        by_family[group.family].append(group)
    families = list(by_family)
    if len(families) < 4:
        return {**outcome, "reason": "insufficient_independent_calibration_families"}
    permutation = torch.randperm(len(families), generator=torch.Generator().manual_seed(0)).tolist()
    split = max(1, len(families) // 4)
    guard = [group for index in permutation[:split] for group in by_family[families[index]]]
    fit = [group for index in permutation[split:] for group in by_family[families[index]]]

    def indices(contexts):
        return torch.cat([torch.arange(group.start, group.stop) for group in contexts])

    fit_rows, guard_rows = indices(fit), indices(guard)
    labels = data.labels
    if (labels[fit_rows].sum(0) < 4).any():
        return {**outcome, "reason": "insufficient_calibration_outcome_support"}

    logits = _predict(model, data, device, batch_size).double()
    before = _metrics(logits, labels, data.groups)
    temperature, bias = _calibration_parameters(logits[fit_rows], labels[fit_rows])
    candidate = logits / temperature + bias
    raw_guard = _metrics(logits, labels, guard)
    new_guard = _metrics(candidate, labels, guard)
    # Restrict the classification metrics here to the guard rows. Its ranking
    # metrics already use only the guard's candidate groups.
    raw_loss = float(-(labels[guard_rows] * logits[guard_rows].log_softmax(-1)).sum(-1).mean())
    new_loss = float(-(labels[guard_rows] * candidate[guard_rows].log_softmax(-1)).sum(-1).mean())
    rank_tolerance = 0.02 if observed_only else 0.0
    acceptable_ranking = (raw_guard["pairwise_accuracy"] is None
                          or new_guard["pairwise_accuracy"] >= raw_guard["pairwise_accuracy"] - rank_tolerance)
    outcome.update({"fit_rows": len(fit_rows), "guard_rows": len(guard_rows), "before": before,
                    "guard_log_loss_before": raw_loss, "guard_log_loss_candidate": new_loss,
                    "guard_pairwise_before": raw_guard["pairwise_accuracy"],
                    "guard_pairwise_candidate": new_guard["pairwise_accuracy"]})
    if new_loss >= raw_loss or not acceptable_ranking:
        return {**outcome, "reason": "calibration_guard_did_not_improve", "after": before}

    observed = getattr(model, "observed_wdl_calibration", None)
    if observed_only and observed is None:
        raise ValueError("observed-only calibration requires a model with an observed WDL calibration buffer")
    if observed is not None and (
        not isinstance(observed, torch.Tensor) or observed.shape != (4,) or not observed.is_floating_point()
    ):
        raise ValueError("observed WDL calibration requires four floating-point coefficients")
    with torch.no_grad():
        if observed_only:
            observed.div_(temperature.to(observed))
            observed[1:].add_(bias.to(observed))
        else:
            head = model.wdl_head
            if not isinstance(head, nn.Linear) or head.out_features != 3 or head.bias is None:
                raise ValueError("WDL calibration requires a biased linear head with three outputs")
            head.weight.div_(temperature.to(head.weight))
            head.bias.div_(temperature.to(head.bias)).add_(bias.to(head.bias))
            if observed is not None:
                # Compose the global transform after the existing observed affine transform.
                observed[1:].div_(temperature.to(observed)).add_((1 - observed[0]) * bias.to(observed))
    after = _metrics(_predict(model, data, device, batch_size), labels, data.groups)
    return {**outcome, "applied": True, "temperature": float(temperature), "class_bias": bias.tolist(), "after": after}
