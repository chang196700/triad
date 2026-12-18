import numpy as np
import pytest
import torch
from torch import nn

from triad_ml.risk_training import (
    _action_wdl_loss, _collect_match, fit_risk_distillation, measure_risk_distillation,
)


class RiskProbe(nn.Module):
    risk_conditioned = True

    def __init__(self):
        super().__init__()
        self.sign = nn.Parameter(torch.zeros(()))

    def forward(self, features, risk_alpha):
        score = self.sign * (risk_alpha - 0.5)
        illegal = features.new_full((len(features), 43), 100.0)
        return torch.cat((-score, score, illegal), dim=1), features.new_zeros((len(features), 3))


def _rows(position, *, tied=False):
    hand = [[2, 5, 4, 7, 0]] * 5
    observation = {
        "board": [None] * 9,
        "hands": [hand, hand],
        "remaining": [31, 31],
        "revealed": [31, 31],
        "rules": [],
        "first": 0,
        "turn": 0,
        "round": 0,
        "forced": None,
        "viewer": 0,
    }
    policies = [(0.85, 0.15), (0.2, 0.8)] if not tied else [(0.5, 0.5)] * 2
    scores = [(0.6, 0.2), (0.6, 0.9)]
    return [
        {"observation": observation, "legal": [0, 1], "position": position,
         "alpha": float(alpha), "pi": [*policy, *([0.0] * 43)], "wdl": [1 / 3] * 3,
         "base_pi": [0.6, 0.4, *([0.0] * 43)], "expert_scores": [*values, *([None] * 43)]}
        for alpha, (policy, values) in enumerate(zip(policies, scores, strict=True))
    ]


def test_fit_distills_different_preferred_legal_actions_for_the_same_position():
    model, reference = RiskProbe(), RiskProbe()
    fit = fit_risk_distillation(
        model, reference, _rows("train"), _rows("validation"), "cpu",
        epochs=8, batch_size=8, lr=0.2, seed=42,
    )
    before = fit["before"]
    after = fit["after"]
    assert before["preference_response"]["model_alpha_sensitive_positions"] == 0
    assert after["preference_response"] == {
        "matched_positions": 1,
        "expert_alpha_sensitive_positions": 1,
        "model_alpha_sensitive_positions": 1,
        "model_changes_on_expert_sensitive_positions": 1,
        "model_matches_distinct_expert_actions": 1,
        "expert_score_tradeoff_positions": 1,
        "model_matches_distinct_expert_tradeoff_actions": 1,
    }
    assert after["teacher_agreement"] == 1
    assert after["action_score_supported_rows"] == 2
    assert after["expert_score_mean_regret"] == 0
    assert after["policy_cross_entropy"] < before["policy_cross_entropy"]


def test_tied_expert_targets_do_not_create_a_preference_pair():
    model = RiskProbe()
    scores = measure_risk_distillation(model, model, _rows("validation", tied=True), "cpu")
    assert scores["preference_response"]["expert_alpha_sensitive_positions"] == 0
    assert scores["preference_response"]["expert_score_tradeoff_positions"] == 0
    assert scores["preference_loss"] == 0


def test_teacher_targets_cannot_include_illegal_actions():
    model = RiskProbe()
    rows = _rows("validation")
    rows[0]["pi"][3] = 1.0
    with pytest.raises(ValueError, match="only to legal"):
        measure_risk_distillation(model, model, rows, "cpu")


def test_action_wdl_supervision_ignores_unvisited_actions():
    target = torch.zeros((2, 45, 3))
    target[0, 7] = torch.tensor([0.25, 0.5, 0.25])
    target[1, 20] = torch.tensor([1.0, 0.0, 0.0])
    logits = torch.zeros_like(target, requires_grad=True)
    loss = _action_wdl_loss(logits, target)
    loss.backward()
    observed = target.sum(-1) > 0
    assert loss.item() > 0
    assert torch.count_nonzero(logits.grad[observed]) > 0
    assert not torch.count_nonzero(logits.grad[~observed])


class UniformEvaluator:
    def __call__(self, observations, beliefs=None):
        return np.ones((len(observations), 45)), np.ones((len(observations), 3))

    def evaluate_with_risk(self, observations, beliefs=None, *, risk_alpha):
        assert len(observations) == len(risk_alpha)
        return self(observations, beliefs)


def test_hidden_search_targets_share_the_same_private_observation_across_draw_weights():
    match = _collect_match(
        6, seed=42, evaluate=UniformEvaluator(), alphas=(0.0, 0.5, 1.0), positions_per_match=1,
        particles=4, base_simulations=4, extra_simulations=4, depth=1,
        base_iterations=2, extra_iterations=2,
    )
    assert match["information"] == "observed"
    rows = match["moves"]
    assert len(rows) == 3
    assert len({row["position"] for row in rows}) == 1
    assert set(row["alpha"] for row in rows) == {0.0, 0.5, 1.0}
    observation = rows[0]["observation"]
    assert observation["hands"][1 - observation["viewer"]].count(None) > 0
    for row in rows:
        assert row["observation"] == observation
        assert row["belief"] == rows[0]["belief"]
        assert sum(row["pi"]) == pytest.approx(1)
        assert sum(row["wdl"]) == pytest.approx(1)
        assert all(not probability or action in row["legal"]
                   for action, probability in enumerate(row["pi"]))
        for action, probabilities in enumerate(row["action_wdl"]):
            if probabilities is not None:
                assert action in row["legal"]
                win, draw, loss = probabilities
                assert win + draw + loss == pytest.approx(1)
                assert row["expert_scores"][action] == pytest.approx(win + row["alpha"] * draw)
