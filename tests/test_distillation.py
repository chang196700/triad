from copy import deepcopy
from math import exp, log1p

import pytest
import torch
from torch import nn

from triad_ml.distillation import fit_policy_distillation
from triad_ml.encoding import ACTION_COUNT


class _CoupledHeads(nn.Module):
    def __init__(self):
        super().__init__()
        self.preference = nn.Parameter(torch.tensor(0.4))

    def forward(self, features):
        preference = self.preference
        # The biggest unmasked logit is illegal and must not enter any metric.
        policy = torch.cat((torch.stack((preference, -preference)), preference.new_full((ACTION_COUNT - 2,), 100)))
        wdl = torch.stack((preference, torch.zeros_like(preference), -preference))
        return policy.expand(len(features), -1), wdl.expand(len(features), -1)


def _row(action):
    target = [0.0] * ACTION_COUNT
    target[action] = 1.0
    card = [1, 3, 5, 7, 0]
    return {
        "observation": {
            "board": [None] * 9, "hands": [[card] * 5, [None] * 5],
            "remaining": [31, 31], "revealed": [0, 0], "rules": [],
            "first": 0, "turn": 0, "viewer": 0, "round": 0, "forced": None,
        },
        "legal": [0, 1], "pi": target,
    }


def test_disagreement_can_shift_legal_argmax_and_frozen_reference_stays_intact():
    model = _CoupledHeads()
    reference = deepcopy(model)
    result = fit_policy_distillation(model, reference, [_row(0), _row(1)], [_row(1)], "cpu",
                                     epochs=8, batch_size=2, lr=0.2, seed=3, value_weight=0.0)
    assert result["before"]["policy_cross_entropy"] == pytest.approx(log1p(exp(0.8)))
    assert result["before"]["teacher_agreement"] == 0
    assert result["after"]["teacher_agreement"] == 1
    assert result["after"]["policy_kl"] < result["before"]["policy_kl"]
    assert result["training_rows"] == 2 and result["validation_rows"] == 1
    assert model.preference.item() < 0
    assert reference.preference.item() == pytest.approx(0.4)


def test_soft_wdl_anchor_reduces_drift_of_shared_parameters():
    unanchored = _CoupledHeads()
    anchored = deepcopy(unanchored)
    reference = deepcopy(unanchored)
    args = {"epochs": 15, "batch_size": 2, "lr": 0.12, "seed": 7}
    rows = [_row(1), _row(1)]
    neutral = fit_policy_distillation(unanchored, reference, rows, rows, "cpu", **args, value_weight=0.0)
    retained = fit_policy_distillation(anchored, reference, rows, rows, "cpu", **args, value_weight=4.0)

    assert retained["before"]["wdl_kl"] == pytest.approx(0, abs=1e-7)
    assert retained["after"]["wdl_mean_l1"] < neutral["after"]["wdl_mean_l1"]
    assert retained["after"]["policy_cross_entropy"] < retained["before"]["policy_cross_entropy"]
    assert len(retained["epochs"]) == 15


def test_worse_validation_epochs_restore_original_weights():
    model = _CoupledHeads()
    initial = model.preference.detach().clone()
    result = fit_policy_distillation(model, model, [_row(1)], [_row(0)], "cpu",
                                     epochs=2, batch_size=1, lr=0.2, seed=1)
    assert result["best_epoch"] == 0
    assert result["after"] == result["before"]
    assert result["epochs"][0]["validation"]["policy_kl"] > result["after"]["policy_kl"]
    torch.testing.assert_close(model.preference, initial)
