from copy import deepcopy

import pytest
import torch
from torch import nn

from triad_ml.deck_training import calibrate_deck_model, fit_deck_model, measure_deck_model
from triad_ml.models import DeckModel
from triad_ml.runtime import encode_openings


class _StrengthModel(nn.Module):
    def __init__(self, sign=1.0):
        super().__init__()
        self.wdl_head = nn.Linear(1, 3)
        self.register_buffer("ranks", torch.arange(1, 11, dtype=torch.float32))
        with torch.no_grad():
            self.wdl_head.weight.copy_(torch.tensor([[sign], [0.0], [-sign]]))
            self.wdl_head.bias.zero_()

    def forward(self, own, opponent, context):
        rank = ((own[:, 0, 2:12] @ self.ranks) - 5) / 2
        return self.wdl_head(rank[:, None])


def _opening(rank, target):
    return {"own": [[rank, 5, 5, 5, 0]] * 5, "opponent": [[4, 5, 5, 5, 0]] * 5,
            "rules": [], "first": True, "information": "full", "beliefs": None, "wdl": target}


WIN, DRAW, LOSS = (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)


def test_measures_ranking_only_within_groups_and_excludes_exact_ties():
    model = _StrengthModel()
    groups = [{"rows": [_opening(4, DRAW), _opening(2, DRAW), _opening(8, WIN)]},
              {"rows": [_opening(3, LOSS)]}]
    measured = measure_deck_model(model, groups, "cpu")
    assert measured["rows"] == 4
    assert measured["ranking_groups"] == 1 and measured["non_tied_pairs"] == 2
    assert measured["pairwise_accuracy"] == 1.0 and measured["top1_accuracy"] == 1.0
    assert measured["random_top1_accuracy"] == pytest.approx(1 / 3)
    assert measured["target_wdl"] == {"win": 0.25, "draw": 0.5, "loss": 0.25}

    singleton = measure_deck_model(model, groups[1:], "cpu")
    assert singleton["top1_accuracy"] is None and singleton["pairwise_accuracy"] is None
    assert singleton["wdl_log_loss"] > 0


def test_trains_both_losses_and_restores_a_measured_checkpoint():
    model = _StrengthModel(sign=-1.0)
    groups = [{"rows": [_opening(3, LOSS), _opening(5, DRAW), _opening(7, WIN)]} for _ in range(6)]
    progress = []
    result = fit_deck_model(model, groups, groups, "cpu", epochs=8, batch_size=6,
                            lr=0.15, seed=11, ranking_weight=0.5, progress=progress.append)
    assert result["before"]["pairwise_accuracy"] == 0.0
    assert result["after"]["pairwise_accuracy"] == 1.0
    assert result["after"]["wdl_log_loss"] < result["before"]["wdl_log_loss"]
    assert result["after"]["ranking_loss"] < result["before"]["ranking_loss"]
    assert result["after"]["wdl_log_loss"] == pytest.approx(measure_deck_model(model, groups, "cpu")["wdl_log_loss"])
    assert [record["epoch"] for record in progress] == [5, 8]
    assert not model.training


def test_training_batch_weights_contexts_with_unequal_pair_counts_equally():
    model = _StrengthModel()
    groups = [{"rows": [_opening(7, LOSS), _opening(3, WIN)]},
              {"rows": [_opening(3, LOSS), _opening(5, DRAW), _opening(7, WIN)]}]
    result = fit_deck_model(model, groups, groups, "cpu", epochs=1, batch_size=8,
                            lr=0.15, seed=11)
    assert result["before"]["non_tied_pairs"] == 4
    assert result["epochs"][0]["train"]["ranking_loss"] == pytest.approx(result["before"]["ranking_loss"])


def test_calibration_requires_support_and_folds_affine_transform_into_head():
    model = _StrengthModel(sign=0.0)
    with torch.no_grad():
        model.wdl_head.bias.copy_(torch.tensor([2.0, 0.0, -2.0]))
    weights = deepcopy(model.wdl_head.state_dict())
    groups = [{"family": i // 2, "rows": [_opening(5, (0.15, 0.65, 0.20))] * 8} for i in range(16)]
    skipped = calibrate_deck_model(model, groups[:4], "cpu")
    assert not skipped["applied"]
    torch.testing.assert_close(model.wdl_head.bias, weights["bias"])

    fitted = calibrate_deck_model(model, groups, "cpu")
    assert fitted["applied"]
    assert fitted["guard_rows"] == 32
    assert 0.5 <= fitted["temperature"] <= 4
    assert fitted["guard_log_loss_candidate"] < fitted["guard_log_loss_before"]
    assert fitted["after"]["wdl_log_loss"] < fitted["before"]["wdl_log_loss"]
    torch.testing.assert_close(model.wdl_head.weight, weights["weight"] / fitted["temperature"])
    torch.testing.assert_close(model.wdl_head.bias,
                               weights["bias"] / fitted["temperature"] + torch.tensor(fitted["class_bias"]))


@pytest.mark.parametrize("observed_only", [True, False])
def test_calibration_composes_existing_observed_transform(observed_only):
    model = DeckModel(width=16, blocks=1, observed_calibration=True).eval()
    with torch.no_grad():
        model.wdl_head.weight.zero_()
        model.wdl_head.bias.copy_(torch.tensor([2.0, 0.0, -2.0]))
        model.observed_wdl_calibration.copy_(torch.tensor([0.8, 0.2, 0.1, -0.1]))

    opening = _opening(5, (0.15, 0.65, 0.20))
    dark_opening = {**opening, "information": "observed"}
    inputs = encode_openings([opening, dark_opening])
    with torch.no_grad():
        before = model(*inputs)
    families = [{"family": i // 2, "rows": [dark_opening if observed_only or i % 2 else opening] * 8}
                for i in range(16)]

    fitted = calibrate_deck_model(model, families, "cpu", observed_only=observed_only)
    assert fitted["applied"]
    expected = before / fitted["temperature"] + torch.tensor(fitted["class_bias"])
    if observed_only:
        expected[0] = before[0]
        assert fitted["information"] == "observed"
    with torch.no_grad():
        torch.testing.assert_close(model(*inputs), expected)


def test_observed_calibration_rejects_a_mixed_information_fold():
    model = DeckModel(width=16, blocks=1, observed_calibration=True)
    full = _opening(5, WIN)
    with pytest.raises(ValueError, match="observed-only calibration"):
        calibrate_deck_model(model, [{"rows": [full, {**full, "information": "observed"}]}], "cpu",
                             observed_only=True)
