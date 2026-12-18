from copy import deepcopy

import pytest
import torch
from torch import nn

from triad_ml.direct_win_training import _policy_anchor, _score_regret, fit_direct_win, measure_direct_win
from triad_ml.encoding import ACTION_COUNT
from triad_ml.models import MoveModel, POSITION_SIZE


class _DirectPolicy(nn.Module):
    risk_conditioned = True

    def __init__(self):
        super().__init__()
        self.preference = nn.Parameter(torch.tensor(0.45))

    def forward(self, features, alpha):
        score = self.preference + 0.8 * (alpha - 0.5)
        illegal = features.new_full((len(features), ACTION_COUNT - 2), 100)
        zeros = torch.zeros_like(score)
        return torch.cat((score, -score, illegal), dim=1), torch.cat((score, zeros, -score), dim=1)


def _row(*, alpha=0.5, wins=(0.2, 0.8), legal=(0, 1)):
    card = [2, 7, 4, 8, 0]
    return {
        "observation": {
            "board": [None] * 9, "hands": [[card] * 5, [None] * 5],
            "remaining": [31, 31], "revealed": [0, 0], "rules": [],
            "first": 0, "turn": 0, "viewer": 0, "round": 0, "forced": None,
        },
        "legal": list(legal), "teacher_action": 1, "alpha": alpha,
        "action_wins": [*wins, *([None] * (ACTION_COUNT - 2))],
    }


def test_expert_win_supervision_changes_legal_argmax_and_reports_regret():
    model = _DirectPolicy()
    reference = deepcopy(model)
    seen = []
    result = fit_direct_win(
        model, reference, [_row(), _row()], [_row()], "cpu",
        epochs=5, batch_size=2, lr=0.2, seed=2,
        risk_replay_rows=[_row(alpha=0), _row(alpha=1)],
        on_epoch=lambda epoch, candidate, scores: seen.append((epoch, candidate.training, scores)),
    )
    assert result["risk_replay_rows"] == 2
    assert result["before"]["teacher_agreement"] == 0
    assert result["before"]["expert_score_mean_regret"] == pytest.approx(0.6)
    assert result["after"]["teacher_agreement"] == 1
    assert result["after"]["expert_score_mean_regret"] == 0
    assert [epoch for epoch, _, _ in seen] == list(range(6))
    assert all(not training for _, training, _ in seen)
    assert reference.preference.item() == pytest.approx(0.45)


def test_equal_certified_win_scores_form_an_unordered_expert_set():
    model = _DirectPolicy()
    scores = measure_direct_win(model, model, [_row(wins=(0.8, 0.8))], "cpu")
    assert scores["teacher_agreement"] == 1
    assert scores["informative_rows"] == 0
    assert scores["top_set_cross_entropy"] == 0
    assert scores["ranking_loss"] == 0


def test_expected_expert_score_gap_uses_only_evaluated_actions():
    logits = torch.tensor([[0.0, 0.0, 100.0], [0.0, 0.0, 0.0]], requires_grad=True)
    scores = torch.tensor([[0.8, 0.2, float("nan")], [float("nan")] * 3])
    regrets = _score_regret(logits, scores)
    torch.testing.assert_close(regrets, torch.tensor([0.3, 0.0]))
    regrets.sum().backward()
    assert logits.grad[0, 0] < 0 < logits.grad[0, 1]
    assert logits.grad[0, 2] == 0
    assert logits.grad[1].count_nonzero() == 0


def test_policy_anchor_relaxes_when_the_expert_finds_a_better_move():
    logits = torch.tensor([[0.0, 1.0]])
    legal = torch.ones_like(logits, dtype=torch.bool)
    reference = torch.tensor([[0.9, 0.1]])
    tied = torch.tensor([[0.2, 0.2]])
    improved = torch.tensor([[0.2, 0.4]])
    assert _policy_anchor(logits, legal, reference, improved) < _policy_anchor(logits, legal, reference, tied)


def test_action_wdl_can_be_trained_separately_from_the_policy_score():
    model = MoveModel(width=16, blocks=1, risk_conditioned=True, risk_action_wdl=True)
    features = torch.zeros(1, POSITION_SIZE)
    policy, _, actions = model.forward_with_action_wdl(features, detach_action_score=True)
    torch.testing.assert_close(policy, model(features)[0])
    policy.sum().backward(retain_graph=True)
    assert model.action_wdl_head.weight.grad is None
    actions.sum().backward()
    assert model.action_wdl_head.weight.grad is not None


def test_local_action_wdl_warm_start_and_alpha_independence():
    options = {"width": 16, "blocks": 1, "risk_conditioned": True, "risk_action_wdl": True,
               "tactical_policy": True}
    source = MoveModel(**options)
    move = MoveModel(**options, tactical_action_wdl=True)
    missing, unexpected = move.load_state_dict(source.state_dict(), strict=False)
    assert not unexpected and all(key.startswith("tactical_policy.wdl.") for key in missing)
    features = torch.zeros(2, POSITION_SIZE)
    alpha = torch.tensor([[0.0], [1.0]])
    torch.testing.assert_close(move.forward_with_action_wdl(features, alpha),
                               source.forward_with_action_wdl(features, alpha))
    with torch.no_grad():
        move.tactical_policy.wdl[-1].bias[0] = .25
    wdl = move.forward_with_action_wdl(features, alpha)[2]
    torch.testing.assert_close(wdl[0], wdl[1])
    assert (wdl[..., 0] > 0).all()


def test_illegal_supervision_is_rejected():
    model = _DirectPolicy()
    with pytest.raises(ValueError, match="teacher_action must be legal"):
        measure_direct_win(model, model, [_row(legal=(0,))], "cpu")
    with pytest.raises(ValueError, match="probabilities for legal moves"):
        measure_direct_win(model, model, [_row(legal=(1,))], "cpu")
