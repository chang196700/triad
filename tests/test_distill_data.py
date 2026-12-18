import json

import numpy as np
import pytest

from triad_ml import distill_data
from triad_ml.search import action_policy
from triad_ml.strict_search import StrictDecision


CONFIGURATION = {"seed": 42, "particles": 4, "simulations": 1, "depth": 1, "iterations": 2}


def test_distillation_counters_balance_each_information_and_opponent_group():
    for family in range(8):
        assert sum(distill_data._teacher_behavior(family, seat) for seat in (0, 1)) == 1
    for family in range(4):
        assert distill_data._teacher_behavior(family, 0) != distill_data._teacher_behavior(family + 4, 0)


def test_student_trajectory_preserves_observed_teacher_targets_and_behavior(monkeypatch):
    class Teacher:
        def __init__(self, *args, **kwargs):
            pass

        def search_observed(self, belief, private_history):
            side = belief.worlds[0].game.turn()
            representative = next(world for world in belief.worlds if world.histories[side] == private_history)
            legal = representative.game.legal_actions()
            return StrictDecision(min(legal), action_policy(legal),
                                  behavior=lambda world: action_policy([min(world.game.legal_actions())]))

    def student_logits(observations, beliefs=None):
        assert beliefs is not None
        return np.tile(np.arange(45), (len(observations), 1))

    original = distill_data.advance_move
    student_updates = []

    def advance(game, action, belief, private, policy=None):
        if game.turn() == 0:
            student_updates.append(action)
            for world in belief.worlds:
                assert np.flatnonzero(policy(world)).tolist() == [max(world.game.legal_actions())]
        return original(game, action, belief, private, policy)

    monkeypatch.setattr(distill_data, "StrictWinPlanner", Teacher)
    monkeypatch.setattr(distill_data, "advance_move", advance)
    match = distill_data.collect_match(10, configuration=CONFIGURATION, seed=46,
                                       teacher=None, student_logits=student_logits, frozen=None)

    assert match["behavior"] == "student"
    assert match["information"] == "observed"
    assert student_updates == [row["played_action"] for row in match["moves"]]
    assert any(row["teacher_action"] != row["played_action"] for row in match["moves"])
    for row in match["moves"]:
        assert row["teacher_action"] == min(row["legal"])
        assert row["played_action"] == max(row["legal"])
        assert np.flatnonzero(row["pi"]).tolist() == row["legal"]
        assert sum(row["pi"]) == pytest.approx(1.0)
        assert row["belief"]


def test_distillation_dispatch_uses_exact_index_range_and_disjoint_seed(tmp_path, monkeypatch):
    (tmp_path / "configuration.json").write_text(json.dumps(CONFIGURATION))
    monkeypatch.setattr(distill_data, "_make_runner", lambda *args: lambda index: index)
    matches = distill_data.iter_distillation_matches(tmp_path, seed=46, start=5, games=3)
    assert list(matches) == [5, 6, 7]
    with pytest.raises(ValueError, match="must differ"):
        list(distill_data.iter_distillation_matches(tmp_path, seed=45, games=1))
