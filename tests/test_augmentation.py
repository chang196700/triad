from copy import deepcopy

import pytest

from triad_ml.augmentation import BOARD_SYMMETRIES, augment_move_rows
from triad_ml.encoding import ACTION_COUNT
from triad_ml.runtime import game_from_request


def _example():
    card = [1, 2, 3, 4, 17]
    hands = [[card] * 5, [card] * 5]
    policy = [0.0] * ACTION_COUNT
    policy[17] = 0.75
    policy[36] = 0.25
    return {
        "observation": {
            "board": [{"card": card, "owner": 1}, *([None] * 8)],
            "hands": [hands[0], [None, None, card, None, None]],
            "rules": ["chaos", "same"], "remaining": [31, 27], "revealed": [0, 4],
            "forced": 1, "first": 1, "turn": 0, "viewer": 0, "round": 0,
        },
        "legal": [1, 17, 36], "pi": policy,
        "belief": [(0.25, hands, 1), (0.75, hands, 4)],
        "wdl": [0.25, 0.5, 0.25], "value": 0.0, "weight": 0.125,
    }


def test_quarter_turn_reorients_policy_and_hidden_worlds():
    row = _example()
    snapshot = deepcopy(row)
    [rotated] = augment_move_rows([row], transforms=("rotate_90",))
    assert row == snapshot
    observation = rotated["observation"]
    rotated_card = [4, 1, 2, 3, 17]
    assert observation["board"][:3] == [None, None, {"card": rotated_card, "owner": 1}]
    assert observation["hands"][0] == [rotated_card] * 5
    assert observation["hands"][1] == [None, None, rotated_card, None, None]
    assert [(mass, forced) for mass, _, forced in rotated["belief"]] == [(0.25, 1), (0.75, 4)]
    assert all(hands == [[rotated_card] * 5, [rotated_card] * 5] for _, hands, _ in rotated["belief"])
    assert rotated["legal"] == [5, 15, 38]
    assert {action: mass for action, mass in enumerate(rotated["pi"]) if mass} == {15: 0.75, 38: 0.25}
    assert {k: v for k, v in observation.items() if k not in ("board", "hands")} == {
        k: v for k, v in row["observation"].items() if k not in ("board", "hands")
    }
    assert (rotated["wdl"], rotated["value"], rotated["weight"]) == (row["wdl"], row["value"], row["weight"])


def test_subset_sampling_skips_sudden_death_and_preserves_value_only_rows():
    row = {**_example(), "pi": None, "legal": []}
    sudden_death = {**row, "observation": {**row["observation"], "rules": ["sudden_death"]}}
    assert list(augment_move_rows([sudden_death])) == []
    assert list(augment_move_rows([row], samples_per_row=0)) == []
    chosen = list(augment_move_rows([row, sudden_death, row], samples_per_row=2, seed=42))
    assert chosen == list(augment_move_rows([row, row], samples_per_row=2, seed=42))
    assert len(chosen) == 4
    assert all(example["pi"] is None and not example["legal"] for example in chosen)
    assert chosen[0]["observation"] != chosen[1]["observation"]
    with pytest.raises(ValueError, match="unknown board symmetry"):
        list(augment_move_rows([row], transforms=("bad",)))


@pytest.mark.parametrize("symmetry", BOARD_SYMMETRIES)
def test_simulator_moves_and_captures_commute_with_board_symmetry(symmetry):
    request = {
        "me": [[2, 5, 3, 8, 1], [9, 7, 6, 4, 2], [1, 5, 10, 7, 1], [5, 2, 8, 9, 0], [4, 9, 6, 2, 3]],
        "opponent": [[3, 9, 8, 7, 3], [4, 6, 3, 8, 0], [7, 5, 8, 5, 3], [9, 3, 1, 5, 1], [3, 5, 9, 3, 2]],
        "rules": ["chaos", "same", "plus"], "first": "me", "information": "full",
    }
    original = game_from_request(request, 41)

    def transform(game, policy=None):
        row = {"observation": game.observe(0, full=True), "legal": game.legal_actions(), "pi": policy}
        return next(augment_move_rows([row], transforms=(symmetry,)))

    me, opponent = transform(original)["observation"]["hands"]
    mirrored = game_from_request({**request, "me": me, "opponent": opponent}, 41)
    for ply in range(9):
        original.sample_chance()
        mirrored.sample_chance()
        actions = original.legal_actions()
        action = actions[(3 * ply + 2) % len(actions)]
        policy = [0.0] * ACTION_COUNT
        policy[action] = 1.0
        row = transform(original, policy)
        assert row["observation"] == mirrored.observe(0, full=True)
        assert row["legal"] == mirrored.legal_actions()
        original.step(action)
        mirrored.step(row["pi"].index(1.0))

    assert transform(original)["observation"] == mirrored.observe(0, full=True)
    assert mirrored.scores() == original.scores()
