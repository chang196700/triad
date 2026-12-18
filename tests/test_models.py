from copy import deepcopy

import numpy as np
import pytest
import torch

from triad_ml.encoding import ACTION_COUNT, encode_decks, encode_positions
from triad_ml.models import DeckModel, MoveModel, ResMLPBlock
from triad_ml.onnx_backend import MOVE_INPUTS, MOVE_RISK_INPUTS, OnnxModels, export_models


OWN = [
    [10, 4, 6, 8, 400],
    [5, 9, 5, 6, 0],
    [8, 5, 9, 2, 401],
    [3, 4, 1, 6, 401],
    [4, 5, 6, 7, 400],
]
OPPONENT = [
    [7, 10, 5, 3, 400],
    [3, 8, 4, 9, 0],
    [8, 4, 7, 5, 0],
    [3, 8, 4, 9, 401],
    [2, 5, 3, 8, 401],
]


def _observation():
    return {
        "board": [{"card": OWN[0], "owner": 0}] + [None] * 8,
        "hands": [OWN, [OPPONENT[0]] + [None] * 4],
        "remaining": [0b11110, 0b11111],
        "revealed": [0, 1],
        "rules": ["same", "three_open"],
        "first": 0,
        "turn": 1,
        "round": 0,
        "forced": None,
        "viewer": 0,
    }


def test_position_encoding_uses_viewer_and_type_equality():
    observation = _observation()
    swapped = {
        **observation,
        "viewer": 1,
        "first": 1,
        "turn": 0,
        "hands": observation["hands"][::-1],
        "remaining": observation["remaining"][::-1],
        "revealed": observation["revealed"][::-1],
        "board": [{"card": OWN[0], "owner": 1}] + [None] * 8,
    }
    renamed = deepcopy(observation)
    for card in (c for hand in renamed["hands"] for c in hand if c is not None):
        card[4] = {0: 0, 400: 12, 401: 60000}[card[4]]
    features = encode_positions([observation, swapped, renamed])
    torch.testing.assert_close(features[0], features[1])
    torch.testing.assert_close(features[0], features[2])

    belief = [(0.75, [OWN, OPPONENT], None), (0.25, [OWN, OPPONENT[::-1]], None)]
    first, second = encode_positions([observation, observation], [belief, belief[::-1]])
    torch.testing.assert_close(first, second)
    assert not torch.equal(first, features[0])


def test_deck_deepsets_preserves_card_multiplicity_and_order_rule():
    model = DeckModel(width=32, blocks=2).eval()
    with torch.no_grad():
        normal = model(*encode_decks([OWN, OWN[::-1]], [OPPONENT, OPPONENT[::-1]], [[], []], [True, True]))
        torch.testing.assert_close(normal[0], normal[1])

        rules = [["order"], ["order"]]
        own, _, _ = encode_decks([OWN, OWN[::-1]], [OPPONENT, OPPONENT], rules, [True, True])
        assert not torch.equal(own[0], own[1].flip(dims=(0,)))

        regrouped = deepcopy(OWN)
        regrouped[2][4], regrouped[4][4] = regrouped[4][4], regrouped[2][4]
        own, _, _ = encode_decks([OWN, regrouped], [OPPONENT, OPPONENT], [[], []], [True, True])
        assert not torch.equal(own[0], own[1])

        cards, _, _ = encode_decks([OWN], [None], [[]], [True], "observed")
        assert cards.shape[:2] == (1, 5)


def test_enhanced_deck_warm_start_matches_original_outputs():
    original = DeckModel(width=32, blocks=2).eval()
    enhanced = DeckModel(width=32, blocks=2, matchup_features=True).eval()
    missing, unexpected = enhanced.load_state_dict(original.state_dict(), strict=False)
    assert missing == ["matchup_projection.weight"] and not unexpected
    assert "rank_values" in dict(enhanced.named_buffers())
    assert "rank_values" not in enhanced.state_dict()

    features = encode_decks([OWN, OWN], [OPPONENT, None], [[], ["reverse"]], [True, False], "observed")
    with torch.no_grad():
        torch.testing.assert_close(original(*features), enhanced(*features))
    enhanced.to(dtype=torch.float64)
    assert enhanced.rank_values.dtype == torch.float64


def test_deck_matchup_compares_opposite_ranks_and_ignores_unknown_rivals():
    model = DeckModel(width=32, blocks=2, matchup_features=True)
    candidate = [[1, 10, 8, 3, 400]] * 5
    rival = [[8, 4, 10, 1, 401], None, None, None, None]
    rules = [[], ["fallen_ace"], ["reverse"], ["reverse", "fallen_ace"], []]
    features = encode_decks([candidate] * 5, [rival] * 4 + [None], rules, [True] * 5, "observed")
    matchup = model._card_matchup(*features)[:, 0]
    torch.testing.assert_close(matchup[:, :4], torch.tensor([0.1, 1.0, 0.8, 0.3]).expand(5, -1))
    expected = [
        ([0, 1, 0, 0], [1, 0, 0, 1], [0, 0, 1, 0]),
        ([1, 1, 0, 0], [1, 1, 0, 1], [0, 0, 1, 0]),
        ([1, 0, 0, 1], [0, 1, 0, 0], [0, 0, 1, 0]),
        ([1, 1, 0, 1], [1, 1, 0, 0], [0, 0, 1, 0]),
        ([0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]),
    ]
    torch.testing.assert_close(matchup[:, 4:].reshape(5, 3, 4), torch.tensor(expected, dtype=matchup.dtype))


def test_belief_distinguishes_candidate_forced_cards():
    observation = _observation()
    observation["rules"] = ["chaos"]
    beliefs = [[(1.0, [OWN, OPPONENT], slot)] for slot in (0, 4)]
    zero, four = encode_positions([observation, observation], beliefs)
    assert not torch.equal(zero, four)


def test_token_mixing_is_shared_across_channels():
    block = ResMLPBlock(token_count=3, width=4)
    tokens = torch.arange(12, dtype=torch.float32).reshape(1, 3, 4)
    with torch.no_grad():
        block.token_mix.weight.zero_()
        block.token_mix.weight[0, 1] = 1
        block.token_mix.bias.zero_()
        block.token_scale.fill_(1)
        block.channel_scale.zero_()

    expected = tokens.clone()
    expected[:, 0] += tokens[:, 1]
    torch.testing.assert_close(block(tokens), expected)


def test_risk_conditioned_move_model_preserves_legacy_weights_at_neutral_alpha():
    original = MoveModel(width=32, blocks=2).eval()
    conditioned = MoveModel(width=32, blocks=2, risk_conditioned=True).eval()
    missing, unexpected = conditioned.load_state_dict(original.state_dict(), strict=False)
    assert missing == ["risk_projection.weight"] and not unexpected
    features = encode_positions([_observation()] * 3)
    alphas = torch.tensor([0.0, 0.5, 1.0])
    with torch.no_grad():
        expected = original(features)
        for actual, legacy in zip(conditioned(features, alphas), expected, strict=True):
            torch.testing.assert_close(actual, legacy, atol=0, rtol=0)
        conditioned.risk_projection.weight.normal_(std=0.25)
        policy, wdl = conditioned(features, alphas)
        assert not torch.allclose(policy[0], policy[2])
        assert not torch.allclose(wdl[0], wdl[2])
        for neutral, explicit, legacy in zip(conditioned(features), conditioned(features, 0.5),
                                            expected, strict=True):
            torch.testing.assert_close(neutral, explicit, atol=0, rtol=0)
            torch.testing.assert_close(neutral, legacy, atol=0, rtol=0)
    with pytest.raises(ValueError, match="one draw weight"):
        conditioned(features, torch.ones((3, 2)))


def test_action_wdl_policy_combines_the_same_outcomes_with_each_risk_alpha():
    original = MoveModel(width=32, blocks=2, risk_conditioned=True).eval()
    model = MoveModel(width=32, blocks=2, risk_conditioned=True, risk_action_wdl=True).eval()
    with torch.no_grad():
        original.risk_projection.weight.normal_(std=0.25)
        missing, unexpected = model.load_state_dict(original.state_dict(), strict=False)
        assert set(missing) == {"action_wdl_head.weight", "action_wdl_head.bias"}
        assert not unexpected

        position = encode_positions([_observation()] * 2)
        alphas = torch.tensor([0.0, 1.0])
        policy, wdl, action_wdl = model.forward_with_action_wdl(position, alphas)
        old_policy, old_wdl = original(position, alphas)
        torch.testing.assert_close(policy, old_policy, atol=0, rtol=0)
        torch.testing.assert_close(wdl, old_wdl, atol=0, rtol=0)
        assert action_wdl.shape == (2, ACTION_COUNT, 3)

        # One action wins more often and the other draws more often.
        model.policy_head.weight.zero_()
        model.policy_head.bias.zero_()
        probabilities = torch.tensor([[0.45, 0.05, 0.5], [0.15, 0.75, 0.1]])
        model.action_wdl_head.bias[:6].copy_(probabilities.log().flatten())
        policy, _, action_wdl = model.forward_with_action_wdl(position, alphas)
        torch.testing.assert_close(action_wdl[0], action_wdl[1])
        torch.testing.assert_close(action_wdl[:, :2].softmax(-1), probabilities.expand(2, -1, -1))
        assert policy[:, :2].argmax(-1).tolist() == [0, 1]


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("risk_conditioned,risk_action_wdl", [(False, False), (True, False), (True, True)])
def test_onnx_dynamic_batch_parity(tmp_path, device, risk_conditioned, risk_action_wdl):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("PyTorch CUDA is unavailable in the active environment")
    move_model = MoveModel(width=32, blocks=2, risk_conditioned=risk_conditioned,
                           risk_action_wdl=risk_action_wdl).eval()
    deck_model = DeckModel(width=32, blocks=2, matchup_features=True).eval()
    with torch.no_grad():
        # Keep the enhanced branch active through ONNX optimization.
        projection = deck_model.matchup_projection.weight
        projection.copy_(torch.linspace(-0.04, 0.04, projection.numel()).reshape_as(projection))
        if risk_conditioned:
            move_model.risk_projection.weight.normal_(std=0.25)
        if risk_action_wdl:
            move_model.action_wdl_head.weight.normal_(std=0.25)
    export_models(move_model, deck_model, tmp_path)
    runtime = OnnxModels(tmp_path, device)
    assert runtime.provider == ("CUDAExecutionProvider" if device == "cuda" else "CPUExecutionProvider")
    assert runtime.move_session.get_modelmeta().custom_metadata_map["triad.architecture"] == "ResMLP"
    assert runtime.deck_session.get_modelmeta().custom_metadata_map["triad.architecture"] == "DeepSets + ResMLP"
    assert runtime.move_input_names == (MOVE_RISK_INPUTS if risk_conditioned else MOVE_INPUTS)

    for batch in (1, 3):
        position = encode_positions([_observation()] * batch)
        rivals = [OPPONENT, [OPPONENT[0], *([None] * 4)], None]
        rules = [["order"], ["reverse", "fallen_ace"], []]
        matchup = encode_decks([OWN] * batch, rivals[:batch], rules[:batch], [False] * batch, "observed")
        alphas = torch.linspace(0.1, 0.9, batch)
        with torch.no_grad():
            expected_move = move_model(position, alphas)
            expected_deck = deck_model(*matchup)
        assert expected_move[0].shape == (batch, ACTION_COUNT)

        for actual, expected in zip(runtime.move(position, alphas), expected_move, strict=True):
            np.testing.assert_allclose(actual, expected.numpy(), atol=1e-5, rtol=1e-5)
        for actual, neutral in zip(runtime.move(position), runtime.move(position, 0.5), strict=True):
            np.testing.assert_array_equal(actual, neutral)
        np.testing.assert_allclose(runtime.deck(*matchup), expected_deck.numpy(), atol=1e-5, rtol=1e-5)
    with pytest.raises(ValueError, match=r"in \[0, 1\]"):
        runtime.move(position, float("nan"))
