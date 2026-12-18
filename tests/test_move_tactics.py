import pytest
import torch

from triad_ml.encoding import CARD_SIZE, POSITION_CARDS, encode_positions
from triad_ml.models import POSITION_CARD_FEATURES, MoveModel
from triad_ml.move_tactics import LOCAL_FEATURES
from triad_ml.runtime import game_from_request
from triad_ml.scenarios import RULE_PROFILES, synthetic_request


def _balance(game, viewer):
    state = game.observe(viewer, full=True)
    return sum(1 if card["owner"] == viewer else -1 for card in state["board"] if card) + (
        state["remaining"][viewer].bit_count() - state["remaining"][1 - viewer].bit_count()
    )


def test_tactical_move_capture_features_match_rust_and_preserve_warm_start():
    states = []
    for index in range(len(RULE_PROFILES)):
        game = game_from_request(synthetic_request(42, index), 42 + index)
        for _ in range(4):
            game.sample_chance()
            legal = game.legal_actions()
            game.step(legal[len(legal) // 2])
        game.sample_chance()
        states.append(game)

    model = MoveModel(width=24, blocks=1, tactical_policy=True).eval()
    baseline = MoveModel(width=24, blocks=1).eval()
    model.load_state_dict(baseline.state_dict(), strict=False)
    features = encode_positions([game.observe(full=True) for game in states])
    cards = features[:, :POSITION_CARD_FEATURES].unflatten(-1, (POSITION_CARDS, CARD_SIZE))
    with torch.no_grad():
        torch.testing.assert_close(model(features), baseline(features))
        local = model.tactical_policy._local_features(cards, features[:, POSITION_CARD_FEATURES:])

    captures = local[..., 28].flatten(1) * 8
    assert captures.max() > 1
    for row, state in zip(captures, states, strict=True):
        viewer = state.turn()
        before = _balance(state, viewer)
        for action in state.legal_actions():
            child = state.clone()
            child.step(action)
            assert row[action] == (_balance(child, viewer) - before) / 2


def _repeated(rank, kind=0):
    return [[rank] * 4 + [kind] for _ in range(5)]


def _observe(own, rival, rules):
    game = game_from_request({"me": own, "opponent": rival, "rules": rules, "first": "me"}, 7)
    game.sample_chance()
    return game.observe()


def _reply_features(observations, beliefs):
    model = MoveModel(width=24, blocks=1, tactical_policy=True, reply_features=True).eval()
    features = encode_positions(observations, beliefs)
    cards = features[:, :POSITION_CARD_FEATURES].unflatten(-1, (POSITION_CARDS, CARD_SIZE))
    return model.tactical_policy._local_features(cards, features[:, POSITION_CARD_FEATURES:])[..., LOCAL_FEATURES:]


def test_reply_risk_conditions_public_hypotheses_on_private_hand_and_visible_cards():
    own = _repeated(6, 7)
    rival = _repeated(2)
    strong = _repeated(7)
    incompatible = _repeated(6, 19)
    obs = _observe(own, rival, [])
    obs["hands"][1][1] = rival[1]
    strong[1] = rival[1]
    belief = [(0.3, [own, strong], None), (0.5, [incompatible, strong], None),
              (0.1, [own, rival], None), (0.1, [own, _repeated(9)], None)]
    risks = _reply_features([obs], [belief])[0, 0, 0]
    torch.testing.assert_close(risks, torch.tensor([0.0, 0.75, 0.75, 0.0,
                                                    0.0, 0.60, 0.60, 0.0, 0.75]))


@pytest.mark.parametrize(("rules", "danger"), [([], 1.0), (["order"], 0.0), (["chaos"], 0.2)])
def test_reply_risk_uses_next_slots_and_exposed_edges(rules, danger):
    own, rival = _repeated(6), _repeated(2)
    rival[1] = [7] * 4 + [0]
    obs = _observe(own, rival, rules)
    belief = [(1.0, [own, rival], obs["forced"])]
    risks = _reply_features([obs], [belief])[0, 0, 0]
    torch.testing.assert_close(risks[:4], torch.tensor([0.0, danger, danger, 0.0]))
    assert risks[-1] == pytest.approx(danger)


def test_reply_risk_advances_ascension_after_the_candidate_is_placed():
    own = _repeated(6, 4)
    neutral_rival, same_type_rival = _repeated(7), _repeated(7, 4)
    obs = _observe(own, neutral_rival, ["ascension"])
    with_same_type = _observe(own, same_type_rival, ["ascension"])
    risks = _reply_features([obs, with_same_type], [
        [(1.0, [own, neutral_rival], None)], [(1.0, [own, same_type_rival], None)],
    ])
    torch.testing.assert_close(risks[:, 0, 0, -1], torch.tensor([0.0, 1.0]))


def test_reply_projection_preserves_legacy_tactical_logits_at_warm_start():
    base = MoveModel(width=24, blocks=1, risk_conditioned=True, tactical_policy=True).eval()
    model = MoveModel(width=24, blocks=1, risk_conditioned=True, tactical_policy=True,
                      reply_features=True).eval()
    missing, unexpected = model.load_state_dict(base.state_dict(), strict=False)
    assert missing == ["tactical_policy.reply.weight"]
    assert not unexpected
    row = _observe(_repeated(8), _repeated(5), [])
    features = encode_positions([row])
    with torch.no_grad():
        torch.testing.assert_close(model(features, 0.25), base(features, 0.25), rtol=0, atol=0)
