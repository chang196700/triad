from triad_ml.models import MoveModel
from triad_ml.selfplay_experiment import _arena_checkpoints, _best_challenger, _development_rows, _fit_value_heads


def test_arena_reuses_fixed_source_match_when_it_is_the_champion(tmp_path):
    initial = tmp_path / "initial.pt"
    challenger = tmp_path / "challenger.pt"
    champion = tmp_path / "subdir" / ".." / "initial.pt"
    paths, alias = _arena_checkpoints(initial, champion, challenger)
    assert paths == {"champion": champion, "challenger": challenger}
    assert alias == "champion"

    champion = tmp_path / "round-0001.pt"
    paths, alias = _arena_checkpoints(initial, champion, challenger)
    assert paths == {"champion": champion, "challenger": challenger, "source": initial}
    assert alias == "source"


def test_development_prefers_separate_expert_validation():
    games = [{"moves": [row]} for row in ({"id": "game-1"}, {"id": "game-2"})]
    expert_validation = [{"id": "expert-holdout"}]
    fit, validation = _development_rows(games, expert_validation)
    assert fit == [{"id": "game-1"}, {"id": "game-2"}]
    assert validation == expert_validation


def test_development_fallback_reserves_whole_selfplay_games():
    games = [{"moves": [(game, row) for row in range(3)]} for game in range(16)]
    fit, validation = _development_rows(games, [])
    assert fit == [row for game in games[:14] for row in game["moves"]]
    assert validation == [row for game in games[14:] for row in game["moves"]]
    assert _development_rows(games[:1], []) == ([], games[0]["moves"])


def test_value_only_keeps_policy_and_shared_features_frozen():
    model = MoveModel(width=16, blocks=1, risk_conditioned=True, risk_action_wdl=True,
                      tactical_policy=True, tactical_action_wdl=True)
    _fit_value_heads(model)
    trainable = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    assert trainable == {name for name, _ in model.named_parameters()
                         if name.startswith(("wdl_head.", "action_wdl_head.", "tactical_policy.wdl."))}


def _challenger(name, overall, observed):
    return {
        "checkpoint": name,
        "promotion_gate": {"comparisons": {
            "versus_source": {
                "overall": {"win_rate_delta": overall},
                "observed": {"win_rate_delta": observed},
            },
        }},
    }


def test_readiness_candidate_uses_source_relative_wins_and_observed_tiebreak(tmp_path):
    unevaluated = {"checkpoint": "round-0001.pt", "promotion_gate": None}
    assert _best_challenger([unevaluated], tmp_path) is None
    rounds = [
        unevaluated,
        _challenger("round-0002.pt", 0.02, 0.09),
        _challenger("round-0003.pt", 0.03, None),
        _challenger("round-0004.pt", 0.03, -0.01),
    ]
    assert _best_challenger(rounds, tmp_path) == tmp_path / "round-0004.pt"
