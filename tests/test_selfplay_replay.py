import json

from triad_ml.selfplay_replay import expert_replay


def _write(folder, name, seed, games):
    folder.mkdir(exist_ok=True)
    rows = []
    for family, seat, information, opponent in games:
        rows.append({
            "family": family, "seat": seat, "information": information, "opponent": opponent,
            "moves": [{"game": [seed, family, seat], "move": move} for move in range(2)],
        })
    (folder / name).write_text(json.dumps({"configuration": {"seed": seed}, "matches": rows}))


def test_uses_tactical_dataset_and_balances_general_games(tmp_path):
    data = tmp_path / "recovery"
    source = tmp_path / "tactical"
    source.mkdir()
    groups = [("full", "historical"), ("full", "random"), ("observed", "historical"), ("observed", "random")]
    _write(data, "expert-round-1.json", 31,
           [(index, 0, *groups[index % 4]) for index in range(500)])
    _write(data, "expert-focus-round-1.json", 32,
           [(index, 0, "observed", "historical") for index in range(220)])
    _write(data, "expert-focus-random-round-1.json", 33,
           [(index, 0, "observed", "random") for index in range(150)])
    _write(data, "expert-validation.json", 34, [(0, 0, "observed", "random")])
    configuration = {"tactical_action_training": {"data": "../recovery"}}

    result = expert_replay(source, configuration, seed=12)
    rows, validation, details = result
    assert result == expert_replay(source, configuration, seed=12)
    assert len(rows) == (420 + 210 + 140) * 2
    assert len({tuple(row["game"]) for row in rows}) == 770
    assert validation == [{"game": [34, 0, 0], "move": 0}, {"game": [34, 0, 0], "move": 1}]
    assert details["training"]["general"]["matchups"] == {
        "full/historical": 105, "full/random": 105, "observed/historical": 105, "observed/random": 105,
    }
    assert details["training"]["historical_observed"]["sources"] == [
        {"path": str(data / "expert-focus-round-1.json"), "scenario_seed": 32, "games": 210},
    ]


def test_fallback_deduplicates_lineage_and_reserves_validation_families(tmp_path):
    source = tmp_path / "warm"
    ancestor = tmp_path / "previous"
    shared = [(1, 0, "observed", "historical")]
    _write(source, "expert-focus-round-1.json", 41, shared * 2)
    _write(source, "expert-round-1.json", 41, [*shared, (2, 0, "full", "random")])
    _write(ancestor, "expert-round-1.json", 41, [(1, 0, "observed", "historical"), (3, 0, "full", "random")])
    _write(ancestor, "expert-focus-random-round-1.json", 41, [(4, 0, "observed", "random")])
    _write(ancestor, "expert-validation.json", 41, [(2, 1, "full", "random")])
    configuration = {"tactical_action_training": {"data": "../unavailable"},
                     "direct_win_training": {"source": "../previous"}}

    rows, validation, details = expert_replay(source, configuration, seed=5)
    assert {tuple(row["game"]) for row in rows} == {(41, 1, 0), (41, 3, 0), (41, 4, 0)}
    assert len(rows) == 6
    assert len(validation) == 2
    assert all(row["game"] == [41, 2, 1] for row in validation)
    assert details["training"]["general"]["games"] == 1
    assert details["training"]["historical_observed"]["games"] == 1
    assert details["training"]["random_observed"]["games"] == 1


def test_source_without_expert_games_returns_empty_banks(tmp_path):
    rows, validation, details = expert_replay(tmp_path, {}, seed=123)
    assert not rows and not validation
    assert details["validation"]["games"] == 0
