import pytest

from triad_ml import deck_training_data as data


def test_both_starters_share_decks_and_convert_actor_wdl_to_own_perspective(monkeypatch):
    def labels(games, node_limit, cache_limit):
        assert len(games) == 4
        return [[1, 0, 0], None, [0, 1, 0], [0, 0, 1]], "test"

    monkeypatch.setattr(data, "_exact_wdls", labels)
    first, second = data.iter_exact_deck_groups(seed=707, groups=2, workers=2)
    assert [first["index"], second["index"]] == [0, 1]
    assert first["first"] is True and second["first"] is False
    assert first["rules"] == second["rules"] == ["order"]
    assert first["opponent"] == second["opponent"]

    for group in (first, second):
        assert (group["attempted"], group["exact"], group["skipped"]) == (4, 3, 1)
        assert [row["candidate"] for row in group["rows"]] == [0, 2, 3]
        assert all(row["first"] == group["first"] for row in group["rows"])
    for left, right in zip(first["rows"], second["rows"], strict=True):
        assert left["own"] == right["own"]
        assert left["opponent"] == right["opponent"]
        assert left["wdl"] == right["wdl"][::-1]


@pytest.mark.parametrize("profile", [("order", "random"), ("order", "swap"), ("draft",), ("roulette",)])
def test_resolved_setup_is_shared_by_candidates_and_both_seats(profile, monkeypatch):
    def labels(games, node_limit, cache_limit):
        return [[0, 1, 0]] * len(games), "test"

    monkeypatch.setattr(data, "_exact_wdls", labels)
    start = 2 * data.DECK_TRAINING_PROFILES.index(profile)
    first, second = data.iter_exact_deck_groups(seed=708, groups=2, start=start)
    assert first["profile"] == "+".join(profile)
    assert first["rules"] == second["rules"]
    assert ("roulette" not in profile or "roulette" not in first["rules"])
    assert [row["own"] for row in first["rows"]] == [row["own"] for row in second["rows"]]
    expected = first["rows"][0]["opponent"]
    assert all(row["opponent"] == expected for group in (first, second) for row in group["rows"])


def test_chaos_symmetry_uses_exact_equivalent_games_and_preserves_features(monkeypatch):
    def labels(games, node_limit, cache_limit):
        for game in games:
            observation = game.observe(full=True)
            assert "chaos" not in observation["rules"]
            assert all(len({tuple(value) for value in deck}) == 1 for deck in observation["hands"])
        return [[0, 1, 0]] * len(games), "test"

    monkeypatch.setattr(data, "_exact_wdls", labels)
    start = 2 * data.DECK_TRAINING_PROFILES.index(("chaos",))
    group, = data.iter_exact_deck_groups(seed=709, groups=1, start=start)
    assert group["exact_equivalence"] == "chaos_identical_cards"
    assert all(row["rules"] == ["chaos"] for row in group["rows"])


def test_exact_budget_skips_stay_in_group_coverage():
    batch = data.collect_exact_deck_groups(seed=707, groups=2, candidates=2, node_limit=1)
    assert batch["groups"] == []
    assert batch["coverage"]["overall/attempted"] == 4
    assert batch["coverage"]["overall/skipped"] == 4
