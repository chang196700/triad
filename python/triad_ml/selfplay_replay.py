"""Pick disjoint expert replay and validation games for a self-play fit."""

import json
from collections import Counter, defaultdict, deque
from itertools import islice, zip_longest
from pathlib import Path
from random import Random


_TRAINING = (
    ("historical_observed", "expert-focus-round-*.json", 210, ("observed", "historical")),
    ("random_observed", "expert-focus-random-round-*.json", 140, ("observed", "random")),
    ("general", "expert-round-*.json", 420, None),
)


def _existing_directory(value, folder):
    if not value:
        return None
    path = Path(value)
    for candidate in (path, folder / path):
        if candidate.is_dir():
            return candidate.resolve()
    return None


def _data_directories(source, configuration):
    pending = deque([(source, configuration)])
    visited = set()
    directories = {}
    while pending:
        folder, config = pending.popleft()
        if folder in visited:
            continue
        visited.add(folder)
        if config is None:
            path = folder / "configuration.json"
            config = json.loads(path.read_text()) if path.is_file() else {}
        tactical_data = _existing_directory(config.get("tactical_action_training", {}).get("data"), folder)
        if tactical_data is not None:
            directories[tactical_data] = None
            pending.append((tactical_data, None))
        directories[folder] = None
        for stage in ("direct_win_training", "tactical_action_training", "selfplay_training"):
            parent = _existing_directory(config.get(stage, {}).get("source"), folder)
            if parent is not None:
                pending.append((parent, None))
    return list(directories)


def _archive_games(path):
    if not path.is_file():
        return
    data = json.loads(path.read_text())
    config = data["configuration"]
    if config.get("risk_alphas"):
        return
    for match in data["matches"]:
        if match["moves"]:
            identity = config["seed"], match["family"], match["seat"]
            yield identity, match, path


def _balanced_sample(entries, size, rng):
    by_group = defaultdict(list)
    for entry in entries:
        _, match, _ = entry
        by_group[(match["information"], match["opponent"])].append(entry)
    groups = [by_group[group] for group in sorted(by_group)]
    for group in groups:
        rng.shuffle(group)
    return list(islice((entry for batch in zip_longest(*groups) for entry in batch if entry is not None), size))


def _summarize(entries):
    sources = Counter((str(path), identity[0]) for identity, _, path in entries)
    counts = Counter(f"{match['information']}/{match['opponent']}" for _, match, _ in entries)
    rows = [row for _, match, _ in entries for row in match["moves"]]
    return rows, {
        "games": len(entries), "rows": len(rows), "matchups": dict(counts),
        "sources": [
            {"path": path, "scenario_seed": seed, "games": count}
            for (path, seed), count in sorted(sources.items())
        ],
    }


def expert_replay(source, configuration, seed):
    """Sample whole expert games while keeping validation families out of the fit."""
    directories = _data_directories(Path(source).resolve(), configuration)
    validation = {}
    for folder in directories:
        for entry in _archive_games(folder / "expert-validation.json"):
            validation.setdefault(entry[0], entry)
        if validation:
            break
    reserved_families = {identity[:2] for identity in validation}
    selected = set()
    rows = []
    details = {"seed": seed, "training": {}}
    rng = Random(seed)
    for scope, pattern, size, matchup in _TRAINING:
        eligible = {}
        for folder in directories:
            for path in sorted(folder.glob(pattern)):
                for identity, match, archive in _archive_games(path):
                    if (identity not in selected and identity[:2] not in reserved_families
                            and (matchup is None or (match["information"], match["opponent"]) == matchup)):
                        eligible.setdefault(identity, (identity, match, archive))
            if len(eligible) >= size:
                break
        sample = _balanced_sample(eligible.values(), size, rng)
        selected.update(identity for identity, _, _ in sample)
        sampled_rows, summary = _summarize(sample)
        rows.extend(sampled_rows)
        details["training"][scope] = {"requested_games": size, **summary}
    validation_rows, details["validation"] = _summarize(list(validation.values()))
    return rows, validation_rows, details
