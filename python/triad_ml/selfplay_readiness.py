"""Paired checks for self-play promotion and independent readiness."""

from collections import Counter, defaultdict
from collections.abc import Mapping
from math import isfinite

import numpy as np


OVERALL = "overall"
OBSERVED_GROUPS = ("observed", "historical/observed")
_GROUPS = (OVERALL, *OBSERVED_GROUPS)
_OUTCOMES = ("win", "draw", "loss")
_PAIR_KEYS = ("index", "family", "seat", "information", "opponent")


def _paired_families(report, before, after):
    families = {scope: defaultdict(lambda: [0, 0]) for scope in _GROUPS}
    results = {scope: {"before": dict.fromkeys(_OUTCOMES, 0), "after": dict.fromkeys(_OUTCOMES, 0),
                       "wins_gained": 0, "wins_lost": 0} for scope in _GROUPS}
    reference = report["candidates"][before]["matches"]
    challenger = report["candidates"][after]["matches"]
    if len(reference) != len(challenger) or len(reference) != report["games"]:
        raise ValueError("evaluation must contain all paired games for both checkpoints")

    seen = set()
    for former, latter in zip(reference, challenger, strict=True):
        if any(former[key] != latter[key] for key in _PAIR_KEYS):
            raise ValueError("evaluation games must match by scenario, seat, information and opponent")
        identity = former["family"], former["seat"]
        if identity in seen:
            raise ValueError("evaluation contains a duplicated family-seat pair")
        seen.add(identity)
        old_outcome, new_outcome = former["outcome"], latter["outcome"]
        if old_outcome not in _OUTCOMES or new_outcome not in _OUTCOMES:
            raise ValueError("evaluation outcome must be win, draw or loss")

        delta = int(new_outcome == "win") - int(old_outcome == "win")
        scopes = [OVERALL]
        if former["information"] == "observed":
            scopes.append("observed")
            if former["opponent"] == "historical":
                scopes.append("historical/observed")
        for scope in scopes:
            family = families[scope][former["family"]]
            family[0] += delta
            family[1] += 1
            totals = results[scope]
            totals["before"][old_outcome] += 1
            totals["after"][new_outcome] += 1
            totals["wins_gained"] += delta > 0
            totals["wins_lost"] += delta < 0

    return families, results


def _family_sign_flip(families):
    """Exact one-sided test of positive paired wins under family exchangeability."""
    deltas = families[:, 0]
    observed = int(deltas.sum())
    mass = {0: 1}
    for delta in map(int, deltas[deltas != 0]):
        flipped = Counter()
        for total, count in mass.items():
            flipped[total + delta] += count
            flipped[total - delta] += count
        mass = flipped
    return sum(count for total, count in mass.items() if total >= observed) / sum(mass.values())


def _bootstrap_bounds(pools, significance, samples, seed):
    """Resample all seats in each family together, within each scenario seed."""
    if sum(len(pool) for pool in pools) < 2:
        return None, None
    rng = np.random.default_rng(seed)
    estimates = np.empty(samples)
    for start in range(0, samples, 128):
        stop = min(samples, start + 128)
        totals = np.zeros((stop - start, 2), dtype=np.int64)
        for pool in pools:
            size = len(pool)
            selected = rng.integers(size, size=(stop - start, size))
            totals += pool[selected].sum(axis=1)
        estimates[start:stop] = totals[:, 0] / totals[:, 1]
    lower, upper = np.quantile(estimates, (significance, 1 - significance))
    return float(lower), float(upper)


def _paired_summary(reports, before, after, significance, samples):
    paired = [_paired_families(report, before, after) for report in reports]
    summaries = {}
    for index, scope in enumerate(_GROUPS):
        pools = [np.array(list(families[scope].values()), dtype=np.int64)
                 for families, _ in paired if families[scope]]
        games = sum(int(pool[:, 1].sum()) for pool in pools)
        net_wins = sum(int(pool[:, 0].sum()) for pool in pools)
        lower, upper = _bootstrap_bounds(pools, significance, samples, seed=index)
        summaries[scope] = {
            "games": games,
            "families": sum(len(pool) for pool in pools),
            "wins_gained": sum(totals[scope]["wins_gained"] for _, totals in paired),
            "wins_lost": sum(totals[scope]["wins_lost"] for _, totals in paired),
            "net_wins": net_wins,
            "win_rate_delta": net_wins / games if games else None,
            "lower_bound": lower,
            "upper_bound": upper,
            "p_value_one_sided": _family_sign_flip(np.concatenate(pools)) if games else None,
            **{name: {outcome: sum(totals[scope][name][outcome] for _, totals in paired)
                      for outcome in _OUTCOMES} for name in ("before", "after")},
        }
    return summaries


def _positive_evidence(summary, significance):
    probability = summary["p_value_one_sided"]
    return summary["net_wins"] > 0 and probability is not None and probability <= significance


def _at_least(value, threshold):
    return value is not None and value >= threshold


def _settings(margin, significance, samples):
    if not isfinite(margin) or not 0 <= margin <= 1:
        raise ValueError("non-inferiority margin must be between zero and one")
    if not isfinite(significance) or not 0 < significance < 0.5 or type(samples) is not int or samples < 1:
        raise ValueError("confidence settings require significance in (0, 0.5) and a positive resample count")
    return {
        "margin": margin,
        "significance": significance,
        "bootstrap_samples": samples,
        "bootstrap_base_seed": 0,
        "methods": {"superiority": "paired_family_sign_flip", "bounds": "paired_family_percentile_bootstrap"},
    }


def assess_promotion(report, *, source="source", champion="champion", challenger="challenger",
                     margin=0.02, significance=0.05, bootstrap_samples=4000):
    """Check a development promotion while protecting the original starting checkpoint."""
    settings = _settings(margin, significance, bootstrap_samples)
    current = _paired_summary([report], champion, challenger, significance, bootstrap_samples)
    initial = current if source == champion else _paired_summary(
        [report], source, challenger, significance, bootstrap_samples,
    )
    tests = {
        "more_wins_versus_champion": _positive_evidence(current[OVERALL], significance),
        "starting_checkpoint_win_floor": _at_least(initial[OVERALL]["win_rate_delta"], 0),
    }
    for scope in OBSERVED_GROUPS:
        tests[f"{scope}_floor_versus_champion"] = _at_least(current[scope]["win_rate_delta"], -margin)
        tests[f"{scope}_floor_versus_source"] = _at_least(initial[scope]["win_rate_delta"], -margin)
    return {
        **settings,
        "stage": "development",
        "promoted": all(tests.values()),
        "source_candidate": source,
        "seeds": [report["seed"]],
        "tests": tests,
        "comparisons": {"versus_champion": current, "versus_source": initial},
    }


def assess_readiness(reports, *, source="source", candidate="trained", development_seeds=(),
                     margin=0.02, significance=0.05, bootstrap_samples=10000):
    """Require fresh paired superiority overall and subgroup non-inferiority to the source."""
    settings = _settings(margin, significance, bootstrap_samples)
    reports = [reports] if isinstance(reports, Mapping) else list(reports)
    if not reports:
        raise ValueError("readiness needs at least one paired evaluation report")
    reports.sort(key=lambda report: report["seed"])
    seeds = [report["seed"] for report in reports]
    if len(set(seeds)) != len(seeds):
        raise ValueError("readiness reports must use distinct scenario seeds")

    first = reports[0]
    for report in reports[1:]:
        if any(report[key] != first[key] for key in ("alpha", "historical_sha256", "opponent_budgets", "learner_policy")):
            raise ValueError("readiness reports must use the same risk weight, learner policy and frozen opponents")
        if any(report["candidates"][name]["checkpoint_sha256"] !=
               first["candidates"][name]["checkpoint_sha256"] for name in (source, candidate)):
            raise ValueError("readiness reports must compare the same fixed source and candidate checkpoints")

    results = _paired_summary(reports, source, candidate, significance, bootstrap_samples)
    overlap = sorted(set(seeds).intersection(development_seeds))
    overall_lower = results[OVERALL]["lower_bound"]
    tests = {
        "fresh_evaluation_seeds": not overlap,
        "more_wins_versus_source": _positive_evidence(results[OVERALL], significance)
        and overall_lower is not None and overall_lower > 0,
    }
    for scope in OBSERVED_GROUPS:
        tests[f"{scope}_noninferior_to_source"] = _at_least(results[scope]["lower_bound"], -margin)
    return {
        **settings,
        "stage": "readiness",
        "ready": all(tests.values()),
        "source_candidate": source,
        "trained_candidate": candidate,
        "seeds": seeds,
        "reused_seeds": overlap,
        "tests": tests,
        "comparisons": {"versus_source": results},
    }
