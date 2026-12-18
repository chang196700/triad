"""Build a paired opening distribution and rank submitted decks."""

from collections import Counter
from hashlib import sha256
from itertools import product
from math import isfinite, prod
from random import Random

SIDES = ("me", "opponent")
OUTCOMES = ("win", "draw", "loss")
EMPTY = (None,) * 5


def validate_card(value, field):
    if (not isinstance(value, (list, tuple)) or len(value) != 5
            or any(type(rank) is not int for rank in value)
            or any(not 1 <= rank <= 10 for rank in value[:4])
            or not 0 <= value[4] <= 65535):
        raise ValueError(f"{field}: expected [top, right, bottom, left, kind]")
    return tuple(value)


def validate_deck(value, field, partial=False):
    if not isinstance(value, (list, tuple)) or len(value) != 5:
        raise ValueError(f"{field}: expected five slots")
    return tuple(None if entry is None and partial else validate_card(entry, f"{field}[{i}]")
                 for i, entry in enumerate(value))


def combine(left, right):
    if any(a is not None and b is not None and a != b for a, b in zip(left, right)):
        return None
    return tuple(a if a is not None else b for a, b in zip(left, right))


def weighted_rows(raw, field, partial=False):
    if not isinstance(raw, list):
        raise ValueError(f"{field}: expected a list of candidates")
    rows = []
    for index, row in enumerate(raw):
        label = f"{field}[{index}]"
        if not isinstance(row, dict) or "cards" not in row:
            raise ValueError(f"{label}: expected cards and optional weight")
        weight = row.get("weight", 1)
        if type(weight) not in (float, int) or not isfinite(weight) or weight <= 0:
            raise ValueError(f"{label}.weight: expected a finite positive number")
        rows.append((validate_deck(row["cards"], f"{label}.cards", partial), float(weight)))
    if not isfinite(sum(weight for _, weight in rows)):
        raise ValueError(f"{field}: total weight must be finite")
    return rows


def draft_lineups(spec):
    offers = spec["offers"]
    locked = tuple(spec.get("choices", ()))
    if len(offers) != 3 or len(locked) > 3 or any(pick not in (1, 2, 3) for pick in locked):
        raise ValueError("draft: expected three groups and a valid locked prefix")
    for group, size in zip(offers, (2, 2, 1)):
        if len(group) != 3 or any(len(option) != size for option in group):
            raise ValueError("draft: each group needs three matching-sized options")
    for rest in product((1, 2, 3), repeat=3 - len(locked)):
        choices = locked + rest
        cards = [entry for group, pick in zip(offers, choices) for entry in group[pick - 1]]
        yield choices, validate_deck(cards, "draft")


def _pool_count(pool, known):
    remaining = list(pool)
    for entry in known:
        if entry is not None:
            try:
                remaining.remove(entry)
            except ValueError:
                return None
    return remaining


def _pool_decks(remaining, known):
    """Enumerate without replacement, weighting duplicate physical copies."""
    missing = [i for i, value in enumerate(known) if value is None]
    counts = Counter(remaining)
    deck = list(known)

    def visit(depth, mass):
        if depth == len(missing):
            yield tuple(deck), mass
            return
        for entry in counts:
            if counts[entry]:
                count = counts[entry]
                counts[entry] -= 1
                deck[missing[depth]] = entry
                yield from visit(depth + 1, mass * count / (len(remaining) - depth))
                counts[entry] += 1

    yield from visit(0, 1.0)


def _prior(request, include_setup):
    priors = request.get("priors") or {}
    if "opponent" in priors:
        return priors["opponent"]
    if include_setup and "random" in request.get("rules", ()):
        pool = (request.get("pools") or {}).get("opponent")
        if pool is None:
            raise ValueError("pools.opponent: random requires an opponent card pool")
        return {"source": "pool", "cards": pool}
    if include_setup and "draft" in request.get("rules", ()):
        offers = (request.get("draft") or {}).get("opponent")
        if offers is None:
            raise ValueError("draft.opponent: draft requires opponent offers")
        return {
            "source": "candidates",
            "decks": [{"cards": deck} for _, deck in draft_lineups(offers)],
        }
    return {"source": "random"}


def opponent_distribution(request, samples, seed, exact_limit=128, include_setup=True):
    """Return (weighted complete lineups, metadata), independent of the first side."""
    if type(samples) is not int or samples < 1:
        raise ValueError("samples must be positive")
    explicit = request.get("opponent")
    known = request.get("known_opponent")
    known = validate_deck(EMPTY if known is None else known, "known_opponent", partial=True)
    supplied = request.get("opponent_candidates")
    candidates = weighted_rows([] if supplied is None else supplied, "opponent_candidates", True)
    if explicit is not None:
        if candidates or any(card is not None for card in known):
            raise ValueError("opponent: provide a complete deck or partial constraints and candidates")
        return [(validate_deck(explicit, "opponent"), 1.0)], {
            "source": "complete", "approximate": False, "samples": 1,
        }

    prior = _prior(request, include_setup)
    source = prior.get("source")
    if source not in {"candidates", "pool", "random"}:
        raise ValueError("priors.opponent.source: expected candidates, pool or random")
    prior_decks = weighted_rows(prior.get("decks", []), "priors.opponent.decks") if source == "candidates" else []
    pool = [validate_card(entry, "priors.opponent.cards") for entry in prior.get("cards", [])] if source == "pool" else []
    components = []
    for row, weight in (candidates or [(EMPTY, 1.0)]):
        constraints = combine(known, row)
        if constraints is None:
            continue
        missing = constraints.count(None)
        if source == "candidates":
            eligible = [(deck, mass) for deck, mass in prior_decks if combine(deck, constraints) is not None]
            if eligible:
                mass_sum = sum(mass for _, mass in eligible)
                components.append((weight, len(eligible), eligible, mass_sum, constraints))
        elif source == "pool":
            remaining = _pool_count(pool, constraints)
            if remaining is not None and len(remaining) >= missing:
                size = prod(range(len(remaining) - missing + 1, len(remaining) + 1))
                components.append((weight, size, remaining, 1.0, constraints))
        else:
            components.append((weight, 10 ** (4 * missing), [], 1.0, constraints))
    if not components:
        raise ValueError("known_opponent: no opponent deck matches the supplied constraints and prior")
    if not isfinite(sum(row[0] for row in components)):
        raise ValueError("opponent_candidates: total weight must be finite")

    count = sum(row[1] for row in components)
    rng = Random(seed)
    total_weight = sum(row[0] for row in components)
    combined = Counter()
    if count <= exact_limit:
        for weight, _, support, mass_sum, constraints in components:
            if source == "candidates":
                outcomes = ((deck, mass / mass_sum) for deck, mass in support)
            elif source == "pool":
                outcomes = _pool_decks(support, constraints)
            else:
                outcomes = [(constraints, 1.0)]
            for deck, probability in outcomes:
                combined[deck] += probability * weight / total_weight
    else:
        for _, _, support, _, constraints in rng.choices(
            components, weights=[row[0] for row in components], k=samples
        ):
            if source == "candidates":
                deck = rng.choices(support, weights=[mass for _, mass in support])[0][0]
            elif source == "pool":
                drawn = iter(rng.sample(support, constraints.count(None)))
                deck = tuple(value if value is not None else next(drawn) for value in constraints)
            else:
                deck = tuple(value if value is not None else (
                    *(rng.randint(1, 10) for _ in range(4)), 0
                ) for value in constraints)
            combined[deck] += 1.0 / samples
    return list(combined.items()), {
        "source": "opponent_candidates+" + source if candidates else source,
        "approximate": count > exact_limit,
        "samples": samples if count > exact_limit else len(combined),
    }


def child_seed(seed, index):
    return int.from_bytes(sha256(f"{seed}/{index}".encode()).digest()[:8], "little")


def _opening_requests(request, own, opponent, first):
    parsed = {**request, "first": first, "policy": "random", "me": own,
              "opponent": opponent, "information": "full"}
    parsed.pop("known_opponent", None)
    parsed.pop("priors", None)
    return parsed


def _regular_openings(request, own, draft_me, samples, seed):
    """Pair both starting roles on a common weighted setup distribution."""
    from . import _native
    from .runtime import game_from_request, request_json

    configured = request.get("rules", ())
    variable_rule = "roulette" in configured
    complex_setup = (variable_rule or "random" in configured or "swap" in configured
                     or "three_open" in configured or any(
                         a in configured and b in configured for a, b in (
                             ("all_open", "three_open"), ("order", "chaos"),
                             ("ascension", "descension"), ("random", "draft"),
                         )
                     ))
    rows = []
    sources = set()
    need_setup_override = variable_rule or bool({"random", "draft"}.intersection(configured))
    random_draft_conflict = {"random", "draft"}.issubset(configured)
    default_roulette_setup = ("pools" in request or "draft" in request) and not request.get("roulette")
    roulette_changes_source = variable_rule and request.get("opponent") is None and (
        default_roulette_setup or any(row.get("rule") in ("random", "draft") for row in request.get("roulette", ()))
    )
    if not roulette_changes_source and not random_draft_conflict:
        distribution, info = opponent_distribution(request, samples, seed)
        sources.add(info["source"])
        limit = max(1, 256 // len(distribution))
        finite = True
        for i, (opponent, weight) in enumerate(distribution):
            branch_seed = child_seed(seed, i)
            pair = []
            for first in SIDES:
                parsed = _opening_requests(request, own, opponent, first)
                override = opponent if need_setup_override else None
                if complex_setup:
                    states = _native.enumerate_starts(request_json(parsed), limit, branch_seed,
                                                     draft_me, None, override)
                else:
                    states = [(game_from_request(parsed, branch_seed, draft_me,
                                                 resolved_opponent=override), 1.0)]
                if states is None:
                    finite = False
                    break
                pair.append(states)
            if not finite:
                break
            for (when_first, chance), (when_second, other_chance) in zip(*pair, strict=True):
                if abs(chance - other_chance) > 1e-12:
                    raise RuntimeError("opening chance probabilities differ by starter")
                rows.append(((when_first, when_second), weight * chance))
        if finite:
            return rows, {"prior_sources": sorted(sources), "approximate": info["approximate"],
                          "samples": info["samples"] if info["approximate"] else len(rows)}

    # Reuse each seed for both roles and resolve the active Roulette rules
    # before deciding which setup-specific opponent distribution to use.
    rows.clear()
    rng = Random(seed)
    cached = {}
    placeholder = own
    for i in range(samples):
        branch_seed = child_seed(seed, i)
        effective = tuple(configured)
        if variable_rule or ({"random", "draft"}.issubset(configured)):
            prototype = _opening_requests(request, own, placeholder, "me")
            effective = tuple(game_from_request(prototype, branch_seed, draft_me)
                              .observe(0, full=True)["rules"])
        if effective not in cached:
            cached[effective] = opponent_distribution(
                {**request, "rules": effective}, samples, child_seed(seed, len(cached))
            )
        distribution, info = cached[effective]
        sources.add(info["source"])
        opponent = rng.choices(distribution, weights=[mass for _, mass in distribution])[0][0]
        pair = []
        for first in SIDES:
            parsed = _opening_requests(request, own, opponent, first)
            pair.append(game_from_request(
                parsed, branch_seed, draft_me,
                resolved_opponent=opponent if {"draft", "random"}.intersection(effective) else None,
            ))
        rows.append((pair, 1.0 / samples))
    return rows, {"prior_sources": sorted(sources), "approximate": True, "samples": samples}


def rank_decks(request, evaluate, *, samples=64, seed=0):
    """Evaluate each own lineup with both starting roles from its own perspective.

    evaluate receives complete opening-feature rows and returns W/D/L probabilities.
    """
    from .runtime import opening_features

    mode = request.get("information", "observed")
    if mode not in ("full", "observed"):
        raise ValueError("information: expected full or observed")
    if request.get("phase", "pregame") != "pregame":
        raise ValueError("phase: deck ranking needs a pregame request")
    configured = request.get("rules", ())
    draft = request.get("draft", {}).get("me") if "draft" in configured else None
    if draft is not None:
        candidates = [(str(index + 1), deck, choices)
                      for index, (choices, deck) in enumerate(draft_lineups(draft))]
    elif "me_candidates" in request:
        candidates = [(str(item.get("id", index + 1)), validate_deck(item["cards"], "me_candidates"), None)
                      for index, item in enumerate(request["me_candidates"])]
    elif request.get("me") is not None:
        candidates = [("1", validate_deck(request["me"], "me"), None)]
    else:
        raise ValueError("me: provide a five-card deck or me_candidates")
    if not candidates or len({row[0] for row in candidates}) != len(candidates):
        raise ValueError("me_candidates: provide at least one candidate with unique ids")

    result = []
    for identifier, own, choices in candidates:
        branches, details = _regular_openings(request, own, choices, samples, seed)
        features = [opening_features(game, mode) for games, _ in branches for game in games]
        if mode == "observed":
            groups = {}
            for row, (game, mass) in zip(
                features, ((game, mass) for pair, mass in branches for game in pair), strict=True
            ):
                obs = game.observe(full=True)
                if "all_open" in obs["rules"]:
                    row["information"] = "full"
                    continue
                public_cards = tuple(
                    tuple(tuple(card) if mask & (1 << slot) else None for slot, card in enumerate(hand))
                    for hand, mask in zip(obs["hands"], obs["revealed"])
                )
                key = (row["first"], tuple(row["rules"]), public_cards)
                groups.setdefault(key, []).append((row, mass))
            for entries in groups.values():
                beliefs = [(mass, [row["own"], row["opponent"]], None) for row, mass in entries]
                for row, _ in entries:
                    row["beliefs"] = beliefs
        predictions = evaluate(features)
        if len(predictions) != len(features):
            raise ValueError("unexpected model batch size")
        totals = [[0.0] * 3 for _ in range(2)]
        for i, (_, mass) in enumerate(branches):
            for side, total in enumerate(totals):
                for outcome in range(3):
                    total[outcome] += mass * float(predictions[i * 2 + side][outcome])
        row = {"id": identifier, "cards": own,
               "going_first": dict(zip(OUTCOMES, totals[0])),
               "going_second": dict(zip(OUTCOMES, totals[1])), "distribution": details}
        if choices is not None:
            row["draft_choices"] = choices
        result.append(row)

    rankings = {role: [row["id"] for row in sorted(
        result, key=lambda row: -(row[role]["win"] + 0.5 * row[role]["draw"])
    )] for role in ("going_first", "going_second")}
    response = {"candidates": result, "ranking": rankings, "information": mode}
    if draft is not None:
        group = len(draft.get("choices", ()))
        if group < 3:
            by_id = {row["id"]: row for row in result}
            response["draft"] = {
                "group": group + 1,
                "recommended_option": {
                    role: by_id[ids[0]]["draft_choices"][group] for role, ids in rankings.items()
                },
            }
    return response
