"""Generate exact opening labels for decks compared against a common opponent."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from random import Random

from .decks import child_seed, draft_lineups
from .runtime import game_from_request, opening_features
from .scenarios import card, draft_offers, lineup


DECK_TRAINING_PROFILES = (
    ("order",), (), ("order", "same"), ("order", "plus"),
    ("order", "reverse"), ("same",), ("order", "fallen_ace"),
    ("order", "ascension"), ("order", "descension"), ("plus",),
    ("order", "reverse", "fallen_ace"), ("order", "same", "plus"),
    ("order", "plus", "ascension"), ("reverse",), ("order", "same", "descension"),
    ("order", "all_open"), ("chaos",), ("ascension",), ("chaos", "reverse"),
    ("order", "random"), ("order", "swap"), ("order", "draft", "three_open"),
    ("order", "roulette"), ("random",), ("swap",), ("draft",), ("roulette",),
    ("order", "sudden_death"),
)


def _freeze_deck(deck):
    return tuple(tuple(card) for card in deck)


def _rank_shift(card, amount):
    return tuple(max(1, min(10, rank + amount)) for rank in card[:4]) + (card[4],)


def _rotate(card, amount):
    ranks = card[:4]
    return ranks[amount:] + ranks[:amount] + (card[4],)


def _variant_decks(base, rng, *, pinned, repeated):
    strength = rng.choice((1, 2))
    yield base
    for shift in (strength, -strength):
        yield tuple(value if i in pinned else _rank_shift(value, shift) for i, value in enumerate(base))
    free = [index for index in range(5) if index not in pinned]
    shuffled = rng.sample([base[index] for index in free], len(free))
    reordered = list(base)
    for index, value in zip(free, shuffled, strict=True):
        reordered[index] = value
    rotated = list(base)
    for index in rng.sample(free, 2):
        rotated[index] = _rotate(base[index], rng.choice((1, 2, 3)))
    alternatives = (tuple(reordered), tuple(rotated))
    yield from alternatives[::rng.choice((-1, 1))] if not repeated else alternatives[:1]
    while True:
        candidate = list(base)
        if repeated:
            prototype = _rotate(_rank_shift(base[0], rng.randint(-3, 3)), rng.randrange(4))
            if prototype == base[0]:
                prototype = tuple(card(rng))
            candidate = [prototype] * 5
        else:
            changed = rng.sample(free, rng.choice((1, 2)))
            for index in changed:
                original = candidate[index]
                candidate[index] = rng.choice((
                    _rotate(original, rng.choice((1, 2, 3))),
                    _rank_shift(original, rng.choice((-3, -2, 2, 3))),
                    tuple(card(rng)),
                ))
        yield tuple(candidate)


def _unique_candidates(deals, count, ordered):
    selected = {}
    for deal in deals:
        key = deal if ordered else tuple(sorted(deal))
        selected.setdefault(key, deal)
        if len(selected) == count:
            break
    return tuple(selected.values())


def _draft_candidates(base, spec, rng):
    available = list(dict.fromkeys(deck for _, deck in draft_lineups(spec) if deck != base))
    rng.shuffle(available)
    available.sort(key=lambda deck: sum(sum(cards[:4]) for cards in deck))
    yield base
    while available:
        # Alternate among strong and weak legal selections from the same offers.
        yield available.pop()
        if available:
            yield available.pop(0)


def _family_decks(seed, family, candidates):
    rules = DECK_TRAINING_PROFILES[family % len(DECK_TRAINING_PROFILES)]
    family_seed = child_seed(seed, family)
    rng = Random(family_seed)
    repeated = "chaos" in rules or "sudden_death" in rules
    if repeated:
        mine, opponent = ([card(rng)] * 5 for _ in range(2))
    else:
        mine, opponent = (lineup(rng) for _ in range(2))
    request = {"me": mine, "opponent": opponent, "rules": rules,
               "information": "full", "first": "me"}
    if "random" in rules:
        request["pools"] = {"me": mine + lineup(rng, 5), "opponent": opponent + lineup(rng, 5)}
    if "draft" in rules:
        request["draft"] = {side: draft_offers(rng) for side in ("me", "opponent")}
    if "roulette" in rules:
        request["roulette"] = [{"rule": rule, "weight": 1}
                               for rule in ("same", "plus", "reverse", "ascension", "descension")]

    resolved = game_from_request(request, family_seed).observe(full=True)
    active_rules = resolved["rules"]
    base, opponent = map(_freeze_deck, resolved["hands"])
    if "draft" in active_rules:
        deals = _draft_candidates(base, request["draft"]["me"], rng)
    elif "random" in active_rules:
        def randomized_pool():
            yield base
            while True:
                yield _freeze_deck(rng.sample(request["pools"]["me"], 5))

        deals = randomized_pool()
    else:
        pinned = {index for index in range(5) if resolved["revealed"][0] & (1 << index)} if "swap" in rules else set()
        deals = _variant_decks(base, rng, pinned=pinned, repeated=repeated)
    own_candidates = _unique_candidates(deals, candidates, ordered="order" in active_rules)
    revealed = {side: [slot + 1 for slot in range(5) if bits & (1 << slot)]
                for side, bits in zip(("me", "opponent"), resolved["revealed"], strict=True)}
    return ("+".join(rules) or "standard", active_rules, opponent, own_candidates, revealed, family_seed)


def _exact_wdls(games, node_limit, cache_limit):
    from . import _native

    if exact_outcomes := getattr(_native, "exact_outcomes", None):
        return exact_outcomes(games, node_limit=node_limit, cache_limit=cache_limit), "exact_outcomes"
    labels = _native.exact_batch(games, node_limit=node_limit, cache_limit=cache_limit)
    return [None if label is None else label["wdl"] for label in labels], "exact_batch"


def exact_deck_group(index, *, seed, candidates, node_limit, cache_limit):
    """Solve distinct candidate lineups against one fixed opening context."""
    family, seat = divmod(index, 2)
    first = seat == 0
    profile, rules, opponent, own_candidates, revealed, family_seed = _family_decks(seed, family, candidates)
    request = {"phase": "position", "information": "full", "rules": rules, "opponent": opponent,
               "first": "me" if first else "opponent", "revealed": revealed}
    games = [game_from_request({**request, "me": own}, family_seed) for own in own_candidates]
    solver_games = games
    equivalence = None
    if "chaos" in rules:
        identical_hands = all(len(set(deck)) == 1 for deck in (opponent, *own_candidates))
        if identical_hands and "sudden_death" not in rules:
            # Forcing a slot among identical cards changes only their slot names.
            # There is no rematch to put different cards into the same hand.
            simpler = {**request, "rules": [rule for rule in rules if rule != "chaos"]}
            solver_games = [game_from_request({**simpler, "me": own}, family_seed) for own in own_candidates]
            equivalence = "chaos_identical_cards"
        else:
            node_limit = min(node_limit, 250_000)
    labels, solver = _exact_wdls(solver_games, node_limit, cache_limit)
    rows = []
    for candidate, (game, label) in enumerate(zip(games, labels, strict=True)):
        if label is None:
            continue
        row = opening_features(game, "full")
        outcome = list(label) if first else list(reversed(label))
        rows.append({**row, "wdl": outcome, "candidate": candidate})
    return {
        "index": index, "family": family, "seed": seed, "profile": profile,
        "rules": rules, "first": first, "opponent": opponent, "rows": rows,
        "attempted": len(games), "exact": len(rows), "skipped": len(games) - len(rows),
        "candidate_shortfall": candidates - len(games), "solver": solver, "node_limit": node_limit,
        "exact_equivalence": equivalence,
    }


def iter_exact_deck_groups(
    *, seed: int, groups: int, candidates: int = 4, node_limit: int = 200_000,
    cache_limit: int = 65_536, workers: int = 1, start: int = 0,
):
    """Yield all attempted groups in index order, including incomplete groups."""
    if seed < 0 or start < 0 or groups < 1 or workers < 1:
        raise ValueError("seed and start must be nonnegative, and groups and workers must be positive")
    if candidates < 2 or node_limit < 1 or cache_limit < 0:
        raise ValueError("need at least two candidates, a positive node limit and a nonnegative cache limit")
    solve = partial(exact_deck_group, seed=seed, candidates=candidates, node_limit=node_limit, cache_limit=cache_limit)
    indices = range(start, start + groups)
    if workers == 1:
        yield from map(solve, indices)
        return
    with ThreadPoolExecutor(max_workers=min(workers, groups)) as pool:
        yield from pool.map(solve, indices)


def collect_exact_deck_groups(**options):
    """Return labeled groups and coverage by profile and starting role."""
    labeled = []
    coverage = Counter()
    for group in iter_exact_deck_groups(**options):
        role = "going_first" if group["first"] else "going_second"
        for scope in ("overall", f"{group['profile']}/{role}"):
            coverage[f"{scope}/groups"] += 1
            for key in ("attempted", "exact", "skipped", "candidate_shortfall"):
                coverage[f"{scope}/{key}"] += group[key]
            coverage[f"{scope}/rankable_groups"] += group["exact"] >= 2
            scores = {row["wdl"][0] + 0.5 * row["wdl"][1] for row in group["rows"]}
            coverage[f"{scope}/non_tied_groups"] += len(scores) >= 2
        if group["rows"]:
            labeled.append(group)
    return {"groups": labeled, "coverage": dict(coverage)}
