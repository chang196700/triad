"""Seeded synthetic match families and rule-compatible setup requests."""

from itertools import product
from math import ceil, isqrt
from random import Random

RULES = (
    "all_open", "three_open", "same", "sudden_death", "plus", "random",
    "order", "chaos", "reverse", "fallen_ace", "ascension", "descension",
    "swap", "draft", "roulette",
)

RULE_PROFILES = ((), *((rule,) for rule in RULES),
                 ("three_open", "chaos", "swap"), ("same", "plus", "sudden_death"),
                 ("order", "reverse", "fallen_ace"), ("random", "swap", "ascension"),
                 ("draft", "three_open"), ("roulette", "swap"))


def card(rng):
    """The synthetic distribution includes weak, strong and asymmetric cards."""
    return [*(rng.randint(1, 10) for _ in range(4)), rng.choice((0, 0, 1, 2, 3, 4))]


def lineup(rng, size=5):
    return [card(rng) for _ in range(size)]


def draft_offers(rng):
    return {"offers": [[lineup(rng, size) for _ in range(3)] for size in (2, 2, 1)]}


def synthetic_request(seed, index, information="full"):
    rng = Random((seed << 32) + index)
    rules = RULE_PROFILES[index % len(RULE_PROFILES)]
    request = {
        "me": lineup(rng), "opponent": lineup(rng), "rules": list(rules),
        "first": "me" if (index // len(RULE_PROFILES)) % 2 == 0 else "opponent",
        "information": information,
    }
    # Select two uniform-strength synthetic hands periodically. They provide
    # opening labels for expensive chance and repeated-match rule combinations.
    if (index // len(RULE_PROFILES)) % 4 == 3:
        for side in ("me", "opponent"):
            request[side] = [[rng.randint(2, 9)] * 4 + [0]] * 5
    if "random" in rules or "roulette" in rules:
        request["pools"] = {
            "me": request["me"] + lineup(rng, 2),
            "opponent": request["opponent"] + lineup(rng, 2),
        }
    if "draft" in rules or "roulette" in rules:
        request["draft"] = {side: draft_offers(rng) for side in ("me", "opponent")}
    if "roulette" in rules:
        request["roulette"] = [
            {"rule": rule, "weight": weight}
            for rule, weight in (("plus", 3), ("reverse", 2), ("random", 1), ("draft", 1))
        ]
    return request


def training_prior(request, seed, count=6, revealed=(0, 0)):
    """A small common prior. The played match is sampled from this prior."""
    rng = Random(seed)
    widths = (max(1, isqrt(count)), ceil(count / max(1, isqrt(count))))
    banks = []
    for side, mask, width in zip(("me", "opponent"), revealed, widths):
        bank = []
        hidden = [slot for slot in range(5) if not mask & (1 << slot)]
        for i in range(width):
            deck = [list(cards) for cards in request[side]]
            for slot in rng.sample(hidden, min(len(hidden), 1 + (i % 2))):
                deck[slot] = card(rng)
            bank.append(deck)
        banks.append(bank)
    return [{"me": mine, "opponent": theirs} for mine, theirs in product(*banks)][:count]
