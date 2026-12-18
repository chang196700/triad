"""Versioned feature encoders shared by training and ONNX inference."""

from collections.abc import Sequence
from math import isfinite
from typing import TypedDict

import numpy as np
import torch

SCHEMA_VERSION = 1
HAND_SIZE = 5
BOARD_SIZE = 9
ACTION_COUNT = HAND_SIZE * BOARD_SIZE
RULES = (
    "all_open",
    "three_open",
    "same",
    "sudden_death",
    "plus",
    "random",
    "order",
    "chaos",
    "reverse",
    "fallen_ace",
    "ascension",
    "descension",
    "swap",
    "draft",
    "roulette",
)
RULE_INDEX = {rule: i for i, rule in enumerate(RULES)}

type Card = Sequence[int]
type Deck = Sequence[Card | None]
type World = tuple[float, Sequence[Deck], int | None]
type Belief = Sequence[World]


class PlacedCard(TypedDict):
    card: Card
    owner: int


class Observation(TypedDict):
    board: Sequence[PlacedCard | None]
    hands: Sequence[Deck]
    remaining: Sequence[int]
    revealed: Sequence[int]
    rules: Sequence[str]
    first: int
    turn: int
    round: int
    forced: int | None
    viewer: int


RANK_VALUES = 10
RANK_SIZE = 4 * RANK_VALUES
CARD_SIZE = 2 + RANK_SIZE
POSITION_CARDS = BOARD_SIZE + 2 * HAND_SIZE
TYPE_PAIRS = np.triu_indices(POSITION_CARDS, 1)
FORCED_SIZE = HAND_SIZE + 1
ROUND_SIZE = 6
MAX_BELIEF_WORLDS = 32
WORLD_SIZE = 1 + 2 * HAND_SIZE * 5 + FORCED_SIZE
BELIEF_SIZE = 1 + MAX_BELIEF_WORLDS * WORLD_SIZE
POSITION_SIZE = (
    POSITION_CARDS * CARD_SIZE
    + 2 * BOARD_SIZE
    + 4 * HAND_SIZE
    + len(TYPE_PAIRS[0])
    + len(RULES)
    + 2
    + ROUND_SIZE
    + FORCED_SIZE
    + BELIEF_SIZE
)
DECK_CARD_SIZE = CARD_SIZE + 2 + HAND_SIZE
DECK_CONTEXT_SIZE = len(RULES) + 2 + BELIEF_SIZE


def _fill_card(target: np.ndarray, card: Card | None) -> None:
    if card is None:
        return
    target[0] = 1
    target[1] = card[4] != 0
    for direction, rank in enumerate(card[:4]):
        if not 1 <= rank <= RANK_VALUES:
            raise ValueError(f"card rank must be in 1..{RANK_VALUES}, received {rank}")
        target[2 + direction * RANK_VALUES + rank - 1] = 1


def _fill_rules(target: np.ndarray, rules: Sequence[str]) -> None:
    for rule in rules:
        target[RULE_INDEX[rule]] = 1


def _fill_belief(
    target: np.ndarray,
    belief: Belief | None,
    viewer: int,
    visible_cards: Sequence[Card | None],
) -> None:
    if belief is None or len(belief) == 0:
        return

    visible_types: dict[int, int] = {0: 0}
    for card in visible_cards:
        if card is not None:
            visible_types.setdefault(card[4], len(visible_types))

    weights: dict[tuple[int, ...], float] = {}
    for weight, decks, forced in belief:
        if not isfinite(weight) or weight < 0:
            raise ValueError("public belief weights must be finite and nonnegative")
        if weight == 0:
            continue
        kinds = visible_types.copy()
        candidate = []
        for seat in (viewer, 1 - viewer):
            for card in decks[seat]:
                if card is None:
                    raise ValueError("public belief candidates need complete hands")
                candidate.extend(card[:4])
                candidate.append(kinds.setdefault(card[4], len(kinds)))
        candidate.append(HAND_SIZE if forced is None else forced)
        signature = tuple(candidate)
        weights[signature] = weights.get(signature, 0) + weight

    if not weights:
        raise ValueError("public belief needs positive total weight")

    ordered = sorted(weights.items(), key=lambda world: (-world[1], world[0]))
    total = sum(weights.values())
    target[0] = sum(weight for _, weight in ordered[MAX_BELIEF_WORLDS:]) / total
    worlds = target[1:].reshape(MAX_BELIEF_WORLDS, WORLD_SIZE)
    for row, (candidate, weight) in zip(worlds, ordered):
        row[0] = weight / total
        cards = np.asarray(candidate[:-1]).reshape(2 * HAND_SIZE, 5)
        encoded = row[1 : 1 + cards.size].reshape(cards.shape)
        encoded[:, :4] = cards[:, :4] / RANK_VALUES
        encoded[:, 4] = cards[:, 4] / (POSITION_CARDS + 2 * HAND_SIZE)
        row[1 + cards.size + candidate[-1]] = 1


def encode_positions(
    observations: Sequence[Observation],
    beliefs: Sequence[Belief | None] | None = None,
) -> torch.Tensor:
    """Encode from each observation's viewer, preserving both seat and hand-slot semantics."""
    if beliefs is not None and len(beliefs) != len(observations):
        raise ValueError("each observation needs one belief entry")

    matrix = np.zeros((len(observations), POSITION_SIZE), dtype=np.float32)
    for index, (row, observation) in enumerate(zip(matrix, observations, strict=True)):
        viewer = observation["viewer"]
        seats = (viewer, 1 - viewer)
        board = observation["board"]
        cards = [None if cell is None else cell["card"] for cell in board]
        cards.extend(observation["hands"][seat][slot] for seat in seats for slot in range(HAND_SIZE))
        card_features_size = POSITION_CARDS * CARD_SIZE
        for token, card in zip(row[:card_features_size].reshape(POSITION_CARDS, CARD_SIZE), cards, strict=True):
            _fill_card(token, card)

        start = card_features_size
        owners = row[start : start + 2 * BOARD_SIZE].reshape(BOARD_SIZE, 2)
        for cell, placed in enumerate(board):
            if placed is not None:
                owners[cell, int(placed["owner"] != viewer)] = 1

        start += 2 * BOARD_SIZE
        for key in ("remaining", "revealed"):
            for seat in seats:
                mask = observation[key][seat]
                row[start : start + HAND_SIZE] = [(mask >> slot) & 1 for slot in range(HAND_SIZE)]
                start += HAND_SIZE

        kinds = np.asarray([0 if card is None else card[4] for card in cards])
        left, right = TYPE_PAIRS
        row[start : start + len(left)] = (kinds[left] != 0) & (kinds[left] == kinds[right])
        start += len(left)
        _fill_rules(row[start : start + len(RULES)], observation["rules"])
        start += len(RULES)
        row[start] = observation["first"] == viewer
        row[start + 1] = observation["turn"] == viewer
        start += 2
        row[start + observation["round"]] = 1
        start += ROUND_SIZE
        forced = observation["forced"]
        row[start + (HAND_SIZE if forced is None else forced)] = 1
        start += FORCED_SIZE
        _fill_belief(row[start:], None if beliefs is None else beliefs[index], viewer, cards)

    return torch.from_numpy(matrix)


def _deck_type_groups(decks: tuple[Deck, Deck], ordered: bool) -> dict[int, int]:
    groups: dict[int, list[tuple[int, ...]]] = {}
    for seat, deck in enumerate(decks):
        for slot, card in enumerate(deck):
            if card is not None and card[4] != 0:
                groups.setdefault(card[4], []).append((seat, slot if ordered else 0, *card[:4]))
    return {kind: index for index, kind in enumerate(sorted(groups, key=lambda kind: sorted(groups[kind])), 1)}


def _fill_deck(target: np.ndarray, deck: Deck, other: Deck, ordered: bool, groups: dict[int, int]) -> None:
    for slot, (features, card) in enumerate(zip(target, deck, strict=True)):
        _fill_card(features, card)
        if card is None:
            continue
        kind = card[4]
        if kind:
            # Canonical groups distinguish card-type membership independently of raw type IDs.
            features[1] = groups[kind] / (2 * HAND_SIZE)
            features[CARD_SIZE] = sum(c is not None and c[4] == kind for c in deck) / HAND_SIZE
            features[CARD_SIZE + 1] = sum(c is not None and c[4] == kind for c in other) / HAND_SIZE
        if ordered:
            features[CARD_SIZE + 2 + slot] = 1


def encode_decks(
    decks: Sequence[Deck],
    opponents: Sequence[Deck | None],
    rules: Sequence[Sequence[str]],
    first: Sequence[bool],
    information: Sequence[str] | str | None = None,
    beliefs: Sequence[Belief | None] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode matchups, with `first` relative to the candidate and belief seats in input order."""
    count = len(decks)
    if information is None:
        information = [
            "observed" if opponent is None or any(card is None for card in opponent) else "full"
            for opponent in opponents
        ]
    elif isinstance(information, str):
        information = [information] * count
    if beliefs is None:
        beliefs = [None] * count

    own_features = np.zeros((count, HAND_SIZE, DECK_CARD_SIZE), dtype=np.float32)
    their_features = np.zeros_like(own_features)
    context = np.zeros((count, DECK_CONTEXT_SIZE), dtype=np.float32)
    for index, (deck, opponent, match_rules, own_first, mode, belief) in enumerate(
        zip(decks, opponents, rules, first, information, beliefs, strict=True)
    ):
        if mode not in ("full", "observed"):
            raise ValueError(f"invalid information mode {mode!r}")
        if mode == "full" and (opponent is None or any(card is None for card in opponent)):
            raise ValueError("full information needs a complete opponent deck")
        if opponent is None:
            opponent = [None] * HAND_SIZE
        ordered = "order" in match_rules
        groups = _deck_type_groups((deck, opponent), ordered)
        _fill_deck(own_features[index], deck, opponent, ordered, groups)
        _fill_deck(their_features[index], opponent, deck, ordered, groups)

        row = context[index]
        _fill_rules(row[: len(RULES)], match_rules)
        row[len(RULES)] = own_first
        row[len(RULES) + 1] = mode == "observed"
        _fill_belief(row[len(RULES) + 2 :], belief, 0, [*deck, *opponent])

    return tuple(torch.from_numpy(tensor) for tensor in (own_features, their_features, context))
