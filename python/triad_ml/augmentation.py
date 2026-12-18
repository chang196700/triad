"""Coherent rotations and reflections for move-training examples."""

from random import Random
from typing import NamedTuple

from .encoding import BOARD_SIZE, HAND_SIZE


class _Symmetry(NamedTuple):
    cells: tuple[int, ...]
    sides: tuple[int, ...]
    actions: tuple[int, ...]


def _symmetry(turns: int, reflected: bool = False) -> _Symmetry:
    cells = []
    for cell in range(BOARD_SIZE):
        row, column = divmod(cell, 3)
        if reflected:
            column = 2 - column
        for _ in range(turns):
            row, column = column, 2 - row
        cells.append(3 * row + column)

    # Cards are stored in north, east, south, west order. Each new side
    # reads the old direction that the board transformation sends there.
    sides = [0] * 4
    for old_side in range(4):
        new_side = ((-old_side if reflected else old_side) + turns) % 4
        sides[new_side] = old_side

    actions = tuple(slot * BOARD_SIZE + cell for slot in range(HAND_SIZE) for cell in cells)
    return _Symmetry(tuple(cells), tuple(sides), actions)


_SYMMETRIES = {
    "rotate_90": _symmetry(1),
    "rotate_180": _symmetry(2),
    "rotate_270": _symmetry(3),
    "reflect_vertical": _symmetry(0, True),
    "reflect_horizontal": _symmetry(2, True),
    "reflect_main_diagonal": _symmetry(3, True),
    "reflect_anti_diagonal": _symmetry(1, True),
}
BOARD_SYMMETRIES = tuple(_SYMMETRIES)


def _card(card, sides):
    if card is None:
        return None
    return [*(card[side] for side in sides), card[4]]


def _hands(hands, sides):
    return [[_card(card, sides) for card in hand] for hand in hands]


def _transform(row, symmetry: _Symmetry):
    observation = row["observation"]
    board = [None] * BOARD_SIZE
    for cell, placed in zip(symmetry.cells, observation["board"], strict=True):
        if placed is not None:
            board[cell] = {**placed, "card": _card(placed["card"], symmetry.sides)}

    result = {
        **row,
        "observation": {
            **observation,
            "board": board,
            "hands": _hands(observation["hands"], symmetry.sides),
        },
        "legal": sorted(symmetry.actions[action] for action in row["legal"]),
    }
    for key in ("pi", "expert_scores", "action_wins", "action_wdl"):
        if row.get(key) is not None:
            transformed = [None] * len(symmetry.actions)
            for action, value in zip(symmetry.actions, row[key], strict=True):
                transformed[action] = value
            result[key] = transformed
    for key in ("teacher_action", "student_action", "played_action"):
        if row.get(key) is not None:
            result[key] = symmetry.actions[row[key]]
    if row.get("belief") is not None:
        result["belief"] = [
            (mass, _hands(hands, symmetry.sides), forced) for mass, hands, forced in row["belief"]
        ]
    return result


def augment_move_rows(rows, *, transforms=BOARD_SYMMETRIES, samples_per_row=None, seed=0):
    """Yield additional examples, optionally sampling transforms without replacement.

    Omit sudden death games because row-major redeals may change hand order.
    """
    transforms = tuple(transforms)
    if len(set(transforms)) != len(transforms):
        raise ValueError("board symmetries must be distinct")
    try:
        choices = tuple(_SYMMETRIES[name] for name in transforms)
    except KeyError as error:
        raise ValueError(f"unknown board symmetry {error.args[0]!r}") from error
    if samples_per_row is None:
        samples_per_row = len(choices)
    if not 0 <= samples_per_row <= len(choices):
        raise ValueError("samples_per_row must be between zero and the number of chosen symmetries")
    if samples_per_row == 0:
        return
    rng = Random(seed)
    for row in rows:
        if "sudden_death" in row["observation"]["rules"]:
            continue
        selected = choices if samples_per_row == len(choices) else rng.sample(choices, samples_per_row)
        for symmetry in selected:
            yield _transform(row, symmetry)
