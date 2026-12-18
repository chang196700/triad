"""Shared bridge from the Python workflows to the Rust simulator."""

import json

SETUP_FIELDS = {
    "phase", "me", "opponent", "known_opponent", "rules", "first", "policy",
    "information", "options", "pools", "draft", "roulette", "priors", "moves",
    "revealed", "forced_slot",
}


def request_json(request):
    return json.dumps({key: value for key, value in request.items() if key in SETUP_FIELDS},
                      separators=(",", ":"))


def game_from_request(request, seed, draft_me=None, draft_opponent=None, resolved_opponent=None):
    from . import _native

    args = (request_json(request), seed, draft_me, draft_opponent)
    if resolved_opponent is not None:
        return _native.Game(*args, resolved_opponent=resolved_opponent)
    return _native.Game(*args)


def opening_features(game, information, perspective=0):
    state = game.observe(perspective, full=True)
    return {
        "own": state["hands"][perspective], "opponent": state["hands"][1 - perspective],
        "rules": state["rules"], "first": state["first"] == perspective,
        "information": information, "beliefs": None,
    }


def wdl_from_scores(scores, perspective):
    mine, theirs = scores[perspective], scores[1 - perspective]
    return [float(mine > theirs), float(mine == theirs), float(mine < theirs)]


def encode_openings(rows):
    from .encoding import encode_decks

    return encode_decks(
        [row["own"] for row in rows], [row["opponent"] for row in rows],
        [row["rules"] for row in rows], [row["first"] for row in rows],
        [row["information"] for row in rows],
        [row.get("beliefs") for row in rows],
    )
