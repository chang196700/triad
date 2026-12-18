"""Build public beliefs and run decisions using the Rust simulator."""

from math import isfinite
from random import Random

from .decks import child_seed, opponent_distribution, validate_deck
from .reward import STANDARD_REWARD, WDLReward
from .runtime import game_from_request

SIDES = ("me", "opponent")
OUTCOMES = ("win", "draw", "loss")


def _action(move):
    slot, cell = move["slot"], move["cell"]
    if type(slot) is not int or type(cell) is not int or not 1 <= slot <= 5 or not 1 <= cell <= 9:
        raise ValueError("moves: expected slot 1 to 5 and cell 1 to 9")
    return (slot - 1) * 9 + cell - 1


def _public_at_start(reference):
    obs = reference.observe(full=True)
    return tuple(
        [card if mask & (1 << slot) else None for slot, card in enumerate(deck)]
        for deck, mask in zip(obs["hands"], obs["revealed"])
    )


def _rows_for_side(request, side, constraints, particles, seed):
    priors = request.get("priors", {})
    mirrored = {"known_opponent": constraints, "rules": request.get("rules", ())}
    if "pools" in request:
        mirrored["pools"] = {"opponent": request["pools"][side]}
    if "draft" in request:
        mirrored["draft"] = {"opponent": request["draft"][side]}
    if side in priors:
        mirrored["priors"] = {"opponent": priors[side]}
    if side == "opponent" and "opponent_candidates" in request:
        mirrored["opponent_candidates"] = request["opponent_candidates"]
    return opponent_distribution(mirrored, particles, seed, include_setup=request.get("phase") != "position")


def _past_constraints(request, reference):
    """Track original slots after publicly played cards in the first round."""
    mine, theirs = _public_at_start(reference)
    first = reference.turn()
    supplied = (request.get("me"), request.get("opponent") or request.get("known_opponent"))
    for index, move in enumerate(request.get("moves", ())[:9]):
        actor = (first + index) % 2
        source = supplied[actor]
        slot = _action(move) // 9
        if source is not None and source[slot] is not None:
            (mine, theirs)[actor][slot] = source[slot]
    return mine, theirs


def _make_position(request, seed, *, me, opponent):
    request = {**request, "me": me, "opponent": opponent}
    request.pop("known_opponent", None)
    request.pop("priors", None)
    return game_from_request(request, seed)


def _combine_populations(populations, count, rng, approximate):
    left, right = populations
    if not approximate and len(left) * len(right) <= count:
        return [(mine, theirs, p * q) for mine, p in left for theirs, q in right], False
    sampled = [rng.choices(rows, weights=[mass for _, mass in rows], k=count) for rows in populations]
    return [(m[0], t[0], 1 / count) for m, t in zip(*sampled)], True


def _swap_populations(request, initial, constraints, fixed_viewer, count, seed):
    """Invert the public swapped slots to condition the pre-swap sources."""
    known = [list(deck) for deck in constraints]
    if fixed_viewer is not None:
        known[fixed_viewer] = list(initial["hands"][fixed_viewer])
    candidates = [[slot for slot in range(5) if mask & (1 << slot)] for mask in initial["revealed"]]
    rng = Random(seed)
    pairs = []
    approximate = False
    alternatives = 0
    for left in candidates[0]:
        for right in candidates[1]:
            mine, theirs = map(list, known)
            mine[left], theirs[right] = theirs[right], mine[left]
            try:
                first, first_meta = _rows_for_side(request, "me", mine, count, child_seed(seed, left))
                second, second_meta = _rows_for_side(request, "opponent", theirs, count, child_seed(seed, right + 5))
            except ValueError as problem:
                if "no opponent deck matches" not in str(problem):
                    raise
                continue
            sampled, estimate = _combine_populations(
                (first, second), count, rng, first_meta["approximate"] or second_meta["approximate"]
            )
            alternatives += 1
            approximate |= estimate
            for mine, theirs, mass in sampled:
                post_mine, post_theirs = list(mine), list(theirs)
                post_mine[left], post_theirs[right] = post_theirs[right], post_mine[left]
                pairs.append((post_mine, post_theirs, mass))
    if not pairs:
        raise ValueError("priors: no pre-swap deal matches the publicly revealed cards")
    if len(pairs) > count:
        selected = rng.choices(pairs, weights=[row[2] for row in pairs], k=count)
        return [(mine, theirs, 1 / count) for mine, theirs, _ in selected], True
    return [(mine, theirs, mass / alternatives) for mine, theirs, mass in pairs], approximate or alternatives > 1


def _visible_setup(reference, request, sample_count, seed, constraints=None, fixed_viewer=None):
    initial = reference.observe(full=True)
    rng = Random(seed)
    explicit = request.get("worlds")
    initial_request = {**request, "first": SIDES[initial["first"]]}
    initial_request.pop("moves", None)
    initial_request.pop("forced_slot", None)
    constraints = constraints or _public_at_start(reference)
    if explicit is not None:
        if not isinstance(explicit, list) or not explicit:
            raise ValueError("worlds: expected a nonempty list of jointly weighted deals")
        games, weights = [], []
        for index, row in enumerate(explicit):
            weight = row.get("weight", 1)
            if type(weight) not in (int, float) or not isfinite(weight) or weight <= 0:
                raise ValueError("worlds: weights must be finite and positive")
            mine = validate_deck(row["me"], f"worlds[{index}].me")
            theirs = validate_deck(row["opponent"], f"worlds[{index}].opponent")
            games.append(_make_position(initial_request, row.get("seed", seed), me=mine, opponent=theirs))
            weights.append(weight)
        return games, weights, False

    source_request = {**request, "rules": initial["rules"]}
    if request.get("phase") != "position" and "swap" in initial["rules"]:
        pairs, approximate = _swap_populations(
            source_request, initial, constraints, fixed_viewer, sample_count, seed
        )
    else:
        populations = []
        approximate = False
        for index, side in enumerate(SIDES):
            if index == fixed_viewer:
                populations.append([(initial["hands"][index], 1.0)])
            else:
                rows, meta = _rows_for_side(
                    source_request, side, constraints[index], sample_count, child_seed(seed, index)
                )
                populations.append(rows)
                approximate |= meta["approximate"]
        pairs, approximate = _combine_populations(populations, sample_count, rng, approximate)

    games, weights = [], []
    for mine, theirs, mass in pairs:
        args = {**initial_request}
        if args.get("phase") != "position":
            # Reconstruct the already revealed setup before varying hidden cards.
            args["phase"] = "position"
            args["rules"] = initial["rules"]
            if "three_open" in initial["rules"] or "swap" in initial["rules"]:
                args["revealed"] = {
                    side: [j + 1 for j in range(5) if initial["revealed"][i] & (1 << j)]
                    for i, side in enumerate(SIDES)
                }
        games.append(_make_position(args, seed, me=mine, opponent=theirs))
        weights.append(mass)
    return games, weights, approximate


def _initial_real(request, seed):
    initial = {key: value for key, value in request.items() if key not in ("moves", "forced_slot")}
    if request.get("opponent") is not None or request.get("information", "full") == "full":
        return game_from_request(initial, seed)
    options, _ = opponent_distribution(request, 1, seed, include_setup=request.get("phase") != "position")
    return _make_position(initial, seed, me=request.get("me"), opponent=options[0][0])


def _position_request(request):
    """Preserve observed non-played slots when completing a private deal."""
    known = request.get("known_opponent")
    if (request.get("phase") != "position" or known is None or
            request.get("information", "full") != "observed"):
        return request
    known = validate_deck(known, "known_opponent", partial=True)
    if request.get("first") not in SIDES:
        raise ValueError("first: position requires a known starter")
    first = SIDES.index(request["first"])
    played = {_action(move) // 9 for index, move in enumerate(request.get("moves", ())[:9])
              if (index + first) % 2 == 1}
    if any(known[slot] is None for slot in played):
        raise ValueError("known_opponent: include all opponent cards played in the first round")
    if "all_open" in request.get("rules", ()):
        if any(card is None for card in known):
            raise ValueError("known_opponent: all_open needs all five opponent cards")
        return request
    if "revealed" in request or "three_open" in request.get("rules", ()):
        return request
    open_slots = [i + 1 for i, card in enumerate(known) if card is not None and i not in played]
    return {**request, "revealed": {"me": [], "opponent": open_slots}}


def _replay(game, actions):
    for action in actions:
        advance_chance(game, None, None, action // 9)
        if action not in game.legal_actions():
            raise ValueError("moves: action is illegal for the publicly specified history")
        game.step(action)


def advance_chance(game, belief, private, forced=None):
    """Follow the simulated chance event while its visibility remains on Rust's terms."""
    from .belief import private_histories

    while (kind := game.chance_kind()) is not None:
        if kind == "forced_slot" and forced is not None:
            game.apply_chance(forced)
        else:
            game.sample_chance_event()
        if belief is not None:
            belief = belief.advance(action=None, observed=game)
            private = private_histories(game, private)
    return belief, private


def advance_move(game, action, belief, private, policy=None, exploration=0.0):
    from .belief import placed_card, private_histories

    card = placed_card(game, action) if belief is not None else None
    game.step(action)
    if belief is not None:
        belief = belief.advance(action=action, observed=game, policy=policy, exploration=exploration, card=card)
        private = private_histories(game, private, action=action, card=card)
    return belief, private


def _from_replayed(games, weights, history, observed):
    from .belief import PublicBelief

    retained, masses = [], []
    for game, mass in zip(games, weights):
        try:
            _replay(game, history)
        except ValueError:
            continue
        retained.append(game)
        masses.append(mass)
    return PublicBelief.from_games(retained, masses, observed=observed)


def _response(game, result, *, diagnostics=None, sampled_action=None, risk_alpha=None):
    policy = result.policy
    actions = game.legal_actions()
    picked = sampled_action if sampled_action is not None else max(actions, key=lambda action: (policy[action], -action))
    observed = game.observe(game.turn())
    return {
        "status": "recommended", "turn": SIDES[game.turn()],
        "first": SIDES[observed["first"]], "rules": observed["rules"], "round": observed["round"] + 1,
        "recommended": {"slot": picked // 9 + 1, "cell": picked % 9 + 1},
        "outcome": dict(zip(OUTCOMES, map(float, result.wdl))),
        **({"risk_alpha": risk_alpha, "expected_score": float(result.value)}
           if risk_alpha is not None else {}),
        "moves": [{"slot": action // 9 + 1, "cell": action % 9 + 1,
                   "probability": float(policy[action])} for action in actions],
        **({"belief": diagnostics} if diagnostics else {}),
    }


def _network_move(game, evaluate, belief, risk_alpha, reward):
    from .reward import search_reward
    from .search import action_policy, bind_risk_alpha, normalize, result

    actor = game.turn()
    call = bind_risk_alpha(evaluate, risk_alpha, actor)
    observations = [game.observe(actor, full=belief is None)]
    probabilities, wdls = call(observations) if belief is None else call(observations, [belief.payload()])
    legal = game.legal_actions()
    decision = result(action_policy(legal, probabilities[0][legal]), normalize(wdls[0]),
                      search_reward(reward, None, risk_alpha))
    return {**_response(game, decision, risk_alpha=risk_alpha), "decision_method": "network"}


def recommend(
    request, evaluate, *, seed=42, particles=64, depth=2, iterations=32, simulations=64,
    reward: WDLReward = STANDARD_REWARD, win_tolerance: float | None = None,
    risk_alpha: float | None = None, direct: bool = False,
):
    import numpy as np

    from .belief import BeliefExhaustedError, PublicBelief, ReBeLSearch, private_histories
    from .reward import validate_risk_alpha
    from .search import PUCTSearch, sample_action

    risk_alpha = request.get("risk_alpha") if risk_alpha is None else risk_alpha
    if risk_alpha is not None:
        validate_risk_alpha(risk_alpha)
        risk_alpha = float(risk_alpha)
        if reward != STANDARD_REWARD or win_tolerance is not None:
            raise ValueError("risk_alpha cannot be combined with custom rewards or win tolerance")
    mode = request.get("information", "full")
    if mode not in ("full", "observed"):
        raise ValueError("information: expected full or observed")
    request = _position_request(request)
    game = _initial_real(request, seed)
    history = [_action(move) for move in request.get("moves", ())]
    forced = request.get("forced_slot")
    forced = None if forced is None else _action({"slot": forced, "cell": 1}) // 9
    rng = np.random.default_rng(seed)
    if mode == "full" or "all_open" in game.observe()["rules"]:
        _replay(game, history)
        if forced is not None and (game.scores() is not None or "chaos" not in game.observe()["rules"]):
            raise ValueError("forced_slot: expected a current Chaos placement")
        advance_chance(game, None, None, forced)
        if game.scores() is not None:
            return {"status": "terminal", "scores": game.scores()}
        if direct:
            return _network_move(game, evaluate, None, risk_alpha, reward)
        result = PUCTSearch(evaluate, simulations=simulations, reward=reward,
                           win_tolerance=win_tolerance, risk_alpha=risk_alpha).search(game, rng=rng)
        return _response(game, result, risk_alpha=risk_alpha)

    initial = game.clone()
    games, weights, approximate = _visible_setup(initial, request, particles, seed)
    search = ReBeLSearch(evaluate, depth=depth, iterations=iterations,
                         reward=reward, win_tolerance=win_tolerance, risk_alpha=risk_alpha)
    history_search = (ReBeLSearch(evaluate, depth=depth, iterations=iterations)
                      if history and risk_alpha is not None else search)
    private = private_histories(game)
    rebuilt = False
    try:
        belief = PublicBelief.from_games(games, weights, observed=game)
        for action in history:
            belief, private = advance_chance(game, belief, private, action // 9)
            policy = history_search.search(belief, rng=rng)
            belief, private = advance_move(
                game, action, belief, private,
                lambda world: policy.policy_for(world, sampled=True), exploration=0.02,
            )
    except BeliefExhaustedError:
        if request.get("worlds") is not None:
            raise
        # A broad prior can miss a long public sequence of revealed cards.
        game = initial.clone()
        _replay(game, history)
        conditional_games, conditional_weights, _ = _visible_setup(
            initial, request, particles, seed, _past_constraints(request, initial)
        )
        belief = _from_replayed(conditional_games, conditional_weights, history, game)
        private = private_histories(game)
        approximate = rebuilt = True

    if forced is not None and (game.scores() is not None or "chaos" not in game.observe()["rules"]):
        raise ValueError("forced_slot: expected a current Chaos placement")
    belief, private = advance_chance(game, belief, private, forced)
    if game.scores() is not None:
        return {"status": "terminal", "scores": game.scores()}
    viewer = request.get("viewer", "me")
    if viewer not in SIDES:
        raise ValueError("viewer: expected me or opponent")
    if game.turn() != SIDES.index(viewer):
        return {"status": "awaiting_turn", "turn": SIDES[game.turn()]}
    if viewer == "opponent" and request.get("opponent") is None:
        raise ValueError("opponent: the viewing player's complete private hand is required")
    if direct:
        return _network_move(game, evaluate, belief, risk_alpha, reward)
    result = search.search(belief, rng=rng)
    actor = game.turn()
    local = game.observe(actor)
    recall = None if rebuilt else private[actor]
    matched = any(world.observations[actor] == local and (recall is None or world.histories[actor] == recall)
                  for world in belief.worlds)
    query = []
    if not matched and request.get("worlds") is None:
        query_games, masses, _ = _visible_setup(
            initial, request, min(particles, 32), child_seed(seed, 2),
            _past_constraints(request, initial), fixed_viewer=actor,
        )
        for hypothetical, mass in zip(query_games, masses):
            _replay(hypothetical, history)
            advance_chance(hypothetical, None, None, local["forced"])
            query.append((hypothetical, mass))
    decision = result.decision(
        game, private_history=recall, sampled=True,
        allow_out_of_support=request.get("worlds") is None, private_games=query if not matched else None,
    )
    return _response(game, decision, sampled_action=sample_action(decision.policy, rng),
                     risk_alpha=risk_alpha, diagnostics={
        "worlds": len(belief.worlds), "effective_samples": 1 / sum(w.weight ** 2 for w in belief.worlds),
        "approximate": approximate or not matched, "reconditioned": rebuilt,
        "private_query": not matched, "query_worlds": len(query), "search_depth": result.depth,
    })
