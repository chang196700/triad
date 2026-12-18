"""Reproducible exact supervision, self-play and model training."""

import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from random import Random

from .decks import child_seed
from .runtime import encode_openings, game_from_request, opening_features, wdl_from_scores
from .scenarios import synthetic_request, training_prior


def atomic_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def _decision_example(game, label):
    observation = game.observe(game.turn(), full=True)
    legal = game.legal_actions()
    optimal = label["optimal_actions"]
    if not optimal:
        return None
    policy = [0.0] * 45
    for action in optimal:
        policy[action] = 1.0 / len(optimal)
    return {
        "observation": observation, "belief": None, "legal": legal, "pi": policy,
        "wdl": label["wdl"], "value": None,
    }


def exact_family(task):
    from . import _native

    seed, index, budget = task
    request = synthetic_request(seed, index)
    base_seed = child_seed(seed, index)
    moves, decks = [], []
    stats = Counter()
    for first in ("me", "opponent"):
        game = game_from_request({**request, "first": first}, base_seed)
        opening = opening_features(game, "full")
        rng = Random(base_seed)
        history = [game.clone()]
        for _ in range(9):
            if game.scores() is not None:
                break
            game.sample_chance()
            legal = game.legal_actions()
            if not legal:
                break
            history.append(game.clone())
            game.step(rng.choice(legal))
        # Reversed, late-to-early labels prime the cache for the opening.
        indexed = [(j, state) for j, state in enumerate(history) if state.legal_actions() and j != 0]
        indexed.reverse()
        indexed.append((0, history[0]))
        labels = _native.exact_batch([state for _, state in indexed], node_limit=budget)
        for (ply, state), label in zip(indexed, labels):
            phase = "opening" if ply == 0 else "early" if ply < 4 else "mid" if ply < 7 else "late"
            group = "+".join(request["rules"]) or "standard"
            stats[f"{group}/{phase}/attempted"] += 1
            if label is None:
                continue
            stats[f"{group}/{phase}/exact"] += 1
            stats["exact_nodes"] += label["nodes"]
            if ply == 0:
                opening["wdl"] = label["wdl"] if opening["first"] else label["wdl"][::-1]
                decks.append(opening)
            else:
                row = _decision_example(state, label)
                if row is not None:
                    moves.append(row)
    return moves, decks, stats


def generate_supervision(directory, seed, move_count, deck_count, budget, workers, split):
    path = directory / f"{split}-teacher.json"
    parameters = {"seed": seed, "move_count": move_count, "deck_count": deck_count, "node_budget": budget}
    config = {**parameters, "opening_wdl_perspective": "me"}
    if path.exists():
        cached = json.loads(path.read_text())
        if cached.get("config") == config:
            return cached
        if cached.get("config") == parameters:
            for opening in cached["decks"]:
                if not opening["first"]:
                    opening["wdl"].reverse()
            cached["config"] = config
            atomic_json(path, cached)
            return cached
    moves, decks, stats = [], [], Counter()
    max_families = max(64, move_count // 2, 8 * deck_count)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, max_families, workers):
            end = min(start + workers, max_families)
            for local_moves, local_decks, local_stats in pool.map(
                exact_family, ((seed, i, budget) for i in range(start, end))
            ):
                moves.extend(local_moves)
                decks.extend(local_decks)
                stats.update(local_stats)
            if start == 0 or start % (workers * 8) == 0:
                print(f"{split} teacher: {end} families, {len(moves)} moves, {len(decks)} openings", flush=True)
            if len(moves) >= move_count and len(decks) >= deck_count:
                break
    if len(moves) < move_count or len(decks) < deck_count:
        raise RuntimeError(f"{split}: exact-label quota unavailable after {max_families} synthetic families")
    rng = Random(seed)
    rng.shuffle(moves)
    rng.shuffle(decks)
    dataset = {"config": config, "moves": moves[:move_count], "decks": decks[:deck_count],
               "coverage": dict(stats)}
    atomic_json(path, dataset)
    return dataset


class TorchEvaluator:
    def __init__(self, model, device):
        self.model = model
        self.device = device

    def _predict(self, observations, beliefs, risk_alpha=None):
        from .encoding import encode_positions

        inputs = encode_positions(observations, beliefs).to(self.device)
        if risk_alpha is not None and self.model.risk_conditioned:
            import torch

            alpha = torch.as_tensor(risk_alpha, dtype=inputs.dtype, device=inputs.device)
            if alpha.ndim == 0:
                alpha = alpha.expand(len(inputs))
            return self.model(inputs, alpha)
        return self.model(inputs)

    def __call__(self, observations, beliefs=None):
        return self.evaluate_with_risk(observations, beliefs, risk_alpha=None)

    def evaluate_with_risk(self, observations, beliefs=None, *, risk_alpha):
        import torch

        with torch.inference_mode():
            policy, value = self._predict(observations, beliefs, risk_alpha)
            return policy.softmax(-1).cpu().numpy(), value.softmax(-1).cpu().numpy()

    def policy_logits(self, observations, beliefs=None, *, risk_alpha=None):
        import torch

        with torch.inference_mode():
            policy, _ = self._predict(observations, beliefs, risk_alpha)
            return policy.cpu().numpy()


def _losses(prediction, logits, targets, value, wdl, legal, use_wdl, use_pi):
    import torch

    mask = legal.any(dim=1)
    legal = torch.where(mask[:, None], legal, torch.ones_like(legal))
    policy_logits = prediction.masked_fill(~legal, -1e9)
    policy = -(targets * policy_logits.log_softmax(-1)).sum(dim=1)
    outcome = -(wdl * logits.log_softmax(-1)).sum(dim=1)
    distribution = logits.softmax(-1)
    predicted_value = distribution[:, 0] - distribution[:, 2]
    value_loss = (predicted_value - value).square()
    return torch.where(use_pi & mask, policy, 0) + torch.where(use_wdl, outcome, value_loss)


def train_moves(model, rows, device, *, epochs, batch_size, lr, seed):
    import torch
    from .encoding import encode_positions

    if not rows:
        raise ValueError("move training needs at least one example")
    features = encode_positions(
        [row["observation"] for row in rows], [row.get("belief") for row in rows]
    )
    targets = torch.tensor([row.get("pi") if row.get("pi") is not None else [0.0] * 45
                            for row in rows], dtype=torch.float32)
    wdl = torch.tensor([row.get("wdl") if row.get("wdl") is not None else [0.0] * 3
                        for row in rows], dtype=torch.float32)
    value = torch.tensor([row.get("value") or 0.0 for row in rows], dtype=torch.float32)
    legal = torch.zeros((len(rows), 45), dtype=torch.bool)
    for index, row in enumerate(rows):
        legal[index, list(row["legal"])] = True
    use_wdl = torch.tensor([row.get("wdl") is not None for row in rows])
    use_pi = torch.tensor([row.get("pi") is not None for row in rows])
    weights = torch.tensor([row.get("weight", 1.0) for row in rows], dtype=torch.float32)
    weights /= weights.mean()
    if getattr(model, "risk_conditioned", False) and any("alpha" in row for row in rows):
        from .reward import validate_risk_alpha

        alphas = [row.get("alpha", 0.5) for row in rows]
        for alpha in alphas:
            validate_risk_alpha(alpha)
        risk = torch.tensor(alphas, dtype=torch.float32).unsqueeze(1)
        return _train(
            model, (features, risk, targets, value, wdl, legal, use_wdl, use_pi, weights),
            device, epochs, batch_size, lr, seed,
            lambda batch: _losses(*model(*batch[:2]), *batch[2:-1]) * batch[-1],
        )
    training = (features, targets, value, wdl, legal, use_wdl, use_pi, weights)
    return _train(
        model, training, device, epochs, batch_size, lr, seed,
        lambda batch: _losses(*model(batch[0]), *batch[1:-1]) * batch[-1],
    )


def train_decks(model, rows, device, *, epochs, batch_size, lr, seed):
    import torch

    if not rows:
        raise ValueError("deck training needs at least one example")
    tensors = (*encode_openings(rows), torch.tensor([row["wdl"] for row in rows], dtype=torch.float32))
    return _train(
        model, tensors, device, epochs, batch_size, lr, seed,
        lambda batch: -(batch[-1] * model(*batch[:-1]).log_softmax(-1)).sum(-1),
    )


def _train(model, tensors, device, epochs, batch_size, lr, seed, loss_fn):
    import torch

    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    rng = torch.Generator().manual_seed(seed)
    counts = len(tensors[0])
    metrics = []
    for _ in range(epochs):
        total = 0.0
        for indices in torch.randperm(counts, generator=rng).split(batch_size):
            batch = tuple(tensor[indices].to(device) for tensor in tensors)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(batch).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item() * len(indices)
        metrics.append(total / counts)
    model.eval()
    return metrics


def save_checkpoint(directory, name, move, deck, configuration):
    import torch

    path = directory / f"{name}.pt"
    temporary = path.with_suffix(".pt.tmp")
    torch.save({"move": move.state_dict(), "deck": deck.state_dict(), "configuration": configuration}, temporary)
    temporary.replace(path)
    return path


def load_models(path, device):
    import torch
    from .models import DeckModel, MoveModel

    saved = torch.load(path, map_location=device, weights_only=True)
    configuration = saved["configuration"]
    move = MoveModel(**configuration["move_model"]).to(device)
    deck = DeckModel(**configuration["deck_model"]).to(device)
    move.load_state_dict(saved["move"])
    deck.load_state_dict(saved["deck"])
    return move.eval(), deck.eval()
