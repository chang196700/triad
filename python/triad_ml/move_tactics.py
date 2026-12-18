"""Local placement features computed in the model's single forward pass."""

import torch
from torch import nn
from torch.nn import functional as F

from .encoding import (
    BOARD_SIZE, FORCED_SIZE, HAND_SIZE, MAX_BELIEF_WORLDS, POSITION_CARDS, RANK_VALUES,
    ROUND_SIZE, RULE_INDEX, RULES, TYPE_PAIRS, WORLD_SIZE,
)


LOCAL_FEATURES = 31
REPLY_FEATURES = 9


def _neighbors():
    cells = []
    for cell in range(BOARD_SIZE):
        row, column = divmod(cell, 3)
        cells.append([cell - 3 if row else BOARD_SIZE,
                      cell + 1 if column < 2 else BOARD_SIZE,
                      cell + 3 if row < 2 else BOARD_SIZE,
                      cell - 1 if column else BOARD_SIZE])
    return torch.tensor(cells)


def _type_pairs():
    missing = len(TYPE_PAIRS[0])
    pairs = torch.full((POSITION_CARDS, POSITION_CARDS), missing, dtype=torch.int64)
    left, right = (torch.as_tensor(index) for index in TYPE_PAIRS)
    pairs[left, right] = pairs[right, left] = torch.arange(missing)
    return pairs


def _beats(attacker, defender, reverse, fallen_ace):
    normal = (attacker > defender) | (fallen_ace & (attacker == 1) & (defender == 10))
    flipped = (attacker < defender) | (fallen_ace & (attacker == 10) & (defender == 1))
    return (~reverse & normal) | (reverse & flipped)


class TacticalPolicy(nn.Module):
    """Score each slot and cell jointly using their tokens and local board geometry."""

    def __init__(self, width, *, reply_features=False, action_wdl=False):
        super().__init__()
        hidden = max(32, width // 2)
        self.hand = nn.Linear(width, hidden)
        self.cell = nn.Linear(width, hidden, bias=False)
        self.context = nn.Linear(width, hidden, bias=False)
        self.local = nn.Linear(LOCAL_FEATURES, hidden, bias=False)
        self.reply = nn.Linear(REPLY_FEATURES, hidden, bias=False) if reply_features else None
        if self.reply is not None:
            nn.init.zeros_(self.reply.weight)
        self.head = nn.Sequential(nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        feature_count = LOCAL_FEATURES + (REPLY_FEATURES if reply_features else 0)
        self.wdl = (nn.Sequential(nn.Linear(feature_count, hidden), nn.GELU(), nn.Linear(hidden, 3))
                    if action_wdl else None)
        if self.wdl is not None:
            nn.init.zeros_(self.wdl[-1].weight)
            nn.init.zeros_(self.wdl[-1].bias)

        neighbors = _neighbors()
        self.register_buffer("neighbors", neighbors, persistent=False)
        self.register_buffer("valid_neighbors", neighbors < BOARD_SIZE, persistent=False)
        self.register_buffer("neighbor_cells", F.one_hot(neighbors, BOARD_SIZE + 1)[..., :BOARD_SIZE].float(),
                             persistent=False)
        self.register_buffer("opposite", torch.tensor([2, 3, 0, 1]), persistent=False)
        pairs = _type_pairs()
        self.register_buffer("type_pairs", pairs[:, :BOARD_SIZE], persistent=False)
        self.register_buffer("rank_values", torch.arange(1, RANK_VALUES + 1, dtype=torch.float32),
                             persistent=False)
        if reply_features:
            self.register_buffer("all_type_pairs", pairs, persistent=False)
            self.register_buffer("type_diagonal", torch.eye(POSITION_CARDS, dtype=torch.bool), persistent=False)
            self.register_buffer("earlier_type", torch.tril(torch.ones_like(self.type_diagonal), diagonal=-1),
                                 persistent=False)

    def _visible_types(self, cards, pairs):
        related = F.pad(pairs, (0, 1))[:, self.all_type_pairs] > 0
        first = (cards[..., 1] > 0) & ~(related & self.earlier_type).any(-1)
        ids = first.cumsum(-1) * first
        return ((related | self.type_diagonal) * ids[:, None]).sum(-1)

    def _reply_features(self, cards, base, pairs, rules, remaining, openings, same_count, type_bonus):
        """Estimate risk to the placed card under legal ordinary captures."""
        hands_end = 1 + 2 * HAND_SIZE * 5
        forced_start = len(RULES) + 2 + ROUND_SIZE
        forced = rules[:, forced_start:forced_start + FORCED_SIZE]
        belief = rules[:, forced_start + FORCED_SIZE:]
        worlds = belief[:, 1:].unflatten(-1, (MAX_BELIEF_WORLDS, WORLD_SIZE))
        hands = worlds[..., 1:hands_end].unflatten(-1, (2 * HAND_SIZE, 5))
        candidate_ranks = (hands[..., :4] * RANK_VALUES).round()
        candidate_types = (hands[..., 4] * (POSITION_CARDS + 2 * HAND_SIZE)).round()
        ids = self._visible_types(cards, pairs)
        visible = cards[:, None, BOARD_SIZE:, 0] > 0
        same_hand = (candidate_ranks == base[:, None, BOARD_SIZE:]).all(-1)
        same_hand = same_hand & (candidate_types == ids[:, None, BOARD_SIZE:])
        matching = (same_hand | ~visible).all(-1)
        forced_known = forced[:, :HAND_SIZE].sum(-1, keepdim=True) > 0
        matching = matching & (~forced_known | ((worlds[..., hands_end:] * forced[:, None]).sum(-1) > 0))
        mass = worlds[..., 0] * matching
        # Discarded or incompatible support falls back to public card ranks.
        fallback = torch.where(mass.sum(-1, keepdim=True) > 0, belief[:, :1], torch.ones_like(belief[:, :1]))
        weights = torch.cat((mass, fallback), dim=1)
        weights = weights / weights.sum(-1, keepdim=True)

        own = slice(BOARD_SIZE, BOARD_SIZE + HAND_SIZE)
        rival = slice(BOARD_SIZE + HAND_SIZE, POSITION_CARDS)
        own_types = ids[:, own]
        board_types = ids[:, :BOARD_SIZE]
        rival_types = candidate_types[..., HAND_SIZE:]
        board_count = (rival_types[..., None] == board_types[:, None, None]).sum(-1)
        placed = rival_types.unsqueeze(2) == own_types[:, None, :, None]
        rival_count = (rival_types > 0).unsqueeze(2) * (board_count.unsqueeze(2) + placed)
        defending = (base[:, own] + ((same_count[:, own] + (own_types > 0)) *
                                     type_bonus[:, None]).unsqueeze(-1)).clamp(1, RANK_VALUES)
        attacking = candidate_ranks[..., HAND_SIZE:, self.opposite].unsqueeze(2)
        attacking = (attacking + (rival_count * type_bonus[:, None, None, None]).unsqueeze(-1)
                     ).clamp(1, RANK_VALUES)
        reverse = rules[:, RULE_INDEX["reverse"], None, None, None, None] > 0
        ace = rules[:, RULE_INDEX["fallen_ace"], None, None, None, None] > 0
        defending = defending[:, None, :, None]
        world_risks = _beats(attacking, defending, reverse, ace).to(base.dtype)

        visible_types = ids[:, rival]
        visible_placed = (visible_types[:, None] == own_types[:, :, None]) & (visible_types[:, None] > 0)
        count = same_count[:, None, rival] + visible_placed
        visible_ranks = base[:, rival, self.opposite].unsqueeze(1)
        visible_ranks = (visible_ranks + (count * type_bonus[:, None, None]).unsqueeze(-1)).clamp(1, RANK_VALUES)
        known_risk = _beats(visible_ranks.unsqueeze(1), defending, reverse, ace).to(base.dtype)
        high = (10 - defending + (ace & (defending == 10))) / 10
        low = (defending - 1 + (ace & (defending == 1))) / 10
        unknown_risk = torch.where(reverse, low, high)
        fallback_risks = torch.where(cards[:, None, None, rival, :1] > 0, known_risk, unknown_risk)
        risks = torch.cat((world_risks, fallback_risks), dim=1)

        available = remaining[:, HAND_SIZE:]
        order = rules[:, RULE_INDEX["order"], None] > 0
        available = available * (~order | (available.cumsum(-1) == 1))
        available = available[:, None, None, :, None]
        chaos = rules[:, RULE_INDEX["chaos"], None, None, None] > 0

        def summarize(probabilities):
            chances = probabilities * available
            random_retakes = chances.sum(dim=3) / available.sum(dim=3).clamp_min(1)
            any_retakes = 1 - (1 - chances).prod(dim=3)
            adversarial = torch.where(chaos, random_retakes, any_retakes)
            return (adversarial * weights[:, :, None, None]).sum(1), (
                random_retakes * weights[:, :, None, None]
            ).sum(1)

        edge_risks, random_risks = summarize(risks)
        survival = 1 - risks[..., 0, None] * openings[:, :, None, :, 0].unsqueeze(1)
        for edge in range(1, 4):
            survival = survival * (1 - risks[..., edge, None] * openings[:, :, None, :, edge].unsqueeze(1))
        placement_risk, _ = summarize(1 - survival)
        return torch.cat((edge_risks[:, :, None] * openings, random_risks[:, :, None] * openings,
                          placement_risk.unsqueeze(-1)), dim=-1)

    def _local_features(self, cards, features):
        owners = features[:, :2 * BOARD_SIZE].unflatten(-1, (BOARD_SIZE, 2))
        offset = 2 * BOARD_SIZE
        remaining = features[:, offset:offset + 2 * HAND_SIZE]
        offset += 4 * HAND_SIZE
        pairs = features[:, offset:offset + len(TYPE_PAIRS[0])]
        rules = features[:, offset + len(TYPE_PAIRS[0]):]
        reverse = rules[:, RULE_INDEX["reverse"], None, None, None] > 0
        fallen_ace = rules[:, RULE_INDEX["fallen_ace"], None, None, None] > 0
        same = rules[:, RULE_INDEX["same"], None, None, None] > 0
        plus = rules[:, RULE_INDEX["plus"], None, None, None] > 0
        type_bonus = rules[:, RULE_INDEX["ascension"]] - rules[:, RULE_INDEX["descension"]]

        base = cards[..., 2:].unflatten(-1, (4, RANK_VALUES)) @ self.rank_values
        known = cards[..., :1]
        same_type = F.pad(pairs, (0, 1))[:, self.type_pairs].sum(-1)
        # A placed card belongs to its own type count.
        on_board = F.pad(cards[:, :BOARD_SIZE, 1], (0, 2 * HAND_SIZE))
        ranks = (base + ((same_type + on_board) * type_bonus[:, None]).unsqueeze(-1)).clamp(1, 10)
        ranks = ranks * known
        board_ranks = ranks[:, :BOARD_SIZE]
        neighbors = F.pad(board_ranks, (0, 0, 0, 1))[:, self.neighbors, self.opposite]
        neighbor_owners = F.pad(owners, (0, 0, 0, 1))[:, self.neighbors]
        rival = neighbor_owners[..., 1] > 0
        occupied = neighbor_owners.sum(-1) > 0
        mine = ranks[:, BOARD_SIZE:BOARD_SIZE + HAND_SIZE, None, :]
        theirs = neighbors[:, None, :, :]

        ordinary = _beats(mine, theirs, reverse, fallen_ace) & rival[:, None]
        equal = (mine == theirs) & occupied[:, None]
        sums = mine + theirs
        valid = occupied[:, None, :, :, None] & occupied[:, None, :, None, :]
        same_sums = ((sums.unsqueeze(-1) == sums.unsqueeze(-2)) & valid).sum(-1) >= 2
        special = ((same & equal & (equal.sum(-1, keepdim=True) >= 2))
                   | (plus & same_sums)) & rival[:, None]

        adjacency = _beats(board_ranks, neighbors, reverse[:, 0], False) & rival
        closure = (adjacency.unsqueeze(-1) * self.neighbor_cells).amax(dim=-2)
        for _ in range(3):
            closure = (closure + closure @ closure).clamp_max(1)
        seeds = (special.unsqueeze(-1) * self.neighbor_cells).amax(dim=-2)
        direct = ((ordinary | special).unsqueeze(-1) * self.neighbor_cells).amax(dim=-2)
        chained = (seeds.flatten(1, 2) @ closure).unflatten(1, (HAND_SIZE, BOARD_SIZE))
        captures = torch.maximum(direct, chained.clamp_max(1)).sum(-1, keepdim=True)

        opponent = ranks[:, None, BOARD_SIZE + HAND_SIZE:, self.opposite]
        known_opponent = known[:, None, BOARD_SIZE + HAND_SIZE:]
        available = remaining[:, None, HAND_SIZE:, None]
        definite = _beats(opponent, mine, reverse, fallen_ace).to(ranks.dtype)
        high = (10 - mine + (fallen_ace & (mine == 10))) / 10
        low = (mine - 1 + (fallen_ace & (mine == 1))) / 10
        unknown = torch.where(reverse, low, high)
        threat = ((definite * known_opponent + unknown * (1 - known_opponent)) * available).sum(2)
        threat = threat / available.sum(2).clamp_min(1)
        openings = self.valid_neighbors[None, None] & ~occupied[:, None]

        action_shape = (*captures.shape[:-1], 4)
        balance = (owners[..., 0] - owners[..., 1]).sum(1) + (
            remaining[:, :HAND_SIZE] - remaining[:, HAND_SIZE:]
        ).sum(1)
        open_count = (BOARD_SIZE - owners.sum((1, 2))) / BOARD_SIZE
        local = torch.cat((
            mine.expand(action_shape) / 10, theirs.expand(action_shape) / 10,
            self.valid_neighbors.expand(action_shape),
            rival[:, None].expand(action_shape), neighbor_owners[:, None, ..., 0].expand(action_shape),
            ordinary | special, threat[:, :, None] * openings,
            captures / 8, (balance[:, None, None, None] + 2 * captures) / 10,
            open_count[:, None, None, None].expand_as(captures),
        ), dim=-1)
        if self.reply is not None:
            reply = self._reply_features(cards, base, pairs, rules, remaining,
                                         openings, same_type + on_board, type_bonus)
            local = torch.cat((local, reply), dim=-1)
        return local

    def forward(self, cards, features, tokens):
        engineered = self._local_features(cards, features)
        local = self.local(engineered[..., :LOCAL_FEATURES])
        if self.reply is not None:
            local = local + self.reply(engineered[..., LOCAL_FEATURES:])
        hand = self.hand(tokens[:, BOARD_SIZE:BOARD_SIZE + HAND_SIZE]).unsqueeze(2)
        cells = self.cell(tokens[:, :BOARD_SIZE]).unsqueeze(1)
        context = self.context(tokens[:, -1])[:, None, None]
        policy = self.head(local + hand + cells + context).flatten(1)
        wdl = self.wdl(engineered).flatten(1, 2) if self.wdl is not None else None
        return policy, wdl
