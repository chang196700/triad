"""ResMLP policy/value and DeepSets deck models."""

import torch
from torch import nn

from .encoding import (
    ACTION_COUNT,
    CARD_SIZE,
    DECK_CARD_SIZE,
    DECK_CONTEXT_SIZE,
    POSITION_CARDS,
    POSITION_SIZE,
    RANK_VALUES,
    RULE_INDEX,
    RULES,
)
from .move_tactics import TacticalPolicy


class Affine(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.bias = nn.Parameter(torch.zeros(width))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.weight * tokens + self.bias


class ResMLPBlock(nn.Module):
    def __init__(self, token_count: int, width: int):
        super().__init__()
        self.token_affine = Affine(width)
        self.token_mix = nn.Linear(token_count, token_count)
        self.token_scale = nn.Parameter(torch.full((width,), 0.1))
        self.channel_mix = nn.Sequential(
            Affine(width),
            nn.Linear(width, 2 * width),
            nn.GELU(),
            nn.Linear(2 * width, width),
        )
        self.channel_scale = nn.Parameter(torch.full((width,), 0.1))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        mixed = self.token_mix(self.token_affine(tokens).transpose(1, 2)).transpose(1, 2)
        tokens = tokens + self.token_scale * mixed
        return tokens + self.channel_scale * self.channel_mix(tokens)


class ResMLP(nn.Sequential):
    def __init__(self, token_count: int, width: int, blocks: int):
        super().__init__(
            *(ResMLPBlock(token_count, width) for _ in range(blocks)),
            Affine(width),
        )


POSITION_CARD_FEATURES = POSITION_CARDS * CARD_SIZE
DEFAULT_RISK_ALPHA = 0.5
RISK_ACTION_LOGIT_SCALE = 8.0


class MoveModel(nn.Module):
    """Predict legal-move logits and WDL logits from the observer's perspective."""

    def __init__(
        self, width: int = 256, blocks: int = 4, risk_conditioned: bool = False,
        risk_action_wdl: bool = False, tactical_policy: bool = False, reply_features: bool = False,
        tactical_action_wdl: bool = False,
    ):
        super().__init__()
        if risk_action_wdl and not risk_conditioned:
            raise ValueError("the action WDL head requires risk conditioning")
        if tactical_action_wdl and not (tactical_policy and risk_action_wdl):
            raise ValueError("tactical action WDL requires the tactical policy and action WDL heads")
        if reply_features and not tactical_policy:
            raise ValueError("reply features require the tactical policy head")
        self.risk_conditioned = risk_conditioned
        self.risk_action_wdl = risk_action_wdl
        self.card_projection = nn.Linear(CARD_SIZE, width)
        self.context_projection = nn.Linear(POSITION_SIZE - POSITION_CARD_FEATURES, width)
        self.backbone = ResMLP(POSITION_CARDS + 1, width, blocks)
        self.policy_head = nn.Linear(width, ACTION_COUNT)
        self.wdl_head = nn.Linear(width, 3)
        if risk_conditioned:
            self.risk_projection = nn.Linear(2, width, bias=False)
            nn.init.zeros_(self.risk_projection.weight)
        else:
            self.risk_projection = None
        if risk_action_wdl:
            self.action_wdl_head = nn.Linear(width, ACTION_COUNT * 3)
            nn.init.zeros_(self.action_wdl_head.weight)
            nn.init.zeros_(self.action_wdl_head.bias)
        else:
            self.action_wdl_head = None
        self.tactical_policy = (TacticalPolicy(width, reply_features=reply_features, action_wdl=tactical_action_wdl)
                                if tactical_policy else None)

    def forward(
        self, features: torch.Tensor, risk_alpha: float | torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Use a scalar or per-position draw weight in [0, 1] when enabled."""
        policy, wdl, _ = self._predict(features, risk_alpha)
        return policy, wdl

    def forward_with_action_wdl(
        self, features: torch.Tensor, risk_alpha: float | torch.Tensor | None = None,
        *, detach_action_score: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return the policy, state WDL and per-action WDL logits for training."""
        if self.action_wdl_head is None:
            raise ValueError("the action WDL head is disabled")
        policy, wdl, action_wdl = self._predict(features, risk_alpha, detach_action_score)
        return policy, wdl, action_wdl

    def _tokens(self, cards: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        return self.backbone(torch.cat((cards, context.unsqueeze(1)), dim=1))

    def _predict(self, features, risk_alpha, detach_action_score=False):
        cards = features[:, :POSITION_CARD_FEATURES].unflatten(-1, (POSITION_CARDS, CARD_SIZE))
        card_tokens = self.card_projection(cards)
        context = self.context_projection(features[:, POSITION_CARD_FEATURES:])
        goal_context = context
        alpha = None
        if self.risk_projection is not None:
            if risk_alpha is None:
                risk_alpha = DEFAULT_RISK_ALPHA
            alpha = torch.as_tensor(risk_alpha, device=features.device, dtype=features.dtype)
            if alpha.ndim == 0:
                alpha = alpha.expand_as(features[:, :1])
            elif alpha.ndim == 1:
                alpha = alpha.unsqueeze(-1)
            if alpha.shape != features[:, :1].shape:
                raise ValueError("risk_alpha needs one draw weight per position")
            centered = 2 * (alpha - DEFAULT_RISK_ALPHA)
            goal_context = context + self.risk_projection(torch.cat((centered, centered.square()), dim=-1))
        tokens = self._tokens(card_tokens, goal_context)
        hidden = tokens.mean(dim=1)
        policy = self.policy_head(hidden)
        local_value = None
        if self.tactical_policy is not None:
            local_policy, local_value = self.tactical_policy(cards, features[:, POSITION_CARD_FEATURES:], tokens)
            policy = policy + local_policy
        action_wdl = None
        if self.action_wdl_head is not None:
            assert alpha is not None
            # Estimate each move's WDL on a shared state representation for all α.
            neutral = self._tokens(card_tokens, context).mean(dim=1)
            action_wdl = self.action_wdl_head(neutral).unflatten(-1, (ACTION_COUNT, 3))
            if local_value is not None:
                action_wdl = action_wdl + local_value
            win, draw, _ = action_wdl.softmax(-1).unbind(-1)
            score = (win - 1 / 3) + alpha * (draw - 1 / 3)
            if detach_action_score:
                score = score.detach()
            policy = policy + RISK_ACTION_LOGIT_SCALE * score
        return policy, self.wdl_head(hidden), action_wdl


class DeckModel(nn.Module):
    """Encode each hand as a set, then predict WDL for the candidate matchup."""

    def __init__(
        self, width: int = 192, blocks: int = 3, matchup_features: bool = False,
        observed_calibration: bool = False,
    ):
        super().__init__()
        card_width = max(width // 2, 16)
        self.card_encoder = nn.Sequential(
            nn.Linear(DECK_CARD_SIZE, card_width),
            nn.GELU(),
            nn.Linear(card_width, width),
            nn.GELU(),
        )
        self.context_projection = nn.Linear(DECK_CONTEXT_SIZE, width)
        self.backbone = ResMLP(3, width, blocks)
        self.wdl_head = nn.Linear(width, 3)
        if matchup_features:
            self.matchup_projection = nn.Linear(16, card_width, bias=False)
            nn.init.zeros_(self.matchup_projection.weight)
            self.register_buffer("rank_values", torch.arange(1, RANK_VALUES + 1, dtype=torch.float32),
                                 persistent=False)
        else:
            self.matchup_projection = None
        self.register_buffer(
            "observed_wdl_calibration", torch.tensor([1.0, 0.0, 0.0, 0.0]) if observed_calibration else None,
        )

    def _card_matchup(
        self, cards: torch.Tensor, rivals: torch.Tensor, context: torch.Tensor,
    ) -> torch.Tensor:
        ranks = cards[..., 2:CARD_SIZE].unflatten(-1, (4, RANK_VALUES)) @ self.rank_values
        opposite = (rivals[..., 2:CARD_SIZE].unflatten(-1, (4, RANK_VALUES))
                    @ self.rank_values).roll(shifts=2, dims=-1)
        reverse = context[:, RULE_INDEX["reverse"], None, None, None] > 0
        fallen_ace = context[:, RULE_INDEX["fallen_ace"], None, None, None] > 0
        mine, theirs = ranks.unsqueeze(2), opposite.unsqueeze(1)
        higher, lower = mine > theirs, mine < theirs
        high_beats_ace, ace_beats_high = (
            (mine == RANK_VALUES) & (theirs == 1),
            (mine == 1) & (theirs == RANK_VALUES),
        )
        normal_attack = higher | (fallen_ace & ace_beats_high)
        reverse_attack = lower | (fallen_ace & high_beats_ace)
        attack = (~reverse & normal_attack) | (reverse & reverse_attack)
        exposure = (reverse & normal_attack) | (~reverse & reverse_attack)
        visible = rivals[:, None, :, :1]
        count = visible.sum(dim=2).clamp_min(1.0)
        rates = tuple((comparison * visible).sum(dim=2) / count
                      for comparison in (attack, exposure, mine == theirs))
        return torch.cat((ranks / RANK_VALUES, *rates), dim=-1)

    def _encode_hand(
        self, cards: torch.Tensor, rivals: torch.Tensor, context: torch.Tensor,
    ) -> torch.Tensor:
        if self.matchup_projection is None:
            projected = self.card_encoder(cards)
        else:
            projected = self.card_encoder[0](cards) + self.matchup_projection(
                self._card_matchup(cards, rivals, context)
            )
            for layer in list(self.card_encoder)[1:]:
                projected = layer(projected)
        return (projected * cards[..., :1]).sum(dim=1)

    def forward(
        self,
        own_cards: torch.Tensor,
        opponent_cards: torch.Tensor,
        context: torch.Tensor,
    ) -> torch.Tensor:
        own = self._encode_hand(own_cards, opponent_cards, context)
        opponent = self._encode_hand(opponent_cards, own_cards, context)
        tokens = torch.stack((own, opponent, self.context_projection(context)), dim=1)
        logits = self.wdl_head(self.backbone(tokens).mean(dim=1))
        if self.observed_wdl_calibration is not None:
            observed = context[:, len(RULES) + 1:len(RULES) + 2]
            scale, offsets = self.observed_wdl_calibration[:1], self.observed_wdl_calibration[1:]
            logits = logits + observed * (logits * (scale - 1) + offsets)
        return logits
