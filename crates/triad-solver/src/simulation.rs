//! Stateful simulation and bounded, zero-sum teacher labels.

use std::collections::BTreeMap;

use num_rational::BigRational;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

use crate::exact::Exact;
use crate::game::{ALL_CARDS, Action, GameCard, MAX_REMATCHES, Position};
use crate::setup::THREE_REVEALS;
use crate::{Card, Rule, Side, SolveError, SolveRequest, Wdl, fraction_as_float};

pub const ACTION_COUNT: usize = 45;
const SNAPSHOT_VERSION: u8 = 1;

/// Simulator truth. Expose observations, rather than the snapshot, to players.
#[derive(Clone)]
pub struct Game {
    position: Position,
    pending_reveal: Option<Side>,
    rng: ChaCha8Rng,
}

#[derive(Serialize, Deserialize)]
struct Snapshot {
    version: u8,
    position: Position,
    pending_reveal: Option<Side>,
    rng: ChaCha8Rng,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct BoardCell {
    pub card: Card,
    pub owner: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Observation {
    pub board: [Option<BoardCell>; 9],
    pub hands: [[Option<Card>; 5]; 2],
    pub remaining: [usize; 2],
    pub revealed: [usize; 2],
    pub rules: Vec<Rule>,
    pub first: usize,
    pub turn: usize,
    pub round: usize,
    pub forced: Option<usize>,
    pub viewer: usize,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ChanceKind {
    ForcedSlot,
    Reveal(Side),
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ExactLabel {
    pub value: f64,
    pub wdl: [f64; 3],
    pub action_values: BTreeMap<usize, f64>,
    pub action_wdl: BTreeMap<usize, [f64; 3]>,
    pub optimal_actions: Vec<usize>,
    pub nodes: u64,
}

impl Game {
    pub fn new(
        request: &SolveRequest,
        seed: u64,
        draft_choices: [Option<[u8; 3]>; 2],
        resolved_opponent: Option<[Card; 5]>,
    ) -> Result<Self, SolveError> {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let position = request.prepare()?.sample_start_with(
            &mut rng,
            draft_choices,
            resolved_opponent,
        )?;
        Ok(Self::from_position(position, rng))
    }

    pub fn enumerate_starts(
        request: &SolveRequest,
        limit: usize,
        seed: u64,
        draft_choices: [Option<[u8; 3]>; 2],
        resolved_opponent: Option<[Card; 5]>,
    ) -> Result<Option<Vec<(Self, f64)>>, SolveError> {
        let rng = ChaCha8Rng::seed_from_u64(seed);
        let starts = request
            .prepare()?
            .training_starts(limit, draft_choices, resolved_opponent)?;
        Ok(starts.map(|starts| {
            starts
                .into_iter()
                .map(|(position, weight)| {
                    (
                        Self::from_position(position, rng.clone()),
                        fraction_as_float(&weight),
                    )
                })
                .collect()
        }))
    }

    fn from_position(position: Position, rng: ChaCha8Rng) -> Self {
        let pending_reveal = (position.round > 0
            && position.board.iter().all(Option::is_none)
            && position.rules.has(Rule::ThreeOpen))
        .then_some(Side::Me);
        Self {
            position,
            pending_reveal,
            rng,
        }
    }

    pub fn turn(&self) -> Side {
        self.position.turn
    }

    pub fn observe(&self, viewer: Side, full: bool) -> Observation {
        let position = &self.position;
        let hands = std::array::from_fn(|side| {
            let visible = if full || side == viewer.index() {
                ALL_CARDS
            } else {
                position.revealed[side] | !position.remaining[side]
            };
            std::array::from_fn(|slot| {
                (visible & (1 << slot) != 0)
                    .then(|| card(position.cards[usize::from(position.hands[side][slot])]))
            })
        });
        Observation {
            board: position.board.map(|cell| {
                cell.map(|placed| BoardCell {
                    card: card(position.cards[usize::from(placed.card)]),
                    owner: placed.owner.index(),
                })
            }),
            hands,
            remaining: position.remaining.map(usize::from),
            revealed: position.revealed.map(usize::from),
            rules: Rule::ALL
                .into_iter()
                .filter(|&rule| position.rules.has(rule))
                .collect(),
            first: position.first.index(),
            turn: position.turn.index(),
            round: usize::from(position.round),
            forced: (full || position.turn == viewer)
                .then_some(position.forced.map(usize::from))
                .flatten(),
            viewer: viewer.index(),
        }
    }

    pub fn legal_actions(&self) -> Vec<usize> {
        if self.pending_reveal.is_some() {
            return Vec::new();
        }
        self.position
            .legal_actions()
            .into_iter()
            .map(action_id)
            .collect()
    }

    pub fn step(&mut self, action: usize) -> Result<(), SolveError> {
        let id = action;
        let action = Action {
            slot: (action / 9) as u8,
            cell: (action % 9) as u8,
        };
        if id >= ACTION_COUNT
            || self.pending_reveal.is_some()
            || !self.position.legal_actions().contains(&action)
        {
            return Err(SolveError::new(
                "action",
                format!("{id} is not legal at the current state"),
            ));
        }
        self.position = self.position.play(action).0;
        if let Some(next) = self.position.rematch() {
            self.position = next;
            self.pending_reveal = next.rules.has(Rule::ThreeOpen).then_some(Side::Me);
        }
        Ok(())
    }

    pub fn scores(&self) -> Option<[u8; 2]> {
        self.position.full().then(|| self.position.scores())
    }

    pub fn chance_kind(&self) -> Option<ChanceKind> {
        if let Some(side) = self.pending_reveal {
            return Some(ChanceKind::Reveal(side));
        }
        self.position
            .forced_slots()
            .next()
            .map(|_| ChanceKind::ForcedSlot)
    }

    fn chance_events(&self) -> arrayvec::ArrayVec<usize, 10> {
        match self.chance_kind() {
            Some(ChanceKind::Reveal(_)) => (0..THREE_REVEALS.len()).collect(),
            Some(ChanceKind::ForcedSlot) => {
                self.position.forced_slots().map(usize::from).collect()
            }
            None => arrayvec::ArrayVec::new(),
        }
    }

    pub fn chance_outcomes(&self) -> Vec<(usize, f64)> {
        let events = self.chance_events();
        let probability = 1.0 / events.len() as f64;
        events.into_iter().map(|event| (event, probability)).collect()
    }

    pub fn apply_chance(&mut self, outcome: usize) -> Result<(), SolveError> {
        if !self.chance_events().contains(&outcome) {
            return Err(SolveError::new(
                "chance",
                format!("{outcome} is not an outcome at the current state"),
            ));
        }
        self.advance_chance(outcome);
        Ok(())
    }

    fn advance_chance(&mut self, outcome: usize) {
        if let Some(side) = self.pending_reveal {
            self.position.revealed[side.index()] |= THREE_REVEALS[outcome];
            self.pending_reveal = (side == Side::Me).then_some(Side::Opponent);
        } else {
            self.position.forced = Some(outcome as u8);
        }
    }

    pub fn sample_chance(&mut self) {
        while self.sample_chance_event().is_some() {}
    }

    pub fn sample_chance_event(&mut self) -> Option<usize> {
        let outcomes = self.chance_events();
        if outcomes.is_empty() {
            return None;
        }
        let outcome = outcomes[self.rng.random_range(0..outcomes.len())];
        self.advance_chance(outcome);
        Some(outcome)
    }

    /// Complete, deterministic game-state identity. The RNG is part of snapshots only.
    pub fn state_key(&self) -> Vec<u8> {
        let pos = &self.position;
        let mut key = Vec::with_capacity(80);
        for card in pos.cards {
            key.extend(card.sides);
            key.extend(card.kind.to_le_bytes());
        }
        key.extend(pos.hands.into_iter().flatten());
        key.extend(pos.packed_board().to_le_bytes());
        key.extend(pos.remaining);
        key.extend(pos.revealed);
        key.extend(pos.rules.0.to_le_bytes());
        key.extend([
            pos.turn as u8,
            pos.first as u8,
            pos.round,
            pos.forced.unwrap_or(u8::MAX),
            self.pending_reveal.map(|side| side as u8).unwrap_or(u8::MAX),
        ]);
        key
    }

    pub fn snapshot(&self) -> String {
        serde_json::to_string(&Snapshot {
            version: SNAPSHOT_VERSION,
            position: self.position,
            pending_reveal: self.pending_reveal,
            rng: self.rng.clone(),
        })
        .expect("simulator state is JSON serializable")
    }

    pub fn from_snapshot(snapshot: &str) -> Result<Self, SolveError> {
        let snapshot: Snapshot = serde_json::from_str(snapshot)
            .map_err(|error| SolveError::new("snapshot", error.to_string()))?;
        let position = snapshot.position;
        if snapshot.version != SNAPSHOT_VERSION {
            return Err(SolveError::new("snapshot", "unsupported version"));
        }
        validate_position(&position, snapshot.pending_reveal)?;
        Ok(Self {
            position,
            pending_reveal: snapshot.pending_reveal,
            rng: snapshot.rng,
        })
    }

    pub fn exact(&self, node_limit: u64, cache_limit: usize) -> Option<ExactLabel> {
        self.exact_with(&mut Exact::zero_sum(node_limit, cache_limit))
    }

    pub fn exact_batch(games: &[Self], node_limit: u64, cache_limit: usize) -> Vec<Option<ExactLabel>> {
        let mut search = Exact::zero_sum(node_limit, cache_limit);
        games.iter().map(|game| game.exact_with(&mut search)).collect()
    }

    /// Search each full-information outcome from its current actor's perspective.
    /// Exhausting the per-game node budget yields no label for that game.
    pub fn exact_outcomes(
        games: &[Self],
        node_limit: u64,
        cache_limit: usize,
    ) -> Vec<Option<[f64; 3]>> {
        let mut search = Exact::zero_sum(node_limit, cache_limit);
        games
            .iter()
            .map(|game| {
                search.reset_budget();
                search
                    .zero_sum_outcome(&game.position)
                    .ok()
                    .map(|wdl| probabilities(&wdl, game.turn()))
            })
            .collect()
    }

    fn exact_with(&self, search: &mut Exact) -> Option<ExactLabel> {
        search.reset_budget();
        let result = search.analyze(&self.position).ok()?;
        let side = self.turn();
        let utility = |wdl: &Wdl| match side {
            Side::Me => &wdl.win - &wdl.loss,
            Side::Opponent => &wdl.loss - &wdl.win,
        };
        let best = utility(&result.outcome);
        let wdl = probabilities(&result.outcome, side);
        let mut action_values = BTreeMap::new();
        let mut action_wdl = BTreeMap::new();
        let mut optimal_actions = Vec::new();
        if self.pending_reveal.is_none() {
            for (action, outcome) in result.candidates {
                let value: BigRational = utility(&outcome);
                let action = action_id(action);
                if value == best {
                    optimal_actions.push(action);
                }
                action_values.insert(action, fraction_as_float(&value));
                action_wdl.insert(action, probabilities(&outcome, side));
            }
        }
        Some(ExactLabel {
            value: fraction_as_float(&best),
            wdl,
            action_values,
            action_wdl,
            optimal_actions,
            nodes: search.nodes,
        })
    }
}

fn probabilities(wdl: &Wdl, side: Side) -> [f64; 3] {
    let values = match side {
        Side::Me => [&wdl.win, &wdl.draw, &wdl.loss],
        Side::Opponent => [&wdl.loss, &wdl.draw, &wdl.win],
    };
    values.map(fraction_as_float)
}

fn action_id(action: Action) -> usize {
    usize::from(action.slot) * 9 + usize::from(action.cell)
}

fn card(game_card: GameCard) -> Card {
    Card {
        sides: game_card.sides,
        kind: game_card.kind,
    }
}

fn validate_position(pos: &Position, reveal: Option<Side>) -> Result<(), SolveError> {
    let invalid = || SolveError::new("snapshot", "invalid simulator position");
    let rule_mask = (1 << Rule::ALL.len()) - 1;
    if pos
        .cards
        .iter()
        .flat_map(|card| &card.sides)
        .any(|rank| !(1..=10).contains(rank))
        || pos.rules.0 & !rule_mask != 0
        || pos.round > MAX_REMATCHES
        || pos.round > 0 && !pos.rules.has(Rule::SuddenDeath)
        || pos
            .remaining
            .iter()
            .chain(&pos.revealed)
            .any(|mask| mask & !ALL_CARDS != 0)
    {
        return Err(invalid());
    }
    let mut hand_cards = 0_u16;
    let mut played_cards = 0_u16;
    for (side, hand) in pos.hands.iter().enumerate() {
        for (slot, &id) in hand.iter().enumerate() {
            if id >= 10 || hand_cards & (1 << id) != 0 {
                return Err(invalid());
            }
            hand_cards |= 1 << id;
            if pos.remaining[side] & (1 << slot) == 0 {
                played_cards |= 1 << id;
            }
        }
    }
    for placed in pos.board.iter().flatten() {
        if placed.card >= 10 || played_cards & (1 << placed.card) == 0 {
            return Err(invalid());
        }
        played_cards ^= 1 << placed.card;
    }
    let first_played = 5 - pos.remaining[pos.first.index()].count_ones();
    let second_played = 5 - pos.remaining[pos.first.other().index()].count_ones();
    let expected_turn = if first_played == second_played {
        pos.first
    } else {
        pos.first.other()
    };
    if played_cards != 0
        || !(second_played..=second_played + 1).contains(&first_played)
        || pos.turn != expected_turn
        || pos.forced.is_some_and(|slot| {
            slot >= 5
                || !pos.rules.has(Rule::Chaos)
                || pos.full()
                || pos.remaining[pos.turn.index()] & (1 << slot) == 0
        })
        || reveal.is_some()
            && (pos.round == 0
                || !pos.rules.has(Rule::ThreeOpen)
                || first_played != 0
                || second_played != 0)
    {
        return Err(invalid());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::Rules;

    fn game(rules: &[Rule]) -> Game {
        let cards = [
            GameCard {
                sides: [5; 4],
                kind: 0,
            };
            10
        ];
        Game::from_position(
            Position::new(cards, Rules::from_rules(rules), Side::Me),
            ChaCha8Rng::seed_from_u64(7),
        )
    }

    #[test]
    fn chance_and_snapshot_keep_hidden_slots_private() {
        let mut game = game(&[Rule::Chaos]);
        assert!(game.legal_actions().is_empty());
        assert_eq!(game.chance_kind(), Some(ChanceKind::ForcedSlot));
        assert_eq!(
            game.chance_outcomes(),
            [(0, 0.2), (1, 0.2), (2, 0.2), (3, 0.2), (4, 0.2)]
        );
        game.apply_chance(3).unwrap();
        assert_eq!(game.observe(Side::Me, false).forced, Some(3));
        assert_eq!(game.observe(Side::Opponent, false).forced, None);
        assert_eq!(
            game.observe(Side::Opponent, false).hands[0],
            [const { None }; 5]
        );
        assert_eq!(game.legal_actions(), (27..36).collect::<Vec<_>>());
        let original = game.state_key();
        assert!(game.step(ACTION_COUNT).is_err());
        assert_eq!(game.state_key(), original);

        game.step(31).unwrap();
        let visible = game.observe(Side::Opponent, false);
        assert!(visible.hands[0][3].is_some());
        assert_eq!(visible.remaining, [0b1_0111, 0b1_1111]);
        assert_eq!(visible.board[4].as_ref().unwrap().owner, 0);
        let mut restored = Game::from_snapshot(&game.snapshot()).unwrap();
        assert_eq!(game.state_key(), restored.state_key());
        game.sample_chance();
        restored.sample_chance();
        assert_eq!(game.state_key(), restored.state_key());
    }

    #[test]
    fn rematch_preserves_turn_and_exposes_public_reveal_events() {
        let mut game = game(&[Rule::SuddenDeath, Rule::ThreeOpen]);
        for round in 0..=MAX_REMATCHES {
            for _ in 0..9 {
                game.step(game.legal_actions()[0]).unwrap();
            }
            if round == MAX_REMATCHES {
                assert_eq!(game.scores(), Some([5, 5]));
                break;
            }
            assert_eq!(game.scores(), None);
            let first = game.observe(game.turn(), false).first;
            assert_eq!(first, usize::from((round + 1) % 2));
            assert_eq!(game.chance_kind(), Some(ChanceKind::Reveal(Side::Me)));
            assert!(game.legal_actions().is_empty());
            game.apply_chance(0).unwrap();
            assert_eq!(
                game.chance_kind(),
                Some(ChanceKind::Reveal(Side::Opponent))
            );
            game.apply_chance(9).unwrap();
            assert_eq!(game.chance_kind(), None);
        }
    }

    #[test]
    fn exact_batch_labels_legal_actions_and_honors_node_budget() {
        let mut game = game(&[Rule::Chaos]);
        for _ in 0..7 {
            game.sample_chance();
            game.step(game.legal_actions()[0]).unwrap();
        }
        game.sample_chance();
        let legal = game.legal_actions();
        let label = game.exact(100, 32).unwrap();
        assert_eq!(
            label.action_values.keys().copied().collect::<Vec<_>>(),
            legal
        );
        assert_eq!(label.optimal_actions, legal);
        assert_eq!(label.wdl, [0.0, 1.0, 0.0]);
        assert_eq!(
            label.action_wdl,
            legal.iter().map(|&action| (action, [0.0, 1.0, 0.0])).collect()
        );
        assert!(game.exact(1, 32).is_none());
        let labels = Game::exact_batch(&[game.clone(), game], 100, 32);
        for actual in labels {
            let actual = actual.unwrap();
            assert_eq!(actual.value, label.value);
            assert_eq!(actual.action_values, label.action_values);
            assert_eq!(actual.action_wdl, label.action_wdl);
        }
    }

    #[test]
    fn exact_action_wdl_is_relative_to_the_acting_side() {
        let mut game = game(&[]);
        for card in &mut game.position.cards[5..] {
            card.sides = [10; 4];
        }
        for _ in 0..7 {
            game.step(game.legal_actions()[0]).unwrap();
        }
        assert_eq!(game.turn(), Side::Opponent);
        let label = game.exact(100, 32).unwrap();
        assert_eq!(label.wdl, [1.0, 0.0, 0.0]);
        assert_eq!(label.action_wdl.len(), game.legal_actions().len());
        for (action, wdl) in label.action_wdl {
            assert_eq!(wdl, [1.0, 0.0, 0.0]);
            assert_eq!(label.action_values[&action], 1.0);
        }
    }

    #[test]
    fn exact_outcomes_match_fractional_chaos_labels_for_both_actors() {
        let cards = [
            [4, 10, 9, 6],
            [9, 3, 7, 3],
            [2, 5, 10, 8],
            [4, 4, 2, 3],
            [3, 6, 5, 3],
            [10, 5, 5, 6],
            [5, 8, 5, 3],
            [5, 4, 5, 7],
            [8, 3, 3, 6],
            [3, 1, 7, 1],
        ]
        .map(|sides| GameCard { sides, kind: 1 });
        let rules = Rules::from_rules(&[Rule::Chaos, Rule::Same]);
        let games: Vec<_> = [Side::Me, Side::Opponent]
            .into_iter()
            .flat_map(|first| {
                let mut cards = cards;
                cards.rotate_left(first.index() * 5);
                let mut game = Game::from_position(
                    Position::new(cards, rules, first),
                    ChaCha8Rng::seed_from_u64(0),
                );
                for action in [28, 29, 25, 15, 9, 41] {
                    game.apply_chance(action / 9).unwrap();
                    game.step(action).unwrap();
                }
                let mut with_slot = game.clone();
                with_slot.apply_chance(0).unwrap();
                [game, with_slot]
            })
            .collect();
        let actual = Game::exact_outcomes(&games, 10_000, 512);
        assert_eq!(
            actual,
            [
                Some([0.25, 0.75, 0.0]),
                Some([0.5, 0.5, 0.0]),
                Some([0.25, 0.75, 0.0]),
                Some([0.5, 0.5, 0.0]),
            ]
        );
        let labeled = Game::exact_batch(&games, 10_000, 512);
        let labeled: Vec<_> = labeled
            .into_iter()
            .map(|label| label.map(|value| value.wdl))
            .collect();
        assert_eq!(actual, labeled);
        assert_eq!(Game::exact_outcomes(&games, 1, 0), [None; 4]);
    }

    #[test]
    fn enumeration_preserves_conditional_prior_weights() {
        let request = serde_json::from_str(include_str!(
            "../../../examples/observed-position.json"
        ))
        .unwrap();
        assert!(
            Game::enumerate_starts(&request, 1, 0, [None; 2], None)
                .unwrap()
                .is_none()
        );
        let outcomes = Game::enumerate_starts(&request, 2, 0, [None; 2], None)
            .unwrap()
            .unwrap();
        assert_eq!(outcomes.len(), 2);
        assert_eq!(outcomes[0].1, 2.0 / 3.0);
        assert_eq!(outcomes[1].1, 1.0 / 3.0);
        assert_eq!(
            outcomes[0].0.observe(Side::Me, false),
            outcomes[1].0.observe(Side::Me, false)
        );
        assert_ne!(outcomes[0].0.state_key(), outcomes[1].0.state_key());
    }
}
