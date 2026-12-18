use arrayvec::ArrayVec;
use serde::{Deserialize, Serialize};

use crate::{Rule, Side};

pub(crate) const ALL_CARDS: u8 = 0b1_1111;
pub(crate) const MAX_REMATCHES: u8 = 5;
const MISSING: u8 = 9;
const NEIGHBORS: [[u8; 4]; 9] = [
    [MISSING, 1, 3, MISSING],
    [MISSING, 2, 4, 0],
    [MISSING, MISSING, 5, 1],
    [0, 4, 6, MISSING],
    [1, 5, 7, 3],
    [2, MISSING, 8, 4],
    [3, 7, MISSING, MISSING],
    [4, 8, MISSING, 6],
    [5, MISSING, MISSING, 7],
];

#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq, Serialize, Deserialize)]
pub(crate) struct Rules(pub u16);

impl Rules {
    pub(crate) fn has(self, rule: Rule) -> bool {
        self.0 & (1 << rule as u16) != 0
    }

    pub(crate) fn from_rules(rules: &[Rule]) -> Self {
        Self(
            rules
                .iter()
                .fold(0, |mask, &rule| mask | (1 << rule as u16)),
        )
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq, Serialize, Deserialize)]
pub(crate) struct GameCard {
    pub(crate) sides: [u8; 4],
    pub(crate) kind: u16,
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq, Serialize, Deserialize)]
pub(crate) struct Placed {
    pub(crate) card: u8,
    pub(crate) owner: Side,
}

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub(crate) struct Action {
    pub(crate) slot: u8,
    pub(crate) cell: u8,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub(crate) struct Position {
    pub(crate) cards: [GameCard; 10],
    pub(crate) hands: [[u8; 5]; 2],
    pub(crate) board: [Option<Placed>; 9],
    pub(crate) remaining: [u8; 2],
    pub(crate) turn: Side,
    pub(crate) first: Side,
    pub(crate) round: u8,
    pub(crate) forced: Option<u8>,
    pub(crate) rules: Rules,
    pub(crate) revealed: [u8; 2],
}

impl Position {
    pub(crate) fn new(cards: [GameCard; 10], rules: Rules, first: Side) -> Self {
        Self {
            cards,
            hands: [[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]],
            board: [None; 9],
            remaining: [ALL_CARDS; 2],
            turn: first,
            first,
            round: 0,
            forced: None,
            rules,
            revealed: [0; 2],
        }
    }

    pub(crate) fn legal_actions(&self) -> ArrayVec<Action, 45> {
        let mut actions = ArrayVec::new();
        let mut cards = self.remaining[self.turn.index()];
        if self.rules.has(Rule::Chaos) {
            cards &= self.forced.map_or(0, |slot| 1 << slot);
        } else if self.rules.has(Rule::Order) {
            cards &= cards.wrapping_neg();
        }

        while cards != 0 {
            let slot = cards.trailing_zeros() as u8;
            cards &= cards - 1;
            for (cell, occupant) in self.board.iter().enumerate() {
                if occupant.is_none() {
                    actions.push(Action {
                        slot,
                        cell: cell as u8,
                    });
                }
            }
        }
        actions
    }

    pub(crate) fn forced_slots(&self) -> impl Iterator<Item = u8> {
        let cards = if self.rules.has(Rule::Chaos) && self.forced.is_none() && !self.full() {
            self.remaining[self.turn.index()]
        } else {
            0
        };
        (0..5).filter(move |&slot| cards & (1 << slot) != 0)
    }

    pub(crate) fn play(&self, action: Action) -> (Self, u8) {
        let mut next = *self;
        let cell = usize::from(action.cell);
        let slot = usize::from(action.slot);
        let owner = self.turn;
        let owner_index = owner.index();
        let card = self.hands[owner_index][slot];
        let ranks = self.effective_sides(card);
        let reverse = self.rules.has(Rule::Reverse);
        let fallen_ace = self.rules.has(Rule::FallenAce);
        let same = self.rules.has(Rule::Same);
        let plus = self.rules.has(Rule::Plus);

        next.board[cell] = Some(Placed { card, owner });
        next.remaining[owner_index] &= !(1 << slot);
        next.turn = owner.other();
        next.forced = None;

        let mut enemies = 0_u8;
        let mut ordinary = 0_u8;
        let mut matches = 0_u8;
        let mut sums = [0_u8; 4];
        for (direction, &adjacent) in NEIGHBORS[cell].iter().enumerate() {
            if adjacent == MISSING {
                continue;
            }
            let Some(placed) = self.board[usize::from(adjacent)] else {
                continue;
            };
            let mine = ranks[direction];
            let theirs = self.effective_sides(placed.card)[direction ^ 2];
            let direction_bit = 1 << direction;
            if same && mine == theirs {
                matches |= direction_bit;
            }
            if plus {
                sums[direction] = mine + theirs;
            }
            if placed.owner != owner {
                enemies |= direction_bit;
                if beats(mine, theirs, reverse, fallen_ace) {
                    ordinary |= direction_bit;
                }
            }
        }

        let mut special = if matches.count_ones() >= 2 {
            matches
        } else {
            0
        };
        if plus {
            for (direction, &sum) in sums.iter().enumerate() {
                if sum != 0 {
                    for (other, &other_sum) in sums.iter().enumerate().skip(direction + 1) {
                        if sum == other_sum {
                            special |= (1 << direction) | (1 << other);
                        }
                    }
                }
            }
        }
        // Friendly neighbors can complete either pattern. Only flipped enemies seed Combo.
        special &= enemies;
        let direct = ordinary | special;
        let mut captured = direct.count_ones() as u8;
        let mut combo = 0_u16;
        for (direction, &adjacent) in NEIGHBORS[cell].iter().enumerate() {
            if direct & (1 << direction) != 0 {
                let index = usize::from(adjacent);
                next.board[index].as_mut().unwrap().owner = owner;
                if special & (1 << direction) != 0 {
                    combo |= 1 << index;
                }
            }
        }

        while combo != 0 {
            let source = combo.trailing_zeros() as usize;
            combo &= combo - 1;
            let source_sides = self.effective_sides(next.board[source].unwrap().card);
            for (direction, &adjacent) in NEIGHBORS[source].iter().enumerate() {
                if adjacent == MISSING {
                    continue;
                }
                let index = usize::from(adjacent);
                let Some(placed) = next.board[index].as_mut() else {
                    continue;
                };
                if placed.owner != owner
                    && beats(
                        source_sides[direction],
                        self.effective_sides(placed.card)[direction ^ 2],
                        reverse,
                        false,
                    )
                {
                    placed.owner = owner;
                    captured += 1;
                    combo |= 1 << index;
                }
            }
        }
        (next, captured)
    }

    pub(crate) fn scores(&self) -> [u8; 2] {
        let mut scores = self.remaining.map(|hand| hand.count_ones() as u8);
        for placed in self.board.iter().flatten() {
            scores[placed.owner.index()] += 1;
        }
        scores
    }

    pub(crate) fn full(&self) -> bool {
        (self.remaining[0].count_ones() + self.remaining[1].count_ones()) == 1
    }

    pub(crate) fn rematch(&self) -> Option<Self> {
        if !self.full()
            || !self.rules.has(Rule::SuddenDeath)
            || self.round >= MAX_REMATCHES
            || self.scores() != [5, 5]
        {
            return None;
        }

        let mut next = Self::new(self.cards, self.rules, self.first.other());
        let mut written = [0; 2];
        for placed in self.board.iter().flatten() {
            let owner = placed.owner.index();
            next.hands[owner][written[owner]] = placed.card;
            next.revealed[owner] |= 1 << written[owner];
            written[owner] += 1;
        }
        let second = self.first.other().index();
        let unused_slot = self.remaining[second].trailing_zeros() as usize;
        next.hands[second][written[second]] = self.hands[second][unused_slot];
        if self.revealed[second] & (1 << unused_slot) != 0 {
            next.revealed[second] |= 1 << written[second];
        }
        next.round = self.round + 1;
        Some(next)
    }

    pub(crate) fn packed_board(&self) -> u64 {
        let mut packed = 0;
        for (index, cell) in self.board.iter().enumerate() {
            if let Some(placed) = cell {
                let bits = u64::from(placed.card + 1) | ((placed.owner.index() as u64) << 4);
                packed |= bits << (index * 5);
            }
        }
        packed
    }

    fn effective_sides(&self, card: u8) -> [u8; 4] {
        let card = self.cards[usize::from(card)];
        let ascension = self.rules.has(Rule::Ascension);
        let descension = self.rules.has(Rule::Descension);
        if card.kind == 0 || (!ascension && !descension) {
            return card.sides;
        }

        let count = self
            .board
            .iter()
            .flatten()
            .filter(|placed| self.cards[usize::from(placed.card)].kind == card.kind)
            .count() as u8;
        if ascension {
            card.sides.map(|rank| (rank + count).min(10))
        } else {
            card.sides.map(|rank| rank.saturating_sub(count).max(1))
        }
    }
}

fn beats(attacker: u8, defender: u8, reverse: bool, fallen_ace: bool) -> bool {
    if reverse {
        attacker < defender || (fallen_ace && attacker == 10 && defender == 1)
    } else {
        attacker > defender || (fallen_ace && attacker == 1 && defender == 10)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn position(rules: &[Rule]) -> Position {
        Position::new(
            [GameCard {
                sides: [5; 4],
                kind: 0,
            }; 10],
            Rules::from_rules(rules),
            Side::Me,
        )
    }

    fn place_fixture(state: &mut Position, cell: usize, card: u8, owner: Side, sides: [u8; 4]) {
        state.cards[usize::from(card)].sides = sides;
        state.board[cell] = Some(Placed { card, owner });
    }

    fn play_center(state: &Position) -> (Position, u8) {
        state.play(Action { slot: 0, cell: 4 })
    }

    #[test]
    fn ordinary_capture_does_not_seed_combo() {
        let mut state = position(&[Rule::Same]);
        place_fixture(&mut state, 0, 5, Side::Opponent, [2; 4]);
        place_fixture(&mut state, 3, 6, Side::Opponent, [8, 2, 1, 1]);

        let (after, captures) = play_center(&state);

        assert_eq!(captures, 1);
        assert_eq!(after.board[0].unwrap().owner, Side::Opponent);
        assert_eq!(after.board[3].unwrap().owner, Side::Me);
    }

    #[test]
    fn same_and_plus_capture_with_friendly_matches() {
        let mut state = position(&[Rule::Same, Rule::Plus]);
        state.cards[0].sides = [4, 2, 5, 3];
        place_fixture(&mut state, 1, 5, Side::Opponent, [1, 1, 4, 1]);
        place_fixture(&mut state, 5, 6, Side::Opponent, [1, 1, 1, 8]);
        place_fixture(&mut state, 7, 1, Side::Me, [5, 1, 1, 1]);
        place_fixture(&mut state, 3, 2, Side::Me, [1, 7, 1, 1]);

        let (after, captures) = play_center(&state);

        assert_eq!(captures, 2);
        assert_eq!(after.board[1].unwrap().owner, Side::Me);
        assert_eq!(after.board[5].unwrap().owner, Side::Me);
    }

    #[test]
    fn combo_chains_across_multiple_cards() {
        let mut state = position(&[Rule::Same]);
        state.cards[0].sides = [1, 1, 3, 5];
        place_fixture(&mut state, 3, 5, Side::Opponent, [9, 5, 1, 1]);
        place_fixture(&mut state, 0, 6, Side::Opponent, [1, 8, 2, 1]);
        place_fixture(&mut state, 1, 7, Side::Opponent, [1, 9, 9, 2]);
        place_fixture(&mut state, 2, 8, Side::Opponent, [1, 1, 1, 2]);
        place_fixture(&mut state, 7, 1, Side::Me, [3, 1, 1, 1]);

        let (after, captures) = play_center(&state);

        assert_eq!(captures, 4);
        assert!(
            after
                .board
                .iter()
                .flatten()
                .all(|card| card.owner == Side::Me)
        );
    }

    #[test]
    fn reverse_applies_during_combo() {
        let mut state = position(&[Rule::Same, Rule::Reverse]);
        place_fixture(&mut state, 0, 5, Side::Opponent, [2; 4]);
        place_fixture(&mut state, 1, 6, Side::Opponent, [5, 5, 5, 1]);
        place_fixture(&mut state, 7, 1, Side::Me, [5; 4]);

        let (after, captures) = play_center(&state);

        assert_eq!(captures, 2);
        assert_eq!(after.board[0].unwrap().owner, Side::Me);
    }

    #[test]
    fn fallen_ace_adds_a_direct_capture_condition() {
        for (rules, attacker, defender) in [
            (&[Rule::FallenAce][..], 1, 10),
            (&[Rule::FallenAce], 10, 1),
            (&[Rule::FallenAce, Rule::Reverse], 10, 1),
            (&[Rule::FallenAce, Rule::Reverse], 1, 10),
        ] {
            let mut state = position(rules);
            state.cards[0].sides[0] = attacker;
            place_fixture(&mut state, 1, 5, Side::Opponent, [5, 5, defender, 5]);
            assert_eq!(play_center(&state).1, 1);
        }

        let mut state = position(&[Rule::Same, Rule::FallenAce]);
        place_fixture(&mut state, 0, 5, Side::Opponent, [5, 10, 5, 5]);
        place_fixture(&mut state, 1, 6, Side::Opponent, [5, 5, 5, 1]);
        place_fixture(&mut state, 7, 1, Side::Me, [5; 4]);
        assert_eq!(play_center(&state).1, 1);
    }

    #[test]
    fn type_modifiers_count_previously_placed_cards_and_clamp_sides() {
        let mut state = position(&[Rule::Ascension]);
        state.cards[0] = GameCard {
            sides: [5, 10, 1, 2],
            kind: 1,
        };
        place_fixture(&mut state, 0, 1, Side::Me, [5; 4]);
        state.cards[1].kind = 1;
        place_fixture(&mut state, 1, 5, Side::Opponent, [5, 5, 6, 5]);
        assert_eq!(state.effective_sides(0), [6, 10, 2, 3]);
        assert_eq!(play_center(&state).1, 0);
        state.cards[5].sides[2] = 5;
        assert_eq!(play_center(&state).1, 1);

        state.rules = Rules::from_rules(&[Rule::Descension]);
        assert_eq!(state.effective_sides(0), [4, 9, 1, 1]);
        assert_eq!(state.effective_sides(5), [5; 4]);
    }

    #[test]
    fn legal_actions_respect_order_and_chaos() {
        let mut state = position(&[Rule::Order]);
        state.remaining[0] = 0b1_1010;
        assert_eq!(state.legal_actions().len(), 9);
        assert!(state.legal_actions().iter().all(|action| action.slot == 1));
        assert_eq!(state.forced_slots().count(), 0);

        state.rules = Rules::from_rules(&[Rule::Chaos]);
        assert!(state.legal_actions().is_empty());
        assert_eq!(state.forced_slots().collect::<Vec<_>>(), [1, 3, 4]);
        state.forced = Some(3);
        assert_eq!(state.forced_slots().count(), 0);
        assert_eq!(state.legal_actions().len(), 9);
        assert!(state.legal_actions().iter().all(|action| action.slot == 3));
        let (next, _) = state.play(Action { slot: 3, cell: 0 });
        assert_eq!(next.forced, None);
    }

    fn finish(mut state: Position) -> Position {
        while !state.full() {
            state = state.play(state.legal_actions()[0]).0;
        }
        state
    }

    #[test]
    fn sudden_death_redeals_controlled_cards_and_stops_after_five_rematches() {
        let mut state = finish(position(&[Rule::SuddenDeath]));
        assert_eq!(state.remaining, [0, 0b1_0000]);
        assert_eq!(state.scores(), [5, 5]);
        state.board[0].as_mut().unwrap().owner = Side::Opponent;
        state.board[1].as_mut().unwrap().owner = Side::Me;

        let next = state.rematch().unwrap();

        assert_eq!(next.hands, [[5, 1, 2, 3, 4], [0, 6, 7, 8, 9]]);
        assert_eq!(next.first, Side::Opponent);
        assert_eq!(next.turn, next.first);
        assert_eq!(next.round, 1);
        assert_eq!(next.board, [None; 9]);
        assert_eq!(next.remaining, [ALL_CARDS; 2]);
        assert_eq!(next.revealed, [ALL_CARDS, 0b0_1111]);
        assert_ne!(state.packed_board(), next.packed_board());

        state.revealed[1] = 0b1_0000;
        assert_eq!(state.rematch().unwrap().revealed, [ALL_CARDS; 2]);

        state = finish(next);
        for round in 2..=5 {
            state = finish(state.rematch().unwrap());
            assert_eq!(state.round, round);
        }
        assert_eq!(state.scores(), [5, 5]);
        assert!(state.rematch().is_none());
    }
}
