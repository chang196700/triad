use std::cmp::{Ordering, Reverse};
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

use arrayvec::ArrayVec;
use num_rational::BigRational;
use num_traits::Zero;

use crate::game::{Action, Position};
use crate::{OpponentPolicy, Rule, Side, Wdl};

pub(crate) struct ExactValue {
    pub(crate) outcome: Wdl,
    pub(crate) candidates: Vec<(Action, Wdl)>,
    pub(crate) variation: Vec<Action>,
}

type Table<T> = HashMap<u128, T, BuildHasherDefault<KeyHasher>>;

#[derive(Default)]
struct KeyHasher(u64);

impl Hasher for KeyHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        self.write_u128(u128::from_ne_bytes(bytes.try_into().expect("u128 key")));
    }

    fn write_u128(&mut self, value: u128) {
        let high = (value >> 64) as u64;
        let mut mixed = (value as u64) ^ high.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        self.0 = mixed ^ (mixed >> 31);
    }
}

#[derive(Clone, Eq, PartialEq)]
struct ContextKey {
    cards: [([u8; 4], u16); 10],
    rules: u16,
}

#[derive(Clone, Copy)]
enum Bound {
    Exact,
    Lower,
    Upper,
}

#[derive(Clone, Copy)]
struct MinimaxEntry {
    score: i8,
    bound: Bound,
    action: Option<Action>,
}

#[derive(Clone, Copy, Default, Eq, Ord, PartialEq, PartialOrd)]
struct Counts {
    win: u64,
    draw: u64,
}

impl Counts {
    fn terminal(scores: [u8; 2]) -> Self {
        Self {
            win: u64::from(scores[0] > scores[1]),
            draw: u64::from(scores[0] == scores[1]),
        }
    }

    fn include(&mut self, other: Self, weight: u64) {
        self.win += other.win * weight;
        self.draw += other.draw * weight;
    }

    fn wdl(self, total: u64) -> Wdl {
        Wdl::from_counts(self.win, self.draw, total - self.win - self.draw)
    }
}

pub(crate) struct Exact {
    policy: OpponentPolicy,
    zero_sum: bool,
    limit: u64,
    cache_limit: usize,
    pub(crate) nodes: u64,
    pub(crate) peak_cache: usize,
    context: Option<ContextKey>,
    minimax: Table<MinimaxEntry>,
    counts: Table<Counts>,
    rational: Table<Wdl>,
}

impl Exact {
    pub(crate) fn new(policy: OpponentPolicy, node_limit: u64, cache_limit: usize) -> Self {
        Self {
            policy,
            zero_sum: false,
            limit: node_limit,
            cache_limit,
            nodes: 0,
            peak_cache: 0,
            context: None,
            minimax: Table::default(),
            counts: Table::default(),
            rational: Table::default(),
        }
    }

    pub(crate) fn zero_sum(node_limit: u64, cache_limit: usize) -> Self {
        let mut search = Self::new(OpponentPolicy::Optimal, node_limit, cache_limit);
        search.zero_sum = true;
        search
    }

    pub(crate) fn reset_budget(&mut self) {
        self.nodes = 0;
    }

    pub(crate) fn analyze(&mut self, pos: &Position) -> Result<ExactValue, ()> {
        self.set_context(pos);
        if matches!(
            self.policy,
            OpponentPolicy::Optimal | OpponentPolicy::Greedy
        ) && !pos.rules.has(Rule::Chaos)
        {
            return self.analyze_minimax(pos);
        }
        if matches!(self.policy, OpponentPolicy::Random)
            && !pos.rules.has(Rule::Chaos)
            && !pos.rules.has(Rule::SuddenDeath)
        {
            return self.analyze_counts(pos);
        }
        self.analyze_rational(pos)
    }

    pub(crate) fn zero_sum_outcome(&mut self, pos: &Position) -> Result<Wdl, ()> {
        debug_assert!(self.zero_sum);
        self.set_context(pos);
        if !pos.rules.has(Rule::Chaos) {
            // A full W/D/L window certifies even a cutoff at either endpoint.
            return Ok(point_wdl(self.alpha_beta(pos, -1, 1)?.0));
        }
        if pos.full() || needs_forced_card(pos) {
            return self.expectimax(pos);
        }
        self.visit()?;
        // Match the labeled root's slot and cell tie order while skipping equivalent actions.
        self.best_expected_child(
            pos.turn,
            weighted_actions(pos)
                .into_iter()
                .map(|(action, _)| pos.play(action).0),
        )
    }

    fn set_context(&mut self, pos: &Position) {
        let context = ContextKey {
            cards: pos.cards.map(|card| (card.sides, card.kind)),
            rules: pos.rules.0,
        };
        if self.context.as_ref() != Some(&context) {
            self.minimax = Table::default();
            self.counts = Table::default();
            self.rational = Table::default();
            self.context = Some(context);
        }
    }

    fn visit(&mut self) -> Result<(), ()> {
        if self.nodes >= self.limit {
            return Err(());
        }
        self.nodes += 1;
        Ok(())
    }

    fn analyze_minimax(&mut self, pos: &Position) -> Result<ExactValue, ()> {
        if pos.full() {
            return Ok(ExactValue {
                outcome: point_wdl(self.alpha_beta(pos, -2, 2)?.0),
                candidates: Vec::new(),
                variation: if self.zero_sum {
                    Vec::new()
                } else {
                    self.minimax_line(*pos, None)?
                },
            });
        }
        self.visit()?;
        let mut actions = pos.legal_actions();
        actions.sort_unstable();
        let mut candidates = Vec::with_capacity(actions.len());
        let mut best = None;
        let mut best_score = if pos.turn == Side::Me { -2 } else { 2 };
        let greedy = (pos.turn == Side::Opponent && matches!(self.policy, OpponentPolicy::Greedy))
            .then(|| greedy_action(pos));
        for action in actions {
            let score = self.alpha_beta(&pos.play(action).0, -2, 2)?.0;
            candidates.push((action, point_wdl(score)));
            if greedy == Some(action)
                || (greedy.is_none() && improves_score(score, best_score, pos.turn))
            {
                best = Some(action);
                best_score = score;
            }
        }
        Ok(ExactValue {
            outcome: point_wdl(best_score),
            candidates,
            variation: if self.zero_sum {
                Vec::new()
            } else {
                self.minimax_line(*pos, best)?
            },
        })
    }

    fn alpha_beta(
        &mut self,
        pos: &Position,
        mut alpha: i8,
        mut beta: i8,
    ) -> Result<(i8, Option<Action>), ()> {
        if pos.full() {
            self.visit()?;
            return match pos.rematch() {
                Some(next) => Ok((self.alpha_beta(&next, alpha, beta)?.0, None)),
                None => Ok((score_point(pos.scores()), None)),
            };
        }

        let key = cache_key(pos);
        let cached = key.and_then(|key| self.minimax.get(&key).copied());
        let alpha_start = alpha;
        let beta_start = beta;
        if let Some(entry) = cached {
            match entry.bound {
                Bound::Exact => return Ok((entry.score, entry.action)),
                Bound::Lower if entry.score >= beta => return Ok((entry.score, entry.action)),
                Bound::Upper if entry.score <= alpha => return Ok((entry.score, entry.action)),
                _ => {}
            }
        }
        self.visit()?;

        let maximize = pos.turn == Side::Me;
        let mut best = if maximize { -2 } else { 2 };
        let mut best_action = None;
        let children = if !maximize && matches!(self.policy, OpponentPolicy::Greedy) {
            let mut actions = ArrayVec::new();
            actions.push((greedy_action(pos), 1));
            actions
        } else {
            weighted_actions(pos)
        };
        for child in ordered_children(pos, children, cached.and_then(|entry| entry.action)) {
            let (score, _) = self.alpha_beta(&child.position, alpha, beta)?;
            if improves_score(score, best, pos.turn) {
                best = score;
                best_action = Some(child.action);
            }
            if maximize {
                alpha = alpha.max(best);
            } else {
                beta = beta.min(best);
            }
            if alpha >= beta || (maximize && best == 1) || (!maximize && best == -1) {
                break;
            }
        }

        let bound = if best <= alpha_start && (maximize || best != -1) {
            Bound::Upper
        } else if best >= beta_start && (!maximize || best != 1) {
            Bound::Lower
        } else {
            Bound::Exact
        };
        if let Some(key) = key {
            store(
                &mut self.minimax,
                self.cache_limit,
                &mut self.peak_cache,
                key,
                MinimaxEntry {
                    score: best,
                    bound,
                    action: best_action,
                },
            );
        }
        Ok((best, best_action))
    }

    fn minimax_line(
        &mut self,
        mut pos: Position,
        mut action: Option<Action>,
    ) -> Result<Vec<Action>, ()> {
        let mut line = Vec::new();
        loop {
            if pos.full() {
                let Some(rematch) = pos.rematch() else {
                    return Ok(line);
                };
                pos = rematch;
            }
            let chosen = match action.take() {
                Some(action) => action,
                None => self.alpha_beta(&pos, -2, 2)?.1.ok_or(())?,
            };
            line.push(chosen);
            pos = pos.play(chosen).0;
        }
    }

    fn analyze_counts(&mut self, pos: &Position) -> Result<ExactValue, ()> {
        if pos.full() {
            self.visit()?;
            return Ok(ExactValue {
                outcome: Wdl::terminal(pos.scores()),
                candidates: Vec::new(),
                variation: Vec::new(),
            });
        }

        self.visit()?;
        let mut actions = pos.legal_actions();
        actions.sort_unstable();
        let representatives = slot_representatives(pos, &actions);
        let mut seen = [[None; 9]; 5];
        let mut candidates = Vec::with_capacity(actions.len());
        let mut total = Counts::default();
        let child_total = random_total(pos, ply(pos) + 1);
        for action in actions {
            let slot = representatives[usize::from(action.slot)];
            let entry = &mut seen[usize::from(slot)][usize::from(action.cell)];
            let counts = match *entry {
                Some(counts) => counts,
                None => {
                    let counts = self.random_counts(&pos.play(action).0, None)?.ok_or(())?;
                    *entry = Some(counts);
                    counts
                }
            };
            candidates.push((action, counts.wdl(child_total)));
            if pos.turn == Side::Me {
                total = total.max(counts);
            } else {
                total.include(counts, 1);
            }
        }
        Ok(ExactValue {
            outcome: total.wdl(random_total(pos, ply(pos))),
            candidates,
            variation: Vec::new(),
        })
    }

    fn random_counts(
        &mut self,
        pos: &Position,
        incumbent: Option<Counts>,
    ) -> Result<Option<Counts>, ()> {
        if pos.full() {
            self.visit()?;
            return Ok(Some(Counts::terminal(pos.scores())));
        }

        let key = cache_key(pos);
        if let Some(counts) = key.and_then(|key| self.counts.get(&key)) {
            return Ok(Some(*counts));
        }
        self.visit()?;

        let mut counts = Counts::default();
        let actions = weighted_actions(pos);
        let total = random_total(pos, ply(pos));
        if pos.turn == Side::Me {
            for child in ordered_children(pos, actions, None) {
                if let Some(candidate) = self.random_counts(&child.position, Some(counts))? {
                    counts = counts.max(candidate);
                }
                if counts.win == total {
                    break;
                }
            }
        } else {
            let child_total = random_total(pos, ply(pos) + 1);
            let mut remaining = total;
            for child in ordered_children(pos, actions, None) {
                let weight = u64::from(child.weight);
                let value = self.random_counts(&child.position, None)?.ok_or(())?;
                counts.include(value, weight);
                remaining -= child_total * weight;
                if remaining > 0
                    && incumbent.is_some_and(|best| {
                        Counts {
                            win: counts.win + remaining,
                            draw: counts.draw,
                        } <= best
                    })
                {
                    // The upper bound assumes every unvisited outcome is a win.
                    // Only complete sums enter the transposition table.
                    return Ok(None);
                }
            }
        }
        if let Some(key) = key {
            store(
                &mut self.counts,
                self.cache_limit,
                &mut self.peak_cache,
                key,
                counts,
            );
        }
        Ok(Some(counts))
    }

    fn analyze_rational(&mut self, pos: &Position) -> Result<ExactValue, ()> {
        if pos.full() || needs_forced_card(pos) {
            return Ok(ExactValue {
                outcome: self.expectimax(pos)?,
                candidates: Vec::new(),
                variation: Vec::new(),
            });
        }

        self.visit()?;
        let mut actions = pos.legal_actions();
        actions.sort_unstable();
        let representatives = slot_representatives(pos, &actions);
        let mut candidates: Vec<(Action, Wdl)> = Vec::with_capacity(actions.len());
        let greedy = (pos.turn == Side::Opponent && matches!(self.policy, OpponentPolicy::Greedy))
            .then(|| greedy_action(pos));
        let mut choice = None;
        let mut mean = Mean::default();
        for action in actions {
            let representative = if greedy.is_some() {
                action
            } else {
                Action {
                    slot: representatives[usize::from(action.slot)],
                    ..action
                }
            };
            let value = match candidates
                .iter()
                .find(|(previous, _)| *previous == representative)
            {
                Some((_, value)) => value.clone(),
                None => self.expectimax(&pos.play(action).0)?,
            };
            if pos.turn == Side::Me || matches!(self.policy, OpponentPolicy::Optimal) {
                choose_wdl(&mut choice, &value, pos.turn, self.zero_sum);
            } else if greedy.is_none_or(|choice| choice == action) {
                mean.include(&value, 1);
            }
            candidates.push((action, value));
        }
        Ok(ExactValue {
            outcome: choice.unwrap_or_else(|| mean.finish()),
            candidates,
            variation: Vec::new(),
        })
    }

    fn expectimax(&mut self, pos: &Position) -> Result<Wdl, ()> {
        if pos.full() {
            self.visit()?;
            return match pos.rematch() {
                Some(next) => self.expectimax(&next),
                None => Ok(Wdl::terminal(pos.scores())),
            };
        }

        let key = cache_key(pos);
        if let Some(value) = key.and_then(|key| self.rational.get(&key)) {
            return Ok(value.clone());
        }
        self.visit()?;

        let value = if needs_forced_card(pos) {
            let mut mean = Mean::default();
            for slot in pos.forced_slots() {
                let mut forced = *pos;
                forced.forced = Some(slot);
                mean.include(&self.expectimax(&forced)?, 1);
            }
            mean.finish()
        } else if pos.turn == Side::Me || matches!(self.policy, OpponentPolicy::Optimal) {
            self.best_expected_child(
                pos.turn,
                ordered_children(pos, weighted_actions(pos), None)
                    .into_iter()
                    .map(|child| child.position),
            )?
        } else if matches!(self.policy, OpponentPolicy::Greedy) {
            self.expectimax(&pos.play(greedy_action(pos)).0)?
        } else {
            let mut mean = Mean::default();
            for (action, weight) in weighted_actions(pos) {
                mean.include(&self.expectimax(&pos.play(action).0)?, weight);
            }
            mean.finish()
        };
        if let Some(key) = key {
            store(
                &mut self.rational,
                self.cache_limit,
                &mut self.peak_cache,
                key,
                value.clone(),
            );
        }
        Ok(value)
    }

    fn best_expected_child(
        &mut self,
        side: Side,
        children: impl IntoIterator<Item = Position>,
    ) -> Result<Wdl, ()> {
        let mut best = None;
        for child in children {
            let value = self.expectimax(&child)?;
            let certain_win = match side {
                Side::Me => value.draw.is_zero() && value.loss.is_zero(),
                Side::Opponent => value.draw.is_zero() && value.win.is_zero(),
            };
            if certain_win {
                return Ok(value);
            }
            choose_wdl(&mut best, &value, side, self.zero_sum);
        }
        best.ok_or(())
    }
}

#[derive(Default)]
struct Mean {
    win: BigRational,
    draw: BigRational,
    loss: BigRational,
    weight: u64,
}

impl Mean {
    fn include(&mut self, value: &Wdl, weight: u8) {
        self.weight += u64::from(weight);
        if weight == 1 {
            self.win += &value.win;
            self.draw += &value.draw;
            self.loss += &value.loss;
        } else {
            let weight = num_bigint::BigInt::from(weight);
            self.win += &value.win * &weight;
            self.draw += &value.draw * &weight;
            self.loss += &value.loss * &weight;
        }
    }

    fn finish(self) -> Wdl {
        let weight = num_bigint::BigInt::from(self.weight);
        Wdl {
            win: self.win / &weight,
            draw: self.draw / &weight,
            loss: self.loss / &weight,
        }
    }
}

fn choose_wdl(best: &mut Option<Wdl>, value: &Wdl, side: Side, zero_sum: bool) {
    if best.as_ref().is_none_or(|old| {
        if zero_sum {
            let order = (&value.win - &value.loss).cmp(&(&old.win - &old.loss));
            return if side == Side::Me {
                order == Ordering::Greater
            } else {
                order == Ordering::Less
            };
        }
        let wins = if side == Side::Me {
            value.win.cmp(&old.win)
        } else {
            value.loss.cmp(&old.loss)
        };
        wins.then_with(|| value.draw.cmp(&old.draw)) == Ordering::Greater
    }) {
        *best = Some(value.clone());
    }
}

fn improves_score(candidate: i8, best: i8, side: Side) -> bool {
    if side == Side::Me {
        candidate > best
    } else {
        candidate < best
    }
}

fn score_point(scores: [u8; 2]) -> i8 {
    match scores[0].cmp(&scores[1]) {
        Ordering::Less => -1,
        Ordering::Equal => 0,
        Ordering::Greater => 1,
    }
}

fn point_wdl(score: i8) -> Wdl {
    Wdl::from_counts(
        u64::from(score > 0),
        u64::from(score == 0),
        u64::from(score < 0),
    )
}

fn needs_forced_card(pos: &Position) -> bool {
    pos.rules.has(Rule::Chaos) && pos.forced.is_none()
}

fn ply(pos: &Position) -> usize {
    10 - (pos.remaining[0].count_ones() + pos.remaining[1].count_ones()) as usize
}

fn random_total(pos: &Position, ply: usize) -> u64 {
    const WE_START: [u64; 10] = [46_080, 46_080, 1_152, 1_152, 48, 48, 4, 4, 1, 1];
    const THEY_START: [u64; 10] = [113_400, 2_520, 2_520, 90, 90, 6, 6, 1, 1, 1];
    const WE_START_ORDER: [u64; 10] = [384, 384, 48, 48, 8, 8, 2, 2, 1, 1];
    const THEY_START_ORDER: [u64; 10] = [945, 105, 105, 15, 15, 3, 3, 1, 1, 1];
    let totals = match (pos.first, pos.rules.has(Rule::Order)) {
        (Side::Me, false) => &WE_START,
        (Side::Opponent, false) => &THEY_START,
        (Side::Me, true) => &WE_START_ORDER,
        (Side::Opponent, true) => &THEY_START_ORDER,
    };
    totals[ply]
}

fn cache_key(pos: &Position) -> Option<u128> {
    if !(2..=7).contains(&ply(pos)) {
        return None;
    }
    let mut key = u128::from(pos.packed_board());
    for (index, card) in pos.hands.into_iter().flatten().enumerate() {
        key |= u128::from(card) << (64 + 4 * index);
    }
    key |= u128::from(pos.remaining[0]) << 104;
    key |= u128::from(pos.remaining[1]) << 109;
    key |= (pos.turn.index() as u128) << 114;
    key |= (pos.first.index() as u128) << 115;
    key |= u128::from(pos.round) << 116;
    key |= u128::from(pos.forced.map_or(0, |slot| slot + 1)) << 124;
    Some(key)
}

fn store<T>(table: &mut Table<T>, limit: usize, peak: &mut usize, key: u128, value: T) {
    if table.len() < limit || table.contains_key(&key) {
        table.insert(key, value);
        *peak = (*peak).max(table.len());
    }
}

pub(crate) fn greedy_action(pos: &Position) -> Action {
    pos.legal_actions()
        .into_iter()
        .min_by_key(|action| (Reverse(pos.play(*action).1), action.slot, action.cell))
        .expect("greedy decision has at least one legal action")
}

fn slot_representatives(pos: &Position, actions: &[Action]) -> [u8; 5] {
    let hand = pos.hands[pos.turn.index()];
    let slots = actions
        .iter()
        .fold(0_u8, |all, action| all | (1 << action.slot));
    let mut representatives = [0, 1, 2, 3, 4];
    for slot in 0..5 {
        if slots & (1 << slot) == 0 {
            continue;
        }
        let card = pos.cards[usize::from(hand[slot])];
        for previous in 0..slot {
            let other = pos.cards[usize::from(hand[previous])];
            if slots & (1 << previous) != 0 && card.sides == other.sides && card.kind == other.kind
            {
                representatives[slot] = representatives[previous];
                break;
            }
        }
    }
    representatives
}

fn weighted_actions(pos: &Position) -> ArrayVec<(Action, u8), 45> {
    group_actions(pos, pos.legal_actions())
}

fn group_actions(pos: &Position, actions: ArrayVec<Action, 45>) -> ArrayVec<(Action, u8), 45> {
    let representatives = slot_representatives(pos, &actions);
    let mut grouped = [[0_u8; 9]; 5];
    for action in actions {
        let slot = representatives[usize::from(action.slot)];
        grouped[usize::from(slot)][usize::from(action.cell)] += 1;
    }
    let mut output = ArrayVec::new();
    for (slot, cells) in grouped.into_iter().enumerate() {
        for (cell, weight) in cells.into_iter().enumerate() {
            if weight > 0 {
                output.push((
                    Action {
                        slot: slot as u8,
                        cell: cell as u8,
                    },
                    weight,
                ));
            }
        }
    }
    output
}

struct Child {
    action: Action,
    weight: u8,
    flips: u8,
    position: Position,
}

fn ordered_children(
    pos: &Position,
    actions: ArrayVec<(Action, u8), 45>,
    preferred: Option<Action>,
) -> ArrayVec<Child, 45> {
    const CELL_PRIORITY: [u8; 9] = [0, 1, 0, 1, 2, 1, 0, 1, 0];
    let mut children: ArrayVec<_, 45> = actions
        .into_iter()
        .map(|(action, weight)| {
            let (position, flips) = pos.play(action);
            Child {
                action,
                weight,
                flips,
                position,
            }
        })
        .collect();
    children.sort_unstable_by_key(|child| {
        (
            Some(child.action) != preferred,
            Reverse(child.flips),
            CELL_PRIORITY[usize::from(child.action.cell)],
            child.action,
        )
    });
    children
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::{GameCard, Rules};

    fn game(first: Side, rules: &[Rule], moves: usize) -> Position {
        let cards = [
            [7, 2, 6, 3],
            [1, 8, 2, 8],
            [6, 4, 1, 7],
            [1, 8, 2, 8],
            [5, 5, 9, 2],
            [8, 3, 8, 1],
            [4, 5, 2, 9],
            [1, 10, 9, 5],
            [6, 2, 7, 1],
            [1, 10, 9, 5],
        ]
        .map(|sides| GameCard { sides, kind: 0 });
        let mut position = Position::new(cards, Rules::from_rules(rules), first);
        for index in 0..moves {
            let forced = position.forced_slots().nth(index % (5 - index / 2));
            position.forced = forced;
            let actions = position.legal_actions();
            position = position.play(actions[index * 3 % actions.len()]).0;
        }
        position
    }

    fn exhaustive(position: &Position, policy: OpponentPolicy) -> Wdl {
        if position.full() {
            return match position.rematch() {
                Some(next) => exhaustive(&next, policy),
                None => Wdl::terminal(position.scores()),
            };
        }
        if needs_forced_card(position) {
            let mut mean = Mean::default();
            for slot in position.forced_slots() {
                let mut forced = *position;
                forced.forced = Some(slot);
                mean.include(&exhaustive(&forced, policy), 1);
            }
            return mean.finish();
        }
        let actions = position.legal_actions();
        if position.turn == Side::Me || policy == OpponentPolicy::Optimal {
            let mut best = None;
            for action in actions {
                choose_wdl(
                    &mut best,
                    &exhaustive(&position.play(action).0, policy),
                    position.turn,
                    false,
                );
            }
            return best.unwrap();
        }
        if policy == OpponentPolicy::Greedy {
            return exhaustive(&position.play(greedy_action(position)).0, policy);
        }

        let mut mean = Mean::default();
        for action in actions {
            mean.include(&exhaustive(&position.play(action).0, policy), 1);
        }
        mean.finish()
    }

    #[test]
    fn random_counts_match_exhaustive_for_each_starter_and_order() {
        for first in [Side::Me, Side::Opponent] {
            for rules in [vec![Rule::Plus], vec![Rule::Order, Rule::Reverse]] {
                for moves in [4, 5] {
                    let position = game(first, &rules, moves);
                    let mut search = Exact::new(OpponentPolicy::Random, 100_000, 32);
                    let actual = search.analyze(&position).unwrap();
                    assert_eq!(
                        actual.outcome,
                        exhaustive(&position, OpponentPolicy::Random)
                    );
                    for (action, value) in actual.candidates {
                        assert_eq!(
                            value,
                            exhaustive(&position.play(action).0, OpponentPolicy::Random)
                        );
                    }
                    assert!(search.peak_cache <= 32);
                }
            }
        }
    }

    #[test]
    fn principal_variations_match_exhaustive_for_optimal_and_greedy() {
        for policy in [OpponentPolicy::Optimal, OpponentPolicy::Greedy] {
            for first in [Side::Me, Side::Opponent] {
                let mut position = game(first, &[Rule::Same, Rule::FallenAce], 4);
                let expected = exhaustive(&position, policy);
                let mut search = Exact::new(policy, 100_000, 4096);
                let actual = search.analyze(&position).unwrap();
                assert_eq!(actual.outcome, expected);
                for (action, value) in actual.candidates {
                    assert_eq!(value, exhaustive(&position.play(action).0, policy));
                }
                assert_eq!(actual.variation.len(), 5);
                for action in actual.variation {
                    assert!(position.legal_actions().contains(&action));
                    if position.turn == Side::Opponent && policy == OpponentPolicy::Greedy {
                        assert_eq!(action, greedy_action(&position));
                    }
                    position = position.play(action).0;
                }
                assert_eq!(actual.outcome, Wdl::terminal(position.scores()));
            }
        }
    }

    #[test]
    fn outcome_only_skips_labels_with_the_same_deterministic_value() {
        let mut labeled_nodes = 0;
        let mut outcome_nodes = 0;
        for first in [Side::Me, Side::Opponent] {
            for moves in [0, 3, 4] {
                let position = game(first, &[Rule::Order, Rule::Reverse], moves);
                let mut search = Exact::zero_sum(500_000, 512);
                let labeled = search.analyze(&position).unwrap();
                labeled_nodes += search.nodes;
                let mut search = Exact::zero_sum(500_000, 512);
                assert_eq!(
                    search.zero_sum_outcome(&position).unwrap(),
                    labeled.outcome
                );
                outcome_nodes += search.nodes;
            }
        }
        assert!(outcome_nodes < labeled_nodes);
    }

    #[test]
    fn chaos_considers_the_card_draw_before_the_placement_decision() {
        let position = game(Side::Me, &[Rule::Chaos, Rule::Plus], 5);
        for policy in [
            OpponentPolicy::Optimal,
            OpponentPolicy::Greedy,
            OpponentPolicy::Random,
        ] {
            let mut search = Exact::new(policy, 100_000, 128);
            let chosen = search.analyze(&position).unwrap();
            assert!(chosen.candidates.is_empty());
            assert_eq!(chosen.outcome, exhaustive(&position, policy));
            let mut forced = position;
            forced.forced = position.forced_slots().next();
            let chosen = search.analyze(&forced).unwrap();
            assert_eq!(chosen.candidates.len(), forced.legal_actions().len());
            assert_eq!(chosen.outcome, exhaustive(&forced, policy));
        }
    }

    #[test]
    fn zero_sum_objective_compares_win_minus_loss() {
        let decisive = Wdl::from_counts(5, 0, 5);
        let safer = Wdl::from_counts(4, 6, 0);
        let mut best = Some(decisive.clone());
        choose_wdl(&mut best, &safer, Side::Me, false);
        assert_eq!(best, Some(decisive.clone()));
        choose_wdl(&mut best, &safer, Side::Me, true);
        assert_eq!(best, Some(safer));
        choose_wdl(&mut best, &decisive, Side::Opponent, true);
        assert_eq!(best, Some(decisive));
    }

    #[test]
    fn rematches_obey_the_global_node_budget_and_final_draw() {
        let cards = [GameCard {
            sides: [5; 4],
            kind: 0,
        }; 10];
        let mut position = Position::new(cards, Rules::from_rules(&[Rule::SuddenDeath]), Side::Me);
        for cell in 0..9 {
            let slot = position.remaining[position.turn.index()].trailing_zeros() as u8;
            position = position.play(Action { slot, cell }).0;
        }
        assert_eq!(position.scores(), [5, 5]);
        let mut search = Exact::new(OpponentPolicy::Random, 1, 128);
        assert!(search.analyze(&position).is_err());
        assert_eq!(search.nodes, 1);
        position.round = 5;
        assert!(search.analyze(&position).is_err());

        let mut search = Exact::new(OpponentPolicy::Optimal, 1, 0);
        let result = search.analyze(&position).unwrap();
        assert_eq!(result.outcome, Wdl::from_counts(0, 1, 0));
        assert!(result.variation.is_empty());
    }

    #[test]
    fn greedy_variation_continues_through_a_rematch() {
        let cards = [GameCard {
            sides: [5; 4],
            kind: 0,
        }; 10];
        let mut position = Position::new(
            cards,
            Rules::from_rules(&[Rule::Order, Rule::SuddenDeath]),
            Side::Me,
        );
        position.round = 4;
        for _ in 0..8 {
            position = position.play(position.legal_actions()[0]).0;
        }

        let result = Exact::new(OpponentPolicy::Greedy, 100_000, 4096)
            .analyze(&position)
            .unwrap();
        assert_eq!(result.candidates.len(), 1);
        assert_eq!(result.outcome, Wdl::from_counts(0, 1, 0));
        assert_eq!(result.variation.len(), 10);
        for action in result.variation {
            if position.full() {
                position = position.rematch().unwrap();
            }
            assert!(position.legal_actions().contains(&action));
            if position.turn == Side::Opponent {
                assert_eq!(action, greedy_action(&position));
            }
            position = position.play(action).0;
        }
        assert!(position.full());
        assert_eq!(position.round, 5);
        assert!(position.rematch().is_none());
        assert_eq!(result.outcome, Wdl::terminal(position.scores()));
    }

    fn baseline(position: &Position, policy: OpponentPolicy, nodes: &mut u64) -> Counts {
        *nodes += 1;
        if position.full() {
            return Counts::terminal(position.scores());
        }

        let results = position
            .legal_actions()
            .into_iter()
            .map(|action| baseline(&position.play(action).0, policy, nodes));
        match (position.turn, policy) {
            (Side::Me, _) => results.max().unwrap(),
            (Side::Opponent, OpponentPolicy::Optimal) => results.min().unwrap(),
            (Side::Opponent, _) => results.fold(Counts::default(), |mut sum, outcome| {
                sum.include(outcome, 1);
                sum
            }),
        }
    }

    #[test]
    #[ignore = "release optimization benchmark"]
    fn benchmark_exact_search() {
        use std::time::Instant;

        let position = game(Side::Me, &[Rule::Same, Rule::Plus], 2);
        for policy in [OpponentPolicy::Optimal, OpponentPolicy::Random] {
            let mut reference_nodes = 0;
            let start = Instant::now();
            let reference = baseline(&position, policy, &mut reference_nodes);
            let reference_time = start.elapsed();

            let mut exact = Exact::new(policy, u64::MAX, 262_144);
            let start = Instant::now();
            let result = exact.analyze(&position).unwrap();
            let optimized_time = start.elapsed();
            let denominator = if policy == OpponentPolicy::Optimal {
                1
            } else {
                random_total(&position, ply(&position))
            };

            assert_eq!(result.outcome, reference.wdl(denominator));
            assert!(exact.nodes < reference_nodes);
            eprintln!(
                "{policy:?}: reference {reference_nodes} nodes in {reference_time:?}, optimized {} nodes in {optimized_time:?}, cache peak {}",
                exact.nodes, exact.peak_cache,
            );
        }
    }
}
