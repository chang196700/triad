use crate::game::{GameCard, Position, Rules};
use crate::{Information, Move, OpponentPolicy, Rule, SearchOptions, Side, SolveError};
use num_rational::BigRational;
use rand::RngCore;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

const FULL_REVEAL: u8 = 0b1_1111;
const DRAFT_SIZES: [usize; 3] = [2, 2, 1];
pub(crate) const THREE_REVEALS: [u8; 10] = [7, 11, 13, 14, 19, 21, 22, 25, 26, 28];
const CONFLICTS: [(Rule, Rule); 4] = [
    (Rule::AllOpen, Rule::ThreeOpen),
    (Rule::Order, Rule::Chaos),
    (Rule::Ascension, Rule::Descension),
    (Rule::Random, Rule::Draft),
];
const ROULETTE_RULES: [Rule; 14] = [
    Rule::AllOpen,
    Rule::ThreeOpen,
    Rule::Same,
    Rule::SuddenDeath,
    Rule::Plus,
    Rule::Random,
    Rule::Order,
    Rule::Chaos,
    Rule::Reverse,
    Rule::FallenAce,
    Rule::Ascension,
    Rule::Descension,
    Rule::Swap,
    Rule::Draft,
];

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Card {
    pub sides: [u8; 4],
    pub kind: u16,
}

impl<'de> Deserialize<'de> for Card {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let (top, right, bottom, left, kind) = Deserialize::deserialize(deserializer)?;
        Ok(Self {
            sides: [top, right, bottom, left],
            kind,
        })
    }
}

impl Serialize for Card {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let [top, right, bottom, left] = self.sides;
        (top, right, bottom, left, self.kind).serialize(serializer)
    }
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Phase {
    #[default]
    Pregame,
    Position,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum First {
    Me,
    Opponent,
    #[default]
    Random,
}

impl First {
    fn fixed(self) -> Option<Side> {
        match self {
            Self::Me => Some(Side::Me),
            Self::Opponent => Some(Side::Opponent),
            Self::Random => None,
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Pair<T> {
    pub me: T,
    pub opponent: T,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct DraftInput {
    pub offers: [[Vec<Card>; 3]; 3],
    #[serde(default)]
    pub choices: Vec<u8>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct WeightedRule {
    pub rule: Rule,
    #[serde(default = "unit_weight")]
    pub weight: u32,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct WeightedDeck {
    pub cards: [Card; 5],
    #[serde(default = "unit_weight")]
    pub weight: u32,
}

const fn unit_weight() -> u32 {
    1
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(tag = "source", rename_all = "snake_case")]
pub enum PriorInput {
    Candidates { decks: Vec<WeightedDeck> },
    Pool { cards: Vec<Card> },
    Random,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct SolveRequest {
    pub phase: Phase,
    pub me: Option<[Card; 5]>,
    pub opponent: Option<[Card; 5]>,
    pub known_opponent: Option<[Option<Card>; 5]>,
    pub rules: Vec<Rule>,
    pub first: First,
    pub policy: OpponentPolicy,
    pub information: Information,
    pub options: SearchOptions,
    pub pools: Option<Pair<Vec<Card>>>,
    pub draft: Option<Pair<DraftInput>>,
    pub roulette: Vec<WeightedRule>,
    pub priors: Option<Pair<PriorInput>>,
    pub moves: Vec<Move>,
    pub revealed: Option<Pair<Vec<u8>>>,
    pub forced_slot: Option<u8>,
}

type Decks = [[GameCard; 5]; 2];

struct Draft {
    offers: [[Vec<GameCard>; 3]; 3],
    choices: Vec<u8>,
    greedy: [u8; 3],
}

fn draft_selections() -> impl Iterator<Item = [u8; 3]> {
    (1..=3).flat_map(|a| (1..=3).flat_map(move |b| (1..=3).map(move |c| [a, b, c])))
}

impl Draft {
    fn deck(&self, choices: [u8; 3]) -> [GameCard; 5] {
        self.offers
            .iter()
            .zip(choices)
            .flat_map(|(options, index)| options[usize::from(index - 1)].iter().copied())
            .collect::<arrayvec::ArrayVec<_, 5>>()
            .into_inner()
            .expect("draft offers contain five cards")
    }
}

enum Prior {
    Candidates(Vec<([GameCard; 5], u32)>),
    Pool(Vec<GameCard>),
    Random,
}

pub(crate) struct Prepared {
    position: Option<Position>,
    decks: Option<Decks>,
    hidden_opponent: Option<[Option<GameCard>; 5]>,
    pools: Option<[Vec<GameCard>; 2]>,
    draft: Option<[Draft; 2]>,
    base_rules: Vec<Rule>,
    roulette_count: usize,
    roulette: Vec<WeightedRule>,
    priors: [Prior; 2],
    use_game_pools: bool,
    first: First,
    policy: OpponentPolicy,
    information: Information,
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub(crate) struct ObservationKey {
    board: [Option<(GameCard, Side)>; 9],
    hands: [[Option<GameCard>; 5]; 2],
    remaining: [u8; 2],
    revealed: [u8; 2],
    rules: u16,
    viewer: Side,
    turn: Side,
    first: Side,
    round: u8,
    forced: Option<u8>,
}

impl SolveRequest {
    pub(crate) fn prepare(&self) -> Result<Prepared, SolveError> {
        if self.rules.len() > 4 {
            return Err(SolveError::new("rules", "expected at most four rule slots"));
        }
        if self.options.node_limit == 0 || self.options.iterations == 0 || self.options.samples == 0
        {
            return Err(SolveError::new(
                "options",
                "node_limit, iterations and samples must be positive",
            ));
        }

        let mut base_rules = Vec::new();
        let mut roulette_count = 0;
        for &rule in &self.rules {
            if rule == Rule::Roulette {
                roulette_count += 1;
            } else if !base_rules.contains(&rule) {
                base_rules.push(rule);
            }
        }

        let me = self
            .me
            .as_ref()
            .map(|deck| parse_deck("me", deck))
            .transpose()?;
        if self.known_opponent.is_some()
            && (self.opponent.is_some() || self.information != Information::Observed)
        {
            return Err(SolveError::new(
                "known_opponent",
                "expected observed information with opponent omitted",
            ));
        }
        let hidden_opponent =
            if self.information == Information::Observed && self.opponent.is_none() && me.is_some()
            {
                let mut known = [None; 5];
                if let Some(cards) = &self.known_opponent {
                    for (i, card) in cards.iter().enumerate() {
                        if let Some(card) = card {
                            known[i] = Some(card.validate(&format!("known_opponent[{i}]"))?);
                        }
                    }
                }
                Some(known)
            } else {
                None
            };
        let opponent = match (&self.opponent, hidden_opponent) {
            (Some(deck), _) => Some(parse_deck("opponent", deck)?),
            (None, Some(known)) => Some(known.map(|card| {
                card.unwrap_or(GameCard {
                    sides: [1; 4],
                    kind: 0,
                })
            })),
            (None, None) => None,
        };
        let decks = me.zip(opponent).map(|(me, opponent)| [me, opponent]);
        let pools = self
            .pools
            .as_ref()
            .map(|pools| {
                Ok::<_, SolveError>([
                    parse_pool("pools.me", &pools.me)?,
                    parse_pool("pools.opponent", &pools.opponent)?,
                ])
            })
            .transpose()?;
        let draft = self
            .draft
            .as_ref()
            .map(|draft| {
                Ok::<_, SolveError>([
                    parse_draft("draft.me", &draft.me)?,
                    parse_draft("draft.opponent", &draft.opponent)?,
                ])
            })
            .transpose()?;
        let priors = match &self.priors {
            Some(priors) => [
                parse_prior("priors.me", &priors.me)?,
                parse_prior("priors.opponent", &priors.opponent)?,
            ],
            None => [Prior::Random, Prior::Random],
        };
        if let Some(known) = &hidden_opponent
            && !priors[1].admits(known)
        {
            return Err(SolveError::new(
                "priors.opponent",
                "no completion matches the known opponent cards",
            ));
        }

        let available = |rule| match rule {
            Rule::Random => pools.is_some(),
            Rule::Draft => draft.is_some(),
            _ => true,
        };
        let roulette = if self.roulette.is_empty() {
            ROULETTE_RULES
                .into_iter()
                .filter(|&rule| available(rule))
                .map(|rule| WeightedRule { rule, weight: 1 })
                .collect::<Vec<_>>()
        } else {
            let mut prior_rules = Vec::new();
            for (index, weighted) in self.roulette.iter().enumerate() {
                let field = format!("roulette[{index}]");
                if weighted.weight == 0
                    || weighted.rule == Rule::Roulette
                    || !available(weighted.rule)
                {
                    return Err(SolveError::new(
                        field,
                        "expected an eligible rule with a positive weight and complete setup input",
                    ));
                }
                if prior_rules.contains(&weighted.rule) {
                    return Err(SolveError::new(field, "roulette candidates must be unique"));
                }
                prior_rules.push(weighted.rule);
            }
            self.roulette.clone()
        };

        let position = match self.phase {
            Phase::Pregame => {
                if !self.moves.is_empty() || self.revealed.is_some() || self.forced_slot.is_some() {
                    return Err(SolveError::new(
                        "phase",
                        "moves, revealed and forced_slot require position phase",
                    ));
                }
                if base_rules.contains(&Rule::Random) && pools.is_none() {
                    return Err(SolveError::new(
                        "pools",
                        "random requires a card pool for each side",
                    ));
                }
                if base_rules.contains(&Rule::Draft) && draft.is_none() {
                    return Err(SolveError::new(
                        "draft",
                        "draft requires three sets of offers for each side",
                    ));
                }
                if decks.is_none()
                    && !base_rules
                        .iter()
                        .any(|rule| matches!(rule, Rule::Random | Rule::Draft))
                {
                    return Err(SolveError::new(
                        if self.me.is_none() { "me" } else { "opponent" },
                        "expected five cards",
                    ));
                }
                if roulette
                    .iter()
                    .filter(|candidate| !base_rules.contains(&candidate.rule))
                    .count()
                    < roulette_count
                {
                    return Err(SolveError::new(
                        "roulette",
                        "not enough distinct candidates for the roulette slots",
                    ));
                }
                None
            }
            Phase::Position => {
                if roulette_count != 0
                    || CONFLICTS
                        .iter()
                        .any(|(a, b)| base_rules.contains(a) && base_rules.contains(b))
                {
                    return Err(SolveError::new(
                        "rules",
                        "position requires concrete, compatible rules",
                    ));
                }
                let decks = decks.ok_or_else(|| {
                    SolveError::new(
                        if self.me.is_none() { "me" } else { "opponent" },
                        "expected five cards",
                    )
                })?;
                let first = self.first.fixed().ok_or_else(|| {
                    SolveError::new("first", "position requires a known first player")
                })?;
                Some(self.replay(
                    initial_position(decks, &base_rules, first),
                    hidden_opponent.as_ref(),
                )?)
            }
        };

        Ok(Prepared {
            position,
            decks,
            hidden_opponent,
            pools,
            draft,
            base_rules,
            roulette_count,
            roulette,
            priors,
            use_game_pools: self.priors.is_none(),
            first: self.first,
            policy: self.policy,
            information: self.information,
        })
    }

    fn replay(
        &self,
        mut position: Position,
        hidden_opponent: Option<&[Option<GameCard>; 5]>,
    ) -> Result<Position, SolveError> {
        if let Some(revealed) = &self.revealed {
            for (side, name, slots) in [
                (Side::Me, "revealed.me", &revealed.me),
                (Side::Opponent, "revealed.opponent", &revealed.opponent),
            ] {
                let mask = slots_mask(name, slots)?;
                if position.rules.has(Rule::AllOpen) && mask != FULL_REVEAL {
                    return Err(SolveError::new(name, "all_open requires all five slots"));
                }
                if position.rules.has(Rule::ThreeOpen)
                    && !(mask.count_ones() == 3
                        || position.rules.has(Rule::Swap) && mask.count_ones() == 4)
                {
                    return Err(SolveError::new(
                        name,
                        "three_open requires three slots, plus any visible swapped slot",
                    ));
                }
                position.revealed[side.index()] = mask;
            }
        } else if self.information == Information::Observed && position.rules.has(Rule::ThreeOpen) {
            return Err(SolveError::new(
                "revealed",
                "observed three_open requires both sides' revealed slots",
            ));
        }
        if let Some(known) = hidden_opponent {
            let mask = known_mask(&known[..]);
            if position.revealed[1] & !mask != 0 {
                return Err(SolveError::new(
                    "known_opponent",
                    "include the value of every revealed opponent slot",
                ));
            }
        }

        for (index, played) in self.moves.iter().enumerate() {
            let field = format!("moves[{index}]");
            if position.full() {
                position = position
                    .rematch()
                    .ok_or_else(|| SolveError::new(&field, "the match already ended"))?;
            }
            let action = played
                .action()
                .ok_or_else(|| SolveError::new(&field, "expected slot 1 to 5 and cell 1 to 9"))?;
            if position.rules.has(Rule::Chaos) {
                position.forced = Some(action.slot);
            }
            if !position.legal_actions().contains(&action) {
                return Err(SolveError::new(
                    field,
                    "the slot and cell are not legal in this position",
                ));
            }
            let physical = position.hands[position.turn.index()][usize::from(action.slot)];
            if physical >= 5
                && hidden_opponent.is_some_and(|known| known[usize::from(physical - 5)].is_none())
            {
                return Err(SolveError::new(
                    "known_opponent",
                    format!("include the value of the opponent card played at {field}"),
                ));
            }
            position = position.play(action).0;
        }

        if position.full()
            && let Some(rematch) = position.rematch()
        {
            position = rematch;
        }
        if let Some(known) = hidden_opponent {
            for (i, &card) in position.hands[1].iter().enumerate() {
                if card < 5 || known[usize::from(card - 5)].is_some() {
                    position.revealed[1] |= 1 << i;
                }
            }
        }
        if let Some(slot) = self.forced_slot {
            if !position.rules.has(Rule::Chaos)
                || position.full()
                || !(1..=5).contains(&slot)
                || position.remaining[position.turn.index()] & (1 << (slot - 1)) == 0
            {
                return Err(SolveError::new(
                    "forced_slot",
                    "expected an available slot on the current chaos turn",
                ));
            }
            position.forced = Some(slot - 1);
        }
        Ok(position)
    }
}

fn slots_mask(field: &str, slots: &[u8]) -> Result<u8, SolveError> {
    let mut mask = 0;
    for &slot in slots {
        if !(1..=5).contains(&slot) || mask & (1 << (slot - 1)) != 0 {
            return Err(SolveError::new(
                field,
                "expected distinct slots numbered 1 to 5",
            ));
        }
        mask |= 1 << (slot - 1);
    }
    Ok(mask)
}

fn known_mask(cards: &[Option<GameCard>]) -> u8 {
    cards
        .iter()
        .enumerate()
        .filter(|(_, card)| card.is_some())
        .fold(0, |mask, (slot, _)| mask | (1 << slot))
}

impl Card {
    fn validate(&self, field: &str) -> Result<GameCard, SolveError> {
        for (index, side) in self.sides.iter().enumerate() {
            if !(1..=10).contains(side) {
                return Err(SolveError::new(
                    format!("{field}[{index}]"),
                    "expected a number from 1 to 10",
                ));
            }
        }
        Ok(GameCard {
            sides: self.sides,
            kind: self.kind,
        })
    }
}

fn parse_cards(field: &str, cards: &[Card]) -> Result<Vec<GameCard>, SolveError> {
    cards
        .iter()
        .enumerate()
        .map(|(i, card)| card.validate(&format!("{field}[{i}]")))
        .collect()
}

fn parse_deck(field: &str, cards: &[Card; 5]) -> Result<[GameCard; 5], SolveError> {
    Ok(parse_cards(field, cards)?
        .try_into()
        .expect("input has five cards"))
}

fn parse_pool(field: &str, cards: &[Card]) -> Result<Vec<GameCard>, SolveError> {
    if cards.len() < 5 {
        return Err(SolveError::new(
            field,
            "expected a card pool of at least five entries",
        ));
    }
    parse_cards(field, cards)
}

fn parse_draft(field: &str, input: &DraftInput) -> Result<Draft, SolveError> {
    if input.choices.len() > 3 || input.choices.iter().any(|choice| !(1..=3).contains(choice)) {
        return Err(SolveError::new(
            format!("{field}.choices"),
            "expected up to three option numbers from 1 to 3",
        ));
    }
    let mut offers: [[Vec<GameCard>; 3]; 3] = Default::default();
    let mut greedy = [1; 3];
    for (set, (row, &size)) in input.offers.iter().zip(&DRAFT_SIZES).enumerate() {
        for (option, cards) in row.iter().enumerate() {
            let offer_field = format!("{field}.offers[{set}][{option}]");
            if cards.len() != size {
                return Err(SolveError::new(
                    offer_field,
                    format!("expected {size} cards in this draft option"),
                ));
            }
            offers[set][option] = parse_cards(&offer_field, cards)?;
        }
        greedy[set] = (1..=3)
            .max_by_key(|&option| {
                let total: u16 = offers[set][usize::from(option - 1)]
                    .iter()
                    .flat_map(|card| card.sides)
                    .map(u16::from)
                    .sum();
                (total, std::cmp::Reverse(option))
            })
            .expect("three options");
    }
    greedy[..input.choices.len()].copy_from_slice(&input.choices);
    Ok(Draft {
        offers,
        choices: input.choices.clone(),
        greedy,
    })
}

fn parse_prior(field: &str, prior: &PriorInput) -> Result<Prior, SolveError> {
    match prior {
        PriorInput::Random => Ok(Prior::Random),
        PriorInput::Pool { cards } => {
            Ok(Prior::Pool(parse_pool(&format!("{field}.cards"), cards)?))
        }
        PriorInput::Candidates { decks } => {
            if decks.is_empty() {
                return Err(SolveError::new(
                    format!("{field}.decks"),
                    "expected at least one candidate deck",
                ));
            }
            let mut candidates = Vec::with_capacity(decks.len());
            for (index, candidate) in decks.iter().enumerate() {
                let path = format!("{field}.decks[{index}]");
                if candidate.weight == 0 {
                    return Err(SolveError::new(
                        format!("{path}.weight"),
                        "expected a positive weight",
                    ));
                }
                candidates.push((
                    parse_deck(&format!("{path}.cards"), &candidate.cards)?,
                    candidate.weight,
                ));
            }
            Ok(Prior::Candidates(candidates))
        }
    }
}

fn initial_position(decks: Decks, rules: &[Rule], first: Side) -> Position {
    let cards = std::array::from_fn(|index| decks[index / 5][index % 5]);
    let mut position = Position::new(cards, Rules::from_rules(rules), first);
    if position.rules.has(Rule::AllOpen) {
        position.revealed = [FULL_REVEAL; 2];
    }
    position
}

impl Prepared {
    pub(crate) fn information(&self) -> Information {
        self.information
    }

    pub(crate) fn draft_options(&self, side: Side) -> Option<Vec<[u8; 3]>> {
        let draft = self.pending_draft(side)?;
        Some(
            draft_selections()
                .filter(|options| options.starts_with(&draft.choices))
                .collect(),
        )
    }

    pub(crate) fn draft_next_group(&self, side: Side) -> Option<u8> {
        self.pending_draft(side)
            .map(|draft| draft.choices.len() as u8 + 1)
    }

    fn pending_draft(&self, side: Side) -> Option<&Draft> {
        if self.position.is_some()
            || !self.base_rules.contains(&Rule::Draft)
                && (self.roulette_count == 0
                    || !self.roulette.iter().any(|item| item.rule == Rule::Draft))
        {
            return None;
        }
        let draft = &self.draft.as_ref()?[side.index()];
        (draft.choices.len() < 3).then_some(draft)
    }

    pub(crate) fn exact_starts(
        &self,
        limit: usize,
    ) -> Result<Option<Vec<(Position, BigRational)>>, SolveError> {
        if self
            .hidden_opponent
            .as_ref()
            .is_some_and(|known| known.iter().any(Option::is_none))
            || self.draft_options(Side::Me).is_some()
            || self.policy == OpponentPolicy::Optimal
                && self.draft_options(Side::Opponent).is_some()
        {
            return Ok(None);
        }
        if let Some(position) = &self.position {
            return Ok(
                (limit > 0 && self.exact_visible(position)).then(|| vec![(*position, certain())])
            );
        }

        let mut starts = Vec::new();
        if enumerate_starts(
            limit,
            &mut Vec::new(),
            certain(),
            &mut starts,
            &mut |choose| {
                self.build_start([None; 2], None, None, true, choose)
                    .filter(|position| self.exact_visible(position))
            },
        ) {
            Ok(Some(starts))
        } else {
            Ok(None)
        }
    }

    pub(crate) fn guide_positions(&self) -> Vec<(Position, BigRational)> {
        if let Some(position) = self.position {
            return vec![(position, certain())];
        }
        if self.roulette_count > 0
            || self.draft_next_group(Side::Me).is_some()
            || self.draft_next_group(Side::Opponent).is_some()
            || CONFLICTS
                .iter()
                .any(|(a, b)| self.base_rules.contains(a) && self.base_rules.contains(b))
            || self
                .base_rules
                .iter()
                .any(|rule| matches!(rule, Rule::Random | Rule::Swap))
            || self.information == Information::Observed
                && self.base_rules.contains(&Rule::ThreeOpen)
            || self.base_rules.contains(&Rule::AllOpen)
                && self
                    .hidden_opponent
                    .as_ref()
                    .is_some_and(|known| known.iter().any(Option::is_none))
        {
            return Vec::new();
        }
        let ready = |first| {
            self.build_start([None; 2], None, None, true, |_| Some(first))
                .expect("known setup resolves")
        };
        if self.first.fixed().is_some() {
            vec![(ready(0), certain())]
        } else {
            let half = BigRational::new(1.into(), 2.into());
            vec![(ready(0), half.clone()), (ready(1), half)]
        }
    }

    fn exact_visible(&self, position: &Position) -> bool {
        self.information == Information::Full
            || position.rules.has(Rule::AllOpen)
            || !position.rules.has(Rule::SuddenDeath)
                && [Side::Me, Side::Opponent].into_iter().all(|side| {
                    let i = side.index();
                    position.remaining[i] & !position.revealed[i] == 0
                })
    }

    pub(crate) fn sample_start(
        &self,
        rng: &mut impl RngCore,
        my_draft: Option<[u8; 3]>,
        opponent_draft: Option<[u8; 3]>,
    ) -> Result<Position, SolveError> {
        self.sample_start_with(rng, [my_draft, opponent_draft], None)
    }

    fn training_options(
        &self,
        picks: [Option<[u8; 3]>; 2],
        resolved_opponent: Option<[Card; 5]>,
    ) -> Result<Option<[GameCard; 5]>, SolveError> {
        for (i, field) in ["draft.me", "draft.opponent"].into_iter().enumerate() {
            let picks = picks[i];
            if let Some(picks) = picks
                && picks.iter().any(|pick| !(1..=3).contains(pick))
            {
                return Err(SolveError::new(
                    field,
                    "expected three option numbers from 1 to 3",
                ));
            }
            if let (Some(picks), Some(drafts)) = (picks, &self.draft)
                && !picks.starts_with(&drafts[i].choices)
            {
                return Err(SolveError::new(
                    field,
                    "the selection must preserve locked draft choices",
                ));
            }
        }
        if self.position.is_some() && resolved_opponent.is_some() {
            return Err(SolveError::new(
                "resolved_opponent",
                "a resolved opponent deck override requires pregame phase",
            ));
        }
        let resolved = resolved_opponent
            .as_ref()
            .map(|deck| parse_deck("resolved_opponent", deck))
            .transpose()?;
        if let (Some(deck), Some(known)) = (&resolved, &self.hidden_opponent)
            && !matches_shown(deck, known)
        {
            return Err(SolveError::new(
                "resolved_opponent",
                "the deck must match known opponent slots",
            ));
        }
        Ok(resolved)
    }

    pub(crate) fn sample_start_with(
        &self,
        rng: &mut impl RngCore,
        picks: [Option<[u8; 3]>; 2],
        resolved_opponent: Option<[Card; 5]>,
    ) -> Result<Position, SolveError> {
        let resolved = self.training_options(picks, resolved_opponent)?;
        if let Some(position) = self.position {
            return Ok(self.sample_guide_position(&position, rng));
        }
        let opponent_deck = match resolved {
            Some(_) => None,
            None => self
                .hidden_opponent
                .as_ref()
                .map(|known| self.priors[1].complete(known, rng)),
        };
        Ok(self
            .build_start(
                picks,
                opponent_deck,
                resolved,
                false,
                |weights| Some(weights.sample(rng)),
            )
            .expect("sampling resolves every setup outcome"))
    }

    pub(crate) fn training_starts(
        &self,
        limit: usize,
        picks: [Option<[u8; 3]>; 2],
        resolved_opponent: Option<[Card; 5]>,
    ) -> Result<Option<Vec<(Position, BigRational)>>, SolveError> {
        let resolved = self.training_options(picks, resolved_opponent)?;
        let mut opponent_decks = vec![(None, certain())];
        if let Some(known) = &self.hidden_opponent
            && known.iter().any(Option::is_none)
            && resolved.is_none()
        {
            let Prior::Candidates(candidates) = &self.priors[1] else {
                return Ok(None);
            };
            let matching: Vec<_> = candidates
                .iter()
                .filter(|(deck, _)| matches_shown(deck, known))
                .collect();
            let total: u64 = matching.iter().map(|(_, weight)| u64::from(*weight)).sum();
            opponent_decks = matching
                .into_iter()
                .map(|(deck, weight)| {
                    (
                        Some(*deck),
                        BigRational::new((*weight).into(), total.into()),
                    )
                })
                .collect();
        }
        let mut starts = Vec::new();
        for (opponent_deck, weight) in opponent_decks {
            let complete = enumerate_starts(
                limit,
                &mut Vec::new(),
                weight,
                &mut starts,
                &mut |choose| {
                    if let Some(mut position) = self.position {
                        if let Some(deck) = opponent_deck {
                            position.cards[5..].copy_from_slice(&deck);
                        }
                        Some(position)
                    } else {
                        self.build_start(picks, opponent_deck, resolved, false, choose)
                    }
                },
            );
            if !complete {
                return Ok(None);
            }
        }
        Ok(Some(starts))
    }

    pub(crate) fn sample_guide_position(
        &self,
        guide: &Position,
        rng: &mut impl RngCore,
    ) -> Position {
        let mut position = *guide;
        if let Some(known) = self.hidden_opponent.as_ref() {
            let deck = self.priors[1].complete(known, rng);
            position.cards[5..].copy_from_slice(&deck);
        }
        position
    }

    fn build_start(
        &self,
        picks: [Option<[u8; 3]>; 2],
        opponent_deck: Option<[GameCard; 5]>,
        resolved_opponent: Option<[GameCard; 5]>,
        exact: bool,
        mut choose: impl FnMut(Weights) -> Option<usize>,
    ) -> Option<Position> {
        let mut rules = self.base_rules.clone();
        for _ in 0..self.roulette_count {
            let candidates = self
                .roulette
                .iter()
                .filter(|item| !rules.contains(&item.rule))
                .collect::<arrayvec::ArrayVec<_, 14>>();
            let weights = candidates
                .iter()
                .map(|item| item.weight)
                .collect::<arrayvec::ArrayVec<_, 14>>();
            let choice = choose(Weights::Custom(weights))?;
            rules.push(candidates[choice].rule);
        }
        for (a, b) in CONFLICTS {
            if rules.contains(&a) && rules.contains(&b) {
                let loser = if choose(Weights::Uniform(2))? == 0 {
                    a
                } else {
                    b
                };
                rules.retain(|rule| *rule != loser);
            }
        }

        let mut reveal_masks = [0; 2];
        let mut decks = if rules.contains(&Rule::Random) {
            let pools = self
                .pools
                .as_ref()
                .expect("validated random requires card pools");
            [
                draw_deck(&pools[0], &mut choose)?,
                match resolved_opponent {
                    Some(deck) => deck,
                    None => draw_deck(&pools[1], &mut choose)?,
                },
            ]
        } else if rules.contains(&Rule::Draft) {
            let drafts = self
                .draft
                .as_ref()
                .expect("validated draft requires offers");
            let deck_for = |i: usize, choose: &mut dyn FnMut(Weights) -> Option<usize>| {
                let draft = &drafts[i];
                let selection = if let Some(locked) = picks[i] {
                    locked
                } else if i == Side::Opponent.index() && self.policy == OpponentPolicy::Random {
                    let mut selection = draft.greedy;
                    for option in &mut selection[draft.choices.len()..] {
                        *option = choose(Weights::Uniform(3))? as u8 + 1;
                    }
                    selection
                } else {
                    draft.greedy
                };
                Some(draft.deck(selection))
            };
            [
                deck_for(0, &mut choose)?,
                match resolved_opponent {
                    Some(deck) => deck,
                    None => deck_for(1, &mut choose)?,
                },
            ]
        } else {
            let mut decks = self.decks.expect("validated rules require preset decks");
            if let Some(deck) = resolved_opponent.or(opponent_deck) {
                decks[1] = deck;
            }
            if let Some(known) = self.hidden_opponent.as_ref() {
                reveal_masks[1] = known_mask(known);
            }
            decks
        };

        if rules.contains(&Rule::Swap) {
            let me = choose(Weights::Uniform(5))?;
            let opponent = choose(Weights::Uniform(5))?;
            let [me_deck, opponent_deck] = &mut decks;
            std::mem::swap(&mut me_deck[me], &mut opponent_deck[opponent]);
            reveal_masks[0] |= 1 << me;
            reveal_masks[1] |= 1 << opponent;
        }
        let first = match self.first.fixed() {
            Some(first) => first,
            None if choose(Weights::Uniform(2))? == 0 => Side::Me,
            None => Side::Opponent,
        };
        let mut position = initial_position(decks, &rules, first);
        if !position.rules.has(Rule::AllOpen) {
            position.revealed = reveal_masks;
            if position.rules.has(Rule::ThreeOpen)
                && (!exact || self.information == Information::Observed)
            {
                for mask in &mut position.revealed {
                    *mask |= THREE_REVEALS[choose(Weights::Uniform(THREE_REVEALS.len()))?];
                }
            }
        }
        Some(position)
    }

    pub(crate) fn observation_key(&self, state: &Position, viewer: Side) -> ObservationKey {
        let known = self.known_cards(state, viewer);
        let hands = state
            .hands
            .map(|deck| deck.map(|card| known[usize::from(card)]));
        let board = state
            .board
            .map(|cell| cell.map(|placed| (state.cards[usize::from(placed.card)], placed.owner)));
        ObservationKey {
            board,
            hands,
            remaining: state.remaining,
            revealed: if self.information == Information::Full {
                [FULL_REVEAL; 2]
            } else {
                state.revealed
            },
            rules: state.rules.0,
            viewer,
            turn: state.turn,
            first: state.first,
            round: state.round,
            forced: if state.turn == viewer || self.information == Information::Full {
                state.forced
            } else {
                None
            },
        }
    }

    fn known_cards(&self, state: &Position, viewer: Side) -> [Option<GameCard>; 10] {
        let mut known = [None; 10];
        for (side, hand) in state.hands.iter().enumerate() {
            let visible = if self.information == Information::Full || side == viewer.index() {
                FULL_REVEAL
            } else {
                state.revealed[side] | !state.remaining[side]
            };
            for (slot, &card) in hand.iter().enumerate() {
                if visible & (1 << slot) != 0 {
                    known[usize::from(card)] = Some(state.cards[usize::from(card)]);
                }
            }
        }
        known
    }

    pub(crate) fn determinize(
        &self,
        state: &Position,
        viewer: Side,
        rng: &mut impl RngCore,
    ) -> Position {
        let mut sampled = *state;
        let visible = self.known_cards(state, viewer);
        for (side, knowledge) in visible.chunks_exact(5).enumerate() {
            if knowledge.iter().all(Option::is_some) {
                continue;
            }
            let knowledge: &[Option<GameCard>; 5] = knowledge.try_into().expect("five slots");
            let sample = if self.use_game_pools && state.rules.has(Rule::Random) {
                self.pools
                    .as_ref()
                    .and_then(|pools| sample_from_pool(&pools[side], knowledge, rng))
            } else {
                self.priors[side].sample(knowledge, rng)
            };
            let deck = sample.unwrap_or_else(|| random_completion(knowledge, rng));
            sampled.cards[(side * 5)..((side + 1) * 5)].copy_from_slice(&deck);
        }
        sampled
    }
}

fn enumerate_starts(
    limit: usize,
    path: &mut Vec<usize>,
    chance: BigRational,
    starts: &mut Vec<(Position, BigRational)>,
    build: &mut impl FnMut(&mut dyn FnMut(Weights) -> Option<usize>) -> Option<Position>,
) -> bool {
    if starts.len() == limit {
        return false;
    }
    let mut taken = 0;
    let mut event = None;
    let position = build(&mut |weights| {
        if let Some(&selected) = path.get(taken) {
            taken += 1;
            Some(selected)
        } else {
            event = Some(weights);
            None
        }
    });
    if let Some(position) = position {
        starts.push((position, chance));
        return true;
    }
    let Some(weights) = event else {
        return false;
    };
    let total = weights.total();
    for option in 0..weights.len() {
        let probability = BigRational::new(weights.get(option).into(), total.into());
        path.push(option);
        let complete = enumerate_starts(limit, path, &chance * probability, starts, build);
        path.pop();
        if !complete {
            return false;
        }
    }
    true
}

impl Prior {
    fn admits(&self, shown: &[Option<GameCard>; 5]) -> bool {
        match self {
            Self::Candidates(decks) => decks.iter().any(|(deck, _)| matches_shown(deck, shown)),
            Self::Pool(pool) => unused_pool(pool, shown).is_some(),
            Self::Random => true,
        }
    }

    fn sample(
        &self,
        shown: &[Option<GameCard>; 5],
        rng: &mut impl RngCore,
    ) -> Option<[GameCard; 5]> {
        match self {
            Self::Candidates(decks) => sample_from_candidates(decks, shown, rng),
            Self::Pool(pool) => sample_from_pool(pool, shown, rng),
            Self::Random => None,
        }
    }

    fn complete(&self, shown: &[Option<GameCard>; 5], rng: &mut impl RngCore) -> [GameCard; 5] {
        self.sample(shown, rng)
            .unwrap_or_else(|| random_completion(shown, rng))
    }
}

fn random_completion(known: &[Option<GameCard>; 5], rng: &mut impl RngCore) -> [GameCard; 5] {
    known.map(|card| {
        card.unwrap_or_else(|| GameCard {
            sides: std::array::from_fn(|_| (uniform(rng, 10) + 1) as u8),
            kind: 0,
        })
    })
}

enum Weights {
    Uniform(usize),
    Custom(arrayvec::ArrayVec<u32, 14>),
}

impl Weights {
    fn len(&self) -> usize {
        match self {
            Self::Uniform(count) => *count,
            Self::Custom(weights) => weights.len(),
        }
    }

    fn get(&self, index: usize) -> u32 {
        match self {
            Self::Uniform(_) => 1,
            Self::Custom(weights) => weights[index],
        }
    }

    fn total(&self) -> u64 {
        match self {
            Self::Uniform(count) => *count as u64,
            Self::Custom(weights) => weights.iter().copied().map(u64::from).sum(),
        }
    }

    fn sample(&self, rng: &mut impl RngCore) -> usize {
        let mut target = uniform(rng, self.total());
        if matches!(self, Self::Uniform(_)) {
            return target as usize;
        }
        for i in 0..self.len() {
            let weight = u64::from(self.get(i));
            if target < weight {
                return i;
            }
            target -= weight;
        }
        unreachable!("draw is less than the sum of weights")
    }
}

fn uniform(rng: &mut impl RngCore, upper: u64) -> u64 {
    let threshold = upper.wrapping_neg() % upper;
    loop {
        let value = rng.next_u64();
        if value >= threshold {
            return value % upper;
        }
    }
}

fn certain() -> BigRational {
    BigRational::from_integer(1.into())
}

fn draw_deck(
    pool: &[GameCard],
    choose: &mut impl FnMut(Weights) -> Option<usize>,
) -> Option<[GameCard; 5]> {
    let mut drawn = arrayvec::ArrayVec::<usize, 5>::new();
    let mut cards = [pool[0]; 5];
    for card in &mut cards {
        let mut index = choose(Weights::Uniform(pool.len() - drawn.len()))?;
        for &excluded in &drawn {
            if index >= excluded {
                index += 1;
            }
        }
        let at = drawn.partition_point(|&existing| existing < index);
        drawn.insert(at, index);
        *card = pool[index];
    }
    Some(cards)
}

pub(crate) fn reveal_round(position: &mut Position, rng: &mut impl RngCore) {
    if position.rules.has(Rule::AllOpen) {
        position.revealed = [FULL_REVEAL; 2];
    } else if position.rules.has(Rule::ThreeOpen) {
        for mask in &mut position.revealed {
            *mask |= THREE_REVEALS[uniform(rng, THREE_REVEALS.len() as u64) as usize];
        }
    }
}

fn sample_from_candidates(
    candidates: &[([GameCard; 5], u32)],
    shown: &[Option<GameCard>; 5],
    rng: &mut impl RngCore,
) -> Option<[GameCard; 5]> {
    let eligible = || {
        candidates
            .iter()
            .filter(|(deck, _)| matches_shown(deck, shown))
    };
    let total = eligible().map(|(_, weight)| u64::from(*weight)).sum();
    if total == 0 {
        return None;
    }
    let mut target = uniform(rng, total);
    for (deck, weight) in eligible() {
        let weight = u64::from(*weight);
        if target < weight {
            return Some(*deck);
        }
        target -= weight;
    }
    unreachable!("draw is less than the sum of eligible weights")
}

fn matches_shown(deck: &[GameCard; 5], shown: &[Option<GameCard>; 5]) -> bool {
    shown
        .iter()
        .zip(deck)
        .all(|(shown, actual)| shown.is_none_or(|card| card == *actual))
}

fn sample_from_pool(
    pool: &[GameCard],
    shown: &[Option<GameCard>; 5],
    rng: &mut impl RngCore,
) -> Option<[GameCard; 5]> {
    let mut available = unused_pool(pool, shown)?;
    Some(shown.map(|shown| {
        shown.unwrap_or_else(|| {
            let index = uniform(rng, available.len() as u64) as usize;
            available.swap_remove(index)
        })
    }))
}

fn unused_pool(pool: &[GameCard], shown: &[Option<GameCard>; 5]) -> Option<Vec<GameCard>> {
    let mut available = pool.to_vec();
    for shown in shown.iter().flatten() {
        let found = available.iter().position(|card| card == shown)?;
        available.swap_remove(found);
    }
    Some(available)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand::rngs::StdRng;
    use serde_json::json;

    fn uniform_deck(value: u8) -> [Card; 5] {
        std::array::from_fn(|_| Card {
            sides: [value; 4],
            kind: 0,
        })
    }

    fn request(rules: Vec<Rule>) -> SolveRequest {
        SolveRequest {
            me: Some(uniform_deck(3)),
            opponent: Some(uniform_deck(7)),
            first: First::Me,
            rules,
            ..Default::default()
        }
    }

    #[test]
    fn root_cases_preserve_roulette_weights_and_resolve_conflicts() {
        let mut request = request(vec![Rule::Roulette, Rule::Order, Rule::Chaos]);
        request.roulette = vec![
            WeightedRule {
                rule: Rule::Same,
                weight: 1,
            },
            WeightedRule {
                rule: Rule::Plus,
                weight: 3,
            },
        ];
        let prepared = request.prepare().unwrap();
        assert!(prepared.exact_starts(3).unwrap().is_none());
        let cases = prepared.exact_starts(4).unwrap().unwrap();
        assert_eq!(cases.len(), 4);
        assert_eq!(
            cases
                .iter()
                .map(|(_, weight)| weight)
                .cloned()
                .sum::<BigRational>(),
            certain()
        );
        let same_weight: BigRational = cases
            .iter()
            .filter(|(position, _)| position.rules.has(Rule::Same))
            .map(|(_, weight)| weight)
            .cloned()
            .sum();
        assert_eq!(same_weight, BigRational::new(1.into(), 4.into()));
        assert!(cases.iter().all(
            |(position, _)| position.rules.has(Rule::Order) != position.rules.has(Rule::Chaos)
        ));
    }

    #[test]
    fn swap_keeps_every_pair_equiprobable_and_public() {
        let request = request(vec![Rule::Swap]);
        let cases = request
            .prepare()
            .unwrap()
            .exact_starts(25)
            .unwrap()
            .unwrap();
        assert_eq!(cases.len(), 25);
        for (position, weight) in cases {
            let swapped_me = position.revealed[0].trailing_zeros() as usize;
            let swapped_opponent = position.revealed[1].trailing_zeros() as usize;
            assert_eq!(weight, BigRational::new(1.into(), 25.into()));
            assert_eq!(position.cards[swapped_me].sides, [7; 4]);
            assert_eq!(position.cards[5 + swapped_opponent].sides, [3; 4]);
        }
    }

    #[test]
    fn collected_cards_follow_selection_order_without_replacement() {
        let pool: Vec<_> = (1..=6)
            .map(|value| GameCard {
                sides: [value; 4],
                kind: 0,
            })
            .collect();
        let mut selected = [3, 0, 3, 1, 1].into_iter();
        let deck = draw_deck(&pool, &mut |weights| {
            assert!(weights.len() >= 2);
            selected.next()
        })
        .unwrap();
        assert_eq!(deck.map(|card| card.sides[0]), [4, 1, 6, 3, 5]);
    }

    #[test]
    fn draft_accepts_a_prefix_and_recommends_the_next_group() {
        let mut request = request(vec![Rule::Draft]);
        let menu = |choices: Vec<u8>| DraftInput {
            offers: std::array::from_fn(|group| {
                std::array::from_fn(|option| {
                    vec![
                        Card {
                            sides: [option as u8 + 1; 4],
                            kind: 0,
                        };
                        DRAFT_SIZES[group]
                    ]
                })
            }),
            choices,
        };
        request.draft = Some(Pair {
            me: menu(vec![2]),
            opponent: menu(vec![1, 2, 3]),
        });
        let prepared = request.prepare().unwrap();
        assert_eq!(prepared.draft_next_group(Side::Me), Some(2));
        assert_eq!(prepared.draft_options(Side::Me).unwrap().len(), 9);
        assert!(prepared.draft_options(Side::Opponent).is_none());
        let mut rng = StdRng::seed_from_u64(1);
        let position = prepared
            .sample_start(&mut rng, Some([2, 1, 3]), None)
            .unwrap();
        assert_eq!(
            position.cards.map(|card| card.sides[0]),
            [2, 2, 1, 1, 3, 1, 1, 2, 2, 3]
        );
        assert!(
            prepared
                .sample_start(&mut rng, Some([3, 1, 3]), None)
                .is_err()
        );
    }

    #[test]
    fn partial_decks_condition_on_known_cards_and_validate_replay() {
        let mut request = request(vec![]);
        request.phase = Phase::Position;
        request.information = Information::Observed;
        request.first = First::Opponent;
        request.opponent = None;
        request.moves = vec![Move { slot: 1, cell: 1 }];
        assert!(request.prepare().is_err());
        request.known_opponent = Some([Some(uniform_deck(7)[0].clone()), None, None, None, None]);
        request.priors = Some(Pair {
            me: PriorInput::Random,
            opponent: PriorInput::Candidates {
                decks: vec![
                    WeightedDeck {
                        cards: uniform_deck(7),
                        weight: 1,
                    },
                    WeightedDeck {
                        cards: uniform_deck(10),
                        weight: 3,
                    },
                ],
            },
        });
        let prepared = request.prepare().unwrap();
        let guide = prepared.guide_positions()[0].0;
        let real = prepared.sample_guide_position(&guide, &mut StdRng::seed_from_u64(0));
        assert_eq!(
            real.cards[5..]
                .iter()
                .map(|card| card.sides[0])
                .collect::<Vec<_>>(),
            [7; 5]
        );
        assert_eq!(
            prepared.observation_key(&guide, Side::Me),
            prepared.observation_key(&real, Side::Me)
        );
        assert!(prepared.exact_starts(1).unwrap().is_none());
    }

    #[test]
    fn observation_depends_on_public_types_and_keeps_hidden_values_private() {
        let mut request = request(vec![Rule::ThreeOpen]);
        request.phase = Phase::Position;
        request.information = Information::Observed;
        request.revealed = Some(Pair {
            me: vec![2, 3, 4],
            opponent: vec![2, 3, 4],
        });
        let opponent = request.opponent.as_mut().unwrap();
        opponent[1].kind = 1;
        let first = request.prepare().unwrap();
        let opponent = request.opponent.as_mut().unwrap();
        opponent[0].kind = 2;
        opponent[0].sides = [9, 2, 3, 4];
        let second = request.prepare().unwrap();
        assert_eq!(
            first.observation_key(&first.guide_positions()[0].0, Side::Me),
            second.observation_key(&second.guide_positions()[0].0, Side::Me),
        );
        request.opponent.as_mut().unwrap()[1].kind = 3;
        let third = request.prepare().unwrap();
        assert_ne!(
            first.observation_key(&first.guide_positions()[0].0, Side::Me),
            third.observation_key(&third.guide_positions()[0].0, Side::Me),
        );
    }

    #[test]
    fn parses_and_serializes_numeric_card_tuples() {
        let input = json!([10, 1, 2, 3, 42]);
        let card: Card = serde_json::from_value(input.clone()).unwrap();
        assert_eq!(card.sides, [10, 1, 2, 3]);
        assert_eq!(card.kind, 42);
        assert_eq!(serde_json::to_value(&card).unwrap(), input);
        for invalid in [
            json!([10, 1, 2, 3]),
            json!([10, 1, 2, 3, 0, 0]),
            json!(["A", 1, 2, 3, 0]),
            json!([10, 1, 2, 3, -1]),
            json!([10, 1, 2, 3, 65536]),
            json!({"sides": [10, 1, 2, 3], "type": "primal"}),
        ] {
            assert!(
                serde_json::from_value::<Card>(invalid.clone()).is_err(),
                "{invalid}"
            );
        }
        let mut request = request(vec![]);
        request.me.as_mut().unwrap()[2].sides[3] = 11;
        assert_eq!(request.prepare().err().unwrap().field, "me[2][3]");
    }
}
