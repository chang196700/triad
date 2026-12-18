use std::fmt;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::ToPrimitive;
use serde::{Deserialize, Serialize};

mod approximate;
mod exact;
mod game;
#[cfg(feature = "python")]
mod python;
mod setup;
pub mod simulation;
mod solve;

pub use setup::*;
pub use solve::solve;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Side {
    Me,
    Opponent,
}

impl Side {
    pub(crate) const fn index(self) -> usize {
        self as usize
    }

    pub const fn other(self) -> Self {
        match self {
            Self::Me => Self::Opponent,
            Self::Opponent => Self::Me,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[repr(u8)]
pub enum Rule {
    AllOpen,
    ThreeOpen,
    Same,
    SuddenDeath,
    Plus,
    Random,
    Order,
    Chaos,
    Reverse,
    FallenAce,
    Ascension,
    Descension,
    Swap,
    Draft,
    Roulette,
}

impl Rule {
    pub const ALL: [Self; 15] = [
        Self::AllOpen,
        Self::ThreeOpen,
        Self::Same,
        Self::SuddenDeath,
        Self::Plus,
        Self::Random,
        Self::Order,
        Self::Chaos,
        Self::Reverse,
        Self::FallenAce,
        Self::Ascension,
        Self::Descension,
        Self::Swap,
        Self::Draft,
        Self::Roulette,
    ];
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OpponentPolicy {
    #[default]
    Random,
    Greedy,
    Optimal,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Information {
    #[default]
    Full,
    Observed,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SearchMode {
    #[default]
    Auto,
    Exact,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SearchOptions {
    pub mode: SearchMode,
    pub node_limit: u64,
    pub cache_limit: usize,
    pub iterations: u32,
    pub samples: u32,
    pub seed: u64,
}

impl Default for SearchOptions {
    fn default() -> Self {
        Self {
            mode: SearchMode::Auto,
            node_limit: 25_000_000,
            cache_limit: 262_144,
            iterations: 1_024,
            samples: 1_000,
            seed: 0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Move {
    pub slot: u8,
    pub cell: u8,
}

impl Move {
    pub(crate) fn action(self) -> Option<game::Action> {
        ((1..=5).contains(&self.slot) && (1..=9).contains(&self.cell)).then(|| game::Action {
            slot: self.slot - 1,
            cell: self.cell - 1,
        })
    }
}

impl From<game::Action> for Move {
    fn from(action: game::Action) -> Self {
        Self {
            slot: action.slot + 1,
            cell: action.cell + 1,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SolveError {
    pub field: String,
    pub message: String,
}

impl SolveError {
    pub(crate) fn new(field: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            field: field.into(),
            message: message.into(),
        }
    }
}

impl fmt::Display for SolveError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.field, self.message)
    }
}

impl std::error::Error for SolveError {}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SolveStatus {
    Exact,
    Estimated,
    Incomplete,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct SolveResult {
    pub status: SolveStatus,
    pub information: Information,
    pub policy: OpponentPolicy,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub outcome: Option<Outcome>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub analysis: Option<Analysis>,
    pub search: SearchStats,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct SearchStats {
    pub nodes: u64,
    pub peak_cache: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub iterations: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub samples: Option<u32>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Outcome {
    pub win: f64,
    pub draw: f64,
    pub loss: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub exact_fractions: Option<[String; 3]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub interval_95: Option<[[f64; 2]; 3]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub samples: Option<u32>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct Analysis {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub turn: Option<Side>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub score: Option<[u8; 2]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub recommended: Option<Move>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub candidates: Vec<MoveResult>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub variation: Vec<Move>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub conditions: Vec<Condition>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub draft: Option<DraftAdvice>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct MoveResult {
    pub action: Move,
    pub outcome: Outcome,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Condition {
    pub event: ConditionEvent,
    pub probability: f64,
    pub outcome: Outcome,
    pub analysis: Analysis,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum ConditionEvent {
    Starter { side: Side },
    ForcedCard { slot: u8 },
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct DraftAdvice {
    pub group: u8,
    pub recommended_option: u8,
    pub candidates: Vec<DraftResult>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct DraftResult {
    pub option: u8,
    pub outcome: Outcome,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Wdl {
    pub win: BigRational,
    pub draw: BigRational,
    pub loss: BigRational,
}

impl Wdl {
    pub fn terminal(scores: [u8; 2]) -> Self {
        Self::from_counts(
            u64::from(scores[0] > scores[1]),
            u64::from(scores[0] == scores[1]),
            u64::from(scores[0] < scores[1]),
        )
    }

    pub fn from_counts(win: u64, draw: u64, loss: u64) -> Self {
        let total = BigInt::from(win + draw + loss);
        let probability = |count| BigRational::new(BigInt::from(count), total.clone());
        Self {
            win: probability(win),
            draw: probability(draw),
            loss: probability(loss),
        }
    }

    fn zero() -> Self {
        let zero = BigRational::default();
        Self {
            win: zero.clone(),
            draw: zero.clone(),
            loss: zero,
        }
    }

    fn add_weighted(&mut self, other: &Self, weight: &BigRational) {
        self.win += &other.win * weight;
        self.draw += &other.draw * weight;
        self.loss += &other.loss * weight;
    }

    fn exact_outcome(&self) -> Outcome {
        let [win, draw, loss] = [&self.win, &self.draw, &self.loss].map(fraction_as_float);
        Outcome {
            win,
            draw,
            loss,
            exact_fractions: Some([
                self.win.to_string(),
                self.draw.to_string(),
                self.loss.to_string(),
            ]),
            interval_95: None,
            samples: None,
        }
    }
}

fn fraction_as_float(value: &BigRational) -> f64 {
    value.to_f64().expect("outcome probabilities are bounded")
}
