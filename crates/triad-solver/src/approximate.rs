use std::collections::HashMap;
use std::hash::{DefaultHasher, Hash, Hasher};

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

use crate::exact::greedy_action;
use crate::game::{Action, Position};
use crate::setup::{ObservationKey, Prepared, reveal_round};
use crate::{OpponentPolicy, Outcome, SearchOptions, Side};

#[derive(Clone, Copy, Default)]
pub(crate) struct Counts([u32; 3]);

impl Counts {
    pub fn record(&mut self, scores: [u8; 2]) {
        let index = match scores[0].cmp(&scores[1]) {
            std::cmp::Ordering::Greater => 0,
            std::cmp::Ordering::Equal => 1,
            std::cmp::Ordering::Less => 2,
        };
        self.0[index] += 1;
    }

    pub fn outcome(self) -> Outcome {
        let samples = self.0.iter().sum::<u32>();
        let n = f64::from(samples);
        let [win, draw, loss] = self.0.map(|count| f64::from(count) / n);
        let interval_95 = [win, draw, loss].map(|estimate| {
            let z: f64 = 1.959_963_984_540_054;
            let z_squared = z.powi(2);
            let denominator = 1.0 + z_squared / n;
            let center = (estimate + z_squared / (2.0 * n)) / denominator;
            let half = z * (estimate * (1.0 - estimate) / n + z_squared / (4.0 * n * n)).sqrt()
                / denominator;
            [(center - half).max(0.0), (center + half).min(1.0)]
        });
        Outcome {
            win,
            draw,
            loss,
            exact_fractions: None,
            interval_95: Some(interval_95),
            samples: Some(samples),
        }
    }

    fn preference(self, side: Side) -> (u32, u32) {
        (self.0[if side == Side::Me { 0 } else { 2 }], self.0[1])
    }
}

#[derive(Clone, Copy, Default)]
struct Edge {
    counts: Counts,
    visits: u32,
}

type Tree = HashMap<ObservationKey, Vec<(Action, Edge)>>;

pub(crate) struct Simulator<'a> {
    prepared: &'a Prepared,
    opponent: OpponentPolicy,
    options: &'a SearchOptions,
    decisions: HashMap<ObservationKey, Action>,
    recommendations: HashMap<ObservationKey, Action>,
    pub nodes: u64,
    pub peak_cache: usize,
}

impl<'a> Simulator<'a> {
    pub fn new(
        prepared: &'a Prepared,
        opponent: OpponentPolicy,
        options: &'a SearchOptions,
    ) -> Self {
        Self {
            prepared,
            opponent,
            options,
            decisions: HashMap::new(),
            recommendations: HashMap::new(),
            nodes: 0,
            peak_cache: 0,
        }
    }

    pub fn recommend(&mut self, position: &Position) -> Action {
        let action = self.train(position, self.options.iterations);
        let key = self.prepared.observation_key(position, position.turn);
        self.recommendations.insert(key, action);
        action
    }

    pub fn simulate(&mut self, mut position: Position, rng: &mut ChaCha8Rng) -> [u8; 2] {
        loop {
            if let Some(scores) = self.resolve(&mut position, rng) {
                return scores;
            }
            let action = match self.fixed_policy(&position, rng) {
                Some(action) => action,
                None => {
                    let key = self.prepared.observation_key(&position, position.turn);
                    if let Some(&action) = self
                        .recommendations
                        .get(&key)
                        .or_else(|| self.decisions.get(&key))
                    {
                        action
                    } else {
                        let iterations = (self.options.iterations / 64).clamp(2, 16);
                        let action = self.train(&position, iterations);
                        self.cache_decision(key, action);
                        action
                    }
                }
            };
            position = position.play(action).0;
            self.nodes += 1;
        }
    }

    fn cache_decision(&mut self, key: ObservationKey, action: Action) {
        if self.decisions.len() < self.options.cache_limit.saturating_sub(self.tree_limit()) {
            self.decisions.insert(key, action);
            self.peak_cache = self.peak_cache.max(self.decisions.len());
        }
    }

    fn tree_limit(&self) -> usize {
        (self.options.cache_limit / 2).clamp(1, 4096)
    }

    fn train(&mut self, position: &Position, iterations: u32) -> Action {
        let choices = position.legal_actions();
        if choices.len() == 1 {
            return choices[0];
        }
        let root = self.prepared.observation_key(position, position.turn);
        let mut hasher = DefaultHasher::new();
        root.hash(&mut hasher);
        let mut rng =
            ChaCha8Rng::seed_from_u64(hasher.finish() ^ self.options.seed ^ 0xe222_039d_52b3_a5e7);
        let mut tree = Tree::new();
        let tree_limit = self.tree_limit();
        for _ in 0..iterations {
            let mut sampled = self.prepared.determinize(position, position.turn, &mut rng);
            let mut path = Vec::new();
            let mut expanded = false;
            let scores = loop {
                if let Some(scores) = self.resolve(&mut sampled, &mut rng) {
                    break scores;
                }
                let action = if let Some(action) = self.fixed_policy(&sampled, &mut rng) {
                    action
                } else if expanded {
                    greedy_action(&sampled)
                } else {
                    let key = self.prepared.observation_key(&sampled, sampled.turn);
                    if tree.len() < tree_limit || tree.contains_key(&key) {
                        let edges = tree.entry(key.clone()).or_insert_with(|| {
                            sampled
                                .legal_actions()
                                .into_iter()
                                .map(|action| (action, Edge::default()))
                                .collect()
                        });
                        let index = select(edges, sampled.turn, &mut rng);
                        expanded = edges[index].1.visits == 0;
                        path.push((key, index));
                        edges[index].0
                    } else {
                        greedy_action(&sampled)
                    }
                };
                sampled = sampled.play(action).0;
                self.nodes += 1;
            };
            for (key, index) in path {
                let edge =
                    &mut tree.get_mut(&key).expect("visited node stays in the tree")[index].1;
                edge.counts.record(scores);
                edge.visits += 1;
            }
        }
        self.peak_cache = self.peak_cache.max(tree.len() + self.decisions.len());
        tree.remove(&root)
            .and_then(|edges| best_edge(edges, position.turn))
            .unwrap_or_else(|| greedy_action(position))
    }

    fn fixed_policy(&self, position: &Position, rng: &mut ChaCha8Rng) -> Option<Action> {
        if position.turn == Side::Me {
            return None;
        }
        match self.opponent {
            OpponentPolicy::Random => {
                let actions = position.legal_actions();
                Some(actions[rng.random_range(0..actions.len())])
            }
            OpponentPolicy::Greedy => Some(greedy_action(position)),
            OpponentPolicy::Optimal => None,
        }
    }

    fn resolve(&self, position: &mut Position, rng: &mut ChaCha8Rng) -> Option<[u8; 2]> {
        if position.full() {
            if let Some(mut next) = position.rematch() {
                reveal_round(&mut next, rng);
                *position = next;
            } else {
                return Some(position.scores());
            }
        }
        let forced: arrayvec::ArrayVec<u8, 5> = position.forced_slots().collect();
        if !forced.is_empty() {
            position.forced = Some(forced[rng.random_range(0..forced.len())]);
        }
        None
    }
}

fn select(edges: &[(Action, Edge)], side: Side, rng: &mut ChaCha8Rng) -> usize {
    let unseen: arrayvec::ArrayVec<usize, 45> = edges
        .iter()
        .enumerate()
        .filter_map(|(index, (_, edge))| (edge.visits == 0).then_some(index))
        .collect();
    if !unseen.is_empty() {
        return unseen[rng.random_range(0..unseen.len())];
    }
    let total = edges
        .iter()
        .map(|(_, edge)| u64::from(edge.visits))
        .sum::<u64>() as f64;
    let exploration = 2.0 * total.ln();
    let value = |edge: Edge| {
        let (win, draw) = edge.counts.preference(side);
        let visits = f64::from(edge.visits);
        (f64::from(win) + 0.125 * f64::from(draw)) / visits + (exploration / visits).sqrt()
    };
    edges
        .iter()
        .enumerate()
        .max_by(|(_, (left_action, left)), (_, (right_action, right))| {
            value(*left)
                .total_cmp(&value(*right))
                .then_with(|| right_action.cmp(left_action))
        })
        .expect("a decision has legal actions")
        .0
}

fn best_edge(edges: Vec<(Action, Edge)>, side: Side) -> Option<Action> {
    edges
        .into_iter()
        .filter(|(_, edge)| edge.visits > 0)
        .max_by(|(left_action, left), (right_action, right)| {
            let (left_win, left_draw) = left.counts.preference(side);
            let (right_win, right_draw) = right.counts.preference(side);
            let left_visits = u64::from(left.visits);
            let right_visits = u64::from(right.visits);
            (u64::from(left_win) * right_visits)
                .cmp(&(u64::from(right_win) * left_visits))
                .then_with(|| {
                    (u64::from(left_draw) * right_visits)
                        .cmp(&(u64::from(right_draw) * left_visits))
                })
                .then_with(|| right_action.cmp(left_action))
        })
        .map(|(action, _)| action)
}
