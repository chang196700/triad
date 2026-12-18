use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};

use crate::simulation::{ACTION_COUNT, ChanceKind, ExactLabel, Game, Observation};
use crate::{Card, Side, SolveError, SolveRequest};

#[pyclass(name = "Game", module = "triad_ml._native")]
struct PyGame {
    game: Game,
}

#[pymethods]
impl PyGame {
    #[new]
    #[pyo3(signature = (request_json, seed=0, draft_me=None, draft_opponent=None, resolved_opponent=None))]
    fn new(
        request_json: &str,
        seed: u64,
        draft_me: Option<[u8; 3]>,
        draft_opponent: Option<[u8; 3]>,
        resolved_opponent: Option<[[u16; 5]; 5]>,
    ) -> PyResult<Self> {
        let request = parse_request(request_json)?;
        let game = Game::new(
            &request,
            seed,
            [draft_me, draft_opponent],
            parse_deck(resolved_opponent)?,
        )
        .map_err(invalid)?;
        Ok(Self { game })
    }

    fn clone(&self) -> Self {
        Self {
            game: self.game.clone(),
        }
    }

    fn turn(&self) -> usize {
        self.game.turn().index()
    }

    #[pyo3(signature = (viewer=None, full=false))]
    fn observe<'py>(
        &self,
        py: Python<'py>,
        viewer: Option<usize>,
        full: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let viewer = match viewer {
            None => self.game.turn(),
            Some(0) => Side::Me,
            Some(1) => Side::Opponent,
            _ => return Err(PyValueError::new_err("viewer must be 0 or 1")),
        };
        observation_to_python(py, self.game.observe(viewer, full))
    }

    fn legal_actions(&self) -> Vec<usize> {
        self.game.legal_actions()
    }

    fn step(&mut self, action: usize) -> PyResult<()> {
        self.game.step(action).map_err(invalid)
    }

    fn chance_kind(&self) -> Option<&'static str> {
        match self.game.chance_kind()? {
            ChanceKind::ForcedSlot => Some("forced_slot"),
            ChanceKind::Reveal(Side::Me) => Some("reveal_me"),
            ChanceKind::Reveal(Side::Opponent) => Some("reveal_opponent"),
        }
    }

    fn chance_outcomes(&self) -> Vec<(usize, f64)> {
        self.game.chance_outcomes()
    }

    fn apply_chance(&mut self, outcome: usize) -> PyResult<()> {
        self.game.apply_chance(outcome).map_err(invalid)
    }

    fn sample_chance(&mut self) {
        self.game.sample_chance();
    }

    fn sample_chance_event(&mut self) -> Option<usize> {
        self.game.sample_chance_event()
    }

    fn scores(&self) -> Option<Vec<usize>> {
        self.game
            .scores()
            .map(|scores| scores.into_iter().map(usize::from).collect())
    }

    fn state_key<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.game.state_key())
    }

    fn snapshot(&self) -> String {
        self.game.snapshot()
    }

    #[staticmethod]
    fn from_snapshot(snapshot: &str) -> PyResult<Self> {
        let game = Game::from_snapshot(snapshot).map_err(invalid)?;
        Ok(Self { game })
    }

    #[pyo3(signature = (node_limit=25_000_000, cache_limit=262_144))]
    fn exact<'py>(
        &self,
        py: Python<'py>,
        node_limit: u64,
        cache_limit: usize,
    ) -> PyResult<Option<Bound<'py, PyDict>>> {
        py.detach(|| self.game.exact(node_limit, cache_limit))
            .map(|label| label_to_python(py, label))
            .transpose()
    }
}

#[pyfunction]
#[pyo3(signature = (games, node_limit=25_000_000, cache_limit=262_144))]
fn exact_batch(
    py: Python<'_>,
    games: Vec<Py<PyGame>>,
    node_limit: u64,
    cache_limit: usize,
) -> PyResult<Vec<Option<Bound<'_, PyDict>>>> {
    let games = clone_games(py, games);
    py.detach(|| Game::exact_batch(&games, node_limit, cache_limit))
        .into_iter()
        .map(|label| label.map(|label| label_to_python(py, label)).transpose())
        .collect()
}

#[pyfunction]
#[pyo3(signature = (games, node_limit=25_000_000, cache_limit=262_144))]
fn exact_outcomes(
    py: Python<'_>,
    games: Vec<Py<PyGame>>,
    node_limit: u64,
    cache_limit: usize,
) -> Vec<Option<[f64; 3]>> {
    let games = clone_games(py, games);
    py.detach(|| Game::exact_outcomes(&games, node_limit, cache_limit))
}

fn clone_games(py: Python<'_>, games: Vec<Py<PyGame>>) -> Vec<Game> {
    games
        .into_iter()
        .map(|game| game.borrow(py).game.clone())
        .collect()
}

#[pyfunction]
#[pyo3(signature = (request_json, limit=4096, seed=0, draft_me=None, draft_opponent=None, resolved_opponent=None))]
fn enumerate_starts(
    py: Python<'_>,
    request_json: &str,
    limit: usize,
    seed: u64,
    draft_me: Option<[u8; 3]>,
    draft_opponent: Option<[u8; 3]>,
    resolved_opponent: Option<[[u16; 5]; 5]>,
) -> PyResult<Option<Vec<(PyGame, f64)>>> {
    let request = parse_request(request_json)?;
    let resolved_opponent = parse_deck(resolved_opponent)?;
    let starts = py
        .detach(|| {
            Game::enumerate_starts(
                &request,
                limit,
                seed,
                [draft_me, draft_opponent],
                resolved_opponent,
            )
        })
        .map_err(invalid)?;
    Ok(starts.map(|starts| {
        starts
            .into_iter()
            .map(|(game, weight)| (PyGame { game }, weight))
            .collect()
    }))
}

#[pymodule]
fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add("ACTION_COUNT", ACTION_COUNT)?;
    module.add_class::<PyGame>()?;
    module.add_function(wrap_pyfunction!(exact_batch, module)?)?;
    module.add_function(wrap_pyfunction!(exact_outcomes, module)?)?;
    module.add_function(wrap_pyfunction!(enumerate_starts, module)?)?;
    Ok(())
}

fn invalid(error: SolveError) -> PyErr {
    PyValueError::new_err(error.to_string())
}

fn parse_request(json: &str) -> PyResult<SolveRequest> {
    let mut deserializer = serde_json::Deserializer::from_str(json);
    let request = serde_path_to_error::deserialize(&mut deserializer)
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    deserializer
        .end()
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    Ok(request)
}

fn parse_deck(deck: Option<[[u16; 5]; 5]>) -> PyResult<Option<[Card; 5]>> {
    let Some(deck) = deck else {
        return Ok(None);
    };
    if deck
        .iter()
        .flat_map(|card| &card[..4])
        .any(|rank| !(1..=10).contains(rank))
    {
        return Err(PyValueError::new_err(
            "resolved_opponent: card ranks must be from 1 to 10",
        ));
    }
    Ok(Some(deck.map(|card| Card {
        sides: std::array::from_fn(|side| card[side] as u8),
        kind: card[4],
    })))
}

fn encode_card(card: Card) -> Vec<u16> {
    card.sides
        .into_iter()
        .map(u16::from)
        .chain([card.kind])
        .collect()
}

fn observation_to_python(py: Python<'_>, observation: Observation) -> PyResult<Bound<'_, PyDict>> {
    let result = PyDict::new(py);
    let board = PyList::empty(py);
    for cell in observation.board {
        if let Some(cell) = cell {
            let entry = PyDict::new(py);
            entry.set_item("card", encode_card(cell.card))?;
            entry.set_item("owner", cell.owner)?;
            board.append(entry)?;
        } else {
            board.append(py.None())?;
        }
    }
    let rules: Vec<_> = observation
        .rules
        .iter()
        .map(|rule| serde_json::to_value(rule).expect("rule is serializable"))
        .collect();
    let rules: Vec<_> = rules
        .iter()
        .map(|rule| rule.as_str().expect("rule serializes to a string"))
        .collect();
    result.set_item("board", board)?;
    result.set_item(
        "hands",
        observation
            .hands
            .map(|hand| hand.map(|card| card.map(encode_card))),
    )?;
    result.set_item("remaining", observation.remaining)?;
    result.set_item("revealed", observation.revealed)?;
    result.set_item("rules", rules)?;
    result.set_item("first", observation.first)?;
    result.set_item("turn", observation.turn)?;
    result.set_item("round", observation.round)?;
    result.set_item("forced", observation.forced)?;
    result.set_item("viewer", observation.viewer)?;
    Ok(result)
}

fn label_to_python(py: Python<'_>, label: ExactLabel) -> PyResult<Bound<'_, PyDict>> {
    let result = PyDict::new(py);
    result.set_item("value", label.value)?;
    result.set_item("wdl", label.wdl)?;
    result.set_item("action_values", label.action_values)?;
    result.set_item("action_wdl", label.action_wdl)?;
    result.set_item("optimal_actions", label.optimal_actions)?;
    result.set_item("nodes", label.nodes)?;
    Ok(result)
}
