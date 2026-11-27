use std::cmp::Ordering;

use num_rational::BigRational;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

use crate::approximate::{Counts, Simulator};
use crate::exact::{Exact, ExactValue, greedy_action};
use crate::game::Position;
use crate::setup::Prepared;
use crate::{
    Analysis, Condition, ConditionEvent, DraftAdvice, DraftResult, MoveResult, OpponentPolicy,
    Outcome, SearchMode, SearchStats, Side, SolveError, SolveRequest, SolveResult, SolveStatus,
    Wdl, fraction_as_float,
};

pub fn solve(request: &SolveRequest) -> Result<SolveResult, SolveError> {
    let prepared = request.prepare()?;
    let options = &request.options;
    let starts = prepared.exact_starts(
        usize::try_from(options.node_limit)
            .unwrap_or(usize::MAX)
            .min(4096),
    )?;
    let mut exact = Exact::new(request.policy, options.node_limit, options.cache_limit);
    let mut result = SolveResult {
        status: SolveStatus::Incomplete,
        information: request.information,
        policy: request.policy,
        outcome: None,
        analysis: None,
        search: SearchStats::default(),
        note: None,
    };
    if let Some(starts) = starts.as_ref() {
        let guide = prepared.guide_positions();
        let solved = exact_starts(&mut exact, starts, &guide, request.policy);
        result.search.nodes = exact.nodes;
        result.search.peak_cache = exact.peak_cache;
        if let Ok((outcome, analysis)) = solved {
            result.status = SolveStatus::Exact;
            result.outcome = Some(outcome.exact_outcome());
            result.analysis = analysis;
            return Ok(result);
        }
    }
    let reason = if starts.is_none() {
        "Hidden information, unresolved draft choices, or the number of setup branches require sampling."
    } else {
        "The exact search reached its node budget."
    };
    if options.mode == SearchMode::Exact {
        result.note = Some(reason.into());
        return Ok(result);
    }

    let mut simulator = Simulator::new(&prepared, request.policy, options);
    let mut rng = ChaCha8Rng::seed_from_u64(options.seed ^ 0x5e31_632c_1e45_c658);
    let mine = prepared.draft_options(Side::Me);
    let theirs = prepared.draft_options(Side::Opponent);
    let opponent_draft = if request.policy == OpponentPolicy::Optimal {
        theirs
            .as_deref()
            .map(|choices| {
                let scored = score_drafts(
                    &mut simulator,
                    &prepared,
                    choices,
                    mine.as_deref(),
                    None,
                    Side::Opponent,
                    options.iterations,
                    &mut rng,
                )?;
                Ok::<_, SolveError>(preferred_draft(&scored, Side::Opponent))
            })
            .transpose()?
    } else {
        None
    };
    let (my_draft, draft_advice) = if let Some(choices) = mine.as_deref() {
        let scored = score_drafts(
            &mut simulator,
            &prepared,
            choices,
            None,
            opponent_draft,
            Side::Me,
            options.iterations,
            &mut rng,
        )?;
        let chosen = preferred_draft(&scored, Side::Me);
        let group = prepared
            .draft_next_group(Side::Me)
            .expect("there is an unresolved draft group");
        let group_index = usize::from(group - 1);
        let mut candidates = Vec::with_capacity(3);
        for option in 1..=3 {
            let group_choices: Vec<_> = scored
                .iter()
                .filter(|(choice, _)| choice[group_index] == option)
                .cloned()
                .collect();
            let best = preferred_draft(&group_choices, Side::Me);
            let estimate = evaluate_draft(
                &mut simulator,
                &prepared,
                Some(best),
                opponent_draft,
                None,
                Side::Me,
                options.samples.min(128),
                &mut rng,
            )?;
            candidates.push(DraftResult {
                option,
                outcome: estimate,
            });
        }
        (
            Some(chosen),
            Some(DraftAdvice {
                group,
                recommended_option: chosen[group_index],
                candidates,
            }),
        )
    } else {
        (None, None)
    };

    let guide = prepared.guide_positions();
    let analysis = if let Some(draft) = draft_advice {
        Some(Analysis {
            draft: Some(draft),
            ..Analysis::default()
        })
    } else {
        analyze_guide(&guide, |position| {
            estimate_position(
                &mut simulator,
                position,
                request.policy,
                options.samples.min(128),
                &mut rng,
                &prepared,
            )
        })
    };
    let outcome = evaluate_draft(
        &mut simulator,
        &prepared,
        my_draft,
        opponent_draft,
        None,
        Side::Me,
        options.samples,
        &mut rng,
    )?;
    result.status = SolveStatus::Estimated;
    result.outcome = Some(outcome);
    result.analysis = analysis;
    result.search.nodes += simulator.nodes;
    result.search.peak_cache = result.search.peak_cache.max(simulator.peak_cache);
    result.search.seed = Some(options.seed);
    result.search.iterations = Some(options.iterations);
    result.search.samples = Some(options.samples);
    result.note = Some(format!(
        "{reason} Probabilities estimate the evaluated policies."
    ));
    Ok(result)
}

fn exact_starts(
    exact: &mut Exact,
    starts: &[(Position, BigRational)],
    guide: &[(Position, BigRational)],
    policy: OpponentPolicy,
) -> Result<(Wdl, Option<Analysis>), ()> {
    let mut outcome = Wdl::zero();
    let mut results = Vec::new();
    for (position, weight) in starts {
        let value = exact.analyze(position)?;
        outcome.add_weighted(&value.outcome, weight);
        if guide.iter().any(|(shown, _)| shown == position) {
            results.push((*position, value));
        }
    }
    let analysis = collect_guide(guide, |position| {
        let value = match results
            .iter()
            .position(|(evaluated, _)| evaluated == position)
        {
            Some(index) => results.swap_remove(index).1,
            None => exact.analyze(position)?,
        };
        let mut analysis = exact_analysis(position, &value, policy);
        if position.turn == Side::Me && position.forced.is_none() {
            for slot in position.forced_slots() {
                let mut forced = *position;
                forced.forced = Some(slot);
                let forced_value = exact.analyze(&forced)?;
                analysis.conditions.push(Condition {
                    event: ConditionEvent::ForcedCard { slot: slot + 1 },
                    probability: 1.0 / position.forced_slots().count() as f64,
                    outcome: forced_value.outcome.exact_outcome(),
                    analysis: exact_analysis(&forced, &forced_value, policy),
                });
            }
        }
        Ok::<_, ()>((value.outcome.exact_outcome(), analysis))
    })?;
    Ok((outcome, analysis))
}

fn exact_analysis(position: &Position, value: &ExactValue, policy: OpponentPolicy) -> Analysis {
    let candidates: Vec<_> = value
        .candidates
        .iter()
        .map(|(action, outcome)| MoveResult {
            action: (*action).into(),
            outcome: outcome.exact_outcome(),
        })
        .collect();
    let known_action = if position.legal_actions().is_empty() {
        None
    } else {
        match (position.turn, policy) {
            (Side::Opponent, OpponentPolicy::Random) => None,
            (Side::Opponent, OpponentPolicy::Greedy) => Some(greedy_action(position)),
            _ => value
                .candidates
                .iter()
                .max_by(|(left_move, left), (right_move, right)| {
                    let preference = if position.turn == Side::Me {
                        left.win.cmp(&right.win)
                    } else {
                        left.loss.cmp(&right.loss)
                    };
                    preference
                        .then_with(|| left.draw.cmp(&right.draw))
                        .then_with(|| right_move.cmp(left_move))
                })
                .map(|(action, _)| *action),
        }
    };
    Analysis {
        turn: (!position.full()).then_some(position.turn),
        score: position.full().then(|| position.scores()),
        recommended: known_action.map(Into::into),
        candidates,
        variation: value.variation.iter().copied().map(Into::into).collect(),
        ..Analysis::default()
    }
}

fn collect_guide<E>(
    guide: &[(Position, BigRational)],
    mut evaluate: impl FnMut(&Position) -> Result<(Outcome, Analysis), E>,
) -> Result<Option<Analysis>, E> {
    match guide {
        [] => Ok(None),
        [(position, _)] => Ok(Some(evaluate(position)?.1)),
        multiple => {
            let mut analysis = Analysis::default();
            for (position, weight) in multiple {
                let (outcome, branch) = evaluate(position)?;
                analysis.conditions.push(Condition {
                    event: ConditionEvent::Starter {
                        side: position.first,
                    },
                    probability: fraction_as_float(weight),
                    outcome,
                    analysis: branch,
                });
            }
            Ok(Some(analysis))
        }
    }
}

fn analyze_guide(
    guide: &[(Position, BigRational)],
    mut evaluate: impl FnMut(&Position) -> (Outcome, Analysis),
) -> Option<Analysis> {
    collect_guide(guide, |position| {
        Ok::<_, std::convert::Infallible>(evaluate(position))
    })
    .unwrap()
}

fn estimate_position(
    simulator: &mut Simulator<'_>,
    position: &Position,
    policy: OpponentPolicy,
    samples: u32,
    rng: &mut ChaCha8Rng,
    prepared: &Prepared,
) -> (Outcome, Analysis) {
    let mut analysis = Analysis {
        turn: (!position.full()).then_some(position.turn),
        score: position.full().then(|| position.scores()),
        ..Analysis::default()
    };
    let actions = position.legal_actions();
    if !actions.is_empty()
        && (position.turn == Side::Me || prepared.information() == crate::Information::Full)
    {
        let recommendation = match (position.turn, policy) {
            (Side::Opponent, OpponentPolicy::Random) => None,
            (Side::Opponent, OpponentPolicy::Greedy) => Some(greedy_action(position)),
            _ => Some(simulator.recommend(position)),
        };
        analysis.recommended = recommendation.map(Into::into);
        let seed = rng.random::<u64>();
        for action in actions {
            let mut evaluation = ChaCha8Rng::seed_from_u64(seed);
            analysis.candidates.push(MoveResult {
                action: action.into(),
                outcome: estimate_from(
                    simulator,
                    *position,
                    Some(action),
                    samples,
                    &mut evaluation,
                    prepared,
                ),
            });
        }
    } else if position.turn == Side::Me {
        for slot in position.forced_slots() {
            let mut branch = *position;
            branch.forced = Some(slot);
            let (outcome, branch) =
                estimate_position(simulator, &branch, policy, samples, rng, prepared);
            analysis.conditions.push(Condition {
                event: ConditionEvent::ForcedCard { slot: slot + 1 },
                probability: 1.0 / position.forced_slots().count() as f64,
                outcome,
                analysis: branch,
            });
        }
    }
    (
        estimate_from(simulator, *position, None, samples, rng, prepared),
        analysis,
    )
}

fn estimate_from(
    simulator: &mut Simulator<'_>,
    position: Position,
    action: Option<crate::game::Action>,
    samples: u32,
    rng: &mut ChaCha8Rng,
    prepared: &Prepared,
) -> Outcome {
    let mut counts = Counts::default();
    for _ in 0..samples {
        let position = prepared.sample_guide_position(&position, rng);
        let position = action.map_or(position, |action| position.play(action).0);
        counts.record(simulator.simulate(position, rng));
    }
    counts.outcome()
}

type DraftChoice = [u8; 3];

fn preferred_draft(scored: &[(DraftChoice, Outcome)], side: Side) -> DraftChoice {
    scored
        .iter()
        .max_by(|(left_choice, left), (right_choice, right)| {
            compare_outcomes(left, right, side).then_with(|| right_choice.cmp(left_choice))
        })
        .expect("draft has at least one option")
        .0
}

fn compare_outcomes(left: &Outcome, right: &Outcome, side: Side) -> Ordering {
    let win = if side == Side::Me {
        left.win.total_cmp(&right.win)
    } else {
        left.loss.total_cmp(&right.loss)
    };
    win.then_with(|| left.draw.total_cmp(&right.draw))
}

#[allow(clippy::too_many_arguments)]
fn score_drafts(
    simulator: &mut Simulator<'_>,
    prepared: &Prepared,
    choices: &[DraftChoice],
    other_choices: Option<&[DraftChoice]>,
    locked_other: Option<DraftChoice>,
    side: Side,
    iterations: u32,
    rng: &mut ChaCha8Rng,
) -> Result<Vec<(DraftChoice, Outcome)>, SolveError> {
    let samples = (iterations / choices.len() as u32).clamp(1, 32);
    let seed = rng.random::<u64>();
    choices
        .iter()
        .map(|&choice| {
            let (mine, theirs) = if side == Side::Me {
                (Some(choice), locked_other)
            } else {
                (locked_other, Some(choice))
            };
            let mut evaluation = ChaCha8Rng::seed_from_u64(seed);
            let outcome = evaluate_draft(
                simulator,
                prepared,
                mine,
                theirs,
                other_choices,
                side,
                samples,
                &mut evaluation,
            )?;
            Ok((choice, outcome))
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn evaluate_draft(
    simulator: &mut Simulator<'_>,
    prepared: &Prepared,
    mine: Option<DraftChoice>,
    theirs: Option<DraftChoice>,
    other_choices: Option<&[DraftChoice]>,
    side: Side,
    samples: u32,
    rng: &mut ChaCha8Rng,
) -> Result<Outcome, SolveError> {
    let mut counts = Counts::default();
    for _ in 0..samples {
        let other = other_choices.map(|choices| choices[rng.random_range(0..choices.len())]);
        let (mine, theirs) = if side == Side::Me {
            (mine, theirs.or(other))
        } else {
            (mine.or(other), theirs)
        };
        let position = prepared.sample_start(rng, mine, theirs)?;
        counts.record(simulator.simulate(position, rng));
    }
    Ok(counts.outcome())
}
