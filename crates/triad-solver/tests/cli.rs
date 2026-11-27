use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Output, Stdio};

use serde_json::{Value, json};

const OBSERVED: &str = include_str!("../../../examples/observed-position.json");

fn triad() -> Command {
    Command::new(env!("CARGO_BIN_EXE_triad"))
}

fn solve_file(name: &str) -> Output {
    let mut path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    path.extend(["..", "..", "examples", name]);
    triad().arg("solve").arg(path).output().unwrap()
}

fn solve_stdin(input: &Value) -> Output {
    let mut child = triad()
        .args(["solve", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(input.to_string().as_bytes())
        .unwrap();
    child.wait_with_output().unwrap()
}

fn result(output: Output, code: i32) -> Value {
    assert_eq!(
        output.status.code(),
        Some(code),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        output.stderr.is_empty(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

fn assert_probabilities(output: &Value) {
    let rates = ["win", "draw", "loss"].map(|name| output["outcome"][name].as_f64().unwrap());
    assert!(rates.into_iter().all(|rate| (0.0..=1.0).contains(&rate)));
    assert!((rates.iter().sum::<f64>() - 1.0).abs() < 1e-10);
}

#[test]
fn rejects_card_encodings_outside_the_five_integer_format() {
    let hand = [[5, 5, 5, 5, 0]; 5];
    let mut request = json!({"me": hand, "opponent": hand});
    for card in [
        json!([5, 5, 5, 5]),
        json!([5, 5, 5, 5, 0, 0]),
        json!({"sides": [5, 5, 5, 5], "type": 0}),
        json!(["A", 5, 5, 5, 0]),
        json!([5, 5, 5, 5, 65536]),
    ] {
        request["me"][0] = card;
        let output = solve_stdin(&request);
        assert_eq!(output.status.code(), Some(2), "{}", request["me"][0]);
        assert!(output.stdout.is_empty());
        assert!(String::from_utf8_lossy(&output.stderr).starts_with("me[0]"));
    }
}

#[test]
fn full_pregame_uses_default_policy_and_reports_both_starters() {
    let hand = [[5, 5, 5, 5, 0]; 5];
    let request = json!({"me": hand, "opponent": hand, "rules": ["order"]});
    let output = result(solve_stdin(&request), 0);
    assert_eq!(output["information"], "full");
    assert_eq!(output["policy"], "random");
    assert_eq!(output["status"], "exact");
    assert_probabilities(&output);
    let starters = output["analysis"]["conditions"].as_array().unwrap();
    assert_eq!(starters.len(), 2);
    assert_eq!(
        starters[0]["event"],
        json!({"event":"starter", "side":"me"})
    );
    assert_eq!(
        starters[1]["event"],
        json!({"event":"starter", "side":"opponent"})
    );
    assert!(starters.iter().all(|starter| starter["probability"] == 0.5));
}

#[test]
fn fixed_late_position_from_stdin_accepts_each_opponent_policy() {
    let uniform_hand = [[5, 5, 5, 5, 0]; 5];
    let mut request = json!({
        "phase": "position",
        "first": "me",
        "rules": ["order"],
        "me": uniform_hand,
        "opponent": uniform_hand,
        "moves": [
            {"slot": 1, "cell": 1}, {"slot": 1, "cell": 2},
            {"slot": 2, "cell": 3}, {"slot": 2, "cell": 4},
            {"slot": 3, "cell": 5}, {"slot": 3, "cell": 6},
            {"slot": 4, "cell": 7}
        ]
    });
    for policy in ["random", "greedy", "optimal"] {
        request["policy"] = json!(policy);
        let output = result(solve_stdin(&request), 0);
        assert_eq!(output["policy"], policy);
        assert_eq!(output["status"], "exact");
        assert_eq!(output["analysis"]["turn"], "opponent");
        assert_eq!(output["outcome"]["exact_fractions"], json!(["0", "1", "0"]));
        if policy == "random" {
            assert!(output["analysis"].get("recommended").is_none());
        } else {
            assert_eq!(output["analysis"]["recommended"]["slot"], 4);
        }
    }
}

#[test]
fn observed_position_reports_estimate_and_supports_exact_only_exit() {
    let mut request: Value = serde_json::from_str(OBSERVED).unwrap();
    let output = result(solve_stdin(&request), 0);
    assert_eq!(output["status"], "estimated");
    assert_eq!(output["information"], "observed");
    assert_eq!(output["analysis"]["turn"], "me");
    assert_eq!(output["outcome"]["samples"], 256);
    assert_eq!(
        output["outcome"]["interval_95"].as_array().unwrap().len(),
        3
    );
    assert_probabilities(&output);

    request["options"]["mode"] = json!("exact");
    let output = result(solve_stdin(&request), 3);
    assert_eq!(output["status"], "incomplete");
    assert!(output.get("outcome").is_none());
    assert!(output["note"].is_string());
}

#[test]
fn observed_recommendation_uses_only_the_visible_cards_and_prior() {
    let mut request: Value = serde_json::from_str(OBSERVED).unwrap();
    request["options"] = json!({"seed": 14, "iterations": 32, "samples": 32});
    let mut actual_opponent = request
        .as_object_mut()
        .unwrap()
        .remove("known_opponent")
        .unwrap();
    actual_opponent[4] = json!([1, 1, 1, 1, 0]);
    request["opponent"] = actual_opponent;
    let weak_hidden_card = result(solve_stdin(&request), 0);

    request["opponent"][4] = json!([10, 10, 10, 10, 0]);
    let strong_hidden_card = result(solve_stdin(&request), 0);

    assert_eq!(weak_hidden_card["status"], "estimated");
    let recommendation = &weak_hidden_card["analysis"]["recommended"];
    assert!(recommendation.is_object());
    assert_eq!(
        *recommendation,
        strong_hidden_card["analysis"]["recommended"]
    );
}

#[test]
fn pregame_chance_uses_configured_weights() {
    let output = result(solve_file("pregame-roulette.json"), 0);
    assert_eq!(output["status"], "exact");
    assert_eq!(
        output["outcome"]["exact_fractions"],
        json!(["3/4", "0", "1/4"])
    );
}

#[test]
fn pregame_draft_recommends_an_option_from_the_current_group() {
    let output = result(solve_file("pregame-draft.json"), 0);
    assert_eq!(output["status"], "estimated");
    let draft = &output["analysis"]["draft"];
    assert_eq!(draft["group"], 1);
    let choices = draft["candidates"].as_array().unwrap();
    assert_eq!(
        choices
            .iter()
            .map(|option| option["option"].as_u64().unwrap())
            .collect::<Vec<_>>(),
        [1, 2, 3]
    );
    assert!(
        choices
            .iter()
            .any(|option| option["option"] == draft["recommended_option"])
    );
    assert_probabilities(&output);
}
