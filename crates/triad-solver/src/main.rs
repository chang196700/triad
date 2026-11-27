use std::env;
use std::fs::File;
use std::io::{self, BufReader, Read, Write};
use std::process::ExitCode;

use triad_solver::{SolveError, SolveRequest, SolveStatus, solve};

const USAGE: &str = "Usage: triad solve <file.json|->";

fn run(args: &[std::ffi::OsString]) -> Result<ExitCode, SolveError> {
    if args.len() == 1 && (args[0] == "--help" || args[0] == "-h") {
        println!("{USAGE}");
        return Ok(ExitCode::SUCCESS);
    }
    let [command, path] = args else {
        return Err(SolveError {
            field: "arguments".into(),
            message: USAGE.into(),
        });
    };
    if command != "solve" {
        return Err(SolveError {
            field: "arguments".into(),
            message: USAGE.into(),
        });
    }
    let reader: Box<dyn Read> = if path == "-" {
        Box::new(io::stdin().lock())
    } else {
        let file = File::open(path).map_err(|err| SolveError {
            field: path.to_string_lossy().into_owned(),
            message: err.to_string(),
        })?;
        Box::new(BufReader::new(file))
    };
    let mut json = serde_json::Deserializer::from_reader(reader);
    let request: SolveRequest =
        serde_path_to_error::deserialize(&mut json).map_err(|err| SolveError {
            field: err.path().to_string(),
            message: err.inner().to_string(),
        })?;
    json.end().map_err(|err| SolveError {
        field: "$".into(),
        message: err.to_string(),
    })?;
    let result = solve(&request)?;
    let mut stdout = io::stdout().lock();
    serde_json::to_writer_pretty(&mut stdout, &result).map_err(|err| SolveError {
        field: "stdout".into(),
        message: err.to_string(),
    })?;
    writeln!(stdout).map_err(|err| SolveError {
        field: "stdout".into(),
        message: err.to_string(),
    })?;
    Ok(if result.status == SolveStatus::Incomplete {
        ExitCode::from(3)
    } else {
        ExitCode::SUCCESS
    })
}

fn main() -> ExitCode {
    match run(&env::args_os().skip(1).collect::<Vec<_>>()) {
        Ok(code) => code,
        Err(err) => {
            eprintln!("{err}");
            ExitCode::from(2)
        }
    }
}
