use anyhow::Result;
use clap::{Parser, Subcommand};
use driftgate::config::DriftGateConfig;
use driftgate::runner::{run_eval, EvalOptions};
use std::path::PathBuf;
use std::process::ExitCode;

#[derive(Parser, Debug)]
#[command(
    name = "driftgate",
    version,
    about = "Zero-dependency Rust CLI for LLM model migration and regression gating"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Run a baseline vs. candidate model migration evaluation
    Eval {
        /// Path to driftgate.toml configuration file
        #[arg(short, long, default_value = "driftgate.toml")]
        config: PathBuf,

        /// Override baseline model (e.g. openai:gpt-4o or mock:baseline)
        #[arg(long)]
        baseline: Option<String>,

        /// Override candidate model (e.g. google:gemini-2.5-flash or mock:candidate-pass)
        #[arg(long)]
        candidate: Option<String>,

        /// Override judge model (e.g. openai:gpt-4o or mock:judge)
        #[arg(long)]
        judge: Option<String>,

        /// Override number of trials per test case
        #[arg(long)]
        trials: Option<usize>,

        /// Force built-in mock provider (no API keys required)
        #[arg(long, default_value_t = false)]
        mock: bool,
    },
}

#[tokio::main]
async fn main() -> ExitCode {
    match run().await {
        Ok(code) => code,
        Err(err) => {
            eprintln!("error: {err:#}");
            ExitCode::from(2)
        }
    }
}

async fn run() -> Result<ExitCode> {
    let cli = Cli::parse();

    match cli.command {
        Commands::Eval {
            config,
            baseline,
            candidate,
            judge,
            trials,
            mock,
        } => {
            let mut cfg = DriftGateConfig::from_file(&config)?;
            if let Some(b) = baseline {
                cfg.models.baseline = b;
            }
            if let Some(c) = candidate {
                cfg.models.candidate = c;
            }
            if let Some(j) = judge {
                cfg.models.judge = Some(j);
            }
            if let Some(t) = trials {
                cfg.execution.trials_per_case = t;
            }
            if mock {
                if !cfg.models.baseline.starts_with("mock:") {
                    cfg.models.baseline = "mock:baseline".to_string();
                }
                if !cfg.models.candidate.starts_with("mock:") {
                    cfg.models.candidate = "mock:candidate-pass".to_string();
                }
                if cfg
                    .models
                    .judge
                    .as_deref()
                    .map(|j| !j.starts_with("mock:"))
                    .unwrap_or(false)
                {
                    cfg.models.judge = Some("mock:judge".to_string());
                }
            }
            cfg.validate()?;

            let summary = run_eval(&cfg, EvalOptions::default()).await?;
            println!("{}", summary.format_terminal_summary());

            if summary.passed_gate {
                Ok(ExitCode::SUCCESS)
            } else {
                Ok(ExitCode::from(1))
            }
        }
    }
}
