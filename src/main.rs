use anyhow::Result;
use clap::{Parser, Subcommand};
use driftgate::config::DriftGateConfig;
use driftgate::report::{write_html_report, write_markdown_report};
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

        /// Override baseline model (e.g. openai:qwen2.5:3b or mock:baseline)
        #[arg(long)]
        baseline: Option<String>,

        /// Override candidate model (e.g. openai:qwen2.5:1.5b or mock:candidate-pass)
        #[arg(long)]
        candidate: Option<String>,

        /// Override judge model (e.g. openai:gemma3:4b or mock:judge)
        #[arg(long)]
        judge: Option<String>,

        /// Override number of trials per test case
        #[arg(long)]
        trials: Option<usize>,

        /// Override sampling temperature for baseline & candidate (e.g. 0.0)
        #[arg(long)]
        temperature: Option<f32>,

        /// Strip ```json markdown fences before schema validation
        #[arg(long, default_value_t = false)]
        strip_fences: bool,

        /// Force built-in mock provider (no API keys required)
        #[arg(long, default_value_t = false)]
        mock: bool,

        /// Write a self-contained HTML Migration Readiness Report to this path
        #[arg(long)]
        report_html: Option<PathBuf>,

        /// Write a GitHub-flavored Markdown report to this path
        #[arg(long)]
        report_md: Option<PathBuf>,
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
            temperature,
            strip_fences,
            mock,
            report_html,
            report_md,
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
            if let Some(temp) = temperature {
                cfg.execution.temperature = Some(temp);
            }
            if strip_fences {
                cfg.checks.strip_markdown_fences = true;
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

            let summary = run_eval(&cfg, EvalOptions { temperature }).await?;
            println!("{}", summary.format_terminal_summary());

            if let Some(html_path) = report_html {
                write_html_report(&summary, &html_path)?;
                println!("Wrote HTML report → {}", html_path.display());
            }
            if let Some(md_path) = report_md {
                write_markdown_report(&summary, &md_path)?;
                println!("Wrote Markdown report → {}", md_path.display());
            }

            if summary.passed_gate {
                Ok(ExitCode::SUCCESS)
            } else {
                Ok(ExitCode::from(1))
            }
        }
    }
}
