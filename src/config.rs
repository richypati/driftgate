use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DriftGateConfig {
    pub models: ModelsConfig,
    #[serde(default)]
    pub execution: ExecutionConfig,
    #[serde(default)]
    pub checks: ChecksConfig,
    #[serde(default)]
    pub gate: GateConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelsConfig {
    /// Format: "<provider>:<model>", e.g. "openai:gpt-4o" or "mock:baseline"
    pub baseline: String,
    /// Format: "<provider>:<model>", e.g. "google:gemini-2.5-flash" or "mock:candidate-pass"
    pub candidate: String,
    /// Optional judge model for blind pairwise evaluation
    pub judge: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExecutionConfig {
    pub dataset: PathBuf,
    #[serde(default = "default_trials")]
    pub trials_per_case: usize,
    #[serde(default = "default_concurrency")]
    pub concurrency: usize,
    #[serde(default = "default_max_rpm")]
    pub max_rpm: u32,
    #[serde(default = "default_true")]
    pub randomize_ab: bool,
    /// Optional sampling temperature (e.g. 0.0 for deterministic reproducibility)
    #[serde(default)]
    pub temperature: Option<f32>,
}

impl Default for ExecutionConfig {
    fn default() -> Self {
        Self {
            dataset: PathBuf::from("./traces.jsonl"),
            trials_per_case: default_trials(),
            concurrency: default_concurrency(),
            max_rpm: default_max_rpm(),
            randomize_ab: true,
            temperature: None,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ChecksConfig {
    pub json_schema: Option<PathBuf>,
    #[serde(default)]
    pub required_fields: Vec<String>,
    /// If true, strips ```json ... ``` fences before JSON Schema validation while still tracking fence leaks
    #[serde(default)]
    pub strip_markdown_fences: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GateConfig {
    #[serde(default = "default_min_det")]
    pub min_deterministic_pass: f64,
    #[serde(default = "default_min_pass_k")]
    pub min_pass_k: f64,
    #[serde(default = "default_min_judge")]
    pub min_judge_win_or_tie: f64,
    /// Optional minimum average semantic similarity (0.0–1.0) between baseline and candidate
    #[serde(default)]
    pub min_semantic_similarity: Option<f64>,
    pub max_cost_increase_pct: Option<f64>,
}

impl Default for GateConfig {
    fn default() -> Self {
        Self {
            min_deterministic_pass: default_min_det(),
            min_pass_k: default_min_pass_k(),
            min_judge_win_or_tie: default_min_judge(),
            min_semantic_similarity: None,
            max_cost_increase_pct: None,
        }
    }
}

fn default_trials() -> usize {
    1
}
fn default_concurrency() -> usize {
    8
}
fn default_max_rpm() -> u32 {
    60
}
fn default_true() -> bool {
    true
}
fn default_min_det() -> f64 {
    0.95
}
fn default_min_pass_k() -> f64 {
    0.90
}
fn default_min_judge() -> f64 {
    0.85
}

impl DriftGateConfig {
    pub fn from_file(path: &Path) -> Result<Self> {
        let raw = fs::read_to_string(path)
            .with_context(|| format!("failed to read config file: {}", path.display()))?;
        let mut cfg: Self = toml::from_str(&raw)
            .with_context(|| format!("failed to parse TOML config: {}", path.display()))?;

        if let Some(parent) = path.parent() {
            if cfg.execution.dataset.is_relative() {
                cfg.execution.dataset = parent.join(&cfg.execution.dataset);
            }
            if let Some(schema) = &cfg.checks.json_schema {
                if schema.is_relative() {
                    cfg.checks.json_schema = Some(parent.join(schema));
                }
            }
        }

        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<()> {
        validate_model_spec(&self.models.baseline, "models.baseline")?;
        validate_model_spec(&self.models.candidate, "models.candidate")?;
        if let Some(judge) = &self.models.judge {
            validate_model_spec(judge, "models.judge")?;
        }
        if self.execution.trials_per_case == 0 {
            bail!("execution.trials_per_case must be >= 1");
        }
        if self.execution.concurrency == 0 {
            bail!("execution.concurrency must be >= 1");
        }
        if let Some(sim) = self.gate.min_semantic_similarity {
            if !(0.0..=1.0).contains(&sim) {
                bail!("gate.min_semantic_similarity must be between 0.0 and 1.0");
            }
        }
        Ok(())
    }
}

pub fn parse_model_spec(spec: &str) -> Result<(&str, &str)> {
    let (provider, model) = spec.split_once(':').with_context(|| {
        format!(
            "invalid model spec '{spec}': expected '<provider>:<model>' (e.g., 'openai:gpt-4o' or 'mock:baseline')"
        )
    })?;
    if provider.trim().is_empty() || model.trim().is_empty() {
        bail!("invalid model spec '{spec}': provider and model must both be non-empty");
    }
    Ok((provider.trim(), model.trim()))
}

fn validate_model_spec(spec: &str, field: &str) -> Result<()> {
    parse_model_spec(spec).with_context(|| format!("invalid {field}"))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_model_spec_correctly() {
        let (p, m) = parse_model_spec("openai:qwen2.5:3b").unwrap();
        assert_eq!(p, "openai");
        assert_eq!(m, "qwen2.5:3b");
    }

    #[test]
    fn rejects_malformed_model_spec() {
        assert!(parse_model_spec("gpt-4o").is_err());
        assert!(parse_model_spec(":gpt-4o").is_err());
        assert!(parse_model_spec("openai:").is_err());
    }
}
