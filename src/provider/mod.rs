pub mod gemini;
pub mod mock;
pub mod openai;

use crate::config::parse_model_spec;
use anyhow::{bail, Result};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompletionRequest {
    pub model: String,
    pub system_prompt: Option<String>,
    pub prompt: String,
    pub temperature: Option<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompletionResponse {
    pub content: String,
    pub input_tokens: u32,
    pub output_tokens: u32,
    pub latency_ms: u64,
    pub estimated_cost_usd: f64,
}

#[async_trait]
pub trait LlmProvider: Send + Sync {
    fn name(&self) -> &str;
    async fn complete(&self, req: &CompletionRequest) -> Result<CompletionResponse>;
}

/// Instantiates a provider from a "<provider>:<model>" spec and returns (provider, model_name).
pub fn build_provider(spec: &str) -> Result<(Box<dyn LlmProvider>, String)> {
    let (provider_name, model_name) = parse_model_spec(spec)?;
    let provider: Box<dyn LlmProvider> = match provider_name {
        "mock" => Box::new(mock::MockProvider::new()),
        "openai" => Box::new(openai::OpenAiProvider::from_env()?),
        "google" | "gemini" => Box::new(gemini::GeminiProvider::from_env()?),
        other => bail!(
            "unsupported provider '{other}' in '{spec}'. Supported providers: mock, openai, google/gemini"
        ),
    };
    Ok((provider, model_name.to_string()))
}
