use super::{CompletionRequest, CompletionResponse, LlmProvider};
use anyhow::{bail, Context, Result};
use async_trait::async_trait;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use std::env;
use std::time::Instant;

pub struct GeminiProvider {
    client: Client,
    api_key: String,
}

impl GeminiProvider {
    pub fn from_env() -> Result<Self> {
        let api_key = env::var("GEMINI_API_KEY").context(
            "GEMINI_API_KEY environment variable is required for 'google:*' / 'gemini:*' models",
        )?;
        Ok(Self {
            client: Client::new(),
            api_key,
        })
    }
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct GeminiRequest<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    system_instruction: Option<GeminiContent<'a>>,
    contents: Vec<GeminiContent<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    generation_config: Option<GeminiGenerationConfig>,
}

#[derive(Serialize)]
struct GeminiContent<'a> {
    parts: Vec<GeminiPart<'a>>,
}

#[derive(Serialize)]
struct GeminiPart<'a> {
    text: &'a str,
}

#[derive(Serialize)]
struct GeminiGenerationConfig {
    temperature: f32,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct GeminiResponse {
    #[serde(default)]
    candidates: Vec<GeminiCandidate>,
    #[serde(default)]
    usage_metadata: Option<GeminiUsage>,
}

#[derive(Deserialize)]
struct GeminiCandidate {
    content: Option<GeminiContentOut>,
}

#[derive(Deserialize)]
struct GeminiContentOut {
    #[serde(default)]
    parts: Vec<GeminiPartOut>,
}

#[derive(Deserialize)]
struct GeminiPartOut {
    text: Option<String>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct GeminiUsage {
    #[serde(default)]
    prompt_token_count: u32,
    #[serde(default)]
    candidates_token_count: u32,
}

#[async_trait]
impl LlmProvider for GeminiProvider {
    fn name(&self) -> &str {
        "google"
    }

    async fn complete(&self, req: &CompletionRequest) -> Result<CompletionResponse> {
        let system_instruction = req.system_prompt.as_deref().map(|s| GeminiContent {
            parts: vec![GeminiPart { text: s }],
        });

        let payload = GeminiRequest {
            system_instruction,
            contents: vec![GeminiContent {
                parts: vec![GeminiPart { text: &req.prompt }],
            }],
            generation_config: req
                .temperature
                .map(|t| GeminiGenerationConfig { temperature: t }),
        };

        let url = format!(
            "https://generativelanguage.googleapis.com/v1beta/models/{}:generateContent",
            req.model
        );

        let start = Instant::now();
        let resp = self
            .client
            .post(&url)
            .header("x-goog-api-key", &self.api_key)
            .json(&payload)
            .send()
            .await
            .with_context(|| format!("Gemini request failed for model '{}'", req.model))?;

        let status = resp.status();
        if !status.is_success() {
            let body = resp.text().await.unwrap_or_default();
            bail!("Gemini API returned HTTP {status}: {body}");
        }

        let parsed: GeminiResponse = resp
            .json()
            .await
            .context("failed to deserialize Gemini response")?;
        let latency_ms = start.elapsed().as_millis() as u64;

        let content = parsed
            .candidates
            .into_iter()
            .next()
            .and_then(|c| c.content)
            .map(|c| {
                c.parts
                    .into_iter()
                    .filter_map(|p| p.text)
                    .collect::<Vec<_>>()
                    .join("")
            })
            .unwrap_or_default();

        let (input_tokens, output_tokens) = match parsed.usage_metadata {
            Some(u) => (u.prompt_token_count, u.candidates_token_count),
            None => (0, 0),
        };

        let estimated_cost_usd =
            (input_tokens as f64 * 0.15 + output_tokens as f64 * 0.60) / 1_000_000.0;

        Ok(CompletionResponse {
            content,
            input_tokens,
            output_tokens,
            latency_ms,
            estimated_cost_usd,
        })
    }
}
