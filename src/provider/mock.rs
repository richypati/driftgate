use super::{CompletionRequest, CompletionResponse, LlmProvider};
use anyhow::Result;
use async_trait::async_trait;
use std::time::Duration;

/// Deterministic built-in provider for zero-cost local testing and CI verification.
/// Supported model profiles:
/// - `mock:baseline`: accurate, slower, higher cost
/// - `mock:candidate-pass`: accurate, faster, lower cost
/// - `mock:candidate-fail`: introduces a deliberate regression on SLA/math cases
/// - `mock:candidate-bad-schema`: emits non-JSON prose on incident triage cases
#[derive(Debug, Default)]
pub struct MockProvider;

impl MockProvider {
    pub fn new() -> Self {
        Self
    }
}

#[async_trait]
impl LlmProvider for MockProvider {
    fn name(&self) -> &str {
        "mock"
    }

    async fn complete(&self, req: &CompletionRequest) -> Result<CompletionResponse> {
        let (delay_ms, cost_usd) = match req.model.as_str() {
            "baseline" => (45, 0.0045),
            "candidate-pass" => (20, 0.0014),
            "candidate-fail" => (18, 0.0011),
            "candidate-bad-schema" => (15, 0.0010),
            _ => (25, 0.0020),
        };

        tokio::time::sleep(Duration::from_millis(delay_ms)).await;

        let lower = req.prompt.to_lowercase();
        let content = if req.model == "candidate-fail" && lower.contains("sla") {
            r#"{"eligible":false,"reason":"47m is under 1 hour, so within standard 99.9% SLA."}"#
                .to_string()
        } else if req.model == "candidate-bad-schema"
            && (lower.contains("pool exhausted") || lower.contains("db.rs:142"))
        {
            "Sure! The error looks like a database timeout at db.rs:142 (pool exhausted)."
                .to_string()
        } else if lower.contains("churn") || lower.contains("arr") {
            r#"{"summary":"Q3 ARR grew 14% to $42M.","risks":["Churn rose from 3.1% to 4.8%"],"citations":["Q3 report"]}"#
                .to_string()
        } else if lower.contains("pool exhausted") || lower.contains("db.rs:142") {
            r#"{"root_cause":"Connection pool exhausted at db.rs:142","action":"Audit unclosed transactions and increase pool limit"}"#
                .to_string()
        } else if lower.contains("sla") {
            r#"{"eligible":true,"reason":"47m downtime exceeds 99.9% SLA monthly budget of 43.2m."}"#
                .to_string()
        } else {
            format!(r#"{{"model":"{}","echo":"{}"}}"#, req.model, req.prompt)
        };

        Ok(CompletionResponse {
            content,
            input_tokens: (req.prompt.len() / 4).max(12) as u32,
            output_tokens: 48,
            latency_ms: delay_ms,
            estimated_cost_usd: cost_usd,
        })
    }
}
