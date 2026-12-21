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
/// - `mock:judge`: blind pairwise judge that inspects Response A vs Response B
#[derive(Debug, Default)]
pub struct MockProvider;

impl MockProvider {
    pub fn new() -> Self {
        Self
    }
}

fn evaluate_mock_judge(prompt: &str) -> String {
    let Some((_, rest)) = prompt.split_once("Response A:\n") else {
        return r#"{"winner":"TIE","reason":"Both responses appear equivalent."}"#.to_string();
    };
    let Some((resp_a, after_a)) = rest.split_once("\n\nResponse B:\n") else {
        return r#"{"winner":"TIE","reason":"Both responses appear equivalent."}"#.to_string();
    };
    let resp_b = after_a
        .split("\n\nReturn ONLY JSON:")
        .next()
        .unwrap_or(after_a);

    let a_bad = resp_a.contains("\"eligible\":false") || !resp_a.trim().starts_with('{');
    let b_bad = resp_b.contains("\"eligible\":false") || !resp_b.trim().starts_with('{');

    if a_bad && !b_bad {
        r#"{"winner":"B","reason":"Response B satisfies accuracy and strict JSON constraints while Response A regressed."}"#.to_string()
    } else if b_bad && !a_bad {
        r#"{"winner":"A","reason":"Response A satisfies accuracy and strict JSON constraints while Response B regressed."}"#.to_string()
    } else {
        r#"{"winner":"TIE","reason":"Both responses accurately satisfy the rubric and JSON format."}"#.to_string()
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
            "judge" => (12, 0.0008),
            _ => (25, 0.0020),
        };

        tokio::time::sleep(Duration::from_millis(delay_ms)).await;

        if req.model == "judge" {
            let content = evaluate_mock_judge(&req.prompt);
            return Ok(CompletionResponse {
                content,
                input_tokens: 180,
                output_tokens: 32,
                latency_ms: delay_ms,
                estimated_cost_usd: cost_usd,
            });
        }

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
