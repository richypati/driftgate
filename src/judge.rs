use crate::dataset::TestCase;
use crate::provider::{CompletionRequest, LlmProvider};
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum JudgeWinner {
    CandidateWin,
    BaselineWin,
    Tie,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JudgeVerdict {
    pub winner: JudgeWinner,
    pub reason: String,
    pub position_swapped: bool,
    pub latency_ms: u64,
    pub cost_usd: f64,
}

#[derive(Debug, Deserialize)]
struct RawJudgeJson {
    winner: String,
    reason: String,
}

const JUDGE_SYSTEM_PROMPT: &str = "\
You are an impartial, strict AI evaluation judge.
Compare Response A and Response B against the user input and evaluation rubric.
Ignore verbosity or style fluff; prioritize factual accuracy, logical correctness, and strict adherence to instructions.
You MUST reply with ONLY a valid JSON object matching:
{\"winner\": \"A\" | \"B\" | \"TIE\", \"reason\": \"One concise sentence explaining your decision.\"}";

/// Deterministically decides whether to swap A/B positions for a given (case_id, trial_idx)
/// so position bias cancels out across the test suite while remaining reproducible.
pub fn should_swap_ab(case_id: &str, trial_idx: usize, randomize_ab: bool) -> bool {
    if !randomize_ab {
        return false;
    }
    let mut hasher = DefaultHasher::new();
    case_id.hash(&mut hasher);
    trial_idx.hash(&mut hasher);
    (hasher.finish() & 1) == 1
}

/// Maps the judge's raw "A" / "B" / "TIE" decision back to BaselineWin / CandidateWin / Tie,
/// accounting for whether Baseline and Candidate were swapped.
pub fn map_raw_winner(raw: &str, swapped: bool) -> JudgeWinner {
    match raw.trim().to_uppercase().as_str() {
        "A" => {
            if swapped {
                JudgeWinner::CandidateWin
            } else {
                JudgeWinner::BaselineWin
            }
        }
        "B" => {
            if swapped {
                JudgeWinner::BaselineWin
            } else {
                JudgeWinner::CandidateWin
            }
        }
        _ => JudgeWinner::Tie,
    }
}

pub fn build_judge_prompt(
    case: &TestCase,
    baseline_output: &str,
    candidate_output: &str,
    swapped: bool,
) -> String {
    let (resp_a, resp_b) = if swapped {
        (candidate_output, baseline_output)
    } else {
        (baseline_output, candidate_output)
    };

    let rubric = case
        .rubric
        .as_deref()
        .unwrap_or("Evaluate factual accuracy, logical consistency, and adherence to constraints.");

    format!(
        "Task Input:\n{}\n\nEvaluation Rubric:\n{}\n\nResponse A:\n{}\n\nResponse B:\n{}\n\nReturn ONLY JSON: {{\"winner\": \"A\" | \"B\" | \"TIE\", \"reason\": \"...\"}}",
        case.input, rubric, resp_a, resp_b
    )
}

pub async fn evaluate_pair(
    judge_provider: &dyn LlmProvider,
    judge_model: &str,
    case: &TestCase,
    baseline_output: &str,
    candidate_output: &str,
    trial_idx: usize,
    randomize_ab: bool,
) -> Result<JudgeVerdict> {
    if baseline_output.trim() == candidate_output.trim() {
        return Ok(JudgeVerdict {
            winner: JudgeWinner::Tie,
            reason:
                "Baseline and candidate outputs are identical (short-circuited without judge call)."
                    .to_string(),
            position_swapped: false,
            latency_ms: 0,
            cost_usd: 0.0,
        });
    }

    let swapped = should_swap_ab(&case.id, trial_idx, randomize_ab);
    let prompt = build_judge_prompt(case, baseline_output, candidate_output, swapped);

    let req = CompletionRequest {
        model: judge_model.to_string(),
        system_prompt: Some(JUDGE_SYSTEM_PROMPT.to_string()),
        prompt,
        temperature: Some(0.0),
    };

    let resp = judge_provider
        .complete(&req)
        .await
        .with_context(|| format!("judge model '{judge_model}' failed on case '{}'", case.id))?;

    let cleaned = strip_code_fences(&resp.content);
    let parsed: RawJudgeJson = serde_json::from_str(cleaned).with_context(|| {
        format!(
            "judge returned non-JSON verdict for case '{}': {}",
            case.id, resp.content
        )
    })?;

    Ok(JudgeVerdict {
        winner: map_raw_winner(&parsed.winner, swapped),
        reason: parsed.reason,
        position_swapped: swapped,
        latency_ms: resp.latency_ms,
        cost_usd: resp.estimated_cost_usd,
    })
}

fn strip_code_fences(raw: &str) -> &str {
    let trimmed = raw.trim();
    if let Some(rest) = trimmed.strip_prefix("```json") {
        if let Some(inner) = rest.strip_suffix("```") {
            return inner.trim();
        }
    }
    if let Some(rest) = trimmed.strip_prefix("```") {
        if let Some(inner) = rest.strip_suffix("```") {
            return inner.trim();
        }
    }
    trimmed
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_swapped_and_unswapped_winners_correctly() {
        // Unswapped: A = Baseline, B = Candidate
        assert_eq!(map_raw_winner("A", false), JudgeWinner::BaselineWin);
        assert_eq!(map_raw_winner("B", false), JudgeWinner::CandidateWin);
        assert_eq!(map_raw_winner("TIE", false), JudgeWinner::Tie);

        // Swapped: A = Candidate, B = Baseline
        assert_eq!(map_raw_winner("A", true), JudgeWinner::CandidateWin);
        assert_eq!(map_raw_winner("B", true), JudgeWinner::BaselineWin);
        assert_eq!(map_raw_winner("tie", true), JudgeWinner::Tie);
    }

    #[test]
    fn strips_markdown_json_code_fences() {
        let fenced = "```json\n{\"winner\":\"A\",\"reason\":\"accurate\"}\n```";
        assert_eq!(
            strip_code_fences(fenced),
            r#"{"winner":"A","reason":"accurate"}"#
        );
    }

    #[tokio::test]
    async fn short_circuits_identical_outputs_to_tie_at_zero_cost() {
        let provider = crate::provider::mock::MockProvider::new();
        let case = TestCase {
            id: "same-1".into(),
            system_prompt: None,
            input: "hi".into(),
            must_contain: vec![],
            rubric: None,
        };
        let v = evaluate_pair(&provider, "judge", &case, "  same  ", "same", 0, true)
            .await
            .unwrap();
        assert_eq!(v.winner, JudgeWinner::Tie);
        assert_eq!(v.cost_usd, 0.0);
        assert_eq!(v.latency_ms, 0);
    }
}
