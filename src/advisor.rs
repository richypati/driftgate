use crate::runner::EvalSummary;

/// Analyzes evaluation failures and generates concrete, actionable prompt-hardening
/// and configuration recommendations.
pub fn generate_recommendations(summary: &EvalSummary) -> Vec<String> {
    let mut recs = Vec::new();

    let mut fence_leaks = 0usize;
    let mut invalid_json_count = 0usize;
    let mut missing_entity_cases = 0usize;
    let mut flaky_cases = 0usize;

    for case in &summary.cases {
        let mut case_missing = false;
        let mut passed_trials = 0usize;

        for t in &case.candidate_trials {
            if t.check.passed {
                passed_trials += 1;
            }
            if t.check.had_markdown_fences {
                fence_leaks += 1;
            }
            if !t.check.schema_valid {
                invalid_json_count += 1;
            }
            if !t.check.missing_entities.is_empty() {
                case_missing = true;
            }
        }

        if case_missing {
            missing_entity_cases += 1;
        }
        if passed_trials > 0 && passed_trials < case.candidate_trials.len() {
            flaky_cases += 1;
        }
    }

    if fence_leaks > 0 {
        recs.push(format!(
            "Markdown fence leak detected on {fence_leaks} candidate run(s): append \"Return raw JSON only. Do NOT wrap output in ```json code fences or add explanatory prose.\" to your system_prompt (or set checks.strip_markdown_fences = true)."
        ));
    } else if invalid_json_count > 0 {
        recs.push(format!(
            "Strict JSON validation failed on {invalid_json_count} candidate run(s): include a concrete one-shot JSON example in your system_prompt and enforce response_format/JSON mode where supported."
        ));
    }

    if missing_entity_cases > 0 {
        recs.push(format!(
            "Required entities were omitted in {missing_entity_cases} case(s): explicitly list mandatory fields/values in system_prompt (e.g., \"Always preserve exact filenames, line numbers, and percentages verbatim\")."
        ));
    }

    if flaky_cases > 0 || summary.temperature.map(|t| t > 0.1).unwrap_or(true) {
        recs.push(
            "Pin sampling temperature to 0.0 (--temperature 0.0 or execution.temperature = 0.0) to reduce run-to-run variance and improve pass^k consistency."
                .to_string(),
        );
    }

    if summary.avg_semantic_similarity < 0.70 {
        recs.push(format!(
            "Low semantic similarity ({:.1}%) between baseline and candidate: candidate verbosity or framing drifted significantly; add a concise length constraint to your system_prompt.",
            summary.avg_semantic_similarity * 100.0
        ));
    }

    if summary.cost_delta_pct() > 15.0 {
        recs.push(format!(
            "Output token volume / estimated cost increased by {:+.1}%: instruct the candidate to omit step-by-step tutorial prose and output only the final structured answer.",
            summary.cost_delta_pct()
        ));
    }

    recs
}
