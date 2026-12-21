use driftgate::config::DriftGateConfig;
use driftgate::judge::JudgeWinner;
use driftgate::report::{render_html, render_markdown};
use driftgate::runner::{run_eval, EvalOptions};
use std::path::Path;

#[tokio::test]
async fn mock_candidate_pass_satisfies_migration_gate_with_judge() {
    let cfg = DriftGateConfig::from_file(Path::new("examples/driftgate.toml")).unwrap();
    let summary = run_eval(&cfg, EvalOptions::default()).await.unwrap();

    assert_eq!(summary.total_cases, 3);
    assert_eq!(summary.trials_per_case, 3);
    assert!(
        summary.passed_gate,
        "expected mock:candidate-pass to pass gate"
    );
    assert_eq!(summary.candidate_pass_rate, 1.0);
    assert_eq!(summary.candidate_pass_k_rate, 1.0);
    assert!(summary.cost_delta_pct() < 0.0);
    assert!(summary.baseline_latency.p95_ms >= summary.candidate_latency.p95_ms);

    let judge = summary.judge.as_ref().expect("expected judge summary");
    assert_eq!(judge.baseline_wins, 0);
    assert_eq!(judge.win_or_tie_rate, 1.0);

    let md = render_markdown(&summary);
    assert!(md.contains("SAFE TO MIGRATE"));
    assert!(md.contains("case-01-q3-exec-briefing"));

    let html = render_html(&summary);
    assert!(html.contains("<!DOCTYPE html>"));
    assert!(html.contains("SAFE TO MIGRATE"));
}

#[tokio::test]
async fn mock_candidate_fail_blocks_migration_gate_and_judge_catches_regression() {
    let mut cfg = DriftGateConfig::from_file(Path::new("examples/driftgate.toml")).unwrap();
    cfg.models.candidate = "mock:candidate-fail".to_string();

    let summary = run_eval(&cfg, EvalOptions::default()).await.unwrap();

    assert!(
        !summary.passed_gate,
        "expected mock:candidate-fail to fail gate"
    );
    assert!(summary.candidate_pass_k_rate < 0.90);

    let judge = summary.judge.as_ref().expect("expected judge summary");
    assert_eq!(
        judge.baseline_wins, 3,
        "expected judge to catch all 3 SLA trials"
    );
    assert!(judge.win_or_tie_rate < 0.85);

    let sla_case = summary
        .cases
        .iter()
        .find(|c| c.case_id == "case-03-policy-logic")
        .unwrap();
    assert!(sla_case
        .judge_verdicts
        .iter()
        .all(|v| v.winner == JudgeWinner::BaselineWin));

    let html = render_html(&summary);
    assert!(html.contains("HOLD — REGRESSION DETECTED"));
}

#[tokio::test]
async fn mock_candidate_bad_schema_triggers_json_schema_failure() {
    let mut cfg = DriftGateConfig::from_file(Path::new("examples/driftgate.toml")).unwrap();
    cfg.models.candidate = "mock:candidate-bad-schema".to_string();

    let summary = run_eval(&cfg, EvalOptions::default()).await.unwrap();

    assert!(
        !summary.passed_gate,
        "expected invalid JSON output to fail gate"
    );
    let triage = summary
        .cases
        .iter()
        .find(|c| c.case_id == "case-02-incident-triage")
        .unwrap();
    assert!(!triage.candidate_all_passed);
    assert!(!triage.candidate_trials[0].check.schema_valid);
}
