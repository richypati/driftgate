use driftgate::config::DriftGateConfig;
use driftgate::runner::{run_eval, EvalOptions};
use std::path::Path;

#[tokio::test]
async fn mock_candidate_pass_satisfies_migration_gate() {
    let cfg = DriftGateConfig::from_file(Path::new("examples/driftgate.toml")).unwrap();
    let summary = run_eval(&cfg, EvalOptions::default()).await.unwrap();

    assert_eq!(summary.total_cases, 3);
    assert_eq!(summary.trials_per_case, 3);
    assert!(summary.passed_gate, "expected mock:candidate-pass to pass gate");
    assert_eq!(summary.candidate_pass_rate, 1.0);
    assert_eq!(summary.candidate_pass_k_rate, 1.0);
    assert!(summary.cost_delta_pct() < 0.0);
    assert!(summary.baseline_latency.p95_ms >= summary.candidate_latency.p95_ms);
}

#[tokio::test]
async fn mock_candidate_fail_blocks_migration_gate() {
    let mut cfg = DriftGateConfig::from_file(Path::new("examples/driftgate.toml")).unwrap();
    cfg.models.candidate = "mock:candidate-fail".to_string();

    let summary = run_eval(&cfg, EvalOptions::default()).await.unwrap();

    assert!(!summary.passed_gate, "expected mock:candidate-fail to fail gate");
    assert!(summary.candidate_pass_k_rate < 0.90);
}

#[tokio::test]
async fn mock_candidate_bad_schema_triggers_json_schema_failure() {
    let mut cfg = DriftGateConfig::from_file(Path::new("examples/driftgate.toml")).unwrap();
    cfg.models.candidate = "mock:candidate-bad-schema".to_string();

    let summary = run_eval(&cfg, EvalOptions::default()).await.unwrap();

    assert!(!summary.passed_gate, "expected invalid JSON output to fail gate");
    let triage = summary
        .cases
        .iter()
        .find(|c| c.case_id == "case-02-incident-triage")
        .unwrap();
    assert!(!triage.candidate_all_passed);
    assert!(!triage.candidate_trials[0].check.schema_valid);
}
