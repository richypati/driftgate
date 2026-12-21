use crate::config::DriftGateConfig;
use crate::dataset::{load_jsonl, TestCase};
use crate::provider::{build_provider, CompletionRequest, CompletionResponse};
use anyhow::Result;
use serde::{Deserialize, Serialize};

#[derive(Debug, Default, Clone)]
pub struct EvalOptions {
    pub temperature: Option<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrialResult {
    pub trial_index: usize,
    pub response: CompletionResponse,
    pub missing_entities: Vec<String>,
    pub deterministic_pass: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CaseComparison {
    pub case_id: String,
    pub baseline_trials: Vec<TrialResult>,
    pub candidate_trials: Vec<TrialResult>,
    pub candidate_all_passed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalSummary {
    pub baseline_model: String,
    pub candidate_model: String,
    pub total_cases: usize,
    pub trials_per_case: usize,
    pub baseline_pass_rate: f64,
    pub candidate_pass_rate: f64,
    pub candidate_pass_k_rate: f64,
    pub baseline_total_cost_usd: f64,
    pub candidate_total_cost_usd: f64,
    pub baseline_avg_latency_ms: f64,
    pub candidate_avg_latency_ms: f64,
    pub passed_gate: bool,
    pub cases: Vec<CaseComparison>,
}

impl EvalSummary {
    pub fn cost_delta_pct(&self) -> f64 {
        if self.baseline_total_cost_usd <= f64::EPSILON {
            return 0.0;
        }
        ((self.candidate_total_cost_usd - self.baseline_total_cost_usd)
            / self.baseline_total_cost_usd)
            * 100.0
    }

    pub fn format_terminal_summary(&self) -> String {
        let verdict = if self.passed_gate {
            "PASS — SAFE TO MIGRATE (exit code 0)"
        } else {
            "FAIL — HOLD MIGRATION (exit code 1)"
        };

        let mut out = String::new();
        out.push_str("============================================================\n");
        out.push_str("  DriftGate Evaluation Summary (Phase 1 Core Runner)\n");
        out.push_str("============================================================\n");
        out.push_str(&format!("  Baseline:    {}\n", self.baseline_model));
        out.push_str(&format!("  Candidate:   {}\n", self.candidate_model));
        out.push_str(&format!(
            "  Workload:    {} cases × {} trials ({} total runs)\n",
            self.total_cases,
            self.trials_per_case,
            self.total_cases * self.trials_per_case * 2
        ));
        out.push_str("------------------------------------------------------------\n");
        out.push_str(&format!(
            "  Deterministic Pass:  Baseline {:5.1}% | Candidate {:5.1}%\n",
            self.baseline_pass_rate * 100.0,
            self.candidate_pass_rate * 100.0
        ));
        out.push_str(&format!(
            "  Consistency pass^{}:  Candidate {:5.1}%\n",
            self.trials_per_case,
            self.candidate_pass_k_rate * 100.0
        ));
        out.push_str(&format!(
            "  Avg Latency:         Baseline {:5.0}ms | Candidate {:5.0}ms\n",
            self.baseline_avg_latency_ms, self.candidate_avg_latency_ms
        ));
        out.push_str(&format!(
            "  Estimated Cost:      ${:.4} → ${:.4} ({:+.1}%)\n",
            self.baseline_total_cost_usd,
            self.candidate_total_cost_usd,
            self.cost_delta_pct()
        ));
        out.push_str("------------------------------------------------------------\n");
        for case in &self.cases {
            let status = if case.candidate_all_passed { "PASS" } else { "FAIL" };
            out.push_str(&format!("  [{status}] {}\n", case.case_id));
            if !case.candidate_all_passed {
                for t in &case.candidate_trials {
                    if !t.deterministic_pass {
                        out.push_str(&format!(
                            "         trial #{}: missing required entities {:?}\n",
                            t.trial_index + 1,
                            t.missing_entities
                        ));
                    }
                }
            }
        }
        out.push_str("============================================================\n");
        out.push_str(&format!("  VERDICT: {verdict}\n"));
        out.push_str("============================================================");
        out
    }
}

pub async fn run_eval(cfg: &DriftGateConfig, opts: EvalOptions) -> Result<EvalSummary> {
    let cases = load_jsonl(&cfg.execution.dataset)?;
    let (baseline_provider, baseline_model_name) = build_provider(&cfg.models.baseline)?;
    let (candidate_provider, candidate_model_name) = build_provider(&cfg.models.candidate)?;

    let trials = cfg.execution.trials_per_case;
    let mut comparisons = Vec::with_capacity(cases.len());

    let mut base_passes = 0usize;
    let mut cand_passes = 0usize;
    let mut cand_all_passed_cases = 0usize;
    let mut total_runs_per_model = 0usize;
    let mut base_cost = 0.0f64;
    let mut cand_cost = 0.0f64;
    let mut base_latency_sum = 0u64;
    let mut cand_latency_sum = 0u64;

    for case in &cases {
        let mut baseline_trials = Vec::with_capacity(trials);
        let mut candidate_trials = Vec::with_capacity(trials);

        for trial_idx in 0..trials {
            let base_req = CompletionRequest {
                model: baseline_model_name.clone(),
                system_prompt: case.system_prompt.clone(),
                prompt: case.input.clone(),
                temperature: opts.temperature,
            };
            let cand_req = CompletionRequest {
                model: candidate_model_name.clone(),
                system_prompt: case.system_prompt.clone(),
                prompt: case.input.clone(),
                temperature: opts.temperature,
            };

            let (base_resp, cand_resp) = tokio::try_join!(
                baseline_provider.complete(&base_req),
                candidate_provider.complete(&cand_req)
            )?;

            let base_trial = evaluate_deterministic(trial_idx, case, base_resp);
            let cand_trial = evaluate_deterministic(trial_idx, case, cand_resp);

            if base_trial.deterministic_pass {
                base_passes += 1;
            }
            if cand_trial.deterministic_pass {
                cand_passes += 1;
            }
            base_cost += base_trial.response.estimated_cost_usd;
            cand_cost += cand_trial.response.estimated_cost_usd;
            base_latency_sum += base_trial.response.latency_ms;
            cand_latency_sum += cand_trial.response.latency_ms;
            total_runs_per_model += 1;

            baseline_trials.push(base_trial);
            candidate_trials.push(cand_trial);
        }

        let candidate_all_passed = candidate_trials.iter().all(|t| t.deterministic_pass);
        if candidate_all_passed {
            cand_all_passed_cases += 1;
        }

        comparisons.push(CaseComparison {
            case_id: case.id.clone(),
            baseline_trials,
            candidate_trials,
            candidate_all_passed,
        });
    }

    let baseline_pass_rate = base_passes as f64 / total_runs_per_model as f64;
    let candidate_pass_rate = cand_passes as f64 / total_runs_per_model as f64;
    let candidate_pass_k_rate = cand_all_passed_cases as f64 / cases.len() as f64;

    let cost_ok = match cfg.gate.max_cost_increase_pct {
        Some(max_inc) => {
            let delta = if base_cost > f64::EPSILON {
                ((cand_cost - base_cost) / base_cost) * 100.0
            } else {
                0.0
            };
            delta <= max_inc
        }
        None => true,
    };

    let passed_gate = candidate_pass_rate >= cfg.gate.min_deterministic_pass
        && candidate_pass_k_rate >= cfg.gate.min_pass_k
        && cost_ok;

    Ok(EvalSummary {
        baseline_model: cfg.models.baseline.clone(),
        candidate_model: cfg.models.candidate.clone(),
        total_cases: cases.len(),
        trials_per_case: trials,
        baseline_pass_rate,
        candidate_pass_rate,
        candidate_pass_k_rate,
        baseline_total_cost_usd: base_cost,
        candidate_total_cost_usd: cand_cost,
        baseline_avg_latency_ms: base_latency_sum as f64 / total_runs_per_model as f64,
        candidate_avg_latency_ms: cand_latency_sum as f64 / total_runs_per_model as f64,
        passed_gate,
        cases: comparisons,
    })
}

fn evaluate_deterministic(
    trial_index: usize,
    case: &TestCase,
    response: CompletionResponse,
) -> TrialResult {
    let lower = response.content.to_lowercase();
    let missing_entities: Vec<String> = case
        .must_contain
        .iter()
        .filter(|needle| !lower.contains(&needle.to_lowercase()))
        .cloned()
        .collect();

    let deterministic_pass = missing_entities.is_empty();
    TrialResult {
        trial_index,
        response,
        missing_entities,
        deterministic_pass,
    }
}
