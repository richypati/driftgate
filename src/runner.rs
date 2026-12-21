use crate::advisor::generate_recommendations;
use crate::config::DriftGateConfig;
use crate::dataset::load_jsonl;
use crate::judge::{evaluate_pair, JudgeVerdict, JudgeWinner};
use crate::provider::{build_provider, CompletionRequest, CompletionResponse, LlmProvider};
use crate::similarity::cosine_similarity;
use crate::stats::LatencyStats;
use crate::verifier::{DeterministicCheckResult, DeterministicVerifier};
use anyhow::{Context, Result};
use futures::future::try_join_all;
use governor::clock::DefaultClock;
use governor::state::{InMemoryState, NotKeyed};
use governor::{Quota, RateLimiter};
use serde::{Deserialize, Serialize};
use std::num::NonZeroU32;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::Semaphore;

type DirectRateLimiter = RateLimiter<NotKeyed, InMemoryState, DefaultClock>;

const MAX_RETRIES: usize = 3;

#[derive(Debug, Default, Clone)]
pub struct EvalOptions {
    pub temperature: Option<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrialResult {
    pub trial_index: usize,
    pub response: CompletionResponse,
    pub check: DeterministicCheckResult,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CaseComparison {
    pub case_id: String,
    pub baseline_trials: Vec<TrialResult>,
    pub candidate_trials: Vec<TrialResult>,
    pub judge_verdicts: Vec<JudgeVerdict>,
    pub avg_semantic_similarity: f64,
    pub candidate_all_passed: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct JudgeSummary {
    pub model: String,
    pub candidate_wins: usize,
    pub ties: usize,
    pub baseline_wins: usize,
    pub win_or_tie_rate: f64,
    pub total_cost_usd: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalSummary {
    pub baseline_model: String,
    pub candidate_model: String,
    pub total_cases: usize,
    pub trials_per_case: usize,
    pub concurrency: usize,
    pub max_rpm: u32,
    pub temperature: Option<f32>,
    pub baseline_pass_rate: f64,
    pub candidate_pass_rate: f64,
    pub candidate_pass_k_rate: f64,
    pub avg_semantic_similarity: f64,
    pub baseline_total_cost_usd: f64,
    pub candidate_total_cost_usd: f64,
    pub baseline_latency: LatencyStats,
    pub candidate_latency: LatencyStats,
    pub judge: Option<JudgeSummary>,
    pub recommendations: Vec<String>,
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

        let temp_str = match self.temperature {
            Some(t) => format!("{t:.2}"),
            None => "default".to_string(),
        };

        let mut out = String::new();
        out.push_str("==================================================================\n");
        out.push_str("  DriftGate Evaluation Summary\n");
        out.push_str("==================================================================\n");
        out.push_str(&format!("  Baseline:    {}\n", self.baseline_model));
        out.push_str(&format!("  Candidate:   {}\n", self.candidate_model));
        if let Some(j) = &self.judge {
            out.push_str(&format!("  Judge (T=0): {}\n", j.model));
        }
        out.push_str(&format!(
            "  Workload:    {} cases × {} trials (temp={}, concurrency={}, max_rpm={})\n",
            self.total_cases, self.trials_per_case, temp_str, self.concurrency, self.max_rpm
        ));
        out.push_str("------------------------------------------------------------------\n");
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
            "  Semantic Similarity: {:5.1}% (local cosine baseline vs candidate)\n",
            self.avg_semantic_similarity * 100.0
        ));
        if let Some(j) = &self.judge {
            out.push_str(&format!(
                "  Blind Judge Win/Tie: {:5.1}% ({} Wins · {} Ties · {} Losses)\n",
                j.win_or_tie_rate * 100.0,
                j.candidate_wins,
                j.ties,
                j.baseline_wins
            ));
        }
        out.push_str(&format!(
            "  Latency P50 / P95:   Baseline {:4}ms / {:4}ms | Candidate {:4}ms / {:4}ms\n",
            self.baseline_latency.p50_ms,
            self.baseline_latency.p95_ms,
            self.candidate_latency.p50_ms,
            self.candidate_latency.p95_ms
        ));
        out.push_str(&format!(
            "  Estimated Cost:      ${:.4} → ${:.4} ({:+.1}%)\n",
            self.baseline_total_cost_usd,
            self.candidate_total_cost_usd,
            self.cost_delta_pct()
        ));
        out.push_str("------------------------------------------------------------------\n");
        for case in &self.cases {
            let judge_lost = case
                .judge_verdicts
                .iter()
                .any(|v| v.winner == JudgeWinner::BaselineWin);
            let status = if case.candidate_all_passed && !judge_lost {
                "PASS"
            } else {
                "FAIL"
            };
            out.push_str(&format!(
                "  [{status}] {} (sim={:.0}%)\n",
                case.case_id,
                case.avg_semantic_similarity * 100.0
            ));
            if !case.candidate_all_passed {
                for t in &case.candidate_trials {
                    if !t.check.passed {
                        if !t.check.missing_entities.is_empty() {
                            out.push_str(&format!(
                                "         trial #{}: missing entities {:?}\n",
                                t.trial_index + 1,
                                t.check.missing_entities
                            ));
                        }
                        if !t.check.missing_fields.is_empty() {
                            out.push_str(&format!(
                                "         trial #{}: missing JSON fields {:?}\n",
                                t.trial_index + 1,
                                t.check.missing_fields
                            ));
                        }
                        for err in &t.check.errors {
                            out.push_str(&format!(
                                "         trial #{}: {err}\n",
                                t.trial_index + 1
                            ));
                        }
                    }
                }
            }
            if judge_lost {
                if let Some(first_loss) = case
                    .judge_verdicts
                    .iter()
                    .find(|v| v.winner == JudgeWinner::BaselineWin)
                {
                    out.push_str(&format!(
                        "         judge: BaselineWin (swapped={}) — {}\n",
                        first_loss.position_swapped, first_loss.reason
                    ));
                }
            }
        }
        if !self.recommendations.is_empty() {
            out.push_str("------------------------------------------------------------------\n");
            out.push_str("  Prompt & Config Recommendations:\n");
            for rec in &self.recommendations {
                out.push_str(&format!("  • {rec}\n"));
            }
        }
        out.push_str("==================================================================\n");
        out.push_str(&format!("  VERDICT: {verdict}\n"));
        out.push_str("==================================================================");
        out
    }
}

async fn complete_with_retry(
    provider: &Arc<dyn LlmProvider>,
    limiter: &Option<Arc<DirectRateLimiter>>,
    semaphore: &Arc<Semaphore>,
    req: &CompletionRequest,
) -> Result<CompletionResponse> {
    let mut attempt = 0usize;
    loop {
        let _permit = semaphore
            .acquire()
            .await
            .context("worker semaphore closed unexpectedly")?;

        if let Some(rl) = limiter {
            rl.until_ready().await;
        }

        match provider.complete(req).await {
            Ok(resp) => return Ok(resp),
            Err(err) => {
                attempt += 1;
                if attempt >= MAX_RETRIES {
                    return Err(err).with_context(|| {
                        format!(
                            "provider '{}' failed after {} attempts for model '{}'",
                            provider.name(),
                            MAX_RETRIES,
                            req.model
                        )
                    });
                }
                drop(_permit);
                let backoff_ms = 200u64 * (1u64 << (attempt - 1));
                tokio::time::sleep(Duration::from_millis(backoff_ms)).await;
            }
        }
    }
}

pub async fn run_eval(cfg: &DriftGateConfig, opts: EvalOptions) -> Result<EvalSummary> {
    let cases = Arc::new(load_jsonl(&cfg.execution.dataset)?);
    let verifier = Arc::new(DeterministicVerifier::from_config(&cfg.checks)?);

    let (base_prov_box, baseline_model_name) = build_provider(&cfg.models.baseline)?;
    let (cand_prov_box, candidate_model_name) = build_provider(&cfg.models.candidate)?;
    let baseline_provider: Arc<dyn LlmProvider> = Arc::from(base_prov_box);
    let candidate_provider: Arc<dyn LlmProvider> = Arc::from(cand_prov_box);

    let judge_ctx: Option<(Arc<dyn LlmProvider>, String, String)> = match &cfg.models.judge {
        Some(spec) => {
            let (jp_box, jmodel) = build_provider(spec)?;
            Some((Arc::from(jp_box), jmodel, spec.clone()))
        }
        None => None,
    };

    let semaphore = Arc::new(Semaphore::new(cfg.execution.concurrency));
    let limiter = NonZeroU32::new(cfg.execution.max_rpm)
        .map(|rpm| Arc::new(RateLimiter::direct(Quota::per_minute(rpm))));

    let trials = cfg.execution.trials_per_case;
    let total_cases = cases.len();
    let randomize_ab = cfg.execution.randomize_ab;
    let effective_temp = opts.temperature.or(cfg.execution.temperature);

    let mut handles = Vec::with_capacity(total_cases * trials);
    for case_idx in 0..total_cases {
        for trial_idx in 0..trials {
            let cases = Arc::clone(&cases);
            let verifier = Arc::clone(&verifier);
            let base_p = Arc::clone(&baseline_provider);
            let cand_p = Arc::clone(&candidate_provider);
            let judge_pair = judge_ctx
                .as_ref()
                .map(|(p, m, _)| (Arc::clone(p), m.clone()));
            let sem = Arc::clone(&semaphore);
            let rl = limiter.clone();
            let base_model = baseline_model_name.clone();
            let cand_model = candidate_model_name.clone();
            let temp = effective_temp;

            handles.push(tokio::spawn(async move {
                let case = &cases[case_idx];
                let base_req = CompletionRequest {
                    model: base_model,
                    system_prompt: case.system_prompt.clone(),
                    prompt: case.input.clone(),
                    temperature: temp,
                };
                let cand_req = CompletionRequest {
                    model: cand_model,
                    system_prompt: case.system_prompt.clone(),
                    prompt: case.input.clone(),
                    temperature: temp,
                };

                let (base_resp, cand_resp) = tokio::try_join!(
                    complete_with_retry(&base_p, &rl, &sem, &base_req),
                    complete_with_retry(&cand_p, &rl, &sem, &cand_req)
                )?;

                let base_check = verifier.verify(case, &base_resp.content);
                let cand_check = verifier.verify(case, &cand_resp.content);
                let sim = cosine_similarity(&base_resp.content, &cand_resp.content);

                let verdict = match judge_pair {
                    Some((jp, jm)) => {
                        let _permit = sem
                            .acquire()
                            .await
                            .context("worker semaphore closed unexpectedly")?;
                        if let Some(limiter_ref) = &rl {
                            limiter_ref.until_ready().await;
                        }
                        Some(
                            evaluate_pair(
                                jp.as_ref(),
                                &jm,
                                case,
                                &base_resp.content,
                                &cand_resp.content,
                                trial_idx,
                                randomize_ab,
                            )
                            .await?,
                        )
                    }
                    None => None,
                };

                Ok::<(usize, TrialResult, TrialResult, f64, Option<JudgeVerdict>), anyhow::Error>((
                    case_idx,
                    TrialResult {
                        trial_index: trial_idx,
                        response: base_resp,
                        check: base_check,
                    },
                    TrialResult {
                        trial_index: trial_idx,
                        response: cand_resp,
                        check: cand_check,
                    },
                    sim,
                    verdict,
                ))
            }));
        }
    }

    let joined = try_join_all(handles)
        .await
        .context("a concurrent evaluation worker panicked")?;

    let mut per_case_base: Vec<Vec<TrialResult>> = vec![Vec::with_capacity(trials); total_cases];
    let mut per_case_cand: Vec<Vec<TrialResult>> = vec![Vec::with_capacity(trials); total_cases];
    let mut per_case_sims: Vec<Vec<f64>> = vec![Vec::with_capacity(trials); total_cases];
    let mut per_case_judge: Vec<Vec<JudgeVerdict>> = vec![Vec::with_capacity(trials); total_cases];

    for item in joined {
        let (case_idx, base_trial, cand_trial, sim, verdict) = item?;
        per_case_base[case_idx].push(base_trial);
        per_case_cand[case_idx].push(cand_trial);
        per_case_sims[case_idx].push(sim);
        if let Some(v) = verdict {
            per_case_judge[case_idx].push(v);
        }
    }

    let mut comparisons = Vec::with_capacity(total_cases);
    let mut base_passes = 0usize;
    let mut cand_passes = 0usize;
    let mut cand_all_passed_cases = 0usize;
    let mut base_cost = 0.0f64;
    let mut cand_cost = 0.0f64;
    let mut base_latencies = Vec::with_capacity(total_cases * trials);
    let mut cand_latencies = Vec::with_capacity(total_cases * trials);
    let mut sim_sum = 0.0f64;
    let mut sim_count = 0usize;

    let mut judge_cand_wins = 0usize;
    let mut judge_ties = 0usize;
    let mut judge_base_wins = 0usize;
    let mut judge_cost = 0.0f64;

    for case_idx in 0..total_cases {
        let mut b_trials = std::mem::take(&mut per_case_base[case_idx]);
        let mut c_trials = std::mem::take(&mut per_case_cand[case_idx]);
        let sims = std::mem::take(&mut per_case_sims[case_idx]);
        let j_verdicts = std::mem::take(&mut per_case_judge[case_idx]);
        b_trials.sort_by_key(|t| t.trial_index);
        c_trials.sort_by_key(|t| t.trial_index);

        for t in &b_trials {
            if t.check.passed {
                base_passes += 1;
            }
            base_cost += t.response.estimated_cost_usd;
            base_latencies.push(t.response.latency_ms);
        }
        for t in &c_trials {
            if t.check.passed {
                cand_passes += 1;
            }
            cand_cost += t.response.estimated_cost_usd;
            cand_latencies.push(t.response.latency_ms);
        }
        for v in &j_verdicts {
            match v.winner {
                JudgeWinner::CandidateWin => judge_cand_wins += 1,
                JudgeWinner::Tie => judge_ties += 1,
                JudgeWinner::BaselineWin => judge_base_wins += 1,
            }
            judge_cost += v.cost_usd;
        }

        let case_sim = if sims.is_empty() {
            0.0
        } else {
            let s: f64 = sims.iter().sum();
            sim_sum += s;
            sim_count += sims.len();
            s / sims.len() as f64
        };

        let candidate_all_passed = c_trials.iter().all(|t| t.check.passed);
        if candidate_all_passed {
            cand_all_passed_cases += 1;
        }

        comparisons.push(CaseComparison {
            case_id: cases[case_idx].id.clone(),
            baseline_trials: b_trials,
            candidate_trials: c_trials,
            judge_verdicts: j_verdicts,
            avg_semantic_similarity: case_sim,
            candidate_all_passed,
        });
    }

    let total_runs_per_model = (total_cases * trials).max(1);
    let baseline_pass_rate = base_passes as f64 / total_runs_per_model as f64;
    let candidate_pass_rate = cand_passes as f64 / total_runs_per_model as f64;
    let candidate_pass_k_rate = cand_all_passed_cases as f64 / total_cases.max(1) as f64;
    let avg_semantic_similarity = if sim_count == 0 {
        0.0
    } else {
        sim_sum / sim_count as f64
    };

    let judge_summary = judge_ctx.map(|(_, _, spec)| {
        let total = (judge_cand_wins + judge_ties + judge_base_wins).max(1);
        JudgeSummary {
            model: spec,
            candidate_wins: judge_cand_wins,
            ties: judge_ties,
            baseline_wins: judge_base_wins,
            win_or_tie_rate: (judge_cand_wins + judge_ties) as f64 / total as f64,
            total_cost_usd: judge_cost,
        }
    });

    let judge_ok = match &judge_summary {
        Some(j) => j.win_or_tie_rate >= cfg.gate.min_judge_win_or_tie,
        None => true,
    };

    let sim_ok = match cfg.gate.min_semantic_similarity {
        Some(min_sim) => avg_semantic_similarity >= min_sim,
        None => true,
    };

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
        && judge_ok
        && sim_ok
        && cost_ok;

    let mut summary = EvalSummary {
        baseline_model: cfg.models.baseline.clone(),
        candidate_model: cfg.models.candidate.clone(),
        total_cases,
        trials_per_case: trials,
        concurrency: cfg.execution.concurrency,
        max_rpm: cfg.execution.max_rpm,
        temperature: effective_temp,
        baseline_pass_rate,
        candidate_pass_rate,
        candidate_pass_k_rate,
        avg_semantic_similarity,
        baseline_total_cost_usd: base_cost,
        candidate_total_cost_usd: cand_cost,
        baseline_latency: LatencyStats::from_samples(&base_latencies),
        candidate_latency: LatencyStats::from_samples(&cand_latencies),
        judge: judge_summary,
        recommendations: Vec::new(),
        passed_gate,
        cases: comparisons,
    };

    summary.recommendations = generate_recommendations(&summary);
    Ok(summary)
}
