use crate::judge::JudgeWinner;
use crate::runner::EvalSummary;
use anyhow::{Context, Result};
use chrono::Utc;
use std::fs;
use std::path::Path;

pub fn write_markdown_report(summary: &EvalSummary, path: &Path) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).with_context(|| {
                format!(
                    "failed to create directory for report: {}",
                    parent.display()
                )
            })?;
        }
    }
    let md = render_markdown(summary);
    fs::write(path, md)
        .with_context(|| format!("failed to write Markdown report to {}", path.display()))
}

pub fn write_html_report(summary: &EvalSummary, path: &Path) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).with_context(|| {
                format!(
                    "failed to create directory for report: {}",
                    parent.display()
                )
            })?;
        }
    }
    let html = render_html(summary);
    fs::write(path, html)
        .with_context(|| format!("failed to write HTML report to {}", path.display()))
}

pub fn render_markdown(summary: &EvalSummary) -> String {
    let verdict = if summary.passed_gate {
        "PASS — SAFE TO MIGRATE (`exit 0`)"
    } else {
        "FAIL — HOLD MIGRATION (`exit 1`)"
    };

    let mut md = String::new();
    md.push_str("# DriftGate Migration Readiness Report\n\n");
    md.push_str(&format!("**Verdict:** {verdict}\n\n"));
    md.push_str(&format!(
        "- **Baseline:** `{}`\n- **Candidate:** `{}`\n",
        summary.baseline_model, summary.candidate_model
    ));
    if let Some(j) = &summary.judge {
        md.push_str(&format!("- **Judge (T=0):** `{}`\n", j.model));
    }
    md.push_str(&format!(
        "- **Workload:** {} cases × {} trials (concurrency={}, max_rpm={})\n",
        summary.total_cases, summary.trials_per_case, summary.concurrency, summary.max_rpm
    ));
    md.push_str(&format!(
        "- **Generated:** {}\n\n",
        Utc::now().format("%Y-%m-%d %H:%M:%S UTC")
    ));

    md.push_str("## Summary Metrics\n\n");
    md.push_str("| Metric | Baseline | Candidate | Delta / Details |\n");
    md.push_str("| --- | ---: | ---: | --- |\n");
    md.push_str(&format!(
        "| Deterministic Pass | {:.1}% | {:.1}% | Schema, fields & required entities |\n",
        summary.baseline_pass_rate * 100.0,
        summary.candidate_pass_rate * 100.0
    ));
    md.push_str(&format!(
        "| Consistency (`pass^{}`) | — | {:.1}% | All trials passing per case |\n",
        summary.trials_per_case,
        summary.candidate_pass_k_rate * 100.0
    ));
    md.push_str(&format!(
        "| Semantic Similarity | — | {:.1}% | Local cosine baseline vs. candidate |\n",
        summary.avg_semantic_similarity * 100.0
    ));
    if let Some(j) = &summary.judge {
        md.push_str(&format!(
            "| Blind Judge Win/Tie | — | {:.1}% | {} Wins · {} Ties · {} Losses |\n",
            j.win_or_tie_rate * 100.0,
            j.candidate_wins,
            j.ties,
            j.baseline_wins
        ));
    }
    md.push_str(&format!(
        "| Latency P50 / P95 | {}ms / {}ms | {}ms / {}ms | Lower is faster |\n",
        summary.baseline_latency.p50_ms,
        summary.baseline_latency.p95_ms,
        summary.candidate_latency.p50_ms,
        summary.candidate_latency.p95_ms
    ));
    md.push_str(&format!(
        "| Estimated Cost | ${:.4} | ${:.4} | {:+.1}% |\n\n",
        summary.baseline_total_cost_usd,
        summary.candidate_total_cost_usd,
        summary.cost_delta_pct()
    ));

    md.push_str("## Case-by-Case Breakdown\n\n");
    md.push_str("| Case ID | Status | Deterministic | Similarity | Judge Verdict | Notes |\n");
    md.push_str("| --- | --- | --- | ---: | --- | --- |\n");
    for c in &summary.cases {
        let judge_lost = c
            .judge_verdicts
            .iter()
            .any(|v| v.winner == JudgeWinner::BaselineWin);
        let status = if c.candidate_all_passed && !judge_lost {
            "PASS"
        } else {
            "FAIL"
        };
        let det_passed = c.candidate_trials.iter().filter(|t| t.check.passed).count();
        let det_str = format!("{}/{}", det_passed, c.candidate_trials.len());

        let (judge_str, note) = if let Some(first_loss) = c
            .judge_verdicts
            .iter()
            .find(|v| v.winner == JudgeWinner::BaselineWin)
        {
            ("BaselineWin".to_string(), first_loss.reason.clone())
        } else if let Some(first) = c.judge_verdicts.first() {
            let label = match first.winner {
                JudgeWinner::CandidateWin => "CandidateWin",
                JudgeWinner::Tie => "Tie",
                JudgeWinner::BaselineWin => "BaselineWin",
            };
            (label.to_string(), first.reason.clone())
        } else {
            ("—".to_string(), String::new())
        };

        md.push_str(&format!(
            "| `{}` | **{}** | {} | {:.0}% | {} | {} |\n",
            c.case_id,
            status,
            det_str,
            c.avg_semantic_similarity * 100.0,
            judge_str,
            note.replace('|', "\\|")
        ));
    }

    if !summary.recommendations.is_empty() {
        md.push_str("\n## Prompt & Config Recommendations\n\n");
        for rec in &summary.recommendations {
            md.push_str(&format!("- {rec}\n"));
        }
    }

    md
}

pub fn render_html(summary: &EvalSummary) -> String {
    let verdict_text = if summary.passed_gate {
        "SAFE TO MIGRATE (exit code 0)"
    } else {
        "HOLD — REGRESSION DETECTED (exit code 1)"
    };
    let verdict_class = if summary.passed_gate { "pass" } else { "fail" };

    let judge_kpi = match &summary.judge {
        Some(j) => format!(
            "<div class=\"kpi\"><div class=\"label\">Blind Judge Win/Tie</div><div class=\"val\">{:.1}%</div><div class=\"sub\">{} Wins · {} Ties · {} Losses</div></div>",
            j.win_or_tie_rate * 100.0,
            j.candidate_wins,
            j.ties,
            j.baseline_wins
        ),
        None => "<div class=\"kpi\"><div class=\"label\">Blind Judge</div><div class=\"val\">Disabled</div><div class=\"sub\">Configure models.judge</div></div>".to_string(),
    };

    let recs_html = if summary.recommendations.is_empty() {
        String::new()
    } else {
        let items: String = summary
            .recommendations
            .iter()
            .map(|r| format!("<li>{}</li>", escape_html(r)))
            .collect();
        format!(
            "<div class=\"case\"><div class=\"case-head\"><strong>Prompt &amp; Config Recommendations</strong></div><ul style=\"margin:0;padding-left:18px;font-size:0.84rem;color:var(--muted)\">{items}</ul></div>"
        )
    };

    let mut cases_html = String::new();
    for c in &summary.cases {
        let judge_lost = c
            .judge_verdicts
            .iter()
            .any(|v| v.winner == JudgeWinner::BaselineWin);
        let ok = c.candidate_all_passed && !judge_lost;
        let badge = if ok {
            "<span class=\"badge pass\">PASS</span>"
        } else {
            "<span class=\"badge fail\">FAIL</span>"
        };

        let base_out = c
            .baseline_trials
            .first()
            .map(|t| t.response.content.as_str())
            .unwrap_or("");
        let cand_out = c
            .candidate_trials
            .first()
            .map(|t| t.response.content.as_str())
            .unwrap_or("");

        let judge_note = c
            .judge_verdicts
            .iter()
            .find(|v| v.winner == JudgeWinner::BaselineWin)
            .or_else(|| c.judge_verdicts.first())
            .map(|v| {
                format!(
                    "<div class=\"judge-note\"><strong>Judge ({:?}, swapped={}):</strong> {}</div>",
                    v.winner,
                    v.position_swapped,
                    escape_html(&v.reason)
                )
            })
            .unwrap_or_default();

        cases_html.push_str(&format!(
            r#"<div class="case">
  <div class="case-head">
    <code>{} (similarity: {:.0}%)</code>
    {}
  </div>
  <div class="diff-grid">
    <div class="box"><div class="box-title">Baseline ({})</div><pre>{}</pre></div>
    <div class="box"><div class="box-title">Candidate ({})</div><pre>{}</pre></div>
  </div>
  {}
</div>"#,
            escape_html(&c.case_id),
            c.avg_semantic_similarity * 100.0,
            badge,
            escape_html(&summary.baseline_model),
            escape_html(base_out),
            escape_html(&summary.candidate_model),
            escape_html(cand_out),
            judge_note
        ));
    }

    format!(
        r#"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>DriftGate Migration Readiness Report</title>
<style>
  :root {{ --bg:#0f1117; --card:#171a23; --border:#2a2f3d; --fg:#e6e8ef; --muted:#9aa3b2; --pass:#22c55e; --fail:#ef4444; --code:#11141c; }}
  @media (prefers-color-scheme: light) {{
    :root {{ --bg:#f8fafc; --card:#ffffff; --border:#e2e8f0; --fg:#0f172a; --muted:#64748b; --pass:#16a34a; --fail:#dc2626; --code:#f1f5f9; }}
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin:0; padding:24px; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--fg); line-height:1.5; }}
  .wrap {{ max-width:980px; margin:0 auto; }}
  .banner {{ padding:16px 20px; border-radius:12px; border:1px solid var(--border); background:var(--card); display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px; }}
  .banner.pass {{ border-color:var(--pass); }}
  .banner.fail {{ border-color:var(--fail); }}
  .verdict.pass {{ color:var(--pass); font-weight:700; font-size:1.1rem; }}
  .verdict.fail {{ color:var(--fail); font-weight:700; font-size:1.1rem; }}
  .meta {{ color:var(--muted); font-size:0.85rem; margin-top:4px; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr)); gap:12px; margin:18px 0; }}
  .kpi {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:14px; }}
  .kpi .label {{ font-size:0.78rem; color:var(--muted); }}
  .kpi .val {{ font-size:1.4rem; font-weight:700; font-family:ui-monospace,monospace; margin:4px 0; }}
  .kpi .sub {{ font-size:0.78rem; color:var(--muted); }}
  .case {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:14px; margin-bottom:12px; }}
  .case-head {{ display:flex; justify-content:space-between; align-items:center; margin-bottom:10px; }}
  .badge {{ font-size:0.75rem; font-family:ui-monospace,monospace; font-weight:700; padding:2px 8px; border-radius:6px; border:1px solid; }}
  .badge.pass {{ color:var(--pass); border-color:var(--pass); }}
  .badge.fail {{ color:var(--fail); border-color:var(--fail); }}
  .diff-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(280px,1fr)); gap:10px; }}
  .box {{ background:var(--code); border:1px solid var(--border); border-radius:8px; padding:10px; }}
  .box-title {{ font-size:0.75rem; color:var(--muted); margin-bottom:6px; font-family:ui-monospace,monospace; }}
  pre {{ margin:0; white-space:pre-wrap; word-break:break-word; font-size:0.8rem; font-family:ui-monospace,monospace; }}
  .judge-note {{ margin-top:10px; font-size:0.82rem; color:var(--muted); }}
</style>
</head>
<body>
  <div class="wrap">
    <div class="banner {verdict_class}">
      <div>
        <div class="verdict {verdict_class}">{verdict_text}</div>
        <div class="meta">Baseline: <code>{base}</code> → Candidate: <code>{cand}</code> · {cases_n} cases × {trials} trials</div>
      </div>
      <div class="meta">Generated {ts}</div>
    </div>

    <div class="kpis">
      <div class="kpi"><div class="label">Deterministic Pass</div><div class="val">{det:.1}%</div><div class="sub">Baseline: {base_det:.1}%</div></div>
      <div class="kpi"><div class="label">Consistency (pass^{trials})</div><div class="val">{pass_k:.1}%</div><div class="sub">All {trials} trials passing</div></div>
      <div class="kpi"><div class="label">Semantic Similarity</div><div class="val">{sim:.1}%</div><div class="sub">Local cosine vs baseline</div></div>
      {judge_kpi}
      <div class="kpi"><div class="label">Cost &amp; P95 Latency</div><div class="val">{cost_delta:+.1}%</div><div class="sub">P95: {base_p95}ms → {cand_p95}ms</div></div>
    </div>

    {recs_html}
    {cases_html}
  </div>
</body>
</html>"#,
        verdict_class = verdict_class,
        verdict_text = verdict_text,
        base = escape_html(&summary.baseline_model),
        cand = escape_html(&summary.candidate_model),
        cases_n = summary.total_cases,
        trials = summary.trials_per_case,
        ts = Utc::now().format("%Y-%m-%d %H:%M UTC"),
        det = summary.candidate_pass_rate * 100.0,
        base_det = summary.baseline_pass_rate * 100.0,
        pass_k = summary.candidate_pass_k_rate * 100.0,
        sim = summary.avg_semantic_similarity * 100.0,
        judge_kpi = judge_kpi,
        cost_delta = summary.cost_delta_pct(),
        base_p95 = summary.baseline_latency.p95_ms,
        cand_p95 = summary.candidate_latency.p95_ms,
        recs_html = recs_html,
        cases_html = cases_html
    )
}

fn escape_html(input: &str) -> String {
    input
        .replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
}
