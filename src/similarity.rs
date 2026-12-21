use std::collections::HashMap;

/// Computes zero-dependency local cosine similarity (0.0 to 1.0) between two outputs
/// using normalized word + character 3-gram frequency vectors.
/// Captures both exact terminology and paraphrased/structural similarity offline.
pub fn cosine_similarity(a: &str, b: &str) -> f64 {
    let va = featurize(a);
    let vb = featurize(b);
    if va.is_empty() && vb.is_empty() {
        return 1.0;
    }
    if va.is_empty() || vb.is_empty() {
        return 0.0;
    }

    let mut dot = 0.0f64;
    let mut norm_a = 0.0f64;
    let mut norm_b = 0.0f64;

    for (k, &w) in &va {
        norm_a += w * w;
        if let Some(&wb) = vb.get(k) {
            dot += w * wb;
        }
    }
    for &w in vb.values() {
        norm_b += w * w;
    }

    let denom = norm_a.sqrt() * norm_b.sqrt();
    if denom <= f64::EPSILON {
        0.0
    } else {
        (dot / denom).clamp(0.0, 1.0)
    }
}

fn featurize(text: &str) -> HashMap<String, f64> {
    let mut counts: HashMap<String, f64> = HashMap::new();
    let lower = text.to_lowercase();

    // Word tokens (weighted higher for semantic precision)
    for token in lower
        .split(|c: char| !c.is_alphanumeric() && c != '.' && c != '%' && c != ':')
        .filter(|t| !t.is_empty())
    {
        *counts.entry(format!("w:{token}")).or_insert(0.0) += 2.0;
    }

    // Character 3-grams (captures morphological variants & paraphrasing)
    let chars: Vec<char> = lower.chars().filter(|c| !c.is_whitespace()).collect();
    if chars.len() >= 3 {
        for win in chars.windows(3) {
            let gram: String = win.iter().collect();
            *counts.entry(format!("g:{gram}")).or_insert(0.0) += 0.5;
        }
    }

    counts
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identical_strings_have_similarity_one() {
        let s = r#"{"eligible":true,"reason":"47m exceeds 43.2m SLA"}"#;
        assert!((cosine_similarity(s, s) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn similar_paraphrase_scores_higher_than_unrelated() {
        let base = "Connection pool exhausted at db.rs:142 after 30000ms timeout";
        let close = "Database connection pool was exhausted in db.rs:142 (30000ms timeout)";
        let far = "The weather in Tokyo is sunny with mild breeze today";

        let sim_close = cosine_similarity(base, close);
        let sim_far = cosine_similarity(base, far);
        assert!(
            sim_close > 0.65,
            "expected close paraphrase > 0.65, got {sim_close}"
        );
        assert!(sim_close > sim_far + 0.5);
    }
}
