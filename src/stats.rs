use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LatencyStats {
    pub avg_ms: f64,
    pub p50_ms: u64,
    pub p95_ms: u64,
}

impl LatencyStats {
    pub fn from_samples(samples: &[u64]) -> Self {
        if samples.is_empty() {
            return Self::default();
        }
        let mut sorted = samples.to_vec();
        sorted.sort_unstable();
        let sum: u64 = sorted.iter().sum();
        Self {
            avg_ms: sum as f64 / sorted.len() as f64,
            p50_ms: percentile(&sorted, 50.0),
            p95_ms: percentile(&sorted, 95.0),
        }
    }
}

/// Nearest-rank percentile over a non-empty, sorted slice.
pub fn percentile(sorted: &[u64], pct: f64) -> u64 {
    if sorted.is_empty() {
        return 0;
    }
    let rank = ((pct / 100.0) * sorted.len() as f64).ceil() as usize;
    let idx = rank.saturating_sub(1).min(sorted.len() - 1);
    sorted[idx]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn computes_p50_and_p95_accurately() {
        let samples: Vec<u64> = (1..=20).map(|x| x * 10).collect(); // 10, 20, ..., 200
        let stats = LatencyStats::from_samples(&samples);
        assert_eq!(stats.p50_ms, 100);
        assert_eq!(stats.p95_ms, 190);
        assert!((stats.avg_ms - 105.0).abs() < 1e-6);
    }

    #[test]
    fn handles_empty_samples() {
        let stats = LatencyStats::from_samples(&[]);
        assert_eq!(stats.p50_ms, 0);
        assert_eq!(stats.p95_ms, 0);
        assert_eq!(stats.avg_ms, 0.0);
    }
}
