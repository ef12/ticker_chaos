use crate::math::{Rng, mean, std_dev};
use serde::Serialize;

// Order-three ordinal patterns with deterministic time-order tie breaking.
// Ties are reported separately because discretized/flat data can bias entropy.
pub fn permutation_entropy(xs: &[f64]) -> (f64, f64) {
    let mut counts = [0usize; 6];
    let mut ties = 0;
    let patterns = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    for w in xs.windows(3) {
        if w[0] == w[1] || w[0] == w[2] || w[1] == w[2] {
            ties += 1;
        }
        let mut order = [0, 1, 2];
        order.sort_by(|a, b| w[*a].total_cmp(&w[*b]).then(a.cmp(b)));
        counts[patterns.iter().position(|p| p == &order).unwrap()] += 1;
    }
    let n = xs.len().saturating_sub(2) as f64;
    if n == 0.0 {
        return (0.0, 0.0);
    }
    let entropy = -counts
        .iter()
        .filter(|&&c| c > 0)
        .map(|&c| {
            let p = c as f64 / n;
            p * p.ln()
        })
        .sum::<f64>()
        / 6f64.ln();
    (entropy, ties as f64 / n)
}

pub fn state_distance(xs: &[f64], a: usize, b: usize, embedding: usize, delay: usize) -> f64 {
    (0..embedding)
        .map(|k| (xs[a - k * delay] - xs[b - k * delay]).powi(2))
        .sum::<f64>()
        .sqrt()
}

#[derive(Debug, Serialize)]
pub struct DivergenceDiagnostic {
    pub slope_per_observation: f64,
    pub linear_fit_r_squared: f64,
    pub neighbor_pairs: usize,
    pub fit_lags: Vec<usize>,
    pub mean_log_distance: Vec<f64>,
}

// Rosenstein-style mean log separation over fixed lags 1..5.
// A fixed fitted slope is a diagnostic, NOT an identified Lyapunov exponent.
pub fn divergence(
    xs: &[f64],
    embedding: usize,
    delay: usize,
    theiler: usize,
) -> Option<DivergenceDiagnostic> {
    let steps = 5;
    let span = (embedding - 1) * delay;
    if xs.len() <= span + steps + theiler + 10 || std_dev(xs) < 1e-12 {
        return None;
    }
    let end = xs.len() - steps;
    let exclusion = theiler.max(span + steps);
    let mut curves: Vec<Vec<f64>> = Vec::new();
    for a in span..end {
        let nearest = (span..end)
            .filter(|&b| a.abs_diff(b) > exclusion)
            .map(|b| (b, state_distance(xs, a, b, embedding, delay)))
            .filter(|&(_, d)| d > 1e-12)
            .min_by(|a, b| a.1.total_cmp(&b.1));
        if let Some((b, _)) = nearest {
            let curve: Vec<f64> = (1..=steps)
                .map(|k| state_distance(xs, a + k, b + k, embedding, delay))
                .collect();
            if curve.iter().all(|d| *d > 1e-12) {
                curves.push(curve.iter().map(|d| d.ln()).collect());
            }
        }
    }
    if curves.len() < 20 {
        return None;
    }
    let ys: Vec<f64> = (0..steps)
        .map(|k| curves.iter().map(|c| c[k]).sum::<f64>() / curves.len() as f64)
        .collect();
    let xm = 3.0;
    let ym = mean(&ys);
    let denominator: f64 = (1..=steps).map(|k| (k as f64 - xm).powi(2)).sum();
    let slope = ys
        .iter()
        .enumerate()
        .map(|(i, y)| ((i + 1) as f64 - xm) * (y - ym))
        .sum::<f64>()
        / denominator;
    let total = ys.iter().map(|y| (y - ym).powi(2)).sum::<f64>();
    let error = ys
        .iter()
        .enumerate()
        .map(|(i, y)| (y - (ym + slope * ((i + 1) as f64 - xm))).powi(2))
        .sum::<f64>();
    Some(DivergenceDiagnostic {
        slope_per_observation: slope,
        linear_fit_r_squared: if total > 1e-20 {
            1.0 - error / total
        } else {
            0.0
        },
        neighbor_pairs: curves.len(),
        fit_lags: (1..=steps).collect(),
        mean_log_distance: ys,
    })
}

#[derive(Debug, Serialize)]
pub struct Diagnostics {
    pub permutation_entropy_order_3: f64,
    pub tied_pattern_fraction: f64,
    pub daily_log_return_std_dev: f64,
    pub shuffled_entropy_lower_tail_p: f64,
    pub shuffled_replicates: usize,
    pub divergence: Option<DivergenceDiagnostic>,
    pub interpretation: String,
}

pub fn latest(
    xs: &[f64],
    embedding: usize,
    delay: usize,
    theiler: usize,
    seed: u64,
) -> Diagnostics {
    let (entropy, ties) = permutation_entropy(xs);
    let mut rng = Rng(seed);
    let replicates = 99;
    let mut lower = 0;
    for _ in 0..replicates {
        let mut shuffled = xs.to_vec();
        rng.shuffle(&mut shuffled);
        lower += usize::from(permutation_entropy(&shuffled).0 <= entropy);
    }
    Diagnostics {
        permutation_entropy_order_3: entropy, tied_pattern_fraction: ties,
        daily_log_return_std_dev: std_dev(xs),
        shuffled_entropy_lower_tail_p: (lower + 1) as f64 / (replicates + 1) as f64,
        shuffled_replicates: replicates,
        divergence: divergence(xs, embedding, delay, theiler),
        interpretation: "Diagnostics do not establish deterministic chaos or forecast confidence. Shuffling tests an exchangeable-order null, not a volatility-clustered stochastic null. A positive fixed-lag divergence slope can also occur in noise.".into(),
    }
}
