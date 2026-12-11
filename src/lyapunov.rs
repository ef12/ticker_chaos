//! Rosenstein-style historical separation slopes, with exposed fit-range sensitivity.
//! These estimates do not establish deterministic dynamics or instantaneous predictability.
use crate::{
    diagnostics::state_distance,
    math::{mean, std_dev},
};
use serde::{Deserialize, Serialize};

#[derive(clap::Args, Clone, Debug, Serialize)]
pub struct LyapunovConfig {
    /// Trailing transformed observations, ending at the reconstruction's as-of close.
    #[arg(long, default_value_t = 504)]
    pub window: usize,
    #[arg(long, default_value_t = 20)]
    pub max_steps: usize,
    #[arg(long, default_value_t = 1)]
    pub fit_start: usize,
    #[arg(long, default_value_t = 5)]
    pub fit_end: usize,
    #[arg(long, default_value_t = 10)]
    pub theiler: usize,
}

impl Default for LyapunovConfig {
    fn default() -> Self {
        Self {
            window: 504,
            max_steps: 20,
            fit_start: 1,
            fit_end: 5,
            theiler: 10,
        }
    }
}

impl LyapunovConfig {
    pub fn validate(&self) -> Result<(), String> {
        if !(100..=5000).contains(&self.window) || !(5..=100).contains(&self.max_steps) {
            return Err("Lyapunov window must be 100..5000 and max-steps 5..100".into());
        }
        if self.fit_start >= self.fit_end
            || self.fit_end > self.max_steps
            || self.fit_end - self.fit_start < 2
            || self.theiler > 10000
        {
            return Err("Fit range must contain at least three lags within 0..max-steps; Theiler exclusion must be <= 10000".into());
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct CurvePoint {
    pub lag_observations: usize,
    pub mean_log_distance: f64,
    pub mean_log_growth_from_initial: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct SlopeFit {
    pub start_lag: usize,
    pub end_lag: usize,
    pub slope_per_observation: f64,
    pub intercept: f64,
    pub r_squared: Option<f64>,
}

fn fit(curve: &[CurvePoint], start: usize, end: usize) -> SlopeFit {
    let rows = &curve[start..=end];
    let xm = (start + end) as f64 / 2.0;
    let ym = rows.iter().map(|p| p.mean_log_distance).sum::<f64>() / rows.len() as f64;
    let numerator: f64 = rows
        .iter()
        .map(|p| (p.lag_observations as f64 - xm) * (p.mean_log_distance - ym))
        .sum();
    let denominator: f64 = rows
        .iter()
        .map(|p| (p.lag_observations as f64 - xm).powi(2))
        .sum();
    let slope = numerator / denominator;
    let intercept = ym - slope * xm;
    let total: f64 = rows
        .iter()
        .map(|p| (p.mean_log_distance - ym).powi(2))
        .sum();
    let error: f64 = rows
        .iter()
        .map(|p| (p.mean_log_distance - intercept - slope * p.lag_observations as f64).powi(2))
        .sum();
    SlopeFit {
        start_lag: start,
        end_lag: end,
        slope_per_observation: slope,
        intercept,
        r_squared: if total > 1e-20 {
            Some((1.0 - error / total).clamp(0.0, 1.0))
        } else {
            None
        },
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct Estimate {
    pub transformed_observations: usize,
    pub embedding_dimension: usize,
    pub delay_observations: usize,
    pub effective_temporal_exclusion: usize,
    pub neighbor_pairs: usize,
    pub primary_fit: SlopeFit,
    pub alternative_fit_ranges: Vec<SlopeFit>,
    pub divergence_curve: Vec<CurvePoint>,
}

#[derive(Clone, Debug, Serialize)]
pub struct DimensionEstimate {
    pub embedding_dimension: usize,
    pub config: LyapunovConfig,
    pub estimate: Option<Estimate>,
    pub unavailable_reason: Option<String>,
}

/// Precompute matching coefficients for the report's selectable full-dimensional states.
/// Failure for a short/flat history is displayed rather than replaced by another m.
pub fn estimates_by_dimension(
    xs: &[f64],
    max_dimension: usize,
    delay: usize,
    theiler: usize,
) -> Vec<DimensionEstimate> {
    let cfg = LyapunovConfig {
        theiler,
        ..LyapunovConfig::default()
    };
    (2..=max_dimension)
        .map(|m| {
            let result = estimate(xs, m, delay, &cfg);
            let (value, reason) = match result {
                Ok(value) => (Some(value), None),
                Err(reason) => (None, Some(reason)),
            };
            DimensionEstimate {
                embedding_dimension: m,
                config: cfg.clone(),
                estimate: value,
                unavailable_reason: reason,
            }
        })
        .collect()
}

pub fn estimate(
    xs: &[f64],
    dimension: usize,
    delay: usize,
    cfg: &LyapunovConfig,
) -> Result<Estimate, String> {
    cfg.validate()?;
    if !(2..=10).contains(&dimension)
        || !(1..=1000).contains(&delay)
        || xs.iter().any(|x| !x.is_finite())
    {
        return Err("Need finite scalar values, embedding 2..10 and delay 1..1000".into());
    }
    if xs.len() < cfg.window {
        return Err(format!(
            "Need {} transformed observations for this trailing window",
            cfg.window
        ));
    }
    let xs = &xs[xs.len() - cfg.window..];
    let sigma = std_dev(xs);
    if sigma <= 1e-10 {
        return Err(
            "Transformed series has insufficient variation for a divergence estimate".into(),
        );
    }
    let span = (dimension - 1) * delay;
    let exclusion = cfg.theiler.max(span + cfg.max_steps);
    if span + cfg.max_steps + exclusion + 20 >= xs.len() {
        return Err(
            "Window too short for the embedding, evolution horizon and temporal exclusion".into(),
        );
    }
    let end = xs.len() - cfg.max_steps;
    let epsilon = sigma * 1e-12;
    let mut curves: Vec<Vec<f64>> = Vec::new();
    for a in span..end {
        let nearest = (span..end)
            .filter(|&b| a.abs_diff(b) > exclusion)
            .map(|b| (b, state_distance(xs, a, b, dimension, delay)))
            .filter(|&(_, distance)| distance > epsilon)
            .min_by(|a, b| a.1.total_cmp(&b.1));
        if let Some((b, _)) = nearest {
            let distances: Vec<f64> = (0..=cfg.max_steps)
                .map(|k| state_distance(xs, a + k, b + k, dimension, delay))
                .collect();
            // Same pair cohort at every lag prevents a changing-denominator artifact.
            if distances.iter().all(|d| *d > epsilon) {
                curves.push(distances.iter().map(|d| d.ln()).collect());
            }
        }
    }
    if curves.len() < 20 {
        return Err("Fewer than 20 usable temporally separated neighbor pairs".into());
    }
    let averages: Vec<f64> = (0..=cfg.max_steps)
        .map(|k| mean(&curves.iter().map(|c| c[k]).collect::<Vec<_>>()))
        .collect();
    let curve: Vec<CurvePoint> = averages
        .iter()
        .enumerate()
        .map(|(lag, y)| CurvePoint {
            lag_observations: lag,
            mean_log_distance: *y,
            mean_log_growth_from_initial: y - averages[0],
        })
        .collect();
    let alternatives = [(1, 5), (2, 6), (1, 10), (6, 10), (11, 20)]
        .into_iter()
        .filter(|&(a, b)| b <= cfg.max_steps && (a != cfg.fit_start || b != cfg.fit_end))
        .map(|(a, b)| fit(&curve, a, b))
        .collect();
    Ok(Estimate {
        transformed_observations: xs.len(),
        embedding_dimension: dimension,
        delay_observations: delay,
        effective_temporal_exclusion: exclusion,
        neighbor_pairs: curves.len(),
        primary_fit: fit(&curve, cfg.fit_start, cfg.fit_end),
        alternative_fit_ranges: alternatives,
        divergence_curve: curve,
    })
}

#[derive(Deserialize)]
pub struct SnapshotPoint {
    pub date: String,
    pub value: f64,
}

#[derive(Deserialize)]
pub struct Snapshot {
    pub schema_version: u32,
    pub ticker: String,
    pub as_of_close: String,
    pub selected_embedding_dimension: usize,
    pub selected_delay: usize,
    pub fnn_candidate_dimension: Option<usize>,
    pub scalar_description: String,
    pub series: Vec<SnapshotPoint>,
}

#[derive(Serialize)]
pub struct Sensitivity {
    pub window: usize,
    pub embedding_dimension: usize,
    pub delay_observations: usize,
    pub slope_per_observation: f64,
    pub r_squared: Option<f64>,
}

#[derive(Serialize)]
pub struct LyapunovReport {
    pub schema_version: u32,
    pub ticker: String,
    pub as_of_close: String,
    pub rolling_window_start: String,
    pub scalar_description: String,
    pub config: LyapunovConfig,
    pub status: String,
    pub units: String,
    pub estimate: Estimate,
    pub parameter_sensitivity: Vec<Sensitivity>,
    pub notes: Vec<String>,
}

pub fn analyze_snapshot(
    snapshot: &Snapshot,
    cfg: &LyapunovConfig,
) -> Result<LyapunovReport, String> {
    if snapshot.schema_version != 1
        || snapshot.series.len() < cfg.window
        || snapshot
            .series
            .last()
            .is_none_or(|p| p.date != snapshot.as_of_close)
        || snapshot.series.windows(2).any(|p| p[0].date >= p[1].date)
    {
        return Err("Need a supported reconstruction snapshot with increasing dates and enough transformed observations".into());
    }
    let xs: Vec<f64> = snapshot.series.iter().map(|p| p.value).collect();
    let m = snapshot.selected_embedding_dimension;
    let delay = snapshot.selected_delay;
    let result = estimate(&xs, m, delay, cfg)?;
    let mut sensitivity = Vec::new();
    let cases = [
        (252, m, delay),
        (1008, m, delay),
        (cfg.window, (m + 1).min(10), delay),
        (cfg.window, m.saturating_sub(1).max(2), delay),
        (cfg.window, m, (delay * 7 / 10).max(1)),
        (cfg.window, m, (delay * 13 / 10).max(1)),
    ];
    for (window, dimension, lag) in cases {
        if (window, dimension, lag) == (cfg.window, m, delay) {
            continue;
        }
        let alternative = LyapunovConfig {
            window,
            ..cfg.clone()
        };
        if let Ok(e) = estimate(&xs, dimension, lag, &alternative) {
            sensitivity.push(Sensitivity {
                window,
                embedding_dimension: dimension,
                delay_observations: lag,
                slope_per_observation: e.primary_fit.slope_per_observation,
                r_squared: e.primary_fit.r_squared,
            });
        }
    }
    let mut notes = vec![
        "Provisional Rosenstein-style historical separation slope, not a validated invariant of a deterministic market system.".into(),
        "This is a trailing-window estimate as of the last completed close, not an instantaneous exponent at today's state. Every neighbor evolution ends by that close.".into(),
        "A high fit R-squared or positive short-lag slope does not establish chaos. Validate an exponential scaling region and stability across embedding and neighborhood settings.".into(),
        "Alternative fit intervals and parameter variations are sensitivity checks, not a statistical confidence interval. Fits use natural logarithms, per input observation.".into(),
        "The existing detrending and reconstruction parameter assumptions still apply. No probability of forecast correctness or guaranteed prediction horizon is inferred.".into(),
    ];
    if snapshot.fnn_candidate_dimension.is_none() {
        notes.insert(0, "The reconstruction's FNN scan did not resolve an embedding dimension; this further limits interpretation as a true largest Lyapunov exponent.".into());
    }
    Ok(LyapunovReport {
        schema_version: 1,
        ticker: snapshot.ticker.clone(),
        as_of_close: snapshot.as_of_close.clone(),
        rolling_window_start: snapshot.series[snapshot.series.len() - cfg.window]
            .date
            .clone(),
        scalar_description: snapshot.scalar_description.clone(),
        config: cfg.clone(),
        status: "provisional_divergence_slope_not_validated_lle".into(),
        units: "natural-log state-space separation per input observation".into(),
        estimate: result,
        parameter_sensitivity: sensitivity,
        notes,
    })
}
