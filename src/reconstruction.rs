//! Descriptive delay-coordinate reconstruction of a transformed scalar price history.
//! Parameter selection describes the selected snapshot; it is not walk-forward validation.
use crate::{
    data::Bar,
    diagnostics::state_distance,
    math::{mean, std_dev},
};
use serde::Serialize;

#[derive(clap::ValueEnum, Clone, Copy, Debug, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Detrend {
    TrailingLinear,
    LogReturns,
    GlobalLinear,
}

#[derive(clap::Args, Clone, Debug, Serialize)]
pub struct ReconstructionConfig {
    #[arg(long, value_enum, default_value_t = Detrend::TrailingLinear)]
    pub detrend: Detrend,
    /// OLS window for removing a trailing linear trend from log price.
    #[arg(long, default_value_t = 63)]
    pub trend_window: usize,
    /// Delay in observations. Omit for mutual-information / autocorrelation selection.
    #[arg(long)]
    pub delay: Option<usize>,
    /// Dimension. Omit for an FNN candidate (at least three), or exploratory 3D fallback.
    #[arg(long)]
    pub embedding: Option<usize>,
    #[arg(long, default_value_t = 60)]
    pub max_delay: usize,
    #[arg(long, default_value_t = 8)]
    pub max_embedding: usize,
    /// Equal-width histogram bins for average mutual information.
    #[arg(long, default_value_t = 16)]
    pub mi_bins: usize,
    #[arg(long, default_value_t = 10)]
    pub theiler: usize,
    /// Maximum uniformly spaced reference anchors for the FNN scan.
    #[arg(long, default_value_t = 1000)]
    pub diagnostic_samples: usize,
    #[arg(long, default_value_t = 10.0)]
    pub fnn_relative_threshold: f64,
    #[arg(long, default_value_t = 2.0)]
    pub fnn_absolute_threshold: f64,
    #[arg(long, default_value_t = 0.05)]
    pub fnn_fraction_threshold: f64,
}

impl Default for ReconstructionConfig {
    fn default() -> Self {
        Self {
            detrend: Detrend::TrailingLinear,
            trend_window: 63,
            delay: None,
            embedding: None,
            max_delay: 60,
            max_embedding: 8,
            mi_bins: 16,
            theiler: 10,
            diagnostic_samples: 1000,
            fnn_relative_threshold: 10.0,
            fnn_absolute_threshold: 2.0,
            fnn_fraction_threshold: 0.05,
        }
    }
}

impl ReconstructionConfig {
    pub fn validate(&self) -> Result<(), String> {
        if !(3..=10000).contains(&self.trend_window) {
            return Err("--trend-window must be 3..10000".into());
        }
        if !(1..=250).contains(&self.max_delay)
            || self.delay.is_some_and(|d| !(1..=1000).contains(&d))
        {
            return Err("--max-delay must be 1..250; an explicit --delay must be 1..1000".into());
        }
        if !(3..=10).contains(&self.max_embedding)
            || self
                .embedding
                .is_some_and(|m| !(2..=self.max_embedding).contains(&m))
        {
            return Err(
                "--max-embedding must be 3..10; --embedding must be 2..max-embedding".into(),
            );
        }
        if !(4..=64).contains(&self.mi_bins)
            || !(50..=5000).contains(&self.diagnostic_samples)
            || self.theiler > 10000
        {
            return Err(
                "MI bins must be 4..64, diagnostic samples 50..5000 and Theiler exclusion <= 10000"
                    .into(),
            );
        }
        if !self.fnn_relative_threshold.is_finite()
            || self.fnn_relative_threshold <= 0.0
            || !self.fnn_absolute_threshold.is_finite()
            || self.fnn_absolute_threshold <= 0.0
            || !self.fnn_fraction_threshold.is_finite()
            || !(0.0..=0.5).contains(&self.fnn_fraction_threshold)
        {
            return Err("FNN distance thresholds must be finite and positive; fraction threshold must be 0..0.5".into());
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct ScalarPoint {
    pub date: String,
    pub source_observation_index: usize,
    pub adjusted_close: f64,
    pub log_price: f64,
    pub trend_log_price: Option<f64>,
    /// 100 * log residual, or 100 * log return. These are log-percentage-point units.
    pub value: f64,
}

fn linear_fit(xs: &[f64]) -> (f64, f64) {
    let mid = (xs.len() - 1) as f64 / 2.0;
    let ym = mean(xs);
    let numerator: f64 = xs
        .iter()
        .enumerate()
        .map(|(i, y)| (i as f64 - mid) * (y - ym))
        .sum();
    let denominator: f64 = (0..xs.len()).map(|i| (i as f64 - mid).powi(2)).sum();
    (ym, numerator / denominator)
}

pub fn detrended_series(
    bars: &[Bar],
    cfg: &ReconstructionConfig,
) -> Result<Vec<ScalarPoint>, String> {
    cfg.validate()?;
    if bars.len() < 3
        || bars
            .iter()
            .any(|b| !b.adjusted_close.is_finite() || b.adjusted_close <= 0.0)
        || bars.windows(2).any(|w| w[0].date >= w[1].date)
    {
        return Err("Need increasing observation dates and finite positive prices".into());
    }
    let logs: Vec<f64> = bars.iter().map(|b| b.adjusted_close.ln()).collect();
    let global_fit = linear_fit(&logs);
    let start = match cfg.detrend {
        Detrend::TrailingLinear => cfg.trend_window - 1,
        Detrend::LogReturns => 1,
        Detrend::GlobalLinear => 0,
    };
    if start >= bars.len() {
        return Err("Not enough prices for the trailing trend window".into());
    }
    Ok((start..bars.len())
        .map(|t| {
            let trend = match cfg.detrend {
                Detrend::TrailingLinear => {
                    let (ym, slope) = linear_fit(&logs[t + 1 - cfg.trend_window..=t]);
                    Some(ym + slope * (cfg.trend_window - 1) as f64 / 2.0)
                }
                Detrend::GlobalLinear => {
                    Some(global_fit.0 + global_fit.1 * (t as f64 - (logs.len() - 1) as f64 / 2.0))
                }
                Detrend::LogReturns => None,
            };
            let scalar = match cfg.detrend {
                Detrend::LogReturns => logs[t] - logs[t - 1],
                _ => logs[t] - trend.unwrap(),
            };
            ScalarPoint {
                date: bars[t].date.to_string(),
                source_observation_index: t,
                adjusted_close: bars[t].adjusted_close,
                log_price: logs[t],
                trend_log_price: trend,
                value: scalar * 100.0,
            }
        })
        .collect())
}

#[derive(Clone, Debug, Serialize)]
pub struct LagDiagnostic {
    pub lag: usize,
    pub mutual_information_nats: f64,
    pub autocorrelation: Option<f64>,
    pub paired_observations: usize,
}

pub fn lag_diagnostics(xs: &[f64], max_lag: usize, bins: usize) -> Vec<LagDiagnostic> {
    let min = xs.iter().copied().fold(f64::INFINITY, f64::min);
    let max = xs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let scale = max - min;
    let indices: Vec<usize> = xs
        .iter()
        .map(|x| {
            if scale > 1e-12 {
                (((x - min) / scale * bins as f64) as usize).min(bins - 1)
            } else {
                0
            }
        })
        .collect();
    (0..=max_lag.min(xs.len().saturating_sub(2)))
        .map(|lag| {
            let n = xs.len() - lag;
            let mut joint = vec![0usize; bins * bins];
            let mut a = vec![0usize; bins];
            let mut b = vec![0usize; bins];
            for i in lag..xs.len() {
                let p = indices[i];
                let q = indices[i - lag];
                joint[p * bins + q] += 1;
                a[p] += 1;
                b[q] += 1;
            }
            let mut mi = 0.0;
            for p in 0..bins {
                for q in 0..bins {
                    let count = joint[p * bins + q];
                    if count > 0 {
                        mi += count as f64 / n as f64
                            * (count as f64 * n as f64 / (a[p] * b[q]) as f64).ln();
                    }
                }
            }
            let x = &xs[lag..];
            let y = &xs[..n];
            let xm = mean(x);
            let ym = mean(y);
            let covariance: f64 = x.iter().zip(y).map(|(a, b)| (a - xm) * (b - ym)).sum();
            let sx: f64 = x.iter().map(|v| (v - xm).powi(2)).sum();
            let sy: f64 = y.iter().map(|v| (v - ym).powi(2)).sum();
            LagDiagnostic {
                lag,
                mutual_information_nats: mi.max(0.0),
                autocorrelation: if sx * sy > 1e-24 {
                    Some((covariance / (sx * sy).sqrt()).clamp(-1.0, 1.0))
                } else {
                    None
                },
                paired_observations: n,
            }
        })
        .collect()
}

pub fn select_delay(curve: &[LagDiagnostic]) -> (usize, String) {
    for window in curve.windows(3) {
        if window[1].mutual_information_nats < window[0].mutual_information_nats
            && window[1].mutual_information_nats <= window[2].mutual_information_nats
        {
            return (
                window[1].lag,
                "first_local_minimum_of_histogram_mutual_information".into(),
            );
        }
    }
    if let Some(point) = curve
        .iter()
        .skip(1)
        .find(|p| p.autocorrelation.is_some_and(|a| a <= (-1.0f64).exp()))
    {
        return (
            point.lag,
            "autocorrelation_first_1_over_e_crossing_no_mi_minimum".into(),
        );
    }
    if curve.iter().all(|p| p.autocorrelation.is_none()) {
        return (1, "constant_or_near_constant_series_fallback".into());
    }
    let point = curve.iter().skip(1).min_by(|a, b| {
        a.mutual_information_nats
            .total_cmp(&b.mutual_information_nats)
    });
    (
        point.map_or(1, |p| p.lag),
        "minimum_mi_in_search_range_no_local_minimum_or_acf_crossing".into(),
    )
}

#[derive(Clone, Debug, Serialize)]
pub struct FnnDiagnostic {
    pub dimension: usize,
    pub false_neighbor_fraction: Option<f64>,
    pub reference_anchors: usize,
    pub anchors_with_neighbors: usize,
    pub effective_temporal_exclusion: usize,
}

pub fn false_nearest_neighbors(
    xs: &[f64],
    delay: usize,
    cfg: &ReconstructionConfig,
) -> Vec<FnnDiagnostic> {
    let start = cfg.max_embedding * delay;
    if start >= xs.len() {
        return Vec::new();
    }
    let available = xs.len() - start;
    let samples = available.min(cfg.diagnostic_samples);
    let anchors: Vec<usize> = (0..samples)
        .map(|k| start + k * (available - 1) / (samples - 1).max(1))
        .collect();
    let sigma = std_dev(xs);
    (1..=cfg.max_embedding)
        .map(|m| {
            let exclusion = cfg.theiler.max(m * delay);
            let mut tested = 0;
            let mut false_count = 0;
            if sigma > 1e-10 {
                for &a in &anchors {
                    let nearest = (start..xs.len())
                        .filter(|&b| a.abs_diff(b) > exclusion)
                        .map(|b| (b, state_distance(xs, a, b, m, delay)))
                        .min_by(|a, b| a.1.total_cmp(&b.1));
                    if let Some((b, distance)) = nearest {
                        let extra = (xs[a - m * delay] - xs[b - m * delay]).abs();
                        let relative_false = if distance > sigma * 1e-12 {
                            extra / distance > cfg.fnn_relative_threshold
                        } else {
                            extra > sigma * 1e-12
                        };
                        let absolute_false =
                            distance.hypot(extra) / sigma > cfg.fnn_absolute_threshold;
                        tested += 1;
                        false_count += usize::from(relative_false || absolute_false);
                    }
                }
            }
            FnnDiagnostic {
                dimension: m,
                false_neighbor_fraction: if tested > 0 {
                    Some(false_count as f64 / tested as f64)
                } else {
                    None
                },
                reference_anchors: anchors.len(),
                anchors_with_neighbors: tested,
                effective_temporal_exclusion: exclusion,
            }
        })
        .collect()
}

#[derive(Clone, Debug, Serialize)]
pub struct StatePoint {
    pub date: String,
    pub source_observation_index: usize,
    pub coordinates: Vec<f64>,
}

pub fn delay_vectors(
    series: &[ScalarPoint],
    dimension: usize,
    delay: usize,
) -> Result<Vec<StatePoint>, String> {
    if !(2..=10).contains(&dimension) || delay == 0 || delay > 1000 {
        return Err("Invalid delay-coordinate parameters".into());
    }
    let span = (dimension - 1) * delay;
    if series.len() <= span {
        return Err("Not enough transformed observations for the embedding span".into());
    }
    Ok((span..series.len())
        .map(|t| StatePoint {
            date: series[t].date.clone(),
            source_observation_index: series[t].source_observation_index,
            coordinates: (0..dimension)
                .map(|k| series[t - k * delay].value)
                .collect(),
        })
        .collect())
}

#[derive(Clone, Debug, Serialize)]
pub struct Neighbor {
    pub state_index: usize,
    pub date: String,
    pub euclidean_distance: f64,
}

#[derive(Debug, Serialize)]
pub struct Reconstruction {
    pub schema_version: u32,
    pub ticker: String,
    pub as_of_close: String,
    pub price_observations: usize,
    pub config: ReconstructionConfig,
    pub scalar_description: String,
    pub scalar_units: String,
    pub selected_delay: usize,
    pub delay_selection: String,
    pub selected_embedding_dimension: usize,
    pub fnn_candidate_dimension: Option<usize>,
    pub dimension_selection: String,
    pub embedding_span_observations: usize,
    pub latest_neighbor_temporal_exclusion: usize,
    pub lag_diagnostics: Vec<LagDiagnostic>,
    pub false_nearest_neighbors: Vec<FnnDiagnostic>,
    pub series: Vec<ScalarPoint>,
    pub states: Vec<StatePoint>,
    pub latest_neighbors: Vec<Neighbor>,
    pub lyapunov_by_dimension: Vec<crate::lyapunov::DimensionEstimate>,
    pub notes: Vec<String>,
}

pub fn reconstruct(
    bars: &[Bar],
    ticker: &str,
    cfg: &ReconstructionConfig,
) -> Result<Reconstruction, String> {
    if ticker.trim().is_empty() {
        return Err("Ticker label cannot be empty".into());
    }
    let series = detrended_series(bars, cfg)?;
    if series.len() < 100 {
        return Err("Need at least 100 transformed observations; provide more price history or a shorter trend window".into());
    }
    let xs: Vec<f64> = series.iter().map(|p| p.value).collect();
    // Keep at least 50 common anchors even in the highest scanned dimension.
    let max_auto_delay = ((xs.len() - 50) / cfg.max_embedding).max(1);
    let curve = lag_diagnostics(&xs, cfg.max_delay.min(max_auto_delay), cfg.mi_bins);
    let (delay, delay_selection) = cfg.delay.map_or_else(
        || select_delay(&curve),
        |d| (d, "explicit_user_value".into()),
    );
    if cfg.max_embedding * delay + 50 >= xs.len() {
        return Err("Delay is too large for the FNN scan; reduce --delay or --max-embedding, or provide more data".into());
    }
    let fnn = false_nearest_neighbors(&xs, delay, cfg);
    let candidate = fnn
        .iter()
        .find(|p| {
            p.dimension >= 2
                && p.anchors_with_neighbors >= 50
                && p.false_neighbor_fraction
                    .is_some_and(|v| v <= cfg.fnn_fraction_threshold)
        })
        .map(|p| p.dimension);
    let best_observed = fnn
        .iter()
        .filter(|p| p.dimension >= 2 && p.anchors_with_neighbors >= 50)
        .filter_map(|p| p.false_neighbor_fraction.map(|fraction| (p.dimension, fraction)))
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(dimension, _)| dimension);
    let (dimension, dimension_selection) = if let Some(m) = cfg.embedding {
        (m, "explicit_user_value")
    } else if let Some(m) = candidate {
        (m, "first_fnn_candidate_at_or_below_threshold")
    } else if let Some(m) = best_observed {
        (m, "minimum_observed_fnn_fraction_threshold_not_reached")
    } else {
        (3, "exploratory_3d_fallback_fnn_unavailable")
    };
    let states = delay_vectors(&series, dimension, delay)?;
    let exclusion = cfg.theiler.max((dimension - 1) * delay);
    let latest = states.last().unwrap();
    let mut neighbors: Vec<Neighbor> = states
        .iter()
        .enumerate()
        .filter(|(_, s)| {
            latest
                .source_observation_index
                .abs_diff(s.source_observation_index)
                > exclusion
        })
        .map(|(index, s)| Neighbor {
            state_index: index,
            date: s.date.clone(),
            euclidean_distance: s
                .coordinates
                .iter()
                .zip(&latest.coordinates)
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f64>()
                .sqrt(),
        })
        .collect();
    neighbors.sort_by(|a, b| {
        a.euclidean_distance
            .total_cmp(&b.euclidean_distance)
            .then(a.state_index.cmp(&b.state_index))
    });
    neighbors.truncate(10);
    let description = match cfg.detrend {
        Detrend::TrailingLinear => format!("100 * (ln adjusted close - endpoint of an OLS log-price trend over the trailing {} observations, including the current close)", cfg.trend_window),
        Detrend::GlobalLinear => "100 * (ln adjusted close - one OLS linear trend fitted over the complete selected history); retrospective descriptive transformation".into(),
        Detrend::LogReturns => "100 * (ln adjusted close at t - ln adjusted close at t-1)".into(),
    };
    let mut notes = vec![
        "Delay-coordinate representation of the selected transformed price series; no claim that a deterministic market attractor or its true state dimension has been recovered.".into(),
        "Takens-style guarantees require assumptions about an underlying deterministic smooth system and its observation function that are not established for these financial data.".into(),
        "Detrending and differencing change the observable and can introduce or remove temporal structure. A visually organized trajectory alone is not evidence of chaos.".into(),
        "Delay and dimension heuristics are estimated over this entire as-of snapshot. They are descriptive and must be re-estimated on each historical prefix before use in a forecast backtest.".into(),
        "Embedding window is (m-1)*delay observations. No universal requirement relating it to an orbital period is assumed. Histogram MI, FNN thresholds and sample size affect the candidates.".into(),
        "Distances and coordinates use every selected dimension. A 3D chart of higher-dimensional states is a projection; crossings in that projection need not be crossings in full delay space.".into(),
    ];
    if cfg.detrend == Detrend::GlobalLinear {
        notes.insert(0, "GLOBAL TREND: earlier residuals change when later prices are added. Use trailing-linear for a causal scalar transformation.".into());
    }
    if candidate.is_none() {
        notes.insert(0, "No FNN candidate reached the configured threshold. The selected dimension is exploratory and is not an estimated physical state dimension.".into());
    }
    if std_dev(&xs) <= 1e-10 {
        notes.insert(
            0,
            "Near-constant transformed series: geometry and parameter diagnostics are degenerate."
                .into(),
        );
    }
    let lyapunov_by_dimension =
        crate::lyapunov::estimates_by_dimension(&xs, cfg.max_embedding, delay, cfg.theiler);
    Ok(Reconstruction {
        schema_version: 1,
        ticker: ticker.into(),
        as_of_close: bars.last().unwrap().date.to_string(),
        price_observations: bars.len(),
        config: cfg.clone(),
        scalar_description: description,
        scalar_units: "log-percentage points (100 times a log-price residual or log return)".into(),
        selected_delay: delay,
        delay_selection,
        selected_embedding_dimension: dimension,
        fnn_candidate_dimension: candidate,
        dimension_selection: dimension_selection.into(),
        embedding_span_observations: (dimension - 1) * delay,
        latest_neighbor_temporal_exclusion: exclusion,
        lag_diagnostics: curve,
        false_nearest_neighbors: fnn,
        series,
        states,
        latest_neighbors: neighbors,
        lyapunov_by_dimension,
        notes,
    })
}
