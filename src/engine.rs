use crate::{
    data::Bar,
    diagnostics,
    math::{self, Interval, PercentRange, Rng},
};
use serde::Serialize;

#[derive(clap::Args, Clone, Debug, Serialize)]
pub struct Config {
    /// Number of historical return observations used by each forecast.
    #[arg(long, default_value_t = 504)]
    pub window: usize,
    #[arg(long, default_value_t = 30)]
    pub neighbors: usize,
    #[arg(long, default_value_t = 3)]
    pub embedding: usize,
    #[arg(long, default_value_t = 1)]
    pub delay: usize,
    /// Minimum temporal exclusion between current and historical states.
    #[arg(long, default_value_t = 10)]
    pub theiler: usize,
    /// Forecast horizon in input observations; default is the next daily close.
    #[arg(long, default_value_t = 1)]
    pub horizon: usize,
    /// Nominal central prediction interval coverage, not pointwise certainty.
    #[arg(long, default_value_t = 0.8)]
    pub coverage: f64,
    #[arg(long, default_value_t = 250)]
    pub calibration_window: usize,
    #[arg(long, default_value_t = 60)]
    pub min_calibration: usize,
    #[arg(long, default_value_t = 750)]
    pub evaluation_window: usize,
    #[arg(long, default_value_t = 100)]
    pub min_evidence: usize,
    #[arg(long, default_value_t = 300)]
    pub bootstrap_replicates: usize,
    /// Circular moving-block length for historical evidence uncertainty.
    #[arg(long, default_value_t = 10)]
    pub block_length: usize,
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            window: 504,
            neighbors: 30,
            embedding: 3,
            delay: 1,
            theiler: 10,
            horizon: 1,
            coverage: 0.8,
            calibration_window: 250,
            min_calibration: 60,
            evaluation_window: 750,
            min_evidence: 100,
            bootstrap_replicates: 300,
            block_length: 10,
            seed: 42,
        }
    }
}

impl Config {
    pub fn validate(&self) -> Result<(), String> {
        if !(100..=5000).contains(&self.window) {
            return Err("--window must be 100..5000".into());
        }
        if !(2..=8).contains(&self.embedding) || !(1..=60).contains(&self.delay) {
            return Err("Embedding must be 2..8 and delay 1..60".into());
        }
        if !(1..=20).contains(&self.horizon) {
            return Err("--horizon must be 1..20".into());
        }
        let span = (self.embedding - 1) * self.delay;
        if self.theiler > self.window / 3 || span + self.horizon + self.theiler + 30 >= self.window
        {
            return Err(
                "Embedding, horizon or Theiler exclusion is too large for the window".into(),
            );
        }
        if !(10..=self.window / 4).contains(&self.neighbors) {
            return Err("--neighbors must be 10..window/4".into());
        }
        if !self.coverage.is_finite() || !(0.5..=0.99).contains(&self.coverage) {
            return Err("--coverage must be 0.5..0.99".into());
        }
        if self.min_calibration < 10
            || self.calibration_window < self.min_calibration
            || self.calibration_window > 10000
        {
            return Err("Calibration window must be >= min-calibration >= 10, and <= 10000".into());
        }
        if ((self.min_calibration + 1) as f64 * self.coverage).ceil() as usize
            > self.min_calibration
        {
            return Err("Increase --min-calibration for this coverage level".into());
        }
        if self.min_evidence < 20
            || self.evaluation_window < self.min_evidence
            || self.evaluation_window > 10000
        {
            return Err("Evaluation window must be >= min-evidence >= 20, and <= 10000".into());
        }
        if !(100..=5000).contains(&self.bootstrap_replicates)
            || !(1..=100).contains(&self.block_length)
        {
            return Err("Bootstrap replicates must be 100..5000 and block length 1..100".into());
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
struct Forecast {
    anchor: usize,
    raw: Option<Interval>,
    raw_baseline: Option<Interval>,
    calibrated: Option<Interval>,
    baseline: Option<Interval>,
    median: Option<f64>,
    entropy: f64,
    volatility: f64,
    distance: Option<f64>,
    analogs: usize,
    calibration_count: usize,
    realized: Option<f64>,
}

#[derive(Debug, Serialize)]
pub struct ConfidenceBounds {
    pub lower: f64,
    pub upper: f64,
}

#[derive(Debug, Serialize)]
pub struct Evidence {
    pub observations: usize,
    pub observed_coverage: Option<f64>,
    pub coverage_bootstrap_95pct: Option<ConfidenceBounds>,
    pub baseline_observed_coverage: Option<f64>,
    pub mean_interval_score_log_return: Option<f64>,
    pub baseline_mean_interval_score_log_return: Option<f64>,
    /// 1 - model interval score / baseline interval score; positive is better.
    pub interval_score_skill: Option<f64>,
    pub skill_bootstrap_95pct: Option<ConfidenceBounds>,
    pub effective_block_length: usize,
}

#[derive(Debug, Serialize)]
pub struct ForecastSummary {
    pub raw_analog_range: Option<PercentRange>,
    pub calibrated_range: Option<PercentRange>,
    pub calibrated_baseline_range: Option<PercentRange>,
    pub analog_median_return_percent: Option<f64>,
    pub analog_count: usize,
    pub mean_analog_distance_in_window_std_units: Option<f64>,
    pub calibration_observations: usize,
}

#[derive(Debug, Serialize)]
pub struct Report {
    pub schema_version: u32,
    pub ticker: String,
    pub as_of_close: String,
    pub observations_used: usize,
    pub price_data_fnv1a64: String,
    pub config: Config,
    pub predictability_status: String,
    pub forecast: ForecastSummary,
    pub recent_evidence: Evidence,
    pub similar_conditions_evidence: Evidence,
    pub diagnostics: diagnostics::Diagnostics,
    pub limitations: Vec<String>,
}

#[derive(Debug, Serialize)]
pub struct TimelineRow {
    pub as_of_close: String,
    pub realized_target_date: Option<String>,
    pub raw_lower_percent: Option<f64>,
    pub raw_upper_percent: Option<f64>,
    pub calibrated_lower_percent: Option<f64>,
    pub calibrated_upper_percent: Option<f64>,
    pub baseline_lower_percent: Option<f64>,
    pub baseline_upper_percent: Option<f64>,
    pub realized_return_percent: Option<f64>,
    pub permutation_entropy: f64,
    pub daily_log_return_std_dev: f64,
    pub calibration_observations: usize,
}

pub struct Analysis {
    pub report: Report,
    pub timeline: Vec<TimelineRow>,
}

fn raw_forecast(
    returns: &[f64],
    t: usize,
    cfg: &Config,
) -> Option<(Interval, Interval, f64, f64, usize)> {
    let start = t - cfg.window;
    let sigma = math::std_dev(&returns[start..t]);
    if sigma < 1e-12 {
        return None;
    }
    let span = (cfg.embedding - 1) * cfg.delay;
    let gap = cfg.theiler.max(span + cfg.horizon);
    let upper = t - gap;
    // A state anchored at price j ends with returns[j-1]; its outcome ends by t.
    let mut candidates: Vec<(usize, f64)> = (start + span + 1..=upper)
        .map(|j| {
            (
                j,
                diagnostics::state_distance(returns, t - 1, j - 1, cfg.embedding, cfg.delay)
                    / sigma,
            )
        })
        .collect();
    candidates.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
    let mut chosen: Vec<(usize, f64)> = Vec::new();
    for candidate in candidates {
        // Avoid overlapping analog embeddings and target intervals.
        if chosen
            .iter()
            .all(|&(j, _)| j.abs_diff(candidate.0) >= span + cfg.horizon)
        {
            chosen.push(candidate);
            if chosen.len() == cfg.neighbors {
                break;
            }
        }
    }
    if chosen.len() < cfg.neighbors {
        return None;
    }
    let outcomes: Vec<f64> = chosen
        .iter()
        .map(|&(j, _)| returns[j..j + cfg.horizon].iter().sum())
        .collect();
    let unconditional: Vec<f64> = (start..=t - cfg.horizon)
        .step_by(cfg.horizon)
        .map(|j| returns[j..j + cfg.horizon].iter().sum())
        .collect();
    Some((
        Interval::from_samples(&outcomes, cfg.coverage),
        Interval::from_samples(&unconditional, cfg.coverage),
        math::quantile(&outcomes, 0.5),
        chosen.iter().map(|x| x.1).sum::<f64>() / chosen.len() as f64,
        chosen.len(),
    ))
}

fn evidence(forecasts: &[&Forecast], cfg: &Config, salt: u64) -> Evidence {
    let rows: Vec<[f64; 4]> = forecasts
        .iter()
        .map(|f| {
            let y = f.realized.unwrap();
            let interval = f.calibrated.unwrap();
            let baseline = f.baseline.unwrap();
            [
                interval.score(y, cfg.coverage),
                baseline.score(y, cfg.coverage),
                if interval.contains(y) { 1.0 } else { 0.0 },
                if baseline.contains(y) { 1.0 } else { 0.0 },
            ]
        })
        .collect();
    let n = rows.len();
    let mut result = Evidence {
        observations: n,
        observed_coverage: None,
        coverage_bootstrap_95pct: None,
        baseline_observed_coverage: None,
        mean_interval_score_log_return: None,
        baseline_mean_interval_score_log_return: None,
        interval_score_skill: None,
        skill_bootstrap_95pct: None,
        effective_block_length: cfg.block_length.min((n / 4).max(1)),
    };
    if n == 0 {
        return result;
    }
    let sums = rows.iter().fold([0.0; 4], |mut acc, row| {
        for i in 0..4 {
            acc[i] += row[i];
        }
        acc
    });
    result.observed_coverage = Some(sums[2] / n as f64);
    result.baseline_observed_coverage = Some(sums[3] / n as f64);
    result.mean_interval_score_log_return = Some(sums[0] / n as f64);
    result.baseline_mean_interval_score_log_return = Some(sums[1] / n as f64);
    if sums[1] > 1e-12 {
        result.interval_score_skill = Some(1.0 - sums[0] / sums[1]);
    }
    if n < 20 {
        return result;
    }
    let mut rng = Rng(cfg.seed ^ salt);
    let mut skills = Vec::new();
    let mut coverages = Vec::new();
    for _ in 0..cfg.bootstrap_replicates {
        let mut sums = [0.0; 3];
        let mut drawn = 0;
        while drawn < n {
            let start = rng.index(n);
            for offset in 0..result.effective_block_length.min(n - drawn) {
                let row = rows[(start + offset) % n];
                for i in 0..3 {
                    sums[i] += row[i];
                }
                drawn += 1;
            }
        }
        if sums[1] > 1e-12 {
            skills.push(1.0 - sums[0] / sums[1]);
        }
        coverages.push(sums[2] / n as f64);
    }
    result.coverage_bootstrap_95pct = Some(ConfidenceBounds {
        lower: math::quantile(&coverages, 0.025),
        upper: math::quantile(&coverages, 0.975),
    });
    if skills.len() == cfg.bootstrap_replicates {
        result.skill_bootstrap_95pct = Some(ConfidenceBounds {
            lower: math::quantile(&skills, 0.025),
            upper: math::quantile(&skills, 0.975),
        });
    }
    result
}

pub fn analyze(bars: &[Bar], ticker: &str, cfg: &Config) -> Result<Analysis, String> {
    cfg.validate()?;
    if bars.len() <= cfg.window {
        return Err(format!(
            "Need at least {} daily prices to issue the first forecast; more are needed for calibration and validation",
            cfg.window + 1
        ));
    }
    if ticker.trim().is_empty() {
        return Err("Ticker label cannot be empty".into());
    }
    if bars
        .iter()
        .any(|b| !b.adjusted_close.is_finite() || b.adjusted_close <= 0.0)
        || bars.windows(2).any(|w| w[0].date >= w[1].date)
    {
        return Err("Bars must have strictly increasing dates and finite positive prices".into());
    }
    let log_prices: Vec<f64> = bars.iter().map(|b| b.adjusted_close.ln()).collect();
    let min = log_prices.iter().copied().fold(f64::INFINITY, f64::min);
    let max = log_prices.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if max - min > 100.0 {
        return Err("Implausibly extreme price scale; check prices and units".into());
    }
    let returns: Vec<f64> = log_prices.windows(2).map(|w| w[1] - w[0]).collect();
    let mut forecasts: Vec<Forecast> = Vec::new();
    for t in cfg.window..bars.len() {
        // Outcomes enter calibration/evaluation only after their target close exists.
        for f in forecasts.iter_mut().rev().take(cfg.horizon) {
            if f.anchor + cfg.horizon == t {
                f.realized = Some(log_prices[t] - log_prices[f.anchor]);
            }
        }
        let window = &returns[t - cfg.window..t];
        let (entropy, _) = diagnostics::permutation_entropy(window);
        let mut forecast = Forecast {
            anchor: t,
            raw: None,
            raw_baseline: None,
            calibrated: None,
            baseline: None,
            median: None,
            entropy,
            volatility: math::std_dev(window),
            distance: None,
            analogs: 0,
            calibration_count: 0,
            realized: None,
        };
        if let Some((raw, baseline, median, distance, count)) = raw_forecast(&returns[..t], t, cfg)
        {
            let past: Vec<&Forecast> = forecasts
                .iter()
                .rev()
                .filter(|f| f.realized.is_some() && f.raw.is_some())
                .take(cfg.calibration_window)
                .collect();
            let scores: Vec<f64> = past
                .iter()
                .map(|f| f.raw.unwrap().nonconformity(f.realized.unwrap()))
                .collect();
            let baseline_scores: Vec<f64> = past
                .iter()
                .map(|f| f.raw_baseline.unwrap().nonconformity(f.realized.unwrap()))
                .collect();
            forecast.raw = Some(raw);
            forecast.raw_baseline = Some(baseline);
            forecast.median = Some(median);
            forecast.distance = Some(distance);
            forecast.analogs = count;
            forecast.calibration_count = past.len();
            forecast.calibrated =
                math::correction(&scores, cfg.coverage, cfg.min_calibration).map(|q| raw.widen(q));
            forecast.baseline =
                math::correction(&baseline_scores, cfg.coverage, cfg.min_calibration)
                    .map(|q| baseline.widen(q));
        }
        forecasts.push(forecast);
    }
    let latest = forecasts.last().unwrap();
    // Thin multi-observation targets before scoring so target periods do not overlap.
    let mut eligible: Vec<&Forecast> = forecasts
        .iter()
        .filter(|f| {
            f.realized.is_some()
                && f.calibrated.is_some()
                && f.baseline.is_some()
                && (f.anchor - cfg.window).is_multiple_of(cfg.horizon)
        })
        .collect();
    if eligible.len() > cfg.evaluation_window {
        eligible.drain(..eligible.len() - cfg.evaluation_window);
    }
    // Fixed rules, chosen without outcomes. This is a local historical analogy, not a
    // statistically guaranteed conditional probability for the current market state.
    let local: Vec<&Forecast> = eligible
        .iter()
        .copied()
        .filter(|f| {
            (f.entropy - latest.entropy).abs() <= 0.05
                && latest.volatility > 1e-12
                && (0.5..=2.0).contains(&(f.volatility / latest.volatility))
        })
        .collect();
    let recent = evidence(&eligible, cfg, 0x1234);
    let similar = evidence(&local, cfg, 0x5678);
    let previous_distances: Vec<f64> = eligible.iter().filter_map(|f| f.distance).collect();
    let distant = previous_distances.len() >= cfg.min_evidence
        && latest
            .distance
            .is_some_and(|d| d > math::quantile(&previous_distances, 0.99));
    let status = if latest.raw.is_none() {
        "insufficient_variation_or_analogs"
    } else if latest.calibrated.is_none() {
        "calibration_warmup"
    } else if similar.observations < cfg.min_evidence {
        "insufficient_evidence"
    } else if distant {
        "unfamiliar_current_state"
    } else if similar
        .skill_bootstrap_95pct
        .as_ref()
        .is_some_and(|ci| ci.lower > 0.0)
        && similar
            .observed_coverage
            .is_some_and(|c| c >= cfg.coverage - 0.05)
        && similar
            .coverage_bootstrap_95pct
            .as_ref()
            .is_some_and(|ci| ci.lower >= cfg.coverage - 0.10)
        && latest
            .calibrated
            .zip(latest.baseline)
            .is_some_and(|(m, b)| m.upper - m.lower < b.upper - b.lower)
    {
        "historical_range_skill_detected"
    } else {
        "no_demonstrated_range_skill"
    };
    let mut fingerprint = 0xcbf29ce484222325u64;
    for b in bars {
        for byte in b
            .date
            .to_string()
            .bytes()
            .chain(b.adjusted_close.to_bits().to_le_bytes())
        {
            fingerprint = (fingerprint ^ byte as u64).wrapping_mul(0x100000001b3);
        }
    }
    let report = Report {
        schema_version: 1, ticker: ticker.into(), as_of_close: bars.last().unwrap().date.to_string(), observations_used: bars.len(),
        price_data_fnv1a64: format!("{fingerprint:016x}"), config: cfg.clone(), predictability_status: status.into(),
        forecast: ForecastSummary { raw_analog_range: latest.raw.map(Interval::percent), calibrated_range: latest.calibrated.map(Interval::percent),
            calibrated_baseline_range: latest.baseline.map(Interval::percent), analog_median_return_percent: latest.median.map(|m| m.exp_m1() * 100.0),
            analog_count: latest.analogs, mean_analog_distance_in_window_std_units: latest.distance, calibration_observations: latest.calibration_count },
        recent_evidence: recent, similar_conditions_evidence: similar,
        diagnostics: diagnostics::latest(&returns[returns.len() - cfg.window..], cfg.embedding, cfg.delay, cfg.theiler, cfg.seed),
        limitations: vec![
            "Nominal interval coverage is not certainty at this exact point in time. Rolling calibration has no guaranteed coverage for dependent, changing market returns.".into(),
            "Historical skill is provisional; trying many parameters or dates can overfit this evaluation. Reserve a separate period for final validation.".into(),
            "Similar conditions use fixed entropy-distance <= 0.05 and volatility-ratio 0.5..2 filters. Bootstrap bounds describe historical sampling uncertainty, not future coverage.".into(),
            "Forecasts use only closes through the selected date. Historical data revisions and adjustment vintages are not modeled; an as-of run is not proof of a point-in-time data feed.".into(),
            "Horizon counts input observations. Supply consecutive completed daily sessions; missing sessions and US exchange holidays are not inferred.".into(),
        ],
    };
    let timeline = forecasts
        .iter()
        .map(|f| {
            let raw = f.raw.map(Interval::percent);
            let calibrated = f.calibrated.map(Interval::percent);
            let baseline = f.baseline.map(Interval::percent);
            TimelineRow {
                as_of_close: bars[f.anchor].date.to_string(),
                realized_target_date: f
                    .realized
                    .map(|_| bars[f.anchor + cfg.horizon].date.to_string()),
                raw_lower_percent: raw.map(|r| r.lower_percent),
                raw_upper_percent: raw.map(|r| r.upper_percent),
                calibrated_lower_percent: calibrated.map(|r| r.lower_percent),
                calibrated_upper_percent: calibrated.map(|r| r.upper_percent),
                baseline_lower_percent: baseline.map(|r| r.lower_percent),
                baseline_upper_percent: baseline.map(|r| r.upper_percent),
                realized_return_percent: f.realized.map(|y| y.exp_m1() * 100.0),
                permutation_entropy: f.entropy,
                daily_log_return_std_dev: f.volatility,
                calibration_observations: f.calibration_count,
            }
        })
        .collect();
    Ok(Analysis { report, timeline })
}
