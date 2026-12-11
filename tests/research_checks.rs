use chaos_ticker::{
    Config, analyze,
    data::{Bar, read_prices},
    diagnostics,
    math::{self, Interval, Rng},
};
use chrono::{Days, NaiveDate};

fn bars_from_returns(returns: &[f64]) -> Vec<Bar> {
    let start = NaiveDate::from_ymd_opt(2010, 1, 1).unwrap();
    let mut bars = vec![Bar {
        date: start,
        adjusted_close: 100.0,
    }];
    let mut price = 100.0;
    for (i, r) in returns.iter().enumerate() {
        price *= r.exp();
        bars.push(Bar {
            date: start + Days::new((i + 1) as u64),
            adjusted_close: price,
        });
    }
    bars
}

fn config() -> Config {
    Config {
        window: 252,
        neighbors: 24,
        min_calibration: 40,
        calibration_window: 150,
        evaluation_window: 500,
        bootstrap_replicates: 100,
        ..Config::default()
    }
}

#[test]
fn interval_score_penalizes_narrow_missed_forecasts() {
    let narrow = Interval {
        lower: -0.01,
        upper: 0.01,
    };
    let wide = Interval {
        lower: -0.03,
        upper: 0.03,
    };
    assert!((narrow.score(0.02, 0.8) - 0.12).abs() < 1e-12);
    assert!(narrow.score(0.02, 0.8) > wide.score(0.02, 0.8));
    assert!(narrow.score(0.0, 0.8) < wide.score(0.0, 0.8));
    assert!((math::correction(&[0.0, 1.0, 2.0, 3.0], 0.8, 4).unwrap() - 3.0).abs() < 1e-12);
    assert!(math::correction(&[0.0; 10], 0.99, 10).is_none());
}

#[test]
fn entropy_separates_monotone_control_from_noise_and_reports_ties() {
    let ordered: Vec<f64> = (0..1000).map(|i| i as f64).collect();
    let mut rng = Rng(1234);
    let noise: Vec<f64> = (0..1000).map(|_| rng.normal()).collect();
    assert!(diagnostics::permutation_entropy(&ordered).0.abs() < 1e-12);
    assert!(diagnostics::permutation_entropy(&noise).0 > 0.98);
    assert_eq!(diagnostics::permutation_entropy(&[0.0; 20]).1, 1.0);
}

#[test]
fn divergence_recovers_logistic_map_order_of_magnitude() {
    let mut x = 0.1837485;
    let mut xs = Vec::new();
    for i in 0..1800 {
        x = 4.0 * x * (1.0 - x);
        if i >= 300 {
            xs.push(x);
        }
    }
    let d = diagnostics::divergence(&xs, 3, 1, 20).unwrap();
    assert!(
        (0.45..0.85).contains(&d.slope_per_observation),
        "{}",
        d.slope_per_observation
    );
    assert!(d.linear_fit_r_squared > 0.9);
    assert!(diagnostics::divergence(&[0.0; 100], 3, 1, 10).is_none());
}

#[test]
fn appending_future_prices_cannot_change_a_historical_forecast() {
    let mut rng = Rng(33);
    let returns: Vec<f64> = (0..1000).map(|_| 0.01 * rng.normal()).collect();
    let bars = bars_from_returns(&returns);
    let cutoff = 750;
    let full = analyze(&bars, "TEST", &config()).unwrap();
    let past = analyze(&bars[..=cutoff], "TEST", &config()).unwrap();
    let then = full
        .timeline
        .iter()
        .find(|f| f.as_of_close == bars[cutoff].date.to_string())
        .unwrap();
    let historical = past.timeline.last().unwrap();
    assert_eq!(
        then.calibrated_lower_percent,
        historical.calibrated_lower_percent
    );
    assert_eq!(
        then.calibrated_upper_percent,
        historical.calibrated_upper_percent
    );
    assert_eq!(
        then.baseline_lower_percent,
        historical.baseline_lower_percent
    );
    assert_eq!(
        then.calibration_observations,
        historical.calibration_observations
    );
    assert!(historical.realized_return_percent.is_none());
    let cutoff_date = bars[cutoff].date;
    let mut csv = String::from("Date,Adj Close\n");
    for (i, b) in bars.iter().enumerate() {
        csv.push_str(&format!(
            "{},{}\n",
            b.date,
            if i <= cutoff {
                b.adjusted_close.to_string()
            } else {
                "NaN".into()
            }
        ));
    }
    let parsed = read_prices(csv.as_bytes(), Some(cutoff_date), false, "TEST").unwrap();
    let rerun = analyze(&parsed.bars, "TEST", &config()).unwrap();
    assert_eq!(
        serde_json::to_string(&past.report).unwrap(),
        serde_json::to_string(&rerun.report).unwrap()
    );
}

#[test]
fn multi_day_targets_are_not_used_before_their_target_close() {
    let mut rng = Rng(9);
    let bars = bars_from_returns(&(0..900).map(|_| 0.01 * rng.normal()).collect::<Vec<_>>());
    let cfg = Config {
        horizon: 5,
        ..config()
    };
    let a = analyze(&bars, "TEST", &cfg).unwrap();
    let first_calibrated = a
        .timeline
        .iter()
        .position(|f| f.calibrated_lower_percent.is_some())
        .unwrap();
    assert!(first_calibrated >= cfg.min_calibration + cfg.horizon - 1);
    assert!(
        a.timeline
            .iter()
            .rev()
            .take(5)
            .all(|f| f.realized_return_percent.is_none())
    );
    let past = analyze(&bars[..=700], "TEST", &cfg).unwrap();
    let historical = a
        .timeline
        .iter()
        .find(|f| f.as_of_close == bars[700].date.to_string())
        .unwrap();
    assert_eq!(
        past.timeline.last().unwrap().calibrated_upper_percent,
        historical.calibrated_upper_percent
    );
}

#[test]
fn no_evidence_is_reported_during_warmup_or_on_flat_data() {
    let mut rng = Rng(77);
    let bars = bars_from_returns(&(0..270).map(|_| 0.01 * rng.normal()).collect::<Vec<_>>());
    let a = analyze(&bars, "TEST", &config()).unwrap();
    assert_eq!(a.report.predictability_status, "calibration_warmup");
    assert!(a.report.forecast.calibrated_range.is_none());
    assert_eq!(a.report.recent_evidence.observations, 0);
    let flat = analyze(&bars_from_returns(&[0.0; 500]), "TEST", &config()).unwrap();
    assert_eq!(
        flat.report.predictability_status,
        "insufficient_variation_or_analogs"
    );
    assert!(flat.report.diagnostics.divergence.is_none());
    let json = serde_json::to_string(&flat.report).unwrap();
    assert!(!json.contains("NaN"));
}

#[test]
fn predictable_control_has_narrower_useful_intervals() {
    let mut rng = Rng(8);
    let returns: Vec<f64> = (0..1700)
        .map(|i| 0.012 * (std::f64::consts::TAU * i as f64 / 23.0).sin() + 0.0005 * rng.normal())
        .collect();
    let a = analyze(&bars_from_returns(&returns), "SYNTHETIC", &config()).unwrap();
    let e = &a.report.similar_conditions_evidence;
    assert!(e.interval_score_skill.unwrap() > 0.5);
    assert!(e.observed_coverage.unwrap() >= 0.7);
    assert_eq!(
        a.report.predictability_status,
        "historical_range_skill_detected"
    );
}

#[test]
fn iid_control_does_not_demonstrate_range_skill() {
    let mut rng = Rng(42);
    let returns: Vec<f64> = (0..1800).map(|_| 0.012 * rng.normal()).collect();
    let a = analyze(&bars_from_returns(&returns), "SYNTHETIC", &config()).unwrap();
    assert_ne!(
        a.report.predictability_status,
        "historical_range_skill_detected"
    );
    let coverage = a.report.recent_evidence.observed_coverage.unwrap();
    assert!((0.70..0.90).contains(&coverage), "coverage {coverage}");
}

#[test]
fn input_validation_handles_adjustment_dates_and_ticker_identity() {
    assert!(
        read_prices(
            "Date,Close\n2020-01-01,10\n".as_bytes(),
            None,
            false,
            "AAPL"
        )
        .is_err()
    );
    assert!(
        read_prices("Date,Close\n2020-01-01,10\n".as_bytes(), None, true, "AAPL")
            .unwrap()
            .used_unadjusted_close
    );
    assert!(
        read_prices(
            "Date,Adj Close\n2020-01-01,0\n".as_bytes(),
            None,
            false,
            "AAPL"
        )
        .is_err()
    );
    assert!(
        read_prices(
            "Date,Adj Close\n2020-01-01,NaN\n".as_bytes(),
            None,
            false,
            "AAPL"
        )
        .is_err()
    );
    assert!(
        read_prices(
            "Date,Adj Close\n2020-01-01,10\n2020-01-01,11\n".as_bytes(),
            None,
            false,
            "AAPL"
        )
        .is_err()
    );
    assert!(
        read_prices(
            "Date,Adj Close,Ticker\n2020-01-01,10,MSFT\n".as_bytes(),
            None,
            false,
            "AAPL"
        )
        .is_err()
    );
    assert!(
        read_prices(
            "Date,Adj Close\n2020-01-01,10\n".as_bytes(),
            Some(NaiveDate::from_ymd_opt(2020, 1, 2).unwrap()),
            false,
            "AAPL"
        )
        .is_err()
    );
}

#[test]
fn invalid_configuration_is_rejected_before_computation() {
    let invalid = Config {
        horizon: 0,
        ..config()
    };
    assert!(invalid.validate().is_err());
    let invalid = Config {
        coverage: f64::NAN,
        ..config()
    };
    assert!(invalid.validate().is_err());
    let invalid = Config {
        embedding: usize::MAX,
        ..config()
    };
    assert!(invalid.validate().is_err());
}
