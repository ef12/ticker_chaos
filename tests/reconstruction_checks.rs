use chaos_ticker::{
    data::Bar,
    math::Rng,
    reconstruction::{self, Detrend, ReconstructionConfig, ScalarPoint},
};
use chrono::{Days, NaiveDate};

fn bars(count: usize) -> Vec<Bar> {
    let date = NaiveDate::from_ymd_opt(2020, 1, 1).unwrap();
    (0..count)
        .map(|i| Bar {
            date: date + Days::new(i as u64),
            adjusted_close: (4.0 + 0.001 * i as f64 + 0.02 * (i as f64 * 0.2).sin()).exp(),
        })
        .collect()
}

fn config() -> ReconstructionConfig {
    ReconstructionConfig {
        trend_window: 31,
        delay: Some(5),
        embedding: Some(3),
        max_embedding: 5,
        max_delay: 30,
        diagnostic_samples: 100,
        ..ReconstructionConfig::default()
    }
}

#[test]
fn trailing_and_global_linear_remove_an_exponential_price_trend() {
    let mut prices = bars(300);
    for (i, b) in prices.iter_mut().enumerate() {
        b.adjusted_close = (4.0 + 0.003 * i as f64).exp();
    }
    for method in [Detrend::TrailingLinear, Detrend::GlobalLinear] {
        let cfg = ReconstructionConfig {
            detrend: method,
            ..config()
        };
        let scalar = reconstruction::detrended_series(&prices, &cfg).unwrap();
        assert!(scalar.iter().all(|p| p.value.abs() < 1e-10));
    }
    let cfg = ReconstructionConfig {
        detrend: Detrend::LogReturns,
        ..config()
    };
    let scalar = reconstruction::detrended_series(&prices, &cfg).unwrap();
    assert!(scalar.iter().all(|p| (p.value - 0.3).abs() < 1e-10));
}

#[test]
fn trailing_detrending_and_fixed_delay_states_do_not_use_future_prices() {
    let mut prices = bars(650);
    let past = reconstruction::reconstruct(&prices[..450], "TEST", &config()).unwrap();
    for (i, p) in prices.iter_mut().enumerate().skip(450) {
        p.adjusted_close *= (0.01 * (i - 450) as f64).exp();
    }
    let all = reconstruction::reconstruct(&prices, "TEST", &config()).unwrap();
    for (a, b) in past.series.iter().zip(&all.series) {
        assert_eq!(a.value, b.value);
    }
    for (a, b) in past.states.iter().zip(&all.states) {
        assert_eq!(a.coordinates, b.coordinates);
        assert_eq!(a.date, b.date);
    }
    assert!(
        past.latest_neighbors
            .iter()
            .all(|n| n.state_index < past.states.len() - 1)
    );
}

#[test]
fn global_fit_is_explicitly_retrospective() {
    let cfg = ReconstructionConfig {
        detrend: Detrend::GlobalLinear,
        ..config()
    };
    let prices = bars(500);
    let before = reconstruction::detrended_series(&prices[..250], &cfg).unwrap();
    let after = reconstruction::detrended_series(&prices, &cfg).unwrap();
    assert!((before[0].value - after[0].value).abs() > 1e-5);
    let model = reconstruction::reconstruct(&prices, "TEST", &cfg).unwrap();
    assert!(model.notes.iter().any(|n| n.starts_with("GLOBAL TREND")));
}

#[test]
fn quarter_period_delay_unfolds_a_sine_wave_into_a_circle() {
    let series: Vec<ScalarPoint> = (0..160)
        .map(|i| ScalarPoint {
            date: i.to_string(),
            source_observation_index: i,
            adjusted_close: 1.0,
            log_price: 0.0,
            trend_log_price: None,
            value: (std::f64::consts::TAU * i as f64 / 32.0).sin(),
        })
        .collect();
    let states = reconstruction::delay_vectors(&series, 2, 8).unwrap();
    assert_eq!(states.len(), 152);
    assert_eq!(states[0].date, "8");
    for s in &states {
        assert!((s.coordinates.iter().map(|x| x * x).sum::<f64>() - 1.0).abs() < 1e-12);
    }
}

#[test]
fn mutual_information_has_known_binary_entropy_and_low_iid_lag_dependence() {
    let mut rng = Rng(44);
    let noise: Vec<f64> = (0..4000)
        .map(|_| if rng.uniform() < 0.5 { 0.0 } else { 1.0 })
        .collect();
    let curve = reconstruction::lag_diagnostics(&noise, 10, 4);
    assert!((curve[0].mutual_information_nats - 2f64.ln()).abs() < 0.002);
    assert!(curve[1..].iter().all(|p| p.mutual_information_nats < 0.01));
    assert!((curve[0].autocorrelation.unwrap() - 1.0).abs() < 1e-12);
}

#[test]
fn false_neighbors_reduce_for_a_resolved_periodic_control() {
    let xs: Vec<f64> = (0..800)
        // Avoid exact repeated phases: identical recurrences can make 1D FNN
        // artificially small even though the continuous orbit needs two coordinates.
        .map(|i| (std::f64::consts::TAU * i as f64 / (12.0 * std::f64::consts::PI)).sin())
        .collect();
    let scan = reconstruction::false_nearest_neighbors(&xs, 8, &config());
    // The absolute 1D fraction depends on finite sampling and recurring phases;
    // the known geometric control should resolve further in two coordinates.
    assert!(
        scan[0].false_neighbor_fraction.unwrap() > scan[1].false_neighbor_fraction.unwrap(),
        "{scan:?}"
    );
    assert!(scan[1].false_neighbor_fraction.unwrap() < 0.05);
    assert!(scan.iter().all(|p| p.anchors_with_neighbors == 100));
}

#[test]
fn flat_transformed_history_has_no_dimension_claim_or_nonfinite_values() {
    let mut prices = bars(300);
    for p in &mut prices {
        p.adjusted_close = 100.0;
    }
    let cfg = ReconstructionConfig {
        embedding: None,
        delay: None,
        ..config()
    };
    let model = reconstruction::reconstruct(&prices, "TEST", &cfg).unwrap();
    assert!(model.fnn_candidate_dimension.is_none());
    assert_eq!(model.selected_delay, 1);
    assert!(model.notes.iter().any(|n| n.contains("degenerate")));
    assert!(!serde_json::to_string(&model).unwrap().contains("NaN"));
}

#[test]
fn reconstruction_rejects_bad_parameters_and_short_history() {
    assert!(
        ReconstructionConfig {
            delay: Some(0),
            ..config()
        }
        .validate()
        .is_err()
    );
    assert!(
        ReconstructionConfig {
            embedding: Some(usize::MAX),
            ..config()
        }
        .validate()
        .is_err()
    );
    assert!(
        ReconstructionConfig {
            fnn_relative_threshold: f64::NAN,
            ..config()
        }
        .validate()
        .is_err()
    );
    assert!(reconstruction::reconstruct(&bars(70), "TEST", &config()).is_err());
    assert!(
        reconstruction::reconstruct(
            &bars(150),
            "TEST",
            &ReconstructionConfig {
                delay: Some(100),
                ..config()
            }
        )
        .is_err()
    );
}
