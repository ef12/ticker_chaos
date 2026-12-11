use chaos_ticker::lyapunov::{self, LyapunovConfig};

#[test]
fn rosenstein_estimate_recovers_known_logistic_map_exponent() {
    let mut x = 0.1837485;
    let mut xs = Vec::new();
    for i in 0..2200 {
        x = 4.0 * x * (1.0 - x);
        if i >= 300 {
            xs.push(x);
        }
    }
    let cfg = LyapunovConfig {
        window: 1500,
        ..LyapunovConfig::default()
    };
    let result = lyapunov::estimate(&xs, 3, 1, &cfg).unwrap();
    assert!((result.primary_fit.slope_per_observation - 2f64.ln()).abs() < 0.15);
    assert!(result.primary_fit.r_squared.unwrap() > 0.95);
    assert_eq!(result.divergence_curve[0].mean_log_growth_from_initial, 0.0);
}

#[test]
fn known_exponential_contraction_has_correct_negative_rate_and_units() {
    let xs: Vec<f64> = (0..600).map(|t| 0.99f64.powi(t)).collect();
    let result = lyapunov::estimate(&xs, 3, 1, &LyapunovConfig::default()).unwrap();
    assert!((result.primary_fit.slope_per_observation - 0.99f64.ln()).abs() < 1e-12);
    assert!(result.primary_fit.r_squared.unwrap() > 0.999999);
    assert!(
        result
            .alternative_fit_ranges
            .iter()
            .all(|f| (f.slope_per_observation - 0.99f64.ln()).abs() < 1e-12)
    );
}

#[test]
fn scaling_and_unused_older_history_do_not_change_trailing_slope() {
    let xs: Vec<f64> = (0..700).map(|t| 0.99f64.powi(t)).collect();
    let cfg = LyapunovConfig::default();
    let a = lyapunov::estimate(&xs, 3, 1, &cfg).unwrap();
    let mut changed: Vec<f64> = xs.iter().map(|x| x * 7.0).collect();
    for x in &mut changed[..100] {
        *x += 1000.0;
    }
    let b = lyapunov::estimate(&changed, 3, 1, &cfg).unwrap();
    assert!(
        (a.primary_fit.slope_per_observation - b.primary_fit.slope_per_observation).abs() < 1e-12
    );
}

#[test]
fn invalid_or_degenerate_inputs_are_rejected() {
    assert!(lyapunov::estimate(&[0.0; 600], 3, 1, &LyapunovConfig::default()).is_err());
    assert!(lyapunov::estimate(&[1.0; 600], 0, 1, &LyapunovConfig::default()).is_err());
    assert!(
        LyapunovConfig {
            fit_start: 10,
            fit_end: 5,
            ..LyapunovConfig::default()
        }
        .validate()
        .is_err()
    );
    assert!(
        LyapunovConfig {
            fit_end: 100,
            ..LyapunovConfig::default()
        }
        .validate()
        .is_err()
    );
}

#[test]
fn report_panels_preserve_the_known_rate_in_each_selected_dimension() {
    let xs: Vec<f64> = (0..700).map(|t| 0.99f64.powi(t)).collect();
    let panels = lyapunov::estimates_by_dimension(&xs, 6, 1, 10);
    assert_eq!(panels.len(), 5);
    for (m, panel) in (2..=6).zip(panels) {
        assert_eq!(panel.embedding_dimension, m);
        let estimate = panel.estimate.unwrap();
        assert_eq!(estimate.embedding_dimension, m);
        assert!((estimate.primary_fit.slope_per_observation - 0.99f64.ln()).abs() < 1e-12);
        assert!(panel.unavailable_reason.is_none());
    }
}

#[test]
fn unsupported_higher_dimensions_are_unavailable_without_borrowing_a_coefficient() {
    let xs: Vec<f64> = (0..700).map(|t| 0.99f64.powi(t)).collect();
    let panels = lyapunov::estimates_by_dimension(&xs, 8, 60, 10);
    assert!(panels[0].estimate.is_some());
    let high = panels.last().unwrap();
    assert_eq!(high.embedding_dimension, 8);
    assert!(high.estimate.is_none());
    assert!(
        high.unavailable_reason
            .as_ref()
            .unwrap()
            .contains("Window too short")
    );
}
