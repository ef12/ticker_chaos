use chaos_ticker::{
    Config, analyze, data,
    lyapunov::{self, LyapunovConfig, Snapshot},
    reconstruction::{self, ReconstructionConfig},
    reconstruction_view,
};
use chrono::NaiveDate;
use clap::{Parser, Subcommand, ValueEnum};
use std::{
    fs::{File, OpenOptions},
    path::{Path, PathBuf},
    process::ExitCode,
};

#[derive(Parser)]
#[command(
    version,
    about = "Explore delay-coordinate state spaces and research calibrated return ranges."
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Estimate historical Lyapunov-style separation slopes from a reconstruction JSON.
    Lyapunov {
        #[arg(long)]
        reconstruction: PathBuf,
        #[arg(long, default_value = "lyapunov.json")]
        out: PathBuf,
        #[arg(long)]
        force: bool,
        #[command(flatten)]
        config: LyapunovConfig,
    },
    /// Reconstruct and plot the state space of detrended log prices (or log returns).
    Reconstruct {
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        ticker: String,
        #[arg(long)]
        as_of: Option<NaiveDate>,
        /// Self-contained HTML report; companion JSON and CSV files use the same stem.
        #[arg(long, default_value = "state-space.html")]
        out: PathBuf,
        /// Optional nearest-neighbor forecast JSON to plot after the observed series.
        #[arg(long)]
        forecast: Option<PathBuf>,
        #[arg(long)]
        allow_unadjusted: bool,
        #[arg(long)]
        force: bool,
        #[command(flatten)]
        config: ReconstructionConfig,
    },
    /// Analyze one ticker's completed daily price history from a CSV file.
    Analyze {
        #[arg(long)]
        input: PathBuf,
        /// Ticker label; checked against a Ticker/Symbol CSV column when present.
        #[arg(long)]
        ticker: String,
        /// Use observations through this close only; date must exist in the file.
        #[arg(long)]
        as_of: Option<NaiveDate>,
        #[arg(long, default_value = "report.json")]
        out: PathBuf,
        #[arg(long)]
        timeline: Option<PathBuf>,
        /// Permit Close when adjusted prices are unavailable; splits can distort results.
        #[arg(long)]
        allow_unadjusted: bool,
        /// Permit replacing existing output files.
        #[arg(long)]
        force: bool,
        #[command(flatten)]
        config: Config,
    },
    /// Generate explicitly synthetic data to explore behavior, never a real ticker.
    Demo {
        #[arg(long)]
        output: PathBuf,
        #[arg(long, value_enum, default_value_t = DemoKind::Noise)]
        kind: DemoKind,
        #[arg(long, default_value_t = 1800)]
        rows: usize,
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
}

#[derive(Clone, Copy, ValueEnum)]
enum DemoKind {
    Noise,
    Structured,
}

fn same_path(a: &Path, b: &Path) -> bool {
    fn resolved(p: &Path) -> PathBuf {
        if let Ok(path) = p.canonicalize() {
            return path;
        }
        let absolute = if p.is_absolute() {
            p.to_owned()
        } else {
            std::env::current_dir().unwrap().join(p)
        };
        absolute
            .parent()
            .and_then(|p| p.canonicalize().ok())
            .map(|p| p.join(absolute.file_name().unwrap_or_default()))
            .unwrap_or(absolute)
    }
    let a = resolved(a);
    let b = resolved(b);
    if cfg!(windows) {
        a.to_string_lossy()
            .eq_ignore_ascii_case(&b.to_string_lossy())
    } else {
        a == b
    }
}

fn output_file(path: &Path, force: bool) -> Result<File, String> {
    OpenOptions::new()
        .write(true)
        .create_new(!force)
        .create(force)
        .truncate(force)
        .open(path)
        .map_err(|e| {
            format!(
                "Cannot create {}: {e}; use --force to replace existing outputs",
                path.display()
            )
        })
}

fn read_input(
    input: &Path,
    as_of: Option<NaiveDate>,
    allow_unadjusted: bool,
    ticker: &str,
) -> Result<data::PriceData, String> {
    let file = File::open(input).map_err(|error| {
        format!(
            "Cannot open input {}: {error}. Relative paths start in {}.",
            input.display(),
            std::env::current_dir()
                .map(|p| p.display().to_string())
                .unwrap_or_default()
        )
    })?;
    data::read_prices(file, as_of, allow_unadjusted, ticker)
}

fn run() -> Result<(), String> {
    match Cli::parse().command {
        Command::Lyapunov {
            reconstruction,
            out,
            force,
            config,
        } => {
            if !out
                .extension()
                .is_some_and(|s| s.eq_ignore_ascii_case("json"))
            {
                return Err("Lyapunov --out must name a .json file".into());
            }
            let curve_path = out.with_extension("csv");
            for path in [&out, &curve_path] {
                if same_path(&reconstruction, path) {
                    return Err("Reconstruction input and output paths must differ".into());
                }
                if path.exists() && !force {
                    return Err(format!(
                        "{} already exists; choose a different name or use --force",
                        path.display()
                    ));
                }
            }
            let snapshot: Snapshot =
                serde_json::from_reader(File::open(&reconstruction).map_err(|e| {
                    format!(
                        "Cannot open reconstruction {}: {e}",
                        reconstruction.display()
                    )
                })?)
                .map_err(|e| format!("Invalid reconstruction JSON: {e}"))?;
            let report = lyapunov::analyze_snapshot(&snapshot, &config)?;
            let json = serde_json::to_vec_pretty(&report).map_err(|e| e.to_string())?;
            use std::io::Write;
            output_file(&out, force)?
                .write_all(&json)
                .map_err(|e| e.to_string())?;
            let mut writer = csv::Writer::from_writer(output_file(&curve_path, force)?);
            for point in &report.estimate.divergence_curve {
                writer.serialize(point).map_err(|e| e.to_string())?;
            }
            writer.flush().map_err(|e| e.to_string())?;
            let e = &report.estimate;
            println!(
                "{} | as of completed close {}",
                report.ticker, report.as_of_close
            );
            println!(
                "Provisional Lyapunov-style slope: {:+.6} per observation",
                e.primary_fit.slope_per_observation
            );
            println!(
                "Fit lags {}..{} | R-squared {:?} | {} neighbor pairs",
                e.primary_fit.start_lag,
                e.primary_fit.end_lag,
                e.primary_fit.r_squared,
                e.neighbor_pairs
            );
            println!(
                "Window: {}..{} | {} scalar observations | m={} | delay={}",
                report.rolling_window_start,
                report.as_of_close,
                e.transformed_observations,
                e.embedding_dimension,
                e.delay_observations
            );
            println!(
                "This is a historical divergence diagnostic, not an instantaneous exponent or a forecast certainty."
            );
            println!("Report: {}", out.display());
            println!("Divergence curve: {}", curve_path.display());
        }
        Command::Reconstruct {
            input,
            ticker,
            as_of,
            out,
            forecast,
            allow_unadjusted,
            force,
            config,
        } => {
            if !out
                .extension()
                .is_some_and(|s| s.eq_ignore_ascii_case("html"))
            {
                return Err("--out must name an .html file".into());
            }
            let json_path = out.with_extension("json");
            let states_path = out.with_extension("csv");
            let series_path = out.with_file_name(format!(
                "{}-series.csv",
                out.file_stem().unwrap().to_string_lossy()
            ));
            let paths = [&out, &json_path, &states_path, &series_path];
            for (i, path) in paths.iter().enumerate() {
                if same_path(&input, path) || paths[..i].iter().any(|other| same_path(path, other))
                {
                    return Err("Input and reconstruction output paths must all differ".into());
                }
                if path.exists() && !force {
                    return Err(format!(
                        "{} already exists; choose another output name or use --force",
                        path.display()
                    ));
                }
            }
            let prices = read_input(&input, as_of, allow_unadjusted, &ticker)?;
            let forecast_value = if let Some(path) = &forecast {
                let value: serde_json::Value = serde_json::from_reader(File::open(path).map_err(|e| {
                    format!("Cannot open forecast {}: {e}", path.display())
                })?).map_err(|e| format!("Invalid forecast JSON: {e}"))?;
                let forecast_ticker = value.get("ticker").and_then(serde_json::Value::as_str);
                let forecast_date = value.get("as_of_close").and_then(serde_json::Value::as_str);
                if forecast_ticker != Some(ticker.as_str())
                    || forecast_date != Some(prices.bars.last().unwrap().date.to_string().as_str())
                {
                    return Err("Forecast ticker and as_of_close must match the reconstruction input".into());
                }
                Some(value)
            } else {
                None
            };
            let mut model = reconstruction::reconstruct(&prices.bars, &ticker, &config)?;
            if prices.used_unadjusted_close {
                model.notes.insert(0, "UNADJUSTED closes used: splits and dividends can create spurious geometric structure.".into());
            }
            if prices.synthetic {
                model.notes.insert(
                    0,
                    "SYNTHETIC INPUT: this reconstruction is not evidence about a real market."
                        .into(),
                );
            }
            let html = reconstruction_view::render(&model, forecast_value.as_ref())?;
            let json = serde_json::to_vec_pretty(&model).map_err(|e| e.to_string())?;
            use std::io::Write;
            output_file(&out, force)?
                .write_all(html.as_bytes())
                .map_err(|e| e.to_string())?;
            output_file(&json_path, force)?
                .write_all(&json)
                .map_err(|e| e.to_string())?;
            let mut states_csv = csv::Writer::from_writer(output_file(&states_path, force)?);
            let mut header = vec!["date".to_string(), "source_observation_index".to_string()];
            header.extend((0..model.selected_embedding_dimension).map(|k| {
                if k == 0 {
                    "x_t".into()
                } else {
                    format!("x_t_minus_{}_observations", k * model.selected_delay)
                }
            }));
            states_csv
                .write_record(&header)
                .map_err(|e| e.to_string())?;
            for state in &model.states {
                let mut row = vec![
                    state.date.clone(),
                    state.source_observation_index.to_string(),
                ];
                row.extend(state.coordinates.iter().map(f64::to_string));
                states_csv.write_record(row).map_err(|e| e.to_string())?;
            }
            states_csv.flush().map_err(|e| e.to_string())?;
            let mut series_csv = csv::Writer::from_writer(output_file(&series_path, force)?);
            for point in &model.series {
                series_csv.serialize(point).map_err(|e| e.to_string())?;
            }
            series_csv.flush().map_err(|e| e.to_string())?;
            println!(
                "{} | snapshot after close {}",
                model.ticker, model.as_of_close
            );
            println!("Scalar: {}", model.scalar_description);
            println!(
                "Delay: {} observations ({})",
                model.selected_delay, model.delay_selection
            );
            println!(
                "Dimension: {} ({})",
                model.selected_embedding_dimension, model.dimension_selection
            );
            println!(
                "Embedding span: {} observations | {} states",
                model.embedding_span_observations,
                model.states.len()
            );
            println!(
                "Delay coordinates are a descriptive reconstruction, not proof of a recovered market attractor."
            );
            println!("Interactive report: {}", out.display());
            println!("Parameters and data: {}", json_path.display());
            println!("State vectors: {}", states_path.display());
            println!("Transformed series: {}", series_path.display());
        }
        Command::Demo {
            output,
            kind,
            rows,
            seed,
        } => {
            if output.exists() {
                return Err("Demo output already exists; choose a new filename".into());
            }
            data::write_demo(&output, rows, matches!(kind, DemoKind::Structured), seed)?;
            println!(
                "Created SYNTHETIC data: {}. This is not a US stock history.",
                output.display()
            );
        }
        Command::Analyze {
            input,
            ticker,
            as_of,
            out,
            timeline,
            allow_unadjusted,
            force,
            config,
        } => {
            if same_path(&input, &out)
                || timeline
                    .as_ref()
                    .is_some_and(|t| same_path(t, &input) || same_path(t, &out))
            {
                return Err("Input, report and timeline must be different files".into());
            }
            for path in std::iter::once(&out).chain(timeline.iter()) {
                if path.exists() && !force {
                    return Err(format!(
                        "{} already exists; choose another path or use --force",
                        path.display()
                    ));
                }
            }
            let prices = read_input(&input, as_of, allow_unadjusted, &ticker)?;
            let mut analysis = analyze(&prices.bars, &ticker, &config)?;
            if prices.used_unadjusted_close {
                analysis.report.limitations.insert(0, "UNADJUSTED close prices used. Splits and dividends can distort returns and diagnostics.".into());
            }
            if prices.synthetic {
                analysis.report.limitations.insert(0, "SYNTHETIC INPUT: results demonstrate software behavior, not investment evidence.".into());
            }
            let json = serde_json::to_vec_pretty(&analysis.report).map_err(|e| e.to_string())?;
            let mut report_file = output_file(&out, force)?;
            use std::io::Write;
            report_file.write_all(&json).map_err(|e| e.to_string())?;
            if let Some(path) = timeline {
                let mut writer = csv::Writer::from_writer(output_file(&path, force)?);
                for row in &analysis.timeline {
                    writer.serialize(row).map_err(|e| e.to_string())?;
                }
                writer.flush().map_err(|e| e.to_string())?;
                println!("Timeline: {}", path.display());
            }
            let report = &analysis.report;
            if prices.synthetic {
                println!("SYNTHETIC INPUT — not investment evidence");
            }
            println!(
                "{} | after close {} | next {} observation(s)",
                report.ticker, report.as_of_close, config.horizon
            );
            println!("Status: {}", report.predictability_status);
            if let Some(range) = &report.forecast.calibrated_range {
                println!(
                    "Nominal {:.0}% return range: {:+.3}% to {:+.3}%",
                    config.coverage * 100.0,
                    range.lower_percent,
                    range.upper_percent
                );
            } else {
                println!(
                    "Calibrated range unavailable: insufficient calibration or usable analogs."
                );
            }
            if let Some(range) = &report.forecast.calibrated_baseline_range {
                println!(
                    "Recent-return baseline: {:+.3}% to {:+.3}%",
                    range.lower_percent, range.upper_percent
                );
            }
            let evidence = &report.similar_conditions_evidence;
            if let Some(coverage) = evidence.observed_coverage {
                println!(
                    "Earlier forecasts in similar conditions: {} | observed coverage {:.1}%",
                    evidence.observations,
                    coverage * 100.0
                );
            }
            println!("Nominal coverage is not certainty for this individual forecast.");
            println!("Report: {}", out.display());
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("Error: {error}");
            ExitCode::FAILURE
        }
    }
}
