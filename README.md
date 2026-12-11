# Ticker Chaos

A Rust command-line research app for estimating a ticker's **next daily return range**, and evaluating how much historical evidence supports that forecast. Run it at the latest close or at any historical observation date.

The app separates a nonlinear analog forecast, its nominal coverage level, its empirical historical performance, and chaos-related diagnostics. It does not claim an exact percentage of certainty that this particular future market move is predictable.

## Run

From this directory, the supplied Windows executable accepts:

```powershell
.\bin\chaos-ticker.exe analyze --ticker AAPL --input AAPL.csv --out report.json --timeline timeline.csv
```

Or build with stable Rust 1.88 or later:

```powershell
cargo run --release -- analyze --ticker AAPL --input AAPL.csv --out report.json --timeline timeline.csv
```

Analyze only information through a particular completed close:

```powershell
.\bin\chaos-ticker.exe analyze --ticker AAPL --input AAPL.csv --as-of 2024-06-28 --out historical-report.json
```

The date must be present in the input. All observations after that date are excluded. An unresolved forecast outcome is never used for calibration or evaluation.

This version reads **local CSV history**. It does not download prices or connect to a brokerage. Supply completed daily sessions for a single ticker:

```csv
Date,Adj Close
2024-01-02,184.532
2024-01-03,183.151
```

`Adj Close`, `adjusted_close` and `Adj_Close` are accepted. Dates are `YYYY-MM-DD`; extra columns are allowed. A `Ticker` or `Symbol` column, if supplied, must match `--ticker`. Without it, the ticker is a label and the app cannot verify the company's identity. Rows can arrive in either date order; duplicate dates, invalid prices and missing adjusted prices are rejected. Plain `Close` requires `--allow-unadjusted` and is flagged in the report.

Adjusted prices generally incorporate splits/dividends, so the default target is an **adjusted total-return-style change**, not an unadjusted exchange closing-price change. Verify your provider's adjustment convention; a different convention changes what the target means.

Default settings need 505 prices for the first raw forecast, 565 for the first calibrated forecast, and at least 665 before the first 100 validated forecasts are available. These are minimums for one-observation horizons; similar-state evidence can require more. Several years of daily data are useful. `analyze --help` lists all settings.

## Explore without real prices

The supplied `examples/noise.csv` and `examples/structured.csv` are explicitly synthetic. To analyze them:

```powershell
.\bin\chaos-ticker.exe analyze --ticker SYNTHETIC_NOISE --input examples/noise.csv --out noise-report.json
.\bin\chaos-ticker.exe analyze --ticker SYNTHETIC_STRUCTURED --input examples/structured.csv --out structured-report.json
```

Generate different examples:

```powershell
.\bin\chaos-ticker.exe demo --kind noise --rows 1800 --output another-noise.csv --seed 123
.\bin\chaos-ticker.exe demo --kind structured --rows 1800 --output another-structured.csv
```

The noise example has independent Gaussian log returns. The structured example is a noisy periodic control that should be forecastable; **it is not a chaotic market simulation**. Weekday dates do not model exchange holidays. Demo results validate software behavior, not investment value.

## Forecast and calibration

At a completed close `t`, using only observations through `t`:

1. Compute log returns and a trailing 504-return training window.
2. Reconstruct the current state from the last three returns, with delay one. Find 30 nearby historical states by Euclidean distance scaled by that window's return standard deviation.
3. Apply a temporal exclusion of at least ten observations, and keep analog state/target spans disjoint. Every analog outcome must already have occurred. Use the analog forward-return distribution for a median and central quantile interval.
4. Construct a baseline interval from unconditional recent returns over the same horizon.
5. Calibrate each model separately using its own previous walk-forward interval errors. Take `max(lower - realized, realized - upper, 0)`, then widen the current interval by the finite-sample quantile at rank `ceil((n+1) * coverage)`. Use up to 250 resolved forecasts, with a default minimum of 60. This expansion-only rolling conformal-style procedure can overcover.
6. Evaluate calibrated intervals against their subsequently realized outcomes. Positive interval-score skill means the nonlinear model improved on the baseline after accounting for both width and missed outcomes. A narrow, inaccurate interval is penalized.

Every historical forecast is created once using its own available prefix of the data. There is no random train/test split, future normalization, or retrospective refitting of old predictions.

## Evidence near the requested point

The report contains recent evidence and a subset representing similar conditions. The subset uses fixed rules: order-three permutation entropy within 0.05 of the current value and volatility within 0.5 to 2 times the current value. These are research defaults, not established universal market regimes.

The evaluation considers up to 750 matured calibrated forecasts. For multi-observation horizons, outcomes are thinned to avoid overlapping target periods. Circular moving-block bootstrapping estimates approximate 95% historical uncertainty bounds for interval-score skill and observed coverage. Default block length is 10; conclusions should be checked for sensitivity to block length and changing regimes. After similar-state filtering, blocks are adjacent selected observations, not necessarily consecutive trading dates.

The current state is flagged as unfamiliar if its normalized analog distance exceeds the historical 99th percentile, once enough previous forecasts exist.

`historical_range_skill_detected` requires all of:

- At least 100 validated forecasts in similar conditions.
- A positive lower 95% bootstrap bound on interval-score skill.
- Observed coverage no more than five percentage points below nominal, and its lower historical bootstrap bound no more than ten points below nominal.
- A current calibrated interval narrower than the calibrated baseline.
- A current state that does not trigger the distance flag.

These are **heuristics for provisional historical evidence**. They are not a formal test of market chaos, pointwise coverage, or future profitability. Other statuses explain warmup, insufficient evidence, unfamiliar states, or lack of demonstrated range skill. A calibrated forecast range can be displayed even when skill is not demonstrated; inspect the status and evidence together.

## Chaos diagnostics

- **Permutation entropy:** normalized Shannon entropy of the six order-three ordinal patterns. Lower values indicate more concentrated ordinal structure. Ties are reported because flat or discretized data can bias this metric.
- **Shuffled-order comparison:** 99 shuffles of the current return window, with a lower-tail rank statistic `(1 + count(shuffled_entropy <= observed_entropy)) / 100`. This tests an exchangeable-order null. Shuffling destroys volatility clustering; rejection cannot distinguish chaos from a structured stochastic process.
- **Rosenstein-style divergence:** mean log separation of temporally separated nearest-neighbor trajectories, fitted over fixed lags 1 through 5. The report exposes the curve, pair count, slope and fit R-squared. A positive fixed-lag slope also occurs in noisy data. The app does not convert it to an alleged probability of predictability or guaranteed Lyapunov horizon.

The analog forecast uses phase-space reconstruction; entropy helps select similar historical conditions. The divergence diagnostic does **not** control the coverage calculation. Establishing that these chaos-related components add value needs further ablations against conventional forecasts, stochastic nulls and an untouched validation period.

## Reading the output

An **illustrative, invented** forecast range of `-1.2% .. +1.5%` at nominal 80% coverage means the model is issuing an interval at that chosen target level. It does not mean an 80% guarantee for tomorrow. For instance, earlier similar forecasts might have achieved only 74% coverage; the report exposes that discrepancy and the sample size.

`report.json` includes the as-of date, exact settings, a noncryptographic fingerprint of the used price data, current intervals, empirical evidence, bootstrap bounds and diagnostics. All displayed returns are simple percentage changes, converted from the model's log-return units. Interval scores remain labeled in log-return units.

`timeline.csv` contains the raw and calibrated ranges at each historical forecast date, the baseline, entropy, volatility, calibration count, and realized returns once their targets have matured. Final pending outcomes are blank. Use a new filename or `--force` to replace existing outputs. Input and output paths must differ.

## Limits affecting interpretation

- Returns are dependent and markets change. Rolling calibration has no distribution-free coverage guarantee here. Historical bootstrap bounds do not become a probability of success for this exact future observation.
- A current interval can be wide even if some structure exists. An unpredictable direction and a reasonably predictable volatility level are different properties.
- Modern historical files can contain revisions and adjustment information unavailable at the original date. Causal code cannot turn a revised dataset into a point-in-time feed.
- The horizon counts **input observations**, not calendar days. The app does not verify an exchange calendar or fill missing sessions. The default assumes completed consecutive daily observations, and its result is available after the final close.
- This prototype evaluates forecast quality, not a trading strategy, execution costs or stock valuation. Those need separate validation before translating forecasts into investment decisions.
- Repeatedly choosing parameters, tickers or historical dates after seeing their results can overfit this evaluation. Freeze choices before a separate final validation. There is no claim of market predictive skill from the synthetic tests.

## Reconstruct the state space of detrended prices

The `reconstruct` command implements scalar delay coordinates:

`s(t) = [x(t), x(t-tau), ..., x(t-(m-1)*tau)]`.

From the project directory, reconstruct the supplied AAPL history:

```powershell
.\bin\chaos-ticker.exe reconstruct --ticker AAPL --input AAPL.csv --out output\aapl-state-space.html --force
```

From inside `bin`, use parent-relative paths:

```powershell
.\chaos-ticker.exe reconstruct --ticker AAPL --input ..\AAPL.csv --out ..\output\aapl-state-space.html --force
```

Open the generated HTML file in a browser. It includes a rotatable state-space projection, a two-coordinate projection, price/trend and transformed-series plots, a mutual-information/autocorrelation scan, and a false-nearest-neighbor (FNN) scan. The latest state is highlighted, along with nearby eligible historical states. Select which coordinates to plot, drag the time slider, or display the entire trajectory. Plotly.js and all data are embedded for offline use.

The **Lyapunov estimate is displayed on this same page**, in the top summary and
the "Largest Lyapunov estimate" section. That section includes the historical
divergence curve, primary fit range, R-squared, rolling window, neighbor count,
and a table of alternative fitted ranges. It uses the same default numerical
settings as the `lyapunov` command and remains explicitly provisional.

Use **Reconstruction dimension m** to choose 2 through the configured maximum
(8 by default). This rebuilds full delay vectors from the embedded scalar and
updates full-dimensional distances, neighbor selection, and the matching
Lyapunov estimate. A reconstruction with more than three coordinates is shown
as a selectable three-coordinate projection, with its dimension stated in the
chart title. The page can export the current full-dimensional vectors as CSV.
The original companion CSV/JSON retain the initial CLI-selected embedding;
use `--embedding` to persist another dimension in those files.

An initial value of three does not mean the market was found to have three
hidden variables. When the FNN scan does not reach its threshold, the app uses
the tested dimension with the lowest observed false-neighbor fraction as a
working estimate and labels the threshold miss. If the scan cannot be computed,
it falls back to an explicitly exploratory three-dimensional display.
Changing the dimension is a manual sensitivity check, not validation of an
attractor. Lyapunov calculations that lack enough data for a selected dimension
are shown as unavailable, without substituting a coefficient from another m.

Four companion files share the output stem:

- `aapl-state-space.html`: interactive plots.
- `aapl-state-space.json`: configuration, parameter candidates, notes, scalar history and all state vectors.
- `aapl-state-space.csv`: full-dimensional state vectors with anchor dates and original observation indices.
- `aapl-state-space-series.csv`: adjusted prices, log prices, removed trends and transformed scalar values.

### Detrending choices

The default `--detrend trailing-linear --trend-window 63` subtracts the endpoint of a linear OLS fit over the trailing 63 **log prices**, including the current close. The scalar is `100 * (ln(P_t) - trailing_fitted_log_price_t)`, measured in log-percentage points. The first 62 prices are warmup. Earlier residuals are unchanged when later prices are appended.

Other modes are `--detrend log-returns` (100 times first differences of log price) and `--detrend global-linear` (subtract one OLS trend fitted over the complete selected history). The global fit is explicitly retrospective; its earlier residuals change when later prices are added.

Detrending is a transformation of the observation, not a way to guarantee stationarity or recover the original physical system. Filters can create or remove apparent temporal structure. Examine alternative trend windows and transformations before interpreting geometry.

### Choosing the delay and dimension

Without explicit settings, delay selection uses the first local minimum of equal-width histogram average mutual information over lags up to 60 observations. If there is no local minimum, the fallback is the first autocorrelation crossing below `1/e`, then the minimum MI within the search range. Search limits are reduced for short histories. The report records which rule selected the lag. The first MI minimum can be sensitive to histogram bins and noise; it is a candidate, not an optimality guarantee.

FNN scans dimensions 1 through 8 by default, comparing a neighbor's separation in `m` and `m+1` coordinates. Relative and absolute thresholds default to 10 and 2, respectively. All scanned dimensions use the same common anchor range; up to 1,000 uniformly spaced reference anchors are compared with all eligible neighbors. Temporal exclusion is at least the configured Theiler interval and the coordinate span being compared.

The first dimension of at least two with an FNN fraction at or below 5% and at least 50 usable anchors is recorded as a threshold candidate. If none qualifies, the app uses the tested dimension with the lowest false-neighbor fraction (at least 50 usable anchors) as a working estimate and clearly reports that the threshold was not reached. The report fixes its reconstruction to that dimension; coordinate selectors only choose axes to display. This finite-scan minimum is not equivalent to a threshold-passing FNN dimension and does not establish a deterministic attractor or the market's true physical state dimension.

Override the candidates, or reconstruct a historical snapshot:

```powershell
.\bin\chaos-ticker.exe reconstruct --ticker AAPL --input AAPL.csv --delay 10 --embedding 4 --trend-window 63 --out output\aapl-manual-state.html
.\bin\chaos-ticker.exe reconstruct --ticker AAPL --input AAPL.csv --as-of 2024-06-28 --out output\aapl-2024-state.html
```

Use `reconstruct --help` for all thresholds and search limits. The embedding window is exactly `(m-1)*tau` observations. Its suitable size depends on the data and purpose; no universal orbital-period condition is imposed.

### Interpretation and historical use

The reconstruction command is separate from the forecast engine. It does not silently substitute detrended prices into the existing return-forecast model. Its parameters are estimated using the whole selected **as-of snapshot**. The report's time slider filters the display; it does not refit those parameters for earlier dates. Before using these states in a forecast backtest, rerun parameter estimation on each available historical prefix.

A plotted trajectory is a delay-coordinate representation of the selected observable. A guarantee that it is diffeomorphic to an original attractor requires assumptions about deterministic smooth dynamics and the observation function that have not been established for these prices. In addition, a three-coordinate view of an `m>3` reconstruction is a projection. Distances use all `m` coordinates, and projected crossings do not establish crossings in the full state space.

Parameter references: [TISEAN embedding parameters](https://www.pks.mpg.de/tisean/Tisean_3.0.1/docs/chaospaper/node7.html), [mutual information](https://www.pks.mpg.de/tisean/Tisean_3.0.1/docs/chaospaper/node8.html), [false nearest neighbors](https://www.pks.mpg.de/tisean/Tisean_3.0.1/docs/chaospaper/node9.html).

## Estimate a Lyapunov-style divergence slope

Use the JSON generated by `reconstruct` so the calculation uses exactly that
detrended scalar, delay and embedding dimension:

```powershell
.\bin\chaos-ticker.exe lyapunov --reconstruction output\aapl-state-space.json --out output\aapl-lyapunov.json --force
```

The default calculation uses the last 504 transformed observations, follows
temporally separated nearest-neighbor pairs for lags 0 through 20, and fits a
straight line to their mean natural-log separation over lags 1 through 5.
Neighbors are chosen in the full selected embedding. The effective temporal
exclusion is at least the embedding span plus the evolution horizon. Only pairs
usable at every lag are included, and all their evolutions end by the snapshot's
last completed close.

The slope has units **per input observation** (per completed trading observation
for daily price files). It is a historical rolling-window estimate, not an
instantaneous exponent at the last state. `--window`, `--max-steps`, `--fit-start`,
`--fit-end` and `--theiler` are configurable. The JSON also includes alternative
fit ranges and selected changes in window, dimension and delay; its companion
CSV contains the complete divergence curve. These variations measure sensitivity,
not a statistical confidence interval.

This command reports a **provisional divergence slope**, even when positive and
well fitted. A credible largest Lyapunov exponent requires an exponential scaling
region and stability over appropriate embedding and neighborhood settings. Noise,
filters, unresolved embedding dimensions and saturation can produce misleading
positive slopes. No forecast certainty or guaranteed prediction horizon is
calculated. See [TISEAN's discussion of the maximal exponent](https://www.pks.mpg.de/tisean/Tisean_3.0.1/docs/chaospaper/node27.html).

## Develop and verify

```powershell
cargo fmt --all -- --check
cargo test --locked --all-targets
cargo clippy --locked --all-targets -- -D warnings
cargo build --locked --release
```

Modules: `data` validates price input; `math` implements intervals and calibration; `diagnostics` computes nonlinear summaries; `engine` performs causal walk-forward forecasting and evidence evaluation; `main` provides the CLI. Tests include future-data leakage, delayed multi-day outcomes, input errors, warmup/flat data, a known chaotic logistic-map diagnostic, independent noise and a predictable periodic control.

Method references:

- [Bandt and Pompe: Permutation Entropy (2002)](https://pubmed.ncbi.nlm.nih.gov/12005759/)
- [Rosenstein, Collins and De Luca: Lyapunov exponents from small data sets (1993)](https://delucafoundation.org/download/bibliography/cjd/056.pdf)
- [Gneiting, Balabdaoui and Raftery: Probabilistic forecasts, calibration and sharpness (2007)](https://academic.oup.com/jrsssb/article/69/2/243/7109375)
- [CFA Institute: Backtesting and Simulation](https://www.cfainstitute.org/insights/professional-learning/refresher-readings/2026/backtesting-and-simulation)
