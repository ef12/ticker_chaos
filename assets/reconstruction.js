/* Offline report controller. `model` is safely embedded by the Rust renderer. */
const $ = id => document.getElementById(id);
const text = (id, value) => { $(id).textContent = value; };
const series = model.series;
const tau = model.selected_delay;
let dims = model.selected_embedding_dimension;
let states = model.states;
let last = states.length - 1;
let exclusion = Math.max(model.config.theiler, (dims - 1) * tau);
const coordLabel = k => k === 0 ? 'x(t)' : `x(t − ${k * tau})`;
const signed = (value, places = 6) => `${value >= 0 ? '+' : ''}${value.toFixed(places)}`;
const plotConfig = { responsive: true, displaylogo: false, toImageButtonOptions: { format: 'png', scale: 2 } };
const base = { paper_bgcolor: '#fff', plot_bgcolor: '#fff', font: { family: 'system-ui, Segoe UI, sans-serif', color: '#263b53', size: 12 }, margin: { l: 55, r: 25, t: 20, b: 45 }, hovermode: 'closest' };
const axis = title => ({ title: { text: title }, gridcolor: '#e4ebf3', zerolinecolor: '#c7d3e2', automargin: true });
const colorscale = [[0, '#1d6f9e'], [0.55, '#56a9a8'], [1, '#eaa148']];

function vectorsForDimension(m) {
    const span = (m - 1) * tau;
    return series.slice(span).map((point, index) => ({
        date: point.date, source_observation_index: point.source_observation_index,
        coordinates: Array.from({ length: m }, (_, k) => series[index + span - k * tau].value)
    }));
}

function updateDimensionLabels() {
    text('dimension', dims);
    text('span', `${(dims - 1) * tau} obs`);
    text('count', states.length.toLocaleString());
    const threshold = (model.config.fnn_fraction_threshold * 100).toFixed(0);
    if (model.fnn_candidate_dimension === null && model.dimension_selection === 'minimum_observed_fnn_fraction_threshold_not_reached') {
        const selected = model.false_nearest_neighbors.find(p => p.dimension === dims);
        text('selection', `FNN did not reach its ${threshold}% threshold. It selected m=${dims}, the lowest observed false-neighbor fraction in the tested range (${(selected.false_neighbor_fraction * 100).toFixed(1)}%). This is a working embedding estimate, not the true number of market variables.`);
    } else if (model.fnn_candidate_dimension === null) {
        text('selection', `FNN could not estimate a dimension from this series; the 3D view is an exploratory fallback.`);
    } else {
        text('selection', `FNN candidate: m=${model.fnn_candidate_dimension}; current reconstruction: m=${dims}. This geometric heuristic does not determine the true number of market variables.`);
    }
    text('spaceTitle', dims > 3 ? `3D projection of ${dims}-dimensional delay space` : `${dims}D delay-space representation`);
    text('distanceNote', `Distances use all ${dims} coordinates. Past-state neighbors exclude separations of ${exclusion} observations or less.`);
    text('downloadStates', `Download all ${dims}-dimensional states CSV`);
}

function fillAxes() {
    for (const id of ['xaxis', 'yaxis', 'zaxis']) {
        $(id).replaceChildren();
        for (let k = 0; k < dims; k++) {
            const option = document.createElement('option');
            option.value = k; option.textContent = coordLabel(k); $(id).append(option);
        }
    }
    $('xaxis').value = 0; $('yaxis').value = 1; $('zaxis').value = Math.min(2, dims - 1);
    $('zaxis').disabled = dims === 2;
}

function nearest(index) {
    const selected = states[index];
    return states.slice(0, index).map((point, i) => ({ point, index: i,
        distance: Math.hypot(...point.coordinates.map((x, k) => x - selected.coordinates[k])) }))
        .filter(n => selected.source_observation_index - n.point.source_observation_index > exclusion)
        .sort((a, b) => a.distance - b.distance).slice(0, 10);
}

async function renderLyapunov() {
    const panel = model.lyapunov_by_dimension?.find(p => p.embedding_dimension === dims);
    const estimate = panel?.estimate;
    text('lyapunovDate', `Snapshot after close ${model.as_of_close} · reconstruction m=${dims}, τ=${tau}`);
    $('lyapunovFitRows').replaceChildren();
    $('lyapunovBody').style.display = estimate ? '' : 'none';
    $('lyapunovUnavailable').style.display = estimate ? 'none' : 'block';
    if (!estimate) {
        text('lyapunovChip', 'Unavailable'); text('lyapunovValue', 'Unavailable');
        text('lyapunovMeta', 'No coefficient is substituted from another embedding dimension.');
        text('lyapunovUnavailable', panel?.unavailable_reason ?? 'No matching Lyapunov calculation is present in this snapshot. Regenerate it with the updated application.');
        return;
    }
    const fit = estimate.primary_fit;
    const windowStart = series[series.length - estimate.transformed_observations].date;
    text('lyapunovChip', signed(fit.slope_per_observation));
    text('lyapunovValue', signed(fit.slope_per_observation));
    text('lyapunovMeta', `${estimate.transformed_observations} trailing scalar observations (${windowStart} to ${model.as_of_close}); ${estimate.neighbor_pairs} neighbor pairs; fit lags ${fit.start_lag}–${fit.end_lag}; R²=${fit.r_squared === null ? 'unavailable' : fit.r_squared.toFixed(3)}. Temporal exclusion: ${estimate.effective_temporal_exclusion} observations.`);
    const fits = [fit, ...estimate.alternative_fit_ranges];
    for (const [index, item] of fits.entries()) {
        const row = document.createElement('tr');
        if (index === 0) row.className = 'fit-selected';
        for (const value of [`${item.start_lag}–${item.end_lag}${index === 0 ? ' · primary' : ''}`, signed(item.slope_per_observation), item.r_squared === null ? '—' : item.r_squared.toFixed(3)]) {
            const td = document.createElement('td'); td.textContent = value; row.append(td);
        }
        $('lyapunovFitRows').append(row);
    }
    text('lyapunovStability', 'These are sensitivity checks, not confidence bounds. A change of sign or large change with fit range argues against treating the short-lag slope as a stable largest Lyapunov exponent.');
    const curve = estimate.divergence_curve;
    const origin = curve[0].mean_log_distance;
    const fitLags = Array.from({ length: fit.end_lag - fit.start_lag + 1 }, (_, i) => fit.start_lag + i);
    await Plotly.react('lyapunovPlot', [
        { x: curve.map(p => p.lag_observations), y: curve.map(p => p.mean_log_growth_from_initial), mode: 'lines+markers', name: 'Mean log separation growth', line: { color: '#147d95', width: 2 }, marker: { size: 5 } },
        { x: fitLags, y: fitLags.map(k => fit.intercept + fit.slope_per_observation * k - origin), mode: 'lines', name: `Primary fit (${fit.start_lag}–${fit.end_lag})`, line: { color: '#dc8d2d', width: 3 } }
    ], { ...base, xaxis: axis('Evolution lag (observations)'), yaxis: axis('Mean ln[d(k)/d(0)]'), legend: { orientation: 'h', y: 1.18 }, uirevision: `lyap-${dims}`, shapes: [{ type: 'rect', x0: fit.start_lag, x1: fit.end_lag, y0: 0, y1: 1, yref: 'paper', line: { width: 0 }, fillcolor: '#f5cb8226', layer: 'below' }] }, plotConfig);
}

async function renderState() {
    const end = Number($('end').value), size = Number($('windowSize').value);
    const start = size ? Math.max(0, end - size + 1) : 0;
    const visible = states.slice(start, end + 1), selected = states[end], neighbors = nearest(end);
    const nearVisible = neighbors.filter(n => n.index >= start).map(n => n.point);
    const ax = Number($('xaxis').value), ay = Number($('yaxis').value), az = Number($('zaxis').value);
    const currentDimension = dims, mode = $('lines').checked ? 'lines+markers' : 'markers';
    text('cursorDate', selected.date); text('stateDate', `${selected.date} · ${visible.length} visible states · ${dims} coordinates`);
    $('state').replaceChildren();
    selected.coordinates.forEach((v, k) => { const span = document.createElement('span'); span.className = 'coordinate'; span.textContent = `${coordLabel(k)} = ${v.toFixed(3)}`; $('state').append(span); });
    $('neighborRows').replaceChildren();
    for (const n of neighbors) { const row = document.createElement('tr'); for (const value of [n.point.date, n.distance.toFixed(4)]) { const td = document.createElement('td'); td.textContent = value; row.append(td); } $('neighborRows').append(row); }
    const trace = (points, type, name, marker) => ({ type, name, mode: 'markers', x: points.map(p => p.coordinates[ax]), y: points.map(p => p.coordinates[ay]), ...(type === 'scatter3d' ? { z: points.map(p => p.coordinates[az]) } : {}), text: points.map(p => p.date), hovertemplate: '%{text}<br>x: %{x:.3f}<br>y: %{y:.3f}' + (type === 'scatter3d' ? '<br>z: %{z:.3f}' : '') + '<extra></extra>', marker });
    const cloud2 = trace(visible, 'scatter', 'Trajectory', { size: 4, color: visible.map((_, i) => start + i), colorscale, cmin: 0, cmax: last, opacity: .65 });
    cloud2.mode = mode; cloud2.line = { width: 1, color: '#8ca6bc' };
    await Plotly.react('projection', [cloud2, trace(nearVisible, 'scatter', 'Neighbors', { size: 9, color: '#178461' }), trace([selected], 'scatter', 'Selected', { size: 12, color: '#db3c32' })], { ...base, xaxis: axis(coordLabel(ax)), yaxis: { ...axis(coordLabel(ay)), scaleanchor: 'x', scaleratio: 1 }, showlegend: false, uirevision: `xy-${currentDimension}-${ax}-${ay}` }, plotConfig);
    if (currentDimension >= 3) {
        const cloud = trace(visible, 'scatter3d', 'Trajectory', { size: 2.5, color: visible.map((_, i) => start + i), colorscale, cmin: 0, cmax: last, opacity: .65 });
        cloud.mode = mode; cloud.line = { width: 2, color: '#8ca6bc' };
        const extent = visible.reduce((m, p) => Math.max(m, Math.abs(p.coordinates[ax]), Math.abs(p.coordinates[ay]), Math.abs(p.coordinates[az])), 1e-8) * 1.1;
        const equalAxis = k => ({ ...axis(coordLabel(k)), range: [-extent, extent] });
        await Plotly.react('space', [cloud, trace(nearVisible, 'scatter3d', 'Neighbors', { size: 5, color: '#178461' }), trace([selected], 'scatter3d', 'Selected', { size: 7, color: '#db3c32' })], { ...base, margin: { l: 0, r: 0, b: 0, t: 0 }, showlegend: false, uirevision: `3d-${currentDimension}-${ax}-${ay}-${az}`, scene: { xaxis: equalAxis(ax), yaxis: equalAxis(ay), zaxis: equalAxis(az), aspectmode: 'cube', camera: { eye: { x: 1.6, y: 1.4, z: 1.1 } } } }, plotConfig);
    } else {
        await Plotly.react('space', [cloud2, trace([selected], 'scatter', 'Selected', { size: 12, color: '#db3c32' })], { ...base, xaxis: axis(coordLabel(ax)), yaxis: { ...axis(coordLabel(ay)), scaleanchor: 'x', scaleratio: 1 }, showlegend: false }, plotConfig);
    }
    const scalar = series.find(p => p.date === selected.date);
    await Plotly.react('scalar', [{ x: series.map(p => p.date), y: series.map(p => p.value), mode: 'lines', line: { color: '#7257a5', width: 1.2 }, name: 'x(t)' }, { x: [selected.date], y: [scalar.value], mode: 'markers', marker: { size: 9, color: '#db3c32' }, name: 'Selected' }], { ...base, xaxis: axis('Date'), yaxis: axis('Log-percentage points'), showlegend: false, shapes: [{ type: 'line', x0: selected.date, x1: selected.date, y0: 0, y1: 1, yref: 'paper', line: { color: '#db3c32', width: 1, dash: 'dot' } }], uirevision: 'scalar' }, plotConfig);
}

let rendering = false, rerender = false, diagnosticsChanged = false;
async function schedule() {
    rerender = true;
    if (rendering) return;
    rendering = true;
    try { do { rerender = false; if (diagnosticsChanged) { diagnosticsChanged = false; await renderLyapunov(); await Plotly.relayout('fnn', { 'shapes[1].x0': dims, 'shapes[1].x1': dims }); } await renderState(); } while (rerender); }
    catch (error) { showError(error); }
    finally { rendering = false; }
}

function downloadStates() {
    const header = ['date', 'source_observation_index', ...Array.from({ length: dims }, (_, k) => k === 0 ? 'x_t' : `x_t_minus_${k * tau}_observations`)];
    const rows = [header.join(','), ...states.map(p => [p.date, p.source_observation_index, ...p.coordinates].join(','))];
    const url = URL.createObjectURL(new Blob([rows.join('\r\n')], { type: 'text/csv;charset=utf-8' }));
    const link = document.createElement('a'); link.href = url; link.download = `${model.ticker.replace(/[^A-Za-z0-9._-]/g, '_')}-${dims}d-states-${model.as_of_close}.csv`; link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function showError(error) { text('error', `Chart error: ${error.message}`); $('error').style.display = 'block'; window.reconstructionError = String(error); }

async function renderForecast() {
    if (!weeklyForecast?.forecast_dates?.length) return;
    const anchor = series.at(-1), count = Number($('forecastHorizon').value);
    const future = weeklyForecast.forecast_dates.slice(0, count);
    const dates = [anchor.date, ...future.map(p => p.date)];
    const recent = series.slice(-90);
    const observed = { x: recent.map(p => p.date), y: recent.map(p => p.adjusted_close), mode: 'lines', name: 'Observed adjusted close', line: { color: '#267da1', width: 1.8 }, hovertemplate: '%{x}<br>Observed: $%{y:.2f}<extra></extra>' };
    const lower = { x: dates, y: [anchor.adjusted_close, ...future.map(p => p.lower_80pct_analog_range)], mode: 'lines', name: 'Raw analog range', line: { color: '#e38a35', width: 1, dash: 'dot' }, hovertemplate: '%{x}<br>Lower analog bound: $%{y:.2f}<extra></extra>' };
    const upper = { x: dates, y: [anchor.adjusted_close, ...future.map(p => p.upper_80pct_analog_range)], mode: 'lines', name: '80% raw analog range', fill: 'tonexty', fillcolor: 'rgba(227,138,53,0.18)', line: { color: '#e38a35', width: 1, dash: 'dot' }, hovertemplate: '%{x}<br>Upper analog bound: $%{y:.2f}<extra></extra>' };
    const median = { x: dates, y: [anchor.adjusted_close, ...future.map(p => p.median_adjusted_close)], mode: 'lines+markers', name: 'Nearest-neighbor median', line: { color: '#c34b3f', width: 2.5 }, marker: { size: 7 }, hovertemplate: '%{x}<br>Median estimate: $%{y:.2f}<extra></extra>' };
    text('forecastHorizonLabel', `${count}`);
    text('forecastMeta', `From the ${weeklyForecast.as_of_close} close of $${anchor.adjusted_close.toFixed(2)}. Orange shading is an uncalibrated raw analog range. Each daily estimate is direct from this snapshot, not chained from earlier estimates.`);
    await Plotly.react('forecastPlot', [observed, lower, upper, median], { ...base, xaxis: { ...axis('Trading date'), range: [recent[0].date, future.at(-1).date] }, yaxis: axis('Adjusted-close equivalent (USD)'), legend: { orientation: 'h', y: 1.18 }, shapes: [{ type: 'line', x0: anchor.date, x1: anchor.date, y0: 0, y1: 1, yref: 'paper', line: { color: '#8995a3', dash: 'dot' } }] }, plotConfig);
}

async function initialize() {
    text('title', `${model.ticker} · State-space reconstruction`); document.title = `${model.ticker} — state space and Lyapunov`;
    text('subtitle', `Snapshot after close ${model.as_of_close} · ${model.price_observations.toLocaleString()} prices · ${series[0].date} to ${series.at(-1).date} after transformation`);
    text('tau', `${tau} obs`); text('method', model.scalar_description); text('scalarLabel', model.scalar_units);
    text('parameterText', `Delay selection: ${model.delay_selection}. Initial dimension selection: ${model.dimension_selection}. MI bins: ${model.config.mi_bins}. FNN relative / absolute thresholds: ${model.config.fnn_relative_threshold} / ${model.config.fnn_absolute_threshold}.`);
    for (const note of model.notes) { const li = document.createElement('li'); li.textContent = note; $('notes').append(li); }
    if (weeklyForecast?.forecast_dates?.length) {
        $('forecastPanel').style.display = '';
        $('forecastTitle').textContent = `${weeklyForecast.display_name ?? weeklyForecast.ticker} nearest-neighbor daily forecast`;
        $('forecastHorizon').max = weeklyForecast.forecast_dates.length;
        $('forecastHorizon').value = weeklyForecast.forecast_dates.length;
        await renderForecast();
    }
    $('end').max = last; $('end').value = last; fillAxes(); updateDimensionLabels();
    const price = [{ x: series.map(p => p.date), y: series.map(p => p.adjusted_close), mode: 'lines', name: 'Adjusted close', line: { color: '#267da1', width: 1.5 } }];
    if (series.some(p => p.trend_log_price !== null)) price.push({ x: series.map(p => p.date), y: series.map(p => p.trend_log_price === null ? null : Math.exp(p.trend_log_price)), mode: 'lines', name: 'Removed trend', line: { color: '#7a889b', width: 1.4, dash: 'dot' } });
    await Plotly.newPlot('price', price, { ...base, xaxis: axis('Date'), yaxis: axis('Adjusted price'), legend: { orientation: 'h', y: 1.15 } }, plotConfig);
    const lags = model.lag_diagnostics.filter(p => p.lag > 0);
    await Plotly.newPlot('mi', [{ x: lags.map(p => p.lag), y: lags.map(p => p.mutual_information_nats), mode: 'lines+markers', name: 'Mutual information', line: { color: '#147d95' }, marker: { size: 3 } }, { x: lags.map(p => p.lag), y: lags.map(p => p.autocorrelation), mode: 'lines', name: 'Autocorrelation', yaxis: 'y2', line: { color: '#d48b35' } }], { ...base, margin: { l: 50, r: 50, t: 25, b: 45 }, xaxis: axis('Lag (observations)'), yaxis: axis('MI (nats)'), yaxis2: { ...axis('Correlation'), overlaying: 'y', side: 'right', range: [-1, 1], showgrid: false }, legend: { orientation: 'h', y: 1.2 }, shapes: [{ type: 'line', x0: tau, x1: tau, y0: 0, y1: 1, yref: 'paper', line: { color: '#9faab8', dash: 'dot' } }] }, plotConfig);
    await Plotly.newPlot('fnn', [{ x: model.false_nearest_neighbors.map(p => p.dimension), y: model.false_nearest_neighbors.map(p => p.false_neighbor_fraction === null ? null : p.false_neighbor_fraction * 100), mode: 'lines+markers', line: { color: '#147d95' }, name: 'False neighbors' }], { ...base, xaxis: { ...axis('Embedding dimension m'), dtick: 1 }, yaxis: { ...axis('False neighbors (%)'), range: [0, 100] }, showlegend: false, shapes: [{ type: 'line', x0: 1, x1: model.config.max_embedding, y0: model.config.fnn_fraction_threshold * 100, y1: model.config.fnn_fraction_threshold * 100, line: { color: '#d48b35', dash: 'dot' } }, { type: 'line', x0: dims, x1: dims, y0: 0, y1: 100, line: { color: '#9faab8', dash: 'dot' } }] }, plotConfig);
    await renderLyapunov(); await renderState();
    for (const id of ['end', 'windowSize', 'xaxis', 'yaxis', 'zaxis', 'lines']) $(id).addEventListener('input', schedule);
    $('forecastHorizon').addEventListener('input', () => renderForecast().catch(showError));
    $('latest').addEventListener('click', () => { $('end').value = last; schedule(); });
    $('downloadStates').addEventListener('click', downloadStates);
    window.reconstructionReady = true;
}
initialize().catch(showError);
