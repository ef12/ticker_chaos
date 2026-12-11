use crate::reconstruction::Reconstruction;

/// A self-contained, offline Plotly report. Embed data as escaped JSON, never HTML.
pub fn render(
    model: &Reconstruction,
    forecast: Option<&serde_json::Value>,
) -> Result<String, String> {
    let json = serde_json::to_string(model)
        .map_err(|e| e.to_string())?
        .replace('<', "\\u003c")
        .replace('\u{2028}', "\\u2028")
        .replace('\u{2029}', "\\u2029");
    let plotly = include_str!("../assets/plotly-4.1.1.min.js").replace("</script", "<\\/script");
    let forecast = serde_json::to_string(&forecast)
        .map_err(|e| e.to_string())?
        .replace('<', "\\u003c")
        .replace('\u{2028}', "\\u2028")
        .replace('\u{2029}', "\\u2029");
    Ok(include_str!("../assets/reconstruction.html")
        .replace("__PLOTLY_JS__", &plotly)
        .replace("__REPORT_JS__", include_str!("../assets/reconstruction.js"))
        .replace("__MODEL_JSON__", &json)
        .replace("__FORECAST_JSON__", &forecast)
        .replace(
            "__PLOTLY_LICENSE__",
            include_str!("../assets/plotly-LICENSE"),
        ))
}
