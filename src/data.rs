use crate::math::Rng;
use chrono::{Datelike, NaiveDate, Weekday};
use std::{io::Read, path::Path};

#[derive(Clone, Debug)]
pub struct Bar {
    pub date: NaiveDate,
    pub adjusted_close: f64,
}

pub struct PriceData {
    pub bars: Vec<Bar>,
    pub used_unadjusted_close: bool,
    pub synthetic: bool,
}

fn normalize(s: &str) -> String {
    s.trim_start_matches('\u{feff}')
        .chars()
        .filter(char::is_ascii_alphanumeric)
        .flat_map(char::to_lowercase)
        .collect()
}

pub fn read_prices(
    reader: impl Read,
    as_of: Option<NaiveDate>,
    allow_unadjusted: bool,
    ticker: &str,
) -> Result<PriceData, String> {
    let mut csv = csv::ReaderBuilder::new()
        .trim(csv::Trim::All)
        .from_reader(reader);
    let headers: Vec<String> = csv
        .headers()
        .map_err(|e| e.to_string())?
        .iter()
        .map(normalize)
        .collect();
    let date_col = headers
        .iter()
        .position(|h| h == "date")
        .ok_or("CSV needs a Date column")?;
    let adjusted = headers
        .iter()
        .position(|h| h == "adjclose" || h == "adjustedclose");
    let price_col = adjusted
        .or_else(|| {
            if allow_unadjusted {
                headers.iter().position(|h| h == "close")
            } else {
                None
            }
        })
        .ok_or("CSV needs Adj Close or adjusted_close; plain Close requires --allow-unadjusted")?;
    let ticker_col = headers.iter().position(|h| h == "ticker" || h == "symbol");
    let source_col = headers.iter().position(|h| h == "source");
    let mut bars = Vec::new();
    let mut synthetic = false;
    for (i, record) in csv.records().enumerate() {
        let record = record.map_err(|e| format!("CSV row {}: {e}", i + 2))?;
        let date = NaiveDate::parse_from_str(&record[date_col], "%Y-%m-%d")
            .map_err(|_| format!("Row {}: date must be YYYY-MM-DD", i + 2))?;
        // Future prices are never parsed or used, even for validation or normalization.
        if as_of.is_some_and(|cutoff| date > cutoff) {
            continue;
        }
        if let Some(col) = ticker_col
            && !record[col].eq_ignore_ascii_case(ticker)
        {
            return Err(format!("Row {}: ticker does not match {ticker}", i + 2));
        }
        let price: f64 = record[price_col]
            .parse()
            .map_err(|_| format!("Row {}: invalid price", i + 2))?;
        if !price.is_finite() || price <= 0.0 {
            return Err(format!("Row {}: price must be finite and positive", i + 2));
        }
        synthetic |= source_col.is_some_and(|col| record[col].eq_ignore_ascii_case("synthetic"));
        bars.push(Bar {
            date,
            adjusted_close: price,
        });
    }
    bars.sort_by_key(|bar| bar.date);
    if bars.windows(2).any(|w| w[0].date == w[1].date) {
        return Err("Duplicate price dates are not allowed".into());
    }
    if bars.is_empty() {
        return Err("No price observations on or before the requested date".into());
    }
    if let Some(date) = as_of
        && bars.last().unwrap().date != date
    {
        return Err("--as-of must be an observation date present in the file".into());
    }
    Ok(PriceData {
        bars,
        used_unadjusted_close: adjusted.is_none(),
        synthetic,
    })
}

pub fn write_demo(path: &Path, rows: usize, structured: bool, seed: u64) -> Result<(), String> {
    if !(100..=100_000).contains(&rows) {
        return Err("Demo rows must be between 100 and 100000".into());
    }
    let mut writer = csv::Writer::from_path(path).map_err(|e| e.to_string())?;
    writer
        .write_record(["Date", "Adj Close", "Source"])
        .map_err(|e| e.to_string())?;
    let mut date = NaiveDate::from_ymd_opt(2010, 1, 4).unwrap();
    let mut price = 100.0;
    let mut rng = Rng(seed);
    for i in 0..rows {
        if i > 0 {
            let r = if structured {
                0.012 * (std::f64::consts::TAU * i as f64 / 23.0).sin() + 0.0005 * rng.normal()
            } else {
                0.012 * rng.normal()
            };
            price *= r.exp();
        }
        writer
            .write_record([date.to_string(), format!("{price:.12}"), "synthetic".into()])
            .map_err(|e| e.to_string())?;
        loop {
            date = date.succ_opt().ok_or("Demo date overflow")?;
            if !matches!(date.weekday(), Weekday::Sat | Weekday::Sun) {
                break;
            }
        }
    }
    writer.flush().map_err(|e| e.to_string())
}
