use serde::Serialize;

pub fn mean(xs: &[f64]) -> f64 {
    xs.iter().sum::<f64>() / xs.len() as f64
}

pub fn std_dev(xs: &[f64]) -> f64 {
    let m = mean(xs);
    (xs.iter().map(|x| (x - m).powi(2)).sum::<f64>() / xs.len() as f64).sqrt()
}

pub fn quantile(xs: &[f64], p: f64) -> f64 {
    let mut sorted = xs.to_vec();
    sorted.sort_by(f64::total_cmp);
    let position = p * (sorted.len() - 1) as f64;
    let lo = position.floor() as usize;
    let hi = position.ceil() as usize;
    sorted[lo] + (sorted[hi] - sorted[lo]) * position.fract()
}

#[derive(Clone, Copy, Debug)]
pub struct Interval {
    pub lower: f64,
    pub upper: f64,
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct PercentRange {
    pub lower_percent: f64,
    pub upper_percent: f64,
}

impl Interval {
    pub fn from_samples(xs: &[f64], coverage: f64) -> Self {
        let alpha = 1.0 - coverage;
        Self {
            lower: quantile(xs, alpha / 2.0),
            upper: quantile(xs, 1.0 - alpha / 2.0),
        }
    }

    pub fn contains(self, y: f64) -> bool {
        y >= self.lower && y <= self.upper
    }

    pub fn nonconformity(self, y: f64) -> f64 {
        (self.lower - y).max(y - self.upper).max(0.0)
    }

    pub fn score(self, y: f64, coverage: f64) -> f64 {
        let penalty = 2.0 / (1.0 - coverage);
        self.upper - self.lower
            + penalty * (self.lower - y).max(0.0)
            + penalty * (y - self.upper).max(0.0)
    }

    pub fn widen(self, correction: f64) -> Self {
        Self {
            lower: self.lower - correction,
            upper: self.upper + correction,
        }
    }

    pub fn percent(self) -> PercentRange {
        PercentRange {
            lower_percent: self.lower.exp_m1() * 100.0,
            upper_percent: self.upper.exp_m1() * 100.0,
        }
    }
}

// Finite-sample conformal rank. Clipping scores to zero permits expansion only.
// Time dependence means this rolling procedure has no distribution-free coverage guarantee.
pub fn correction(scores: &[f64], coverage: f64, minimum: usize) -> Option<f64> {
    if scores.len() < minimum {
        return None;
    }
    let rank = ((scores.len() + 1) as f64 * coverage).ceil() as usize;
    if rank == 0 || rank > scores.len() {
        return None;
    }
    let mut sorted = scores.to_vec();
    sorted.sort_by(f64::total_cmp);
    Some(sorted[rank - 1])
}

// Deterministic SplitMix64 for repeatable synthetic examples and bootstrap sampling.
pub struct Rng(pub u64);
impl Rng {
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        x ^ (x >> 31)
    }
    pub fn uniform(&mut self) -> f64 {
        // Exactly [0, 1): adding a half-step could round the largest value to 1.
        (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64)
    }
    pub fn index(&mut self, n: usize) -> usize {
        (self.uniform() * n as f64) as usize
    }
    pub fn normal(&mut self) -> f64 {
        (-2.0 * (1.0 - self.uniform()).ln()).sqrt() * (std::f64::consts::TAU * self.uniform()).cos()
    }
    pub fn shuffle(&mut self, xs: &mut [f64]) {
        for i in (1..xs.len()).rev() {
            let j = self.index(i + 1);
            xs.swap(i, j);
        }
    }
}
