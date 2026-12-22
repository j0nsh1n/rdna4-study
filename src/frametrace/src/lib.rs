pub mod analyse;
pub mod flipgap;
pub mod flipq;
pub mod record;

/// Nearest-rank percentile on values already sorted ascending: the value at
/// rank ceil(p/100 * n) (1-based). `pct` is 0..=100.
pub fn percentile_nearest_rank(sorted: &[i64], pct: f64) -> Option<i64> {
    if sorted.is_empty() {
        return None;
    }
    let rank = (pct * sorted.len() as f64 / 100.0).ceil() as usize;
    let rank = rank.clamp(1, sorted.len());
    Some(sorted[rank - 1])
}

#[cfg(test)]
mod tests {
    use super::percentile_nearest_rank;

    #[test]
    fn pct_7_on_100_values_gives_rank_7() {
        let values: Vec<i64> = (1..=100).collect();
        assert_eq!(percentile_nearest_rank(&values, 7.0), Some(7));
        assert_eq!(percentile_nearest_rank(&values, 50.0), Some(50));
        assert_eq!(percentile_nearest_rank(&values, 95.0), Some(95));
        assert_eq!(percentile_nearest_rank(&values, 100.0), Some(100));
        assert_eq!(percentile_nearest_rank(&[], 50.0), None);
    }
}
