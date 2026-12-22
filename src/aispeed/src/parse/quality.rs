use crate::types::Quality;

const KLD_HEADER: &str = "====== KL divergence statistics ======";

/// `llama-perplexity` output. A log with the KL divergence header must carry every statistic; a
/// log without it is a plain run and carries only the final estimate.
pub fn parse_quality(log: &str) -> Result<Quality, String> {
    let kld = log.lines().any(|l| l.contains(KLD_HEADER));
    let mut out = Quality::default();
    let mut estimate = None;
    let mut statistics_seen = false;

    for line in log.lines() {
        if let Some(rest) = final_estimate(line) {
            estimate = Some(value(rest, "Final estimate")?);
            continue;
        }
        let Some((label, rest)) = line.split_once(':') else {
            continue;
        };
        let label = label.trim();
        let slot = match label {
            "Mean PPL(Q)" => &mut out.ppl,
            "Mean PPL(base)" => &mut out.ppl_base,
            "Mean PPL(Q)-PPL(base)" => &mut out.ppl_delta,
            "Mean    KLD" => &mut out.kl_mean,
            "Maximum KLD" => &mut out.kl_max,
            "99.0%   KLD" => &mut out.kl_p99,
            "Same top p" => &mut out.same_top_pct,
            _ => continue,
        };
        *slot = Some(value(rest, label)?);
        statistics_seen = true;
    }

    if !kld {
        if statistics_seen {
            return Err("statistics without the KL divergence header: cut-off log".to_string());
        }
        out.ppl = Some(estimate.ok_or("no final estimate found")?);
        return Ok(out);
    }
    if estimate.is_some() {
        return Err("a final estimate in a KL divergence log".to_string());
    }
    let all = [
        out.ppl,
        out.ppl_base,
        out.ppl_delta,
        out.kl_mean,
        out.kl_max,
        out.kl_p99,
        out.same_top_pct,
    ];
    if all.iter().any(Option::is_none) {
        return Err("KL divergence statistics are incomplete: cut-off log".to_string());
    }
    Ok(out)
}

fn final_estimate(line: &str) -> Option<&str> {
    let (_, after) = line.split_once("Final estimate:")?;
    let after = after.trim_start().strip_prefix("PPL")?.trim_start();
    after.strip_prefix('=')
}

/// The number before the uncertainty (`+/-` on the plain line, `±` in the statistics).
fn value(rest: &str, name: &str) -> Result<f64, String> {
    let text = rest
        .split('±')
        .next()
        .and_then(|s| s.split("+/-").next())
        .unwrap_or(rest)
        .trim();
    let v: f64 = text
        .parse()
        .map_err(|e| format!("invalid {name} value '{text}': {e}"))?;
    if !v.is_finite() {
        return Err(format!("non-finite {name} value '{text}'"));
    }
    Ok(v)
}

#[cfg(test)]
mod tests {
    use super::*;

    const PLAIN: &str = include_str!("../../tests/data/perplexity.log");
    const KLD: &str = include_str!("../../tests/data/kld.log");

    #[test]
    fn plain_log_has_only_the_perplexity() {
        let got = parse_quality(PLAIN).expect("parse");
        assert_eq!(
            got,
            Quality {
                ppl: Some(7.4489),
                ppl_base: None,
                ppl_delta: None,
                kl_mean: None,
                kl_max: None,
                kl_p99: None,
                same_top_pct: None,
            }
        );
    }

    #[test]
    fn kld_log_has_every_statistic() {
        let got = parse_quality(KLD).expect("parse");
        assert_eq!(
            got,
            Quality {
                ppl: Some(9.462_283),
                ppl_base: Some(9.459_727),
                ppl_delta: Some(0.002_556),
                kl_mean: Some(0.000_003),
                kl_max: Some(0.000_405),
                kl_p99: Some(0.000_045),
                same_top_pct: Some(99.898),
            }
        );
    }

    #[test]
    fn a_log_cut_off_inside_the_statistics_is_an_error() {
        let cut = &KLD[..KLD.find("99.0%   KLD").unwrap()];
        assert!(parse_quality(cut).unwrap_err().contains("incomplete"));
        let before_header = &KLD[..KLD.find(KLD_HEADER).unwrap()];
        assert!(parse_quality(before_header)
            .unwrap_err()
            .contains("cut-off"));
    }

    #[test]
    fn a_final_estimate_in_a_kld_log_is_an_error() {
        let mixed = format!("{KLD}\nFinal estimate: PPL = 7.0 +/- 0.1\n");
        assert!(parse_quality(&mixed)
            .unwrap_err()
            .contains("final estimate"));
    }

    #[test]
    fn no_result_line_is_error() {
        assert!(parse_quality("nothing useful here\n").is_err());
    }

    #[test]
    fn non_finite_values_are_errors() {
        for bad in ["nan", "inf"] {
            let log = format!("Final estimate: PPL = {bad} +/- 0.1\n");
            assert!(parse_quality(&log).unwrap_err().contains("non-finite"));
        }
    }
}
