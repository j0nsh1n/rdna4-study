use serde::Deserialize;

use crate::types::Batched;

/// One record of `llama-batched-bench --output-format jsonl`; other keys are ignored.
#[derive(Deserialize)]
struct Record {
    pp: u32,
    tg: u32,
    pl: u32,
    t_pp: f64,
    speed_pp: f64,
    t_tg: f64,
    speed_tg: f64,
}

/// A record the tool printed with `inf` or `nan` is not JSON, so it fails here instead of
/// being dropped.
pub fn parse_batched_jsonl(log: &str) -> Result<Vec<Batched>, String> {
    let mut out = Vec::new();
    for line in log.lines().map(str::trim).filter(|l| l.starts_with('{')) {
        let r: Record =
            serde_json::from_str(line).map_err(|e| format!("invalid batched record: {e}"))?;
        out.push(Batched {
            pp: r.pp,
            tg: r.tg,
            b: r.pl,
            t_pp_s: r.t_pp,
            s_pp: r.speed_pp,
            t_tg_s: r.t_tg,
            s_tg: r.speed_tg,
        });
    }
    if out.is_empty() {
        return Err("no batched records found".to_string());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const LOG: &str = include_str!("../../tests/data/batched.jsonl");

    fn first_record() -> &'static str {
        LOG.lines().find(|l| l.starts_with('{')).unwrap()
    }

    #[test]
    fn parses_batched_log() {
        let got = parse_batched_jsonl(LOG).expect("parse");
        assert_eq!(
            got,
            vec![
                Batched {
                    pp: 512,
                    tg: 128,
                    b: 1,
                    t_pp_s: 0.045,
                    s_pp: 11431.12,
                    t_tg_s: 0.911,
                    s_tg: 140.51,
                },
                Batched {
                    pp: 512,
                    tg: 128,
                    b: 2,
                    t_pp_s: 0.080,
                    s_pp: 12830.47,
                    t_tg_s: 1.032,
                    s_tg: 248.16,
                },
            ]
        );
    }

    #[test]
    fn truncated_line_is_error() {
        let rec = first_record();
        assert!(parse_batched_jsonl(&rec[..rec.len() - 20]).is_err());
    }

    #[test]
    fn non_finite_values_are_errors() {
        for bad in ["inf", "-inf", "nan"] {
            let rec = first_record().replace("0.911000", bad);
            assert!(parse_batched_jsonl(&rec).is_err(), "{bad}");
        }
    }

    #[test]
    fn missing_key_is_error() {
        let rec = first_record().replace("\"speed_tg\"", "\"other\"");
        assert!(parse_batched_jsonl(&rec).unwrap_err().contains("speed_tg"));
    }

    #[test]
    fn no_record_is_error() {
        assert!(parse_batched_jsonl("nothing\n").is_err());
    }
}
