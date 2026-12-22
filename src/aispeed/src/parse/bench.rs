use crate::types::Bench;

pub fn parse_bench_jsonl(log: &str) -> Result<Vec<Bench>, String> {
    let mut out = Vec::new();
    for line in log.lines() {
        let trimmed = line.trim();
        if !trimmed.starts_with('{') {
            continue;
        }
        let bench: Bench =
            serde_json::from_str(trimmed).map_err(|e| format!("invalid bench record: {e}"))?;
        if bench.samples_ns.is_empty() {
            return Err("bench record has empty samples_ns".to_string());
        }
        out.push(bench);
    }
    if out.is_empty() {
        return Err("no bench records found".to_string());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_bench_log() {
        let log = include_str!("../../tests/data/bench.log");
        let got = parse_bench_jsonl(log).expect("parse");
        assert_eq!(got.len(), 2);
        assert_eq!(
            got[0],
            Bench {
                n_prompt: 0,
                n_gen: 128,
                n_depth: 0,
                model_type: "arch 3B TYPE_A".to_string(),
                build_commit: "abc1234".to_string(),
                samples_ns: vec![879_038_299, 871_009_469, 867_436_656],
            }
        );
        assert_eq!(
            got[1],
            Bench {
                n_prompt: 512,
                n_gen: 0,
                n_depth: 0,
                model_type: "arch 3B TYPE_A".to_string(),
                build_commit: "abc1234".to_string(),
                samples_ns: vec![
                    111_250_632,
                    108_411_356,
                    107_289_210,
                    108_150_897,
                    107_992_747,
                ],
            }
        );
    }

    #[test]
    fn no_records_is_error() {
        let err = parse_bench_jsonl("# nothing here\n").unwrap_err();
        assert!(err.contains("no bench records"));
    }

    #[test]
    fn empty_samples_is_error() {
        let line = r#"{"n_prompt":0,"n_gen":1,"n_depth":0,"model_type":"m","build_commit":"c","samples_ns":[]}"#;
        let err = parse_bench_jsonl(line).unwrap_err();
        assert!(err.contains("empty samples_ns"));
    }

    #[test]
    fn invalid_json_is_error() {
        let err = parse_bench_jsonl("{not json}\n").unwrap_err();
        assert!(err.contains("invalid bench record"));
    }
}
