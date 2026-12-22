//! llama.cpp side of a job: the three command lines, the timed part of their output, the
//! measurement window in the sampler's clock, and the weight type read from a GGUF header.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, BufReader, Read};
use std::path::{Path, PathBuf};

use crate::stats;
use crate::types::{Batched, Sample, Window};

/// Records or samples the tools print before the timed work, dropped from the front.
pub const WARMUP_DROP: usize = 2;
/// Timed prefill work per cell, in seconds, before a cell has enough repetitions.
pub const MIN_TIMED_S: f64 = 1.0;
/// Fewest repetitions llama-bench is asked for, warm-ups not counted.
pub const MIN_REPS: u32 = 5;
/// Records llama-batched-bench prints for one cell: one per entry of its stream list.
pub const DECODE_RECORDS: usize = 7;
/// Context size of the perplexity runs (the study's shape).
pub const PPL_CTX: u32 = 512;
/// Busy percentage above which a sample counts as working during prefill.
pub const PREFILL_BUSY_PCT: f64 = 90.0;
/// Lower bar for decode, whose kernels keep the card less busy.
pub const DECODE_BUSY_PCT: f64 = 50.0;

/// The binaries of one llama.cpp build and the model it runs.
#[derive(Clone, Debug, PartialEq)]
pub struct Tools {
    pub bin_dir: PathBuf,
    pub model: PathBuf,
    pub ngl: u32,
    pub extra: Vec<String>,
}

fn base(t: &Tools, tool: &str) -> Vec<String> {
    vec![
        t.bin_dir.join(tool).to_string_lossy().into_owned(),
        "-m".into(),
        t.model.to_string_lossy().into_owned(),
        "-ngl".into(),
        t.ngl.to_string(),
    ]
}

/// `llama-bench` prefill: prompt `pp` tokens, no generation, `reps` repetitions, JSON lines.
pub fn prefill_argv(t: &Tools, pp: u32, reps: u32) -> Vec<String> {
    let mut v = base(t, "llama-bench");
    v.extend([
        "-p".to_string(),
        pp.to_string(),
        "-n".to_string(),
        "0".to_string(),
        "-r".to_string(),
        reps.to_string(),
        "-o".to_string(),
        "jsonl".to_string(),
    ]);
    v.extend(t.extra.iter().cloned());
    v
}

/// `llama-batched-bench` decode: `b` streams, prompt `pp`, `tg` generated tokens per stream.
/// The stream list repeats `b` seven times so the tool prints `DECODE_RECORDS` records.
pub fn decode_argv(t: &Tools, pp: u32, tg: u32, b: u32) -> Result<Vec<String>, String> {
    let ctx = b
        .checked_mul(pp.checked_add(tg).ok_or("prompt + generation overflows")?)
        .ok_or("streams times context overflows")?;
    let npl = vec![b.to_string(); DECODE_RECORDS].join(",");
    let mut v = base(t, "llama-batched-bench");
    v.extend([
        "-c".to_string(),
        ctx.to_string(),
        "-npp".to_string(),
        pp.to_string(),
        "-ntg".to_string(),
        tg.to_string(),
        "-npl".to_string(),
        npl,
        "--output-format".to_string(),
        "jsonl".to_string(),
    ]);
    v.extend(t.extra.iter().cloned());
    Ok(v)
}

/// `llama-perplexity` over `chunks` chunks of `text`. With `kl_base`, the run compares its
/// logits with the saved base logits (KL divergence mode).
pub fn quality_argv(t: &Tools, text: &Path, chunks: u32, kl_base: Option<&Path>) -> Vec<String> {
    let mut v = base(t, "llama-perplexity");
    v.extend([
        "-f".to_string(),
        text.to_string_lossy().into_owned(),
        "-c".to_string(),
        PPL_CTX.to_string(),
        "--chunks".to_string(),
        chunks.to_string(),
    ]);
    v.extend(t.extra.iter().cloned());
    if let Some(b) = kl_base {
        v.extend([
            "--kl-divergence-base".to_string(),
            b.to_string_lossy().into_owned(),
            "--kl-divergence".to_string(),
        ]);
    }
    v
}

/// Repetitions for llama-bench so that the timed ones add up to `MIN_TIMED_S`, given the
/// expected time of one repetition. Adds the warm-up repetitions that are dropped later.
pub fn reps_for(expected_rep_s: f64) -> Result<u32, String> {
    if !(expected_rep_s.is_finite() && expected_rep_s > 0.0) {
        return Err(format!(
            "expected_rep_s must be a positive number, got {expected_rep_s}"
        ));
    }
    let need = (MIN_TIMED_S / expected_rep_s).ceil() as u32;
    Ok(need.max(MIN_REPS).saturating_add(WARMUP_DROP as u32))
}

/// Timed repetitions in seconds: the sample times with the first `WARMUP_DROP` removed.
pub fn timed_reps(samples_ns: &[u64]) -> Result<Vec<f64>, String> {
    if samples_ns.len() <= WARMUP_DROP {
        return Err(format!(
            "llama-bench gave {} samples; need more than {WARMUP_DROP}",
            samples_ns.len()
        ));
    }
    Ok(samples_ns[WARMUP_DROP..]
        .iter()
        .map(|&ns| ns as f64 / 1e9)
        .collect())
}

/// The timed records of a decode cell: all `DECODE_RECORDS` must be present and match the
/// cell's shape, and the first `WARMUP_DROP` are dropped.
pub fn timed_decode(recs: &[Batched], pp: u32, tg: u32, b: u32) -> Result<&[Batched], String> {
    if recs.len() != DECODE_RECORDS {
        return Err(format!(
            "llama-batched-bench gave {} records; need {DECODE_RECORDS}",
            recs.len()
        ));
    }
    if let Some(r) = recs.iter().find(|r| r.pp != pp || r.tg != tg || r.b != b) {
        return Err(format!(
            "record for pp {} tg {} streams {} does not match the cell",
            r.pp, r.tg, r.b
        ));
    }
    Ok(&recs[WARMUP_DROP..])
}

/// Median generation speed of the timed decode records.
pub fn decode_tok_s(timed: &[Batched]) -> Option<f64> {
    let v: Vec<f64> = timed.iter().map(|r| r.s_tg).collect();
    stats::median(&v)
}

/// Median prefill speed, tokens per second, over the timed repetitions.
pub fn prefill_tok_s(reps_s: &[f64], pp: u32) -> Option<f64> {
    let v: Vec<f64> = reps_s.iter().map(|t| pp as f64 / t).collect();
    stats::median(&v)
}

/// Length of the timed prefill work, in nanoseconds.
pub fn prefill_span_ns(reps_s: &[f64]) -> u64 {
    (reps_s.iter().sum::<f64>() * 1e9).round() as u64
}

/// Length of the timed decode work (prefill plus generation of each record), in nanoseconds.
pub fn decode_span_ns(timed: &[Batched]) -> u64 {
    (timed.iter().map(|r| r.t_pp_s + r.t_tg_s).sum::<f64>() * 1e9).round() as u64
}

/// The window is the `span_ns` of timed work that ends at the last sample that was busy
/// (`busy >= busy_min`). The tools print no clock stamp at the end of the timed work, so this
/// leaves out model load, warm-up and teardown. `None` when no sample was busy enough.
pub fn tail_window(samples: &[Sample], busy_min: f64, span_ns: u64) -> Option<Window> {
    let last = samples
        .iter()
        .filter(|s| s.busy.is_some_and(|b| b >= busy_min))
        .map(|s| s.mono_ns)
        .max()?;
    Some(Window::Marked(vec![(last.saturating_sub(span_ns), last)]))
}

/// Weight type that holds most matrix bytes in a GGUF file, e.g. `Q8_0`.
pub fn gguf_weight_type(path: &Path) -> Result<String, String> {
    let f = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    gguf_weight_type_from(BufReader::new(f)).map_err(|e| format!("{}: {e}", path.display()))
}

/// The header parser, on any reader. Only tensors with at least two dimensions count, as
/// matrices; the type is the one with the most bytes, and a tie is an error.
pub fn gguf_weight_type_from<R: Read>(mut r: R) -> Result<String, String> {
    let mut magic = [0u8; 4];
    read_exact(&mut r, &mut magic)?;
    if &magic != b"GGUF" {
        return Err("not a GGUF file".into());
    }
    let version = read_u32(&mut r)?;
    if version != 2 && version != 3 {
        return Err(format!("unsupported GGUF version {version}"));
    }
    let n_tensors = read_u64(&mut r)?;
    let n_kv = read_u64(&mut r)?;
    for _ in 0..n_kv {
        read_string(&mut r)?;
        let ty = read_u32(&mut r)?;
        skip_value(&mut r, ty, 0)?;
    }
    let mut bytes: BTreeMap<&'static str, u64> = BTreeMap::new();
    for _ in 0..n_tensors {
        read_string(&mut r)?;
        let n_dims = read_u32(&mut r)?;
        if n_dims > 4 {
            return Err(format!("tensor with {n_dims} dimensions"));
        }
        let mut elems: u64 = 1;
        for _ in 0..n_dims {
            let d = read_u64(&mut r)?;
            elems = elems.checked_mul(d).ok_or("tensor size overflows")?;
        }
        let ty = read_u32(&mut r)?;
        read_u64(&mut r)?; // data offset, not needed
        if n_dims < 2 {
            continue;
        }
        let (name, block_elems, block_bytes) = ggml_type(ty)?;
        if !elems.is_multiple_of(block_elems) {
            return Err(format!(
                "{name} tensor of {elems} elements is not whole blocks"
            ));
        }
        *bytes.entry(name).or_insert(0) += elems / block_elems * block_bytes;
    }
    let best = bytes.values().copied().max().ok_or("no matrix tensors")?;
    let top: Vec<&str> = bytes
        .iter()
        .filter(|(_, b)| **b == best)
        .map(|(n, _)| *n)
        .collect();
    match top.as_slice() {
        [one] => Ok((*one).to_string()),
        _ => Err(format!(
            "no single weight type holds most bytes: {}",
            top.join(" ")
        )),
    }
}

/// Name, elements per block, bytes per block, for the ggml types the study can meet. An unknown
/// type is an error, never a guess.
fn ggml_type(ty: u32) -> Result<(&'static str, u64, u64), String> {
    Ok(match ty {
        0 => ("F32", 1, 4),
        1 => ("F16", 1, 2),
        2 => ("Q4_0", 32, 18),
        3 => ("Q4_1", 32, 20),
        6 => ("Q5_0", 32, 22),
        7 => ("Q5_1", 32, 24),
        8 => ("Q8_0", 32, 34),
        9 => ("Q8_1", 32, 36),
        10 => ("Q2_K", 256, 84),
        11 => ("Q3_K", 256, 110),
        12 => ("Q4_K", 256, 144),
        13 => ("Q5_K", 256, 176),
        14 => ("Q6_K", 256, 210),
        15 => ("Q8_K", 256, 292),
        24 => ("I8", 1, 1),
        25 => ("I16", 1, 2),
        26 => ("I32", 1, 4),
        27 => ("I64", 1, 8),
        28 => ("F64", 1, 8),
        30 => ("BF16", 1, 2),
        43 => ("F8_E4M3", 1, 1),
        _ => return Err(format!("unknown ggml type {ty}")),
    })
}

fn read_exact<R: Read>(r: &mut R, buf: &mut [u8]) -> Result<(), String> {
    r.read_exact(buf)
        .map_err(|_| "truncated GGUF header".to_string())
}

fn read_u32<R: Read>(r: &mut R) -> Result<u32, String> {
    let mut b = [0u8; 4];
    read_exact(r, &mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R) -> Result<u64, String> {
    let mut b = [0u8; 8];
    read_exact(r, &mut b)?;
    Ok(u64::from_le_bytes(b))
}

/// Names and keys are short; a long length means the file is not a GGUF header.
const MAX_STRING: u64 = 1 << 24;

fn read_string<R: Read>(r: &mut R) -> Result<String, String> {
    let n = read_u64(r)?;
    if n > MAX_STRING {
        return Err(format!("GGUF string of {n} bytes"));
    }
    let mut buf = vec![0u8; n as usize];
    read_exact(r, &mut buf)?;
    String::from_utf8(buf).map_err(|_| "GGUF string is not UTF-8".to_string())
}

fn skip_bytes<R: Read>(r: &mut R, n: u64) -> Result<(), String> {
    let copied = io::copy(&mut r.by_ref().take(n), &mut io::sink()).map_err(|e| e.to_string())?;
    if copied != n {
        return Err("truncated GGUF header".into());
    }
    Ok(())
}

/// Fixed-size scalar types by GGUF value type; `None` for strings and arrays.
fn scalar_size(ty: u32) -> Option<u64> {
    match ty {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4..=6 => Some(4),
        10..=12 => Some(8),
        _ => None,
    }
}

fn skip_value<R: Read>(r: &mut R, ty: u32, depth: u32) -> Result<(), String> {
    if let Some(n) = scalar_size(ty) {
        return skip_bytes(r, n);
    }
    match ty {
        8 => {
            let n = read_u64(r)?;
            skip_bytes(r, n)
        }
        9 => {
            if depth >= 2 {
                return Err("GGUF arrays nested too deeply".into());
            }
            let elem = read_u32(r)?;
            let n = read_u64(r)?;
            match scalar_size(elem) {
                Some(size) => skip_bytes(r, n.checked_mul(size).ok_or("GGUF array overflows")?),
                None => (0..n).try_for_each(|_| skip_value(r, elem, depth + 1)),
            }
        }
        _ => Err(format!("unknown GGUF value type {ty}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tools() -> Tools {
        Tools {
            bin_dir: PathBuf::from("/b"),
            model: PathBuf::from("/m.gguf"),
            ngl: 99,
            extra: vec![],
        }
    }

    fn s(v: &[&str]) -> Vec<String> {
        v.iter().map(|x| x.to_string()).collect()
    }

    #[test]
    fn prefill_command_line() {
        assert_eq!(
            prefill_argv(&tools(), 512, 7),
            s(&[
                "/b/llama-bench",
                "-m",
                "/m.gguf",
                "-ngl",
                "99",
                "-p",
                "512",
                "-n",
                "0",
                "-r",
                "7",
                "-o",
                "jsonl"
            ])
        );
    }

    #[test]
    fn a_tiny_expected_time_does_not_overflow_the_repetition_count() {
        assert_eq!(reps_for(1e-12).unwrap(), u32::MAX);
    }

    #[test]
    fn decode_command_line_repeats_the_stream_count() {
        let mut t = tools();
        t.extra = vec!["-fa".into(), "on".into()];
        assert_eq!(
            decode_argv(&t, 128, 128, 8).unwrap(),
            s(&[
                "/b/llama-batched-bench",
                "-m",
                "/m.gguf",
                "-ngl",
                "99",
                "-c",
                "2048",
                "-npp",
                "128",
                "-ntg",
                "128",
                "-npl",
                "8,8,8,8,8,8,8",
                "--output-format",
                "jsonl",
                "-fa",
                "on",
            ])
        );
    }

    #[test]
    fn decode_context_overflow_is_an_error() {
        assert!(decode_argv(&tools(), u32::MAX, 1, 1).is_err());
        assert!(decode_argv(&tools(), 1 << 20, 1 << 20, 1 << 12).is_err());
    }

    #[test]
    fn perplexity_plain_and_kld_command_lines() {
        assert_eq!(
            quality_argv(&tools(), Path::new("/t.txt"), 4, None),
            s(&[
                "/b/llama-perplexity",
                "-m",
                "/m.gguf",
                "-ngl",
                "99",
                "-f",
                "/t.txt",
                "-c",
                "512",
                "--chunks",
                "4"
            ])
        );
        let kld = quality_argv(
            &tools(),
            Path::new("/t.txt"),
            50,
            Some(Path::new("/base.bin")),
        );
        assert_eq!(
            &kld[kld.len() - 3..],
            s(&["--kl-divergence-base", "/base.bin", "--kl-divergence"]).as_slice()
        );
        assert!(kld.contains(&"50".to_string()));
    }

    #[test]
    fn reps_cover_one_second_of_timed_work() {
        assert_eq!(reps_for(0.125).unwrap(), 10); // ceil(1.0 / 0.125) = 8, plus 2 warm-ups
        assert_eq!(reps_for(0.5).unwrap(), 7); // 2 timed is below the minimum of 5
        assert_eq!(reps_for(2.0).unwrap(), 7); // one rep is enough: the minimum of 5 applies
        assert!(reps_for(0.0).is_err());
        assert!(reps_for(f64::NAN).is_err());
    }

    #[test]
    fn timed_reps_drop_the_warmups() {
        let v = timed_reps(&[
            1_000_000_000,
            2_000_000_000,
            3_000_000_000,
            4_000_000_000,
            5_000_000_000,
        ])
        .unwrap();
        assert_eq!(v, vec![3.0, 4.0, 5.0]);
        assert!(timed_reps(&[1, 2]).is_err());
    }

    fn rec(pp: u32, tg: u32, b: u32, s_tg: f64) -> Batched {
        Batched {
            pp,
            tg,
            b,
            t_pp_s: 0.5,
            s_pp: 1.0,
            t_tg_s: 1.0,
            s_tg,
        }
    }

    #[test]
    fn decode_keeps_the_last_five_of_seven_records() {
        let recs: Vec<Batched> = (0..7).map(|i| rec(128, 128, 8, i as f64)).collect();
        let timed = timed_decode(&recs, 128, 128, 8).unwrap();
        assert_eq!(timed.len(), 5);
        assert_eq!(timed[0].s_tg, 2.0);
        assert_eq!(decode_tok_s(timed), Some(4.0));
        assert_eq!(decode_span_ns(timed), 5 * 1_500_000_000);
    }

    #[test]
    fn decode_rejects_short_or_foreign_records() {
        let six: Vec<Batched> = (0..6).map(|_| rec(128, 128, 8, 1.0)).collect();
        assert!(timed_decode(&six, 128, 128, 8).is_err());
        let mut seven: Vec<Batched> = (0..7).map(|_| rec(128, 128, 8, 1.0)).collect();
        seven[4].tg = 64;
        assert!(timed_decode(&seven, 128, 128, 8).is_err());
    }

    #[test]
    fn prefill_speed_is_tokens_over_time() {
        assert_eq!(prefill_tok_s(&[0.5, 1.0, 0.25], 512), Some(1024.0));
        assert_eq!(prefill_span_ns(&[0.5, 0.25]), 750_000_000);
    }

    fn sample(mono_ns: u64, busy: Option<f64>) -> Sample {
        Sample {
            mono_ns,
            mem_clock: None,
            core_clock: None,
            limit_a: None,
            limit_b: None,
            power: None,
            hot: None,
            memt: None,
            busy,
        }
    }

    #[test]
    fn tail_window_ends_at_the_last_busy_sample() {
        let v = [
            sample(1_000, Some(95.0)),
            sample(2_000, Some(10.0)),
            sample(5_000, Some(92.0)),
            sample(6_000, Some(40.0)),
        ];
        assert_eq!(
            tail_window(&v, 90.0, 2_000),
            Some(Window::Marked(vec![(3_000, 5_000)]))
        );
    }

    #[test]
    fn tail_window_does_not_go_below_zero() {
        let v = [sample(1_000, Some(95.0))];
        assert_eq!(
            tail_window(&v, 90.0, 9_000),
            Some(Window::Marked(vec![(0, 1_000)]))
        );
    }

    #[test]
    fn tail_window_needs_a_busy_sample() {
        let v = [sample(1_000, Some(20.0)), sample(2_000, None)];
        assert_eq!(tail_window(&v, 90.0, 500), None);
        assert_eq!(tail_window(&[], 90.0, 500), None);
    }

    // Builds a GGUF header with the given key/value blobs and tensors (dims, ggml type).
    fn gguf(kv: &[Vec<u8>], tensors: &[(&[u64], u32)]) -> Vec<u8> {
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend((tensors.len() as u64).to_le_bytes());
        b.extend((kv.len() as u64).to_le_bytes());
        for k in kv {
            b.extend(k);
        }
        for (i, (dims, ty)) in tensors.iter().enumerate() {
            let name = format!("t{i}");
            b.extend((name.len() as u64).to_le_bytes());
            b.extend(name.as_bytes());
            b.extend((dims.len() as u32).to_le_bytes());
            for d in dims.iter() {
                b.extend(d.to_le_bytes());
            }
            b.extend(ty.to_le_bytes());
            b.extend(0u64.to_le_bytes());
        }
        b
    }

    fn kv_str(key: &str, val: &str) -> Vec<u8> {
        let mut b = (key.len() as u64).to_le_bytes().to_vec();
        b.extend(key.as_bytes());
        b.extend(8u32.to_le_bytes());
        b.extend((val.len() as u64).to_le_bytes());
        b.extend(val.as_bytes());
        b
    }

    #[test]
    fn gguf_picks_the_type_with_most_bytes_not_most_elements() {
        // F32 1000 elements = 4000 bytes; Q4_0 1024 elements = 576 bytes.
        let h = gguf(&[], &[(&[100, 10], 0), (&[32, 32], 2)]);
        assert_eq!(gguf_weight_type_from(&h[..]).unwrap(), "F32");
    }

    #[test]
    fn gguf_sums_tensors_of_one_type() {
        let h = gguf(&[], &[(&[64, 64], 1), (&[64, 64], 8), (&[64, 64], 8)]);
        // F16 4096 elements = 8192 bytes; two Q8_0 = 2 * 4352 = 8704 bytes.
        assert_eq!(gguf_weight_type_from(&h[..]).unwrap(), "Q8_0");
    }

    #[test]
    fn gguf_ignores_vectors_and_skips_key_values_of_any_kind() {
        let arr_str = {
            let mut b = (3u64).to_le_bytes().to_vec();
            b.extend(b"arr");
            b.extend(9u32.to_le_bytes());
            b.extend(8u32.to_le_bytes());
            b.extend(2u64.to_le_bytes());
            for s in ["ab", "cde"] {
                b.extend((s.len() as u64).to_le_bytes());
                b.extend(s.as_bytes());
            }
            b
        };
        let arr_u32 = {
            let mut b = (3u64).to_le_bytes().to_vec();
            b.extend(b"u32");
            b.extend(9u32.to_le_bytes());
            b.extend(4u32.to_le_bytes());
            b.extend(3u64.to_le_bytes());
            b.extend([1u8; 12]);
            b
        };
        let h = gguf(
            &[kv_str("general.name", "x"), arr_str, arr_u32],
            &[(&[4096], 0), (&[256, 8], 12)],
        );
        assert_eq!(gguf_weight_type_from(&h[..]).unwrap(), "Q4_K");
    }

    #[test]
    fn gguf_rejects_unknown_type_mixed_blocks_and_bad_headers() {
        assert!(gguf_weight_type_from(&gguf(&[], &[(&[64, 64], 99)])[..]).is_err());
        assert!(gguf_weight_type_from(&gguf(&[], &[(&[100, 10], 8)])[..]).is_err()); // 1000 is not 32-blocks
        assert!(gguf_weight_type_from(&b"GGML"[..]).is_err());
        let mut h = gguf(&[], &[(&[64, 64], 1)]);
        h.truncate(h.len() - 4);
        assert!(gguf_weight_type_from(&h[..]).is_err());
        assert!(gguf_weight_type_from(&gguf(&[], &[(&[64], 1)])[..]).is_err()); // no matrices
    }

    #[test]
    fn gguf_reads_fp8_e4m3_files() {
        // As the study's FP8 files: FP8 matrices (4096 bytes) beside a smaller F32 one (400 bytes).
        let h = gguf(&[], &[(&[64, 64], 43), (&[10, 10], 0)]);
        assert_eq!(gguf_weight_type_from(&h[..]).unwrap(), "F8_E4M3");
    }

    #[test]
    fn gguf_refuses_a_tie() {
        let h = gguf(&[], &[(&[64, 64], 1), (&[64, 64], 30)]);
        assert!(gguf_weight_type_from(&h[..]).is_err());
    }
}
