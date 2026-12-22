//! Command-line parsing. Everything is hand-rolled because the crate must not
//! use any dependency.

use std::ffi::{OsStr, OsString};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::time::Duration;

pub const DEFAULT_READY_TIMEOUT_SECS: u64 = 120;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Config {
    pub listen: SocketAddr,
    pub backend: SocketAddr,
    pub idle: Duration,
    pub block_names: Vec<String>,
    pub block_suffix: Option<String>,
    /// Programs that do not block by themselves. A matching process is ignored
    /// when every name it matched is in this list.
    pub allow_names: Vec<String>,
    pub ready_timeout: Duration,
    pub pid_file: Option<PathBuf>,
    /// Lock files whose held exclusive lock means "blocking process present".
    pub block_locks: Vec<PathBuf>,
    /// `argv` of the backend command, exactly as given after `--`.
    pub command: Vec<OsString>,
}

pub fn usage() -> &'static str {
    "usage: ondemand-proxy --listen ADDR:PORT --backend ADDR:PORT --idle-secs N --block-names a,b,c\n\
     [--block-suffix .exe] [--allow-names a,b,c] [--ready-timeout-secs 120] [--pid-file PATH] [--block-lock PATH]...\n\
     -- COMMAND [ARGS...]\n\
     --listen and --backend must be loopback addresses."
}

/// Parses the arguments that follow the program name (i.e. `argv[1..]`).
pub fn parse_args(args: Vec<OsString>) -> Result<Config, String> {
    let mut listen = None;
    let mut backend = None;
    let mut idle = None;
    let mut block_names = None;
    let mut block_suffix = None;
    let mut allow_names = Vec::new();
    let mut ready_timeout = None;
    let mut pid_file = None;
    let mut block_locks = Vec::new();
    let mut command = None;

    let mut i = 0;
    while i < args.len() {
        let arg = &args[i];
        if arg.as_os_str() == OsStr::new("--") {
            let rest = args[i + 1..].to_vec();
            if rest.is_empty() {
                return Err("empty backend command: nothing follows --".to_string());
            }
            command = Some(rest);
            break;
        }

        let flag = arg.to_string_lossy().into_owned();
        match flag.as_str() {
            "--listen" => {
                let value = take_value(&args, i, "--listen")?;
                listen = Some(parse_addr("--listen", &value)?);
                i += 2;
            }
            "--backend" => {
                let value = take_value(&args, i, "--backend")?;
                backend = Some(parse_addr("--backend", &value)?);
                i += 2;
            }
            "--idle-secs" => {
                let value = take_value(&args, i, "--idle-secs")?;
                idle = Some(parse_secs("--idle-secs", &value)?);
                i += 2;
            }
            "--ready-timeout-secs" => {
                let value = take_value(&args, i, "--ready-timeout-secs")?;
                ready_timeout = Some(parse_secs("--ready-timeout-secs", &value)?);
                i += 2;
            }
            "--block-names" => {
                let value = take_value(&args, i, "--block-names")?;
                block_names = Some(parse_block_names(&value));
                i += 2;
            }
            "--block-suffix" => {
                let value = take_value(&args, i, "--block-suffix")?;
                let text = value.to_string_lossy().into_owned();
                block_suffix = if text.is_empty() { None } else { Some(text) };
                i += 2;
            }
            "--allow-names" => {
                let value = take_value(&args, i, "--allow-names")?;
                allow_names = parse_block_names(&value);
                i += 2;
            }
            "--pid-file" => {
                let value = take_value(&args, i, "--pid-file")?;
                pid_file = Some(PathBuf::from(value));
                i += 2;
            }
            "--block-lock" => {
                let value = take_value(&args, i, "--block-lock")?;
                block_locks.push(PathBuf::from(value));
                i += 2;
            }
            other if other.starts_with('-') => {
                return Err(format!("unknown option {other}"));
            }
            other => {
                return Err(format!(
                    "unexpected argument {other}: the backend command must follow --"
                ));
            }
        }
    }

    let config = Config {
        listen: listen.ok_or_else(|| "missing required --listen".to_string())?,
        backend: backend.ok_or_else(|| "missing required --backend".to_string())?,
        idle: idle.ok_or_else(|| "missing required --idle-secs".to_string())?,
        block_names: block_names.ok_or_else(|| "missing required --block-names".to_string())?,
        block_suffix,
        allow_names,
        ready_timeout: ready_timeout.unwrap_or(Duration::from_secs(DEFAULT_READY_TIMEOUT_SECS)),
        pid_file,
        block_locks,
        command: command.ok_or_else(|| "missing -- before the backend command".to_string())?,
    };

    // A name in both lists would let the allow entry undo the block with no warning.
    for allow in &config.allow_names {
        if let Some(block) = config
            .block_names
            .iter()
            .find(|block| block.eq_ignore_ascii_case(allow))
        {
            return Err(format!(
                "--allow-names entry {allow:?} matches --block-names entry {block:?}; remove it from one list"
            ));
        }
    }
    Ok(config)
}

fn take_value(args: &[OsString], i: usize, name: &str) -> Result<OsString, String> {
    args.get(i + 1)
        .cloned()
        .ok_or_else(|| format!("{name} requires a value"))
}

fn parse_addr(name: &str, value: &OsStr) -> Result<SocketAddr, String> {
    let text = value.to_string_lossy();
    let addr: SocketAddr = text
        .parse()
        .map_err(|_| format!("{name}: invalid socket address {text:?}"))?;
    // A proxy on a public or all-interfaces address would expose the model to
    // the network, so only loopback is accepted.
    if !addr.ip().is_loopback() {
        return Err(format!(
            "{name}: {addr} is not loopback (use 127.0.0.1 or [::1])"
        ));
    }
    Ok(addr)
}

fn parse_secs(name: &str, value: &OsStr) -> Result<Duration, String> {
    let text = value.to_string_lossy();
    let secs: u64 = text
        .parse()
        .map_err(|_| format!("{name}: invalid number of seconds {text:?}"))?;
    Ok(Duration::from_secs(secs))
}

fn parse_block_names(value: &OsStr) -> Vec<String> {
    value
        .to_string_lossy()
        .split(',')
        .map(str::trim)
        .filter(|name| !name.is_empty())
        .map(str::to_string)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn argv(items: &[&str]) -> Vec<OsString> {
        items.iter().map(OsString::from).collect()
    }

    const BASE: &[&str] = &[
        "--listen",
        "127.0.0.1:9000",
        "--backend",
        "127.0.0.1:9001",
        "--idle-secs",
        "5",
        "--block-names",
        "Steam,steamwebhelper",
        "--",
        "python3",
        "-c",
        "print(1)",
    ];

    #[test]
    fn parses_all_options_and_keeps_command_verbatim() {
        let config = parse_args(argv(&[
            "--block-suffix",
            ".exe",
            "--pid-file",
            "/run/ondemand.pid",
            "--block-lock",
            "/run/game.lock",
            "--block-lock",
            "/run/vr.lock",
            "--listen",
            "127.0.0.1:9000",
            "--backend",
            "127.0.0.1:9001",
            "--ready-timeout-secs",
            "3",
            "--idle-secs",
            "5",
            "--block-names",
            "Steam,steamwebhelper",
            "--",
            "python3",
            "-c",
            "print(1)",
            "--weird-looking-arg",
        ]))
        .expect("valid arguments");
        assert_eq!(config.listen, "127.0.0.1:9000".parse().unwrap());
        assert_eq!(config.backend, "127.0.0.1:9001".parse().unwrap());
        assert_eq!(config.idle, Duration::from_secs(5));
        assert_eq!(config.block_names, vec!["Steam", "steamwebhelper"]);
        assert_eq!(config.block_suffix.as_deref(), Some(".exe"));
        assert_eq!(config.ready_timeout, Duration::from_secs(3));
        assert_eq!(config.pid_file, Some(PathBuf::from("/run/ondemand.pid")));
        assert_eq!(
            config.block_locks,
            vec![
                PathBuf::from("/run/game.lock"),
                PathBuf::from("/run/vr.lock")
            ]
        );
        assert_eq!(
            config.command,
            argv(&["python3", "-c", "print(1)", "--weird-looking-arg"])
        );
    }

    #[test]
    fn ready_timeout_defaults_to_120s() {
        let config = parse_args(argv(BASE)).expect("valid arguments");
        assert_eq!(config.ready_timeout, Duration::from_secs(120));
        assert_eq!(config.block_suffix, None);
        assert_eq!(config.pid_file, None);
        assert!(config.block_locks.is_empty());
    }

    #[test]
    fn non_loopback_addresses_are_refused() {
        for (flag, bad) in [
            ("--listen", "0.0.0.0:9000"),
            ("--listen", "192.168.1.5:9000"),
            ("--listen", "[::]:9000"),
            ("--backend", "0.0.0.0:9001"),
            ("--backend", "10.0.0.2:9001"),
        ] {
            let mut items = BASE.to_vec();
            let pos = items.iter().position(|arg| *arg == flag).unwrap();
            items[pos + 1] = bad;
            let err = parse_args(argv(&items)).unwrap_err();
            assert!(
                err.contains("not loopback"),
                "{flag} {bad}: unexpected error: {err}"
            );
        }
    }

    #[test]
    fn loopback_ipv6_addresses_are_accepted() {
        let mut items = BASE.to_vec();
        let pos = items.iter().position(|arg| *arg == "--listen").unwrap();
        items[pos + 1] = "[::1]:9000";
        let config = parse_args(argv(&items)).expect("loopback IPv6 listen");
        assert_eq!(config.listen, "[::1]:9000".parse().unwrap());
    }

    #[test]
    fn missing_double_dash_is_an_error() {
        let items = &BASE[..BASE.len() - 3];
        let err = parse_args(argv(items)).unwrap_err();
        assert!(err.contains("--"), "unexpected error: {err}");
    }

    #[test]
    fn empty_command_is_an_error() {
        let err = parse_args(argv(&[
            "--listen",
            "127.0.0.1:9000",
            "--backend",
            "127.0.0.1:9001",
            "--idle-secs",
            "5",
            "--block-names",
            "Steam",
            "--",
        ]))
        .unwrap_err();
        assert!(
            err.contains("empty backend command"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn bad_numbers_are_errors() {
        let mut items = BASE.to_vec();
        let pos = items.iter().position(|a| *a == "5").unwrap();
        items[pos] = "not-a-number";
        assert!(parse_args(argv(&items)).is_err());

        let mut items = BASE.to_vec();
        let pos = items.iter().position(|a| *a == "--").unwrap();
        items.splice(pos..pos, ["--ready-timeout-secs", "soon"]);
        assert!(parse_args(argv(&items)).is_err());

        let mut items = BASE.to_vec();
        let pos = items.iter().position(|a| *a == "127.0.0.1:9000").unwrap();
        items[pos] = "not-an-address";
        assert!(parse_args(argv(&items)).is_err());
    }

    #[test]
    fn unknown_option_and_missing_value_are_errors() {
        let mut items = BASE.to_vec();
        let pos = items.iter().position(|a| *a == "--").unwrap();
        items.splice(pos..pos, ["--bogus"]);
        let err = parse_args(argv(&items)).unwrap_err();
        assert!(err.contains("unknown option"), "unexpected error: {err}");

        assert!(parse_args(argv(&["--listen"])).is_err());
        assert!(parse_args(argv(&["--block-names"])).is_err());
    }

    #[test]
    fn positional_before_double_dash_is_an_error() {
        let err = parse_args(argv(&["stray", "--"])).unwrap_err();
        assert!(
            err.contains("unexpected argument"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn allow_names_parse_as_a_comma_list_and_default_to_empty() {
        assert!(parse_args(argv(BASE))
            .expect("valid")
            .allow_names
            .is_empty());

        let mut items = BASE.to_vec();
        let pos = items.iter().position(|a| *a == "--").unwrap();
        items.splice(
            pos..pos,
            ["--allow-names", " dxc.exe, ,DXV.exe,dxil_asm.exe,"],
        );
        let config = parse_args(argv(&items)).expect("valid arguments");
        assert_eq!(
            config.allow_names,
            vec!["dxc.exe", "DXV.exe", "dxil_asm.exe"]
        );

        let mut items = BASE.to_vec();
        items.splice(0..0, ["--allow-names", ","]);
        assert!(parse_args(argv(&items))
            .expect("valid")
            .allow_names
            .is_empty());

        assert!(parse_args(argv(&["--allow-names"])).is_err());
    }

    /// BASE with `--block-names` set to `block`, and `--allow-names allow`
    /// placed before or after it.
    fn with_lists(block: &str, allow: &str, allow_first: bool) -> Result<Config, String> {
        let mut items = BASE.to_vec();
        let pos = items.iter().position(|a| *a == "--block-names").unwrap();
        items[pos + 1] = block;
        let at = if allow_first { pos } else { pos + 2 };
        items.splice(at..at, ["--allow-names", allow]);
        parse_args(argv(&items))
    }

    #[test]
    fn a_name_in_both_lists_is_refused_in_either_flag_order() {
        for allow_first in [false, true] {
            let err = with_lists("wine,gamescope", "dxc.exe,gamescope", allow_first).unwrap_err();
            assert!(
                err.contains("\"gamescope\"")
                    && err.contains("--block-names")
                    && err.contains("--allow-names"),
                "allow_first={allow_first}: unexpected error: {err}"
            );
        }
        let err = with_lists(" wine , gamescope", "gamescope ,x", false).unwrap_err();
        assert!(err.contains("\"gamescope\""), "unexpected error: {err}");
    }

    #[test]
    fn the_clash_check_ignores_ascii_case() {
        let err = with_lists("wine", "WINE", false).unwrap_err();
        assert!(
            err.contains("\"WINE\"") && err.contains("\"wine\""),
            "unexpected error: {err}"
        );
        let err = with_lists("Wine", "wINE", false).unwrap_err();
        assert!(
            err.contains("\"wINE\"") && err.contains("\"Wine\""),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn several_clashes_name_the_first_allow_entry() {
        let err = with_lists("a,b,c", "c,b", false).unwrap_err();
        assert!(err.contains("\"c\""), "unexpected error: {err}");
    }

    #[test]
    fn empty_lists_never_clash() {
        assert!(with_lists("Steam", ",", false).is_ok());
        assert!(with_lists(",", ",", false).is_ok());
        assert!(with_lists(",", "dxc.exe", false).is_ok());
    }

    #[test]
    fn llm_serve_sh_lists_still_parse() {
        let config = with_lists(
            "wine,wine64,wine64-preloader,wineserver,gamescope,proton",
            "dxc.exe,dxv.exe,dxil_asm.exe",
            false,
        )
        .expect("llm-serve.sh lists must parse");
        assert_eq!(
            config.block_names,
            vec![
                "wine",
                "wine64",
                "wine64-preloader",
                "wineserver",
                "gamescope",
                "proton"
            ]
        );
        assert_eq!(
            config.allow_names,
            vec!["dxc.exe", "dxv.exe", "dxil_asm.exe"]
        );
    }

    #[test]
    fn empty_block_names_mean_no_name_blocking() {
        let mut items = BASE.to_vec();
        let pos = items
            .iter()
            .position(|a| *a == "Steam,steamwebhelper")
            .unwrap();
        items[pos] = ",";
        let config = parse_args(argv(&items)).expect("valid arguments");
        assert!(config.block_names.is_empty());
    }
}
