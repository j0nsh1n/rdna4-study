//! Checks on the client's first HTTP header block.
//!
//! The proxy only listens on loopback, but any web page in a local browser can
//! still reach it. A page that talks to `127.0.0.1:11435` sends its own `Host`
//! or `Origin`, and browsers mark such requests `Sec-Fetch-Site: cross-site`.
//! Requests from local tools (curl, SDKs) either carry no such headers or name
//! localhost, so they pass.

/// Largest client header block inspected before forwarding starts.
pub const HEADER_MAX: usize = 16 * 1024;

const ALLOWED_HOSTS: [&str; 3] = ["localhost", "127.0.0.1", "::1"];

/// Returns `Ok(())` when the header block may be forwarded to the backend.
///
/// Fails closed: anything that is not a complete HTTP/1.x request head (no
/// bytes, a cut-off head, a TLS ClientHello, any non-HTTP data) is refused,
/// because its headers cannot be judged. A block that fills [HEADER_MAX]
/// without ending is refused too, because a web page can force that with a
/// long URL.
pub fn check(head: &[u8]) -> Result<(), String> {
    if head.len() >= HEADER_MAX && header_end(head).is_none() {
        return Err(format!("header block exceeds {HEADER_MAX} bytes"));
    }
    let Some(headers) = parse_headers(head) else {
        return Err(format!(
            "no complete HTTP header block in {} bytes",
            head.len()
        ));
    };

    for (name, value) in &headers {
        match name.as_str() {
            "host" => {
                if !host_allowed(value) {
                    return Err(format!("Host {value:?} is not localhost"));
                }
            }
            "origin" => {
                if !origin_allowed(value) {
                    return Err(format!("Origin {value:?} is not localhost"));
                }
            }
            "sec-fetch-site" => {
                let site = value.to_ascii_lowercase();
                if site == "cross-site" || site == "same-site" {
                    return Err(format!("Sec-Fetch-Site: {site}"));
                }
            }
            _ => {}
        }
    }
    Ok(())
}

/// Offset of the blank line that ends the header block.
pub fn header_end(bytes: &[u8]) -> Option<usize> {
    let find = |needle: &[u8]| bytes.windows(needle.len()).position(|w| w == needle);
    find(b"\r\n\r\n").into_iter().chain(find(b"\n\n")).min()
}

/// Splits a complete header block into lower-cased name/value pairs.
/// Returns `None` when the bytes are not an HTTP/1.x request head.
fn parse_headers(head: &[u8]) -> Option<Vec<(String, String)>> {
    // Only the head is decoded, and lossily: a binary body or a Latin-1 header
    // value must not switch the check off.
    let text = String::from_utf8_lossy(&head[..header_end(head)?]);
    let mut lines = text.split('\n').map(|line| line.trim_end_matches('\r'));

    let request_line = lines.next()?;
    let mut parts = request_line.split(' ');
    let (_method, _target, version) = (parts.next()?, parts.next()?, parts.next()?);
    if parts.next().is_some() || !version.starts_with("HTTP/") {
        return None;
    }

    let mut headers: Vec<(String, String)> = Vec::new();
    for line in lines {
        if line.is_empty() {
            break;
        }
        if line.starts_with([' ', '\t']) {
            // Obsolete line folding: the continuation belongs to the value above.
            if let Some(last) = headers.last_mut() {
                last.1.push(' ');
                last.1.push_str(line.trim());
            }
            continue;
        }
        let Some((name, value)) = line.split_once(':') else {
            continue;
        };
        headers.push((name.trim().to_ascii_lowercase(), value.trim().to_string()));
    }
    Some(headers)
}

/// `host[:port]`, `[v6][:port]` or a bare host.
///
/// The host must be one of [ALLOWED_HOSTS], and whatever follows it must be
/// empty or a colon and one or more ASCII digits, so `[::1]evil.example` and
/// `localhost:` cannot ride on an allowed host name.
fn host_allowed(value: &str) -> bool {
    let value = value.trim();
    let Some((host, rest)) = split_host(value) else {
        return false;
    };
    if !ALLOWED_HOSTS.contains(&host.to_ascii_lowercase().as_str()) {
        return false;
    }
    match rest.strip_prefix(':') {
        Some(port) => !port.is_empty() && port.bytes().all(|b| b.is_ascii_digit()),
        None => rest.is_empty(),
    }
}

/// Splits a host token from the remainder that starts right after it, which is
/// either empty or begins with `:`. Bracket hosts end at their closing `]`.
fn split_host(value: &str) -> Option<(&str, &str)> {
    if let Some(rest) = value.strip_prefix('[') {
        let end = rest.find(']')?;
        return Some((&rest[..end], &rest[end + 1..]));
    }
    match value.find(':') {
        Some(end) => Some((&value[..end], &value[end..])),
        None => Some((value, "")),
    }
}

/// `scheme://host[:port]`. The scheme must be `http` or `https`, and the part
/// after `://` must be nothing but the host, because anything else (userinfo,
/// a path, a query, a fragment) can smuggle in another origin.
fn origin_allowed(value: &str) -> bool {
    let value = value.trim();
    let Some((scheme, rest)) = value.split_once("://") else {
        return false;
    };
    if !scheme.eq_ignore_ascii_case("http") && !scheme.eq_ignore_ascii_case("https") {
        return false;
    }
    if rest.contains(['@', '/', '?', '#']) {
        return false;
    }
    host_allowed(rest)
}

#[cfg(test)]
mod tests {
    use super::check;

    fn req(headers: &str) -> Vec<u8> {
        format!("GET /v1/models HTTP/1.1\r\n{headers}\r\n").into_bytes()
    }

    #[test]
    fn empty_and_non_http_blocks_are_rejected() {
        // Nothing can be judged, so nothing is forwarded.
        assert!(check(b"").is_err());
        assert!(check(b"hello proxy").is_err());
        // TLS ClientHello: binary, not a request head.
        assert!(check(&[0x16, 0x03, 0x01, 0x00, 0xa5, 0xff, 0x00]).is_err());
        // A request head that never reached its blank line is not judged.
        assert!(check(b"GET / HTTP/1.1\r\nHost: evil.example\r\n").is_err());
    }

    #[test]
    fn local_hosts_pass() {
        for host in [
            "localhost",
            "localhost:11435",
            "LOCALHOST:11435",
            "127.0.0.1",
            "127.0.0.1:11435",
            "[::1]",
            "[::1]:11435",
        ] {
            let head = req(&format!("Host: {host}\r\n"));
            assert!(check(&head).is_ok(), "Host {host} should pass");
        }
    }

    #[test]
    fn non_local_hosts_are_rejected() {
        for host in [
            "evil.example",
            "evil.example:11435",
            "127.0.0.2:11435",
            "localhost.evil.example",
            "0.0.0.0:11435",
            "[::2]:11435",
        ] {
            let head = req(&format!("Host: {host}\r\n"));
            assert!(check(&head).is_err(), "Host {host} should be rejected");
        }
    }

    #[test]
    fn nothing_may_follow_an_allowed_host() {
        for host in [
            "[::1]evil.example",
            "[::1].evil.example:11435",
            "localhost:",
            "localhost:abc",
            "localhost:11 435",
            "127.0.0.1:",
            "127.0.0.1:11435x",
            "localhost:11435:80",
        ] {
            let head = req(&format!("Host: {host}\r\n"));
            assert!(check(&head).is_err(), "Host {host} should be rejected");
        }
    }

    #[test]
    fn absent_host_passes() {
        // HTTP/1.0 and SDK clients may omit Host entirely.
        assert!(check(b"GET /v1/models HTTP/1.0\r\n\r\n").is_ok());
        assert!(check(
            b"POST /v1/chat/completions HTTP/1.1\r\nContent-Type: application/json\r\n\r\n"
        )
        .is_ok());
    }

    #[test]
    fn origin_must_be_local() {
        for origin in [
            "http://localhost:3000",
            "https://localhost:3443",
            "HTTPS://LOCALHOST",
            "http://127.0.0.1:3000",
            "http://[::1]:8080",
        ] {
            let head = req(&format!("Origin: {origin}\r\n"));
            assert!(check(&head).is_ok(), "Origin {origin} should pass");
        }
        for origin in [
            "http://evil.example",
            "https://evil.example:443",
            "null",
            "chrome-extension://abcdef",
            "chrome-extension://localhost",
            "ftp://localhost",
            "http://evil.example@localhost",
            "http://localhost/path",
            "http://localhost?query",
            "http://localhost#fragment",
            "http://[::1]evil.example",
        ] {
            let head = req(&format!("Origin: {origin}\r\n"));
            assert!(check(&head).is_err(), "Origin {origin} should be rejected");
        }
    }

    #[test]
    fn cross_site_fetch_metadata_is_rejected() {
        for site in ["cross-site", "Cross-Site", "same-site"] {
            let head = req(&format!("Sec-Fetch-Site: {site}\r\n"));
            assert!(
                check(&head).is_err(),
                "Sec-Fetch-Site {site} should be rejected"
            );
        }
        for site in ["same-origin", "none"] {
            let head = req(&format!("Sec-Fetch-Site: {site}\r\n"));
            assert!(check(&head).is_ok(), "Sec-Fetch-Site {site} should pass");
        }
    }

    #[test]
    fn header_names_are_case_insensitive() {
        assert!(check(&req("HOST: evil.example\r\n")).is_err());
        assert!(check(&req("host: localhost:11435\r\n")).is_ok());
        assert!(check(&req("ORIGIN: http://evil.example\r\n")).is_err());
    }

    #[test]
    fn multiple_host_headers_are_all_checked() {
        assert!(check(&req("Host: localhost\r\nHost: evil.example\r\n")).is_err());
    }

    #[test]
    fn binary_body_does_not_hide_the_headers() {
        let mut head = b"POST / HTTP/1.1\r\nOrigin: http://evil.example\r\n\r\n".to_vec();
        head.extend_from_slice(&[0xff, 0xfe]);
        assert!(check(&head).is_err());
        assert!(check(b"GET / HTTP/1.1\r\nAccept: \xe9\r\nHost: evil.example\r\n\r\n").is_err());
    }

    #[test]
    fn oversized_unterminated_head_is_rejected() {
        let head = format!("GET /{} HTTP/1.1", "a".repeat(super::HEADER_MAX)).into_bytes();
        assert!(check(&head).is_err());
    }

    #[test]
    fn folded_header_values_are_joined() {
        assert!(check(&req("Host: localhost\r\n Origin: http://evil.example\r\n")).is_err());
    }
}
