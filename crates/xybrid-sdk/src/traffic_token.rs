//! Traffic token for registry analytics.
//!
//! Xybrid's own machines, coding-agent sandboxes, CI jobs and monitors hold a
//! traffic token, so the registry can tell their requests from outside use. The
//! registry checks the token after it has answered and only labels the
//! request's analytics event: a token grants nothing and changes no response,
//! rate limit or route. Outside developers have no token and need none.
//!
//! The token comes from `XYBRID_TRAFFIC_TOKEN`, or else from the first line of
//! `~/.config/xybrid/traffic-token`, read at run time on the first registry
//! call and cached for the process, like [`crate::ci`]. Nothing is read at
//! build time, so no token can ship inside a binary. The SDK sends it as
//! [`TRAFFIC_TOKEN_HEADER`] on registry metadata requests to Xybrid's own
//! registry hosts only: never to a custom registry URL, never on a model
//! download, and never when telemetry is opted out
//! ([`crate::telemetry_optout`]). A value that is empty, longer than
//! [`MAX_TOKEN_LEN`] bytes or holds a character outside `[A-Za-z0-9._-]` is not
//! sent. The value is never logged, and [`TrafficToken`]'s `Debug` output
//! redacts it.

use std::fmt;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// Request header carrying the traffic token.
pub(crate) const TRAFFIC_TOKEN_HEADER: &str = "X-Xybrid-Traffic-Token";

/// Environment variable holding the token. Wins over the file.
const TOKEN_ENV_VAR: &str = "XYBRID_TRAFFIC_TOKEN";

/// The token file, relative to the home directory.
const TOKEN_FILE: &str = ".config/xybrid/traffic-token";

/// Longest token sent, in bytes. A GitHub OIDC token is about 1.2 KB, an
/// opaque `xyt_` token 47 bytes.
const MAX_TOKEN_LEN: usize = 4096;

/// Hosts that receive the token: the registry, its fallback and staging.
const XYBRID_REGISTRY_HOSTS: &[&str] = &[
    "registry.xybrid.dev",
    "r2.xybrid.dev",
    "staging.registry.xybrid.dev",
];

/// A traffic token that passed the shape check. Its `Debug` output never
/// shows the value, and it has no `Display`.
pub(crate) struct TrafficToken(String);

impl TrafficToken {
    /// Trims `raw` and accepts it when it is 1 to [`MAX_TOKEN_LEN`] bytes of
    /// `[A-Za-z0-9._-]`.
    fn parse(raw: &str) -> Option<Self> {
        let value = raw.trim();
        let valid = !value.is_empty()
            && value.len() <= MAX_TOKEN_LEN
            && value
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'));
        valid.then(|| Self(value.to_string()))
    }

    /// The header value. Only [`apply_with`] puts it on the wire.
    fn expose(&self) -> &str {
        &self.0
    }
}

impl fmt::Debug for TrafficToken {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("TrafficToken(<redacted>)")
    }
}

static TOKEN: OnceLock<Option<TrafficToken>> = OnceLock::new();

/// The process's traffic token, read on first call and cached.
fn traffic_token() -> Option<&'static TrafficToken> {
    TOKEN
        .get_or_init(|| resolve(process_env, read_home_token_file))
        .as_ref()
}

/// Reads a variable from the process environment. A value that is not valid
/// UTF-8 holds a character a token cannot, so it is converted lossily and
/// refused by [`TrafficToken::parse`].
fn process_env(name: &str) -> Option<String> {
    std::env::var_os(name).map(|value| value.to_string_lossy().into_owned())
}

/// Pure decision behind [`traffic_token`]: the variable when it is set and not
/// blank, else the file's first line. Takes both sources as parameters so the
/// precedence can be tested without the process environment or the cache.
fn resolve(
    env: impl Fn(&str) -> Option<String>,
    file: impl FnOnce() -> Option<String>,
) -> Option<TrafficToken> {
    let (source, raw) = match env(TOKEN_ENV_VAR).filter(|value| !value.trim().is_empty()) {
        Some(value) => (TOKEN_ENV_VAR, value),
        None => (TOKEN_FILE, file()?),
    };
    let token = TrafficToken::parse(&raw);
    if token.is_none() {
        // Never the value itself.
        log::debug!(
            target: "xybrid_sdk",
            "traffic token in {source} is empty, too long or has characters outside [A-Za-z0-9._-]; none sent"
        );
    }
    token
}

/// First line of `~/.config/xybrid/traffic-token`, or `None` without a home
/// directory or the file.
fn read_home_token_file() -> Option<String> {
    read_token_file(&token_file_path()?)
}

fn token_file_path() -> Option<PathBuf> {
    dirs::home_dir().map(|home| home.join(TOKEN_FILE))
}

/// The first line of `path`, reading no more than a token's length. `None`
/// when the file is missing or unreadable, the line is not UTF-8, or the line
/// runs past the read limit.
fn read_token_file(path: &Path) -> Option<String> {
    // Room for the longest token, surrounding whitespace and the newline.
    const READ_LIMIT: u64 = MAX_TOKEN_LEN as u64 + 256;
    let mut bytes = Vec::new();
    File::open(path)
        .ok()?
        .take(READ_LIMIT)
        .read_to_end(&mut bytes)
        .ok()?;
    let line = match bytes.iter().position(|&b| b == b'\n') {
        Some(end) => &bytes[..end],
        // A line cut off by the limit is not the whole token.
        None if bytes.len() as u64 == READ_LIMIT => return None,
        None => &bytes[..],
    };
    std::str::from_utf8(line).ok().map(str::to_string)
}

/// Whether `url` is an HTTPS URL on one of [`XYBRID_REGISTRY_HOSTS`], on the
/// default port and without credentials.
fn is_xybrid_registry_url(url: &str) -> bool {
    let Ok(url) = url::Url::parse(url) else {
        return false;
    };
    url.scheme() == "https"
        && url.port().is_none()
        && url.username().is_empty()
        && url.password().is_none()
        && matches!(
            url.host(),
            Some(url::Host::Domain(host)) if XYBRID_REGISTRY_HOSTS.contains(&host)
        )
}

/// Add the process's traffic token to a registry metadata request, when
/// telemetry is not opted out and the request goes to a Xybrid registry host.
/// The token is read only then.
pub(crate) fn apply(req: ureq::Request, opted_out: bool) -> ureq::Request {
    apply_with(req, opted_out, traffic_token)
}

/// [`apply`] with the token source as a parameter, for tests.
fn apply_with<'a>(
    req: ureq::Request,
    opted_out: bool,
    token: impl FnOnce() -> Option<&'a TrafficToken>,
) -> ureq::Request {
    if opted_out || !is_xybrid_registry_url(req.url()) {
        return req;
    }
    match token() {
        Some(token) => req.set(TRAFFIC_TOKEN_HEADER, token.expose()),
        None => req,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    // Opaque-token shaped (47 bytes). Split so the repository's leak check,
    // which fails on any committed `xyt_` token, doesn't match the samples.
    const OPAQUE: &str = concat!("xyt_", "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA");
    const OTHER: &str = concat!("xyt_", "BBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBB");
    // The shape of a GitHub OIDC token: three base64url segments.
    const JWT: &str = "eyJhbGciOiJSUzI1NiJ9.eyJzdWIiOiJyZXBvIn0.c2lnbmF0dXJl-_";

    fn env_of<'a>(vars: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
        move |name| {
            vars.iter()
                .find(|(key, _)| *key == name)
                .map(|(_, value)| (*value).to_string())
        }
    }

    fn value(token: Option<TrafficToken>) -> Option<String> {
        token.map(|token| token.0)
    }

    #[test]
    fn opaque_and_oidc_tokens_are_accepted() {
        for raw in [OPAQUE, JWT, "a", &"a".repeat(MAX_TOKEN_LEN)] {
            assert_eq!(
                value(TrafficToken::parse(raw)).as_deref(),
                Some(raw),
                "{raw}"
            );
        }
        assert_eq!(
            value(TrafficToken::parse(&format!("  {OPAQUE}\r\n"))).as_deref(),
            Some(OPAQUE),
            "surrounding whitespace is trimmed"
        );
    }

    #[test]
    fn empty_long_or_odd_tokens_are_refused() {
        for raw in [
            String::new(),
            "   ".to_string(),
            "a".repeat(MAX_TOKEN_LEN + 1),
            format!("{OPAQUE} extra"),
            format!("{OPAQUE};binding=monitor"),
            format!("{OPAQUE}\r\nX-Injected: 1"),
            "Bearer xyt_abc".to_string(),
            "xyt_abc=".to_string(),
            "xyt_abc+/".to_string(),
            "xyt_caf\u{e9}".to_string(),
        ] {
            assert!(TrafficToken::parse(&raw).is_none(), "{raw:?}");
        }
    }

    #[test]
    fn debug_output_redacts_the_token() {
        let token = TrafficToken::parse(OPAQUE).unwrap();
        let shown = format!("{token:?} {:?} {token:#?}", Some(&token));
        assert!(!shown.contains("xyt_"), "{shown}");
        assert!(shown.contains("<redacted>"), "{shown}");
    }

    #[test]
    fn the_variable_wins_over_the_file() {
        let read = Cell::new(false);
        let token = resolve(env_of(&[(TOKEN_ENV_VAR, OPAQUE)]), || {
            read.set(true);
            Some(OTHER.to_string())
        });
        assert_eq!(value(token).as_deref(), Some(OPAQUE));
        assert!(!read.get(), "the file is not read when the variable is set");
    }

    #[test]
    fn an_unset_or_blank_variable_falls_back_to_the_file() {
        for env in [
            &[][..],
            &[(TOKEN_ENV_VAR, "")][..],
            &[(TOKEN_ENV_VAR, " \t")][..],
        ] {
            let token = resolve(env_of(env), || Some(OTHER.to_string()));
            assert_eq!(value(token).as_deref(), Some(OTHER), "{env:?}");
        }
    }

    #[test]
    fn an_invalid_variable_sends_nothing_rather_than_the_file() {
        // A variable someone set on purpose is never swapped for another token.
        let token = resolve(env_of(&[(TOKEN_ENV_VAR, "not a token")]), || {
            Some(OTHER.to_string())
        });
        assert!(token.is_none());
    }

    #[test]
    fn no_source_means_no_token() {
        assert!(resolve(env_of(&[]), || None).is_none());
        assert!(resolve(env_of(&[]), || Some("bad token".to_string())).is_none());
    }

    #[test]
    fn the_file_contributes_its_first_line() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("traffic-token");

        std::fs::write(&path, format!("  {OPAQUE}  \nsecond line\n")).unwrap();
        let line = read_token_file(&path);
        assert_eq!(
            value(line.as_deref().and_then(TrafficToken::parse)).as_deref(),
            Some(OPAQUE)
        );

        std::fs::write(&path, OPAQUE).unwrap();
        assert_eq!(
            read_token_file(&path).as_deref(),
            Some(OPAQUE),
            "no newline"
        );

        assert!(read_token_file(&dir.path().join("missing")).is_none());
    }

    #[test]
    fn an_overlong_or_binary_file_yields_no_token() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("traffic-token");

        std::fs::write(&path, "a".repeat(MAX_TOKEN_LEN * 3)).unwrap();
        assert!(read_token_file(&path).is_none(), "a line past the limit");

        std::fs::write(&path, [b'x', b'y', 0xff, 0xfe, b'\n']).unwrap();
        assert!(read_token_file(&path).is_none(), "not UTF-8");

        // Leading whitespace pushes a full-length token past the limit: the
        // cut-off line must not become a shorter, wrong token.
        std::fs::write(
            &path,
            format!("{}{}", " ".repeat(300), "a".repeat(MAX_TOKEN_LEN)),
        )
        .unwrap();
        assert!(read_token_file(&path).is_none(), "truncated line");
    }

    #[test]
    fn only_xybrid_registry_hosts_qualify() {
        for url in [
            "https://registry.xybrid.dev/v1/models",
            "https://r2.xybrid.dev/v1/models/kokoro-82m/resolve?platform=linux-x86_64",
            "https://staging.registry.xybrid.dev/v1/models/x",
            "https://REGISTRY.xybrid.dev/v1/models",
            "https://registry.xybrid.dev:443/v1/models",
        ] {
            assert!(is_xybrid_registry_url(url), "{url}");
        }
        for url in [
            "http://registry.xybrid.dev/v1/models",
            "https://registry.xybrid.dev:8443/v1/models",
            "https://user:pw@registry.xybrid.dev/v1/models",
            "https://registry.xybrid.dev.example.com/v1/models",
            "https://evilregistry.xybrid.dev/v1/models",
            "https://api.xybrid.dev/v1/models",
            "https://huggingface.co/org/repo/resolve/main/model.gguf",
            "https://registry.example.com/v1/models",
            "http://127.0.0.1:8080/v1/models",
            "not a url",
        ] {
            assert!(!is_xybrid_registry_url(url), "{url}");
        }
    }

    fn header(req: &ureq::Request) -> Option<&str> {
        req.header(TRAFFIC_TOKEN_HEADER)
    }

    #[test]
    fn the_token_goes_to_xybrid_registry_hosts_only() {
        let token = TrafficToken::parse(OPAQUE).unwrap();
        let agent = ureq::agent();

        let req = apply_with(
            agent.get("https://registry.xybrid.dev/v1/models"),
            false,
            || Some(&token),
        );
        assert_eq!(header(&req), Some(OPAQUE));
        assert_eq!(req.header("Authorization"), None, "never as a bearer");

        let read = Cell::new(false);
        for url in [
            "https://registry.example.com/v1/models",
            "http://127.0.0.1:1/v1/models",
            "https://huggingface.co/org/repo/resolve/main/model.gguf",
        ] {
            let req = apply_with(agent.get(url), false, || {
                read.set(true);
                Some(&token)
            });
            assert_eq!(header(&req), None, "{url}");
        }
        assert!(!read.get(), "no token is read for other hosts");
    }

    #[test]
    fn opting_out_sends_and_reads_no_token() {
        let token = TrafficToken::parse(OPAQUE).unwrap();
        let read = Cell::new(false);
        let req = apply_with(
            ureq::agent().get("https://registry.xybrid.dev/v1/models"),
            true,
            || {
                read.set(true);
                Some(&token)
            },
        );
        assert_eq!(header(&req), None);
        assert!(!read.get());
    }

    #[test]
    fn no_token_sends_no_header() {
        let req = apply_with(
            ureq::agent().get("https://registry.xybrid.dev/v1/models"),
            false,
            || None,
        );
        assert_eq!(header(&req), None);
    }

    #[test]
    fn other_hosts_never_get_the_process_token() {
        // Whatever this process's environment holds, a request to another
        // host goes through `apply` untouched.
        let req = apply(ureq::agent().get("http://127.0.0.1:1/v1/models"), false);
        assert_eq!(header(&req), None);
    }
}
