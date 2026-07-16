/// Resolve the effective proxy: config wins, else env in priority ALL_ > HTTPS_ > HTTP_.
pub fn resolve_proxy(
    config_proxy: Option<&str>,
    lookup: impl Fn(&str) -> Option<String>,
) -> Option<String> {
    if let Some(p) = config_proxy {
        if !p.is_empty() {
            return Some(p.to_string());
        }
    }
    for key in ["ALL_PROXY", "HTTPS_PROXY", "HTTP_PROXY"] {
        if let Some(v) = lookup(key) {
            if !v.is_empty() {
                return Some(v);
            }
        }
    }
    None
}

/// Default per-request timeout. Without it a stuck/slow backend (e.g. a reasoning LLM that
/// stalls mid-generation) hangs the whole run forever; a bounded timeout lets callers fail-soft.
pub const REQUEST_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(300);

/// Build a reqwest client, routing through `proxy` (http/https/socks5 URL) when set.
pub fn build_client(proxy: Option<&str>) -> reqwest::Result<reqwest::Client> {
    let mut builder = reqwest::Client::builder().timeout(REQUEST_TIMEOUT);
    if let Some(p) = proxy {
        builder = builder.proxy(reqwest::Proxy::all(p)?);
    }
    builder.build()
}

/// Build a reqwest client like [`build_client`], but with a custom `User-Agent` header
/// so both `robots.txt` and page fetches identify themselves correctly.
pub fn build_client_ua(proxy: Option<&str>, user_agent: &str) -> reqwest::Result<reqwest::Client> {
    let mut builder = reqwest::Client::builder().user_agent(user_agent).timeout(REQUEST_TIMEOUT);
    if let Some(p) = proxy {
        builder = builder.proxy(reqwest::Proxy::all(p)?);
    }
    builder.build()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn env<'a>(map: &'a HashMap<&'a str, &'a str>) -> impl Fn(&str) -> Option<String> + 'a {
        move |k| map.get(k).map(|v| v.to_string())
    }

    #[test]
    fn config_proxy_wins_over_env() {
        let mut m = HashMap::new();
        m.insert("ALL_PROXY", "socks5://env:1");
        let got = resolve_proxy(Some("http://cfg:2"), env(&m));
        assert_eq!(got.as_deref(), Some("http://cfg:2"));
    }

    #[test]
    fn falls_back_to_env_in_priority_order() {
        let mut m = HashMap::new();
        m.insert("HTTP_PROXY", "http://low:1");
        m.insert("HTTPS_PROXY", "http://mid:1");
        assert_eq!(resolve_proxy(None, env(&m)).as_deref(), Some("http://mid:1"));
        m.insert("ALL_PROXY", "socks5://top:1");
        assert_eq!(resolve_proxy(None, env(&m)).as_deref(), Some("socks5://top:1"));
    }

    #[test]
    fn none_when_unset() {
        let m: HashMap<&str, &str> = HashMap::new();
        assert_eq!(resolve_proxy(None, env(&m)), None);
    }

    #[test]
    fn builds_client_with_and_without_proxy() {
        assert!(build_client(None).is_ok());
        assert!(build_client(Some("socks5://127.0.0.1:9050")).is_ok());
    }

    #[test]
    fn builds_client_ua_with_and_without_proxy() {
        assert!(build_client_ua(None, "kirby-crawler/1.0").is_ok());
        assert!(build_client_ua(Some("socks5://127.0.0.1:9050"), "kirby-crawler/1.0").is_ok());
    }
}
