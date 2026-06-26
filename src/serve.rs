use std::net::{IpAddr, ToSocketAddrs};

fn url_host(url: &str) -> Option<String> {
    let after = url.split_once("://").map(|(_, r)| r).unwrap_or(url);
    let host = after.split(['/', '?', '#']).next().unwrap_or("");
    let host = host.rsplit('@').next().unwrap_or(host);
    // bracketed IPv6: [::1]:port → ::1
    if let Some(end) = host.strip_prefix('[').and_then(|h| h.split_once(']')).map(|(h, _)| h) {
        return Some(end.to_lowercase());
    }
    // non-bracketed host[:port] → drop the port
    let host = host.split(':').next().unwrap_or(host);
    if host.is_empty() { None } else { Some(host.to_lowercase()) }
}

fn ip_is_blocked(ip: &IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => {
            v4.is_loopback() || v4.is_private() || v4.is_link_local()
                || v4.is_unspecified() || v4.is_multicast() || v4.is_broadcast()
        }
        IpAddr::V6(v6) => {
            // IPv4-mapped (::ffff:a.b.c.d) targets a v4 address — classify it as v4.
            if let Some(v4) = v6.to_ipv4_mapped() {
                return ip_is_blocked(&IpAddr::V4(v4));
            }
            v6.is_loopback() || v6.is_unspecified() || v6.is_multicast()
                // unique-local fc00::/7 and link-local fe80::/10
                || (v6.segments()[0] & 0xfe00) == 0xfc00
                || (v6.segments()[0] & 0xffc0) == 0xfe80
        }
    }
}

pub fn url_is_allowed(url: &str, allow_hosts: &[String]) -> Result<(), String> {
    let host = url_host(url).ok_or_else(|| format!("no host in url: {url}"))?;
    if allow_hosts.iter().any(|h| h.to_lowercase() == host) {
        return Ok(());
    }
    // literal IP?
    if let Ok(ip) = host.parse::<IpAddr>() {
        return if ip_is_blocked(&ip) { Err(format!("blocked ip: {host}")) } else { Ok(()) };
    }
    // resolve hostname; reject if any resolved ip is blocked
    let addrs = (host.as_str(), 80u16)
        .to_socket_addrs()
        .map_err(|e| format!("cannot resolve {host}: {e}"))?;
    let mut any = false;
    for a in addrs {
        any = true;
        if ip_is_blocked(&a.ip()) {
            return Err(format!("blocked resolved ip {} for {host}", a.ip()));
        }
    }
    if !any {
        return Err(format!("no addresses for {host}"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_loopback_and_private_literals() {
        assert!(url_is_allowed("http://127.0.0.1/x", &[]).is_err());
        assert!(url_is_allowed("http://10.0.0.5/x", &[]).is_err());
        assert!(url_is_allowed("http://169.254.169.254/latest/meta-data/", &[]).is_err());
        assert!(url_is_allowed("http://[::1]/x", &[]).is_err());
    }

    #[test]
    fn allow_hosts_bypasses_guard() {
        assert!(url_is_allowed("http://127.0.0.1:8080/x", &["127.0.0.1".to_string()]).is_ok());
    }

    #[test]
    fn rejects_unresolvable_host() {
        assert!(url_is_allowed("http://no.such.host.invalid./x", &[]).is_err());
    }

    #[test]
    fn rejects_ipv4_mapped_ipv6_loopback() {
        // ::ffff:127.0.0.1 must be blocked (maps to 127.0.0.1)
        assert!(url_is_allowed("http://[::ffff:127.0.0.1]/x", &[]).is_err());
        // ::ffff:10.0.0.1 (mapped private) blocked too
        assert!(url_is_allowed("http://[::ffff:10.0.0.1]/x", &[]).is_err());
    }

    #[test]
    fn userinfo_at_host_uses_connect_target() {
        // http://evil.com@127.0.0.1/ connects to 127.0.0.1 (after @), which must be blocked
        assert!(url_is_allowed("http://evil.com@127.0.0.1/x", &[]).is_err());
    }
}
