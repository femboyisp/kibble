use std::path::Path;
use std::process::Command;

pub fn proxy_env(proxy: Option<&str>) -> Vec<(String, String)> {
    match proxy {
        Some(p) => vec![
            ("ALL_PROXY".to_string(), p.to_string()),
            ("https_proxy".to_string(), p.to_string()),
            ("http_proxy".to_string(), p.to_string()),
        ],
        None => Vec::new(),
    }
}

pub fn cache_slug(url: &str) -> String {
    url.chars()
        .map(|c| if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') { c } else { '_' })
        .collect()
}

pub fn clone_repo(url: &str, dest: &Path, proxy: Option<&str>) -> std::io::Result<()> {
    if dest.exists() {
        return Ok(()); // cached clone — reuse
    }
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut cmd = Command::new("git");
    cmd.args(["clone", "--depth", "1", "--single-branch", url])
        .arg(dest);
    for (k, v) in proxy_env(proxy) {
        cmd.env(k, v);
    }
    let output = cmd.output()?;
    if !output.status.success() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::Other,
            format!(
                "git clone failed for {url}: {}",
                String::from_utf8_lossy(&output.stderr).trim()
            ),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::process::Command;

    #[test]
    fn proxy_env_empty_when_none() {
        assert!(proxy_env(None).is_empty());
    }

    #[test]
    fn proxy_env_sets_all_three() {
        let env = proxy_env(Some("socks5://127.0.0.1:9050"));
        let keys: Vec<&str> = env.iter().map(|(k, _)| k.as_str()).collect();
        assert!(keys.contains(&"ALL_PROXY"));
        assert!(keys.contains(&"https_proxy"));
        assert!(keys.contains(&"http_proxy"));
        assert!(env.iter().all(|(_, v)| v == "socks5://127.0.0.1:9050"));
    }

    #[test]
    fn cache_slug_sanitizes() {
        assert_eq!(cache_slug("https://github.com/u/r"), "https___github.com_u_r");
    }

    #[test]
    fn clone_repo_clones_local_repo_and_reuses() {
        // Build a real source git repo in a temp dir (no network).
        let base = std::env::temp_dir().join(format!("kirby_git_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let src = base.join("src_repo");
        fs::create_dir_all(&src).unwrap();
        let run = |args: &[&str], cwd: &Path| {
            let ok = Command::new("git").args(args).current_dir(cwd).output().unwrap();
            assert!(ok.status.success(), "git {:?} failed: {}", args, String::from_utf8_lossy(&ok.stderr));
        };
        run(&["init", "-q"], &src);
        run(&["config", "user.email", "t@t"], &src);
        run(&["config", "user.name", "t"], &src);
        fs::write(src.join("main.rs"), "fn main() {}").unwrap();
        run(&["add", "."], &src);
        run(&["commit", "-q", "-m", "init"], &src);

        let dest = base.join("clone");
        // clone via filesystem path (offline)
        clone_repo(src.to_str().unwrap(), &dest, None).unwrap();
        assert!(dest.join("main.rs").is_file());

        // second call reuses (no error, dest already present)
        clone_repo(src.to_str().unwrap(), &dest, None).unwrap();
    }
}
