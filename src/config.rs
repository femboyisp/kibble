use serde::Deserialize;
use std::path::Path;

#[derive(Debug, Deserialize, Clone)]
pub struct SourceConfig {
    pub path: String,
    #[serde(rename = "type")]
    pub r#type: Option<String>,
    pub name: Option<String>,
    pub max_rows: Option<usize>,
    pub system_prompt: Option<String>,
    pub user_prefix: Option<String>,
    #[allow(dead_code)]
    pub role: Option<String>,
    pub preserve_code: Option<bool>,
}

impl SourceConfig {
    pub fn source_name(&self) -> String {
        if let Some(n) = &self.name {
            return n.clone();
        }
        Path::new(&self.path)
            .file_stem()
            .and_then(|s| s.to_str())
            .map(|s| s.to_string())
            .unwrap_or_else(|| self.path.clone())
    }
}

#[derive(Debug, Deserialize, Default)]
pub struct NetworkConfig {
    pub proxy: Option<String>,
}

fn default_data_root() -> String { "data".to_string() }
fn default_dataset_dir() -> String { "data/datasets/unsloth".to_string() }

#[derive(Debug, Deserialize)]
pub struct PathsConfig {
    #[serde(default = "default_data_root")]
    pub data_root: String,
    #[serde(default = "default_dataset_dir")]
    pub dataset_dir: String,
}

impl Default for PathsConfig {
    fn default() -> Self {
        PathsConfig { data_root: default_data_root(), dataset_dir: default_dataset_dir() }
    }
}

#[derive(Debug, Deserialize, Default)]
pub struct KirbyConfig {
    #[serde(default)]
    pub source: Vec<SourceConfig>,
    #[serde(default)]
    pub network: NetworkConfig,
    #[serde(default)]
    pub paths: PathsConfig,
}

#[derive(Debug, PartialEq)]
pub enum SourceType {
    Dataset,
    Codebase,
    Web,
    Blog,
    Files,
}

fn url_host(url: &str) -> Option<String> {
    // strip scheme
    let after = url.split_once("://").map(|(_, r)| r).unwrap_or(url);
    // host ends at the first '/', '?', or '#'
    let host = after.split(['/', '?', '#']).next().unwrap_or("");
    // drop userinfo and port
    let host = host.rsplit('@').next().unwrap_or(host);
    let host = host.split(':').next().unwrap_or(host);
    if host.is_empty() { None } else { Some(host.to_lowercase()) }
}

fn is_github_host(url: &str) -> bool {
    matches!(url_host(url).as_deref(), Some("github.com") | Some("www.github.com"))
}

pub fn detect_type(path: &str, explicit: Option<&str>) -> SourceType {
    if let Some(t) = explicit {
        return match t.to_lowercase().as_str() {
            "dataset" => SourceType::Dataset,
            "codebase" => SourceType::Codebase,
            "web" => SourceType::Web,
            "blog" => SourceType::Blog,
            _ => SourceType::Files,
        };
    }
    let lower = path.to_lowercase();
    if lower.starts_with("http://") || lower.starts_with("https://") {
        if is_github_host(path) {
            return SourceType::Codebase;
        }
        return SourceType::Web;
    }
    if lower.ends_with(".jsonl") {
        return SourceType::Dataset;
    }
    if lower.ends_with(".html") || lower.ends_with(".htm") {
        return SourceType::Blog;
    }
    let p = Path::new(path);
    if p.is_dir() {
        if p.join(".git").exists() {
            return SourceType::Codebase;
        }
        if let Ok(entries) = std::fs::read_dir(p) {
            for entry in entries.flatten() {
                let ep = entry.path();
                if ep.is_file() {
                    if let Some(name) = ep.file_name().and_then(|n| n.to_str()) {
                        if !crate::codebase::lang_for_path(name).is_empty()
                            || name.eq_ignore_ascii_case("dockerfile")
                        {
                            return SourceType::Codebase;
                        }
                    }
                }
            }
        }
        return SourceType::Files;
    }
    SourceType::Files
}

pub fn load_config(path: &Path) -> KirbyConfig {
    std::fs::read_to_string(path)
        .ok()
        .and_then(|s| toml::from_str(&s).ok())
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_types_from_path() {
        assert!(matches!(detect_type("https://github.com/u/r", None), SourceType::Codebase));
        assert!(matches!(detect_type("https://example.com/post", None), SourceType::Web));
        assert!(matches!(detect_type("data/x.jsonl", None), SourceType::Dataset));
        assert!(matches!(detect_type("page.html", None), SourceType::Blog));
    }

    #[test]
    fn explicit_type_overrides() {
        assert!(matches!(detect_type("https://example.com/x", Some("dataset")), SourceType::Dataset));
    }

    #[test]
    fn parses_toml_sources_and_network() {
        let toml = r#"
            [[source]]
            path = "a.jsonl"
            name = "mythos"
            max_rows = 5

            [[source]]
            path = "https://github.com/u/r"

            [network]
            proxy = "socks5://127.0.0.1:9050"
        "#;
        let cfg: KirbyConfig = toml::from_str(toml).unwrap();
        assert_eq!(cfg.source.len(), 2);
        assert_eq!(cfg.source[0].source_name(), "mythos");
        assert_eq!(cfg.source[0].max_rows, Some(5));
        // default name derives from path stem
        assert_eq!(cfg.source[1].source_name(), "r");
        assert_eq!(cfg.network.proxy.as_deref(), Some("socks5://127.0.0.1:9050"));
    }

    #[test]
    fn missing_config_is_default() {
        let cfg = load_config(Path::new("/no/such/kirby.toml"));
        assert!(cfg.source.is_empty());
    }

    #[test]
    fn github_detection_is_host_anchored() {
        // genuine github → Codebase
        assert!(matches!(detect_type("https://github.com/u/r", None), SourceType::Codebase));
        assert!(matches!(detect_type("https://www.github.com/u/r", None), SourceType::Codebase));
        // a non-github host that merely contains the string must be Web, not Codebase
        assert!(matches!(detect_type("https://evil.com/?x=github.com", None), SourceType::Web));
        assert!(matches!(detect_type("https://notgithub.com.evil.net/x", None), SourceType::Web));
    }

    #[test]
    fn paths_default_and_override() {
        let def: KirbyConfig = toml::from_str("").unwrap();
        assert_eq!(def.paths.data_root, "data");
        assert_eq!(def.paths.dataset_dir, "data/datasets/unsloth");

        let cfg: KirbyConfig = toml::from_str(
            "[paths]\ndata_root = \"corpus\"\ndataset_dir = \"out/ds\"\n",
        )
        .unwrap();
        assert_eq!(cfg.paths.data_root, "corpus");
        assert_eq!(cfg.paths.dataset_dir, "out/ds");
    }

    #[test]
    fn detects_code_dir_without_git() {
        use std::fs;
        let dir = std::env::temp_dir().join(format!("kirby_detect_cb_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("main.rs"), "fn main() {}").unwrap();
        assert!(matches!(detect_type(dir.to_str().unwrap(), None), SourceType::Codebase));
    }
}
