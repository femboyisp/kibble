pub const MAX_CODE_CHUNK_CHARS: usize = 5500;
pub const MIN_CODE_CHARS: usize = 40;

pub const CODE_USER_PROMPT_TEMPLATES: &[&str] = &[
    "Walk through this code the way I'd explain it: {topic}",
    "Explain what this code does in my voice (technical, no fluff): {topic}",
    "Write up this file like I'd document it: {topic}",
];

pub fn lang_for_path(path: &str) -> &'static str {
    let p = std::path::Path::new(path);
    let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
    let ext = p.extension().and_then(|e| e.to_str()).unwrap_or("").to_lowercase();
    if ext.is_empty() && name.eq_ignore_ascii_case("dockerfile") {
        return "dockerfile";
    }
    match ext.as_str() {
        "rs" => "rust",
        "go" | "mod" => "go",
        "py" => "python",
        "sh" | "bash" | "hook" => "bash",
        "zsh" => "zsh",
        "fish" => "fish",
        "toml" => "toml",
        "yaml" | "yml" => "yaml",
        "c" | "h" => "c",
        "cpp" | "cc" => "cpp",
        "ts" => "typescript",
        "tsx" => "tsx",
        "js" => "javascript",
        "lua" => "lua",
        "nix" => "nix",
        _ => "",
    }
}

fn comment_prefix(lang: &str) -> &'static str {
    match lang {
        "rust" | "go" | "c" | "cpp" | "typescript" | "tsx" | "javascript" => "// ",
        "lua" => "-- ",
        _ => "# ", // python, bash, zsh, fish, toml, yaml, nix, dockerfile, unknown
    }
}

pub fn is_mostly_text(content: &str) -> bool {
    if content.is_empty() {
        return false;
    }
    let sample: String = content.chars().take(8000).collect();
    if sample.contains('\0') {
        return false;
    }
    let printable = sample
        .chars()
        .filter(|c| !c.is_control() || matches!(c, '\n' | '\t' | '\r'))
        .count();
    printable as f64 / sample.chars().count() as f64 >= 0.92
}

pub fn format_code_block(code: &str, lang: &str, rel_path: &str) -> String {
    let code = code.trim();
    let prefix = comment_prefix(lang);
    let first_line = code.split('\n').next().unwrap_or("");
    let body = if !first_line.trim_start().starts_with(prefix.trim()) {
        format!("{prefix}{rel_path}\n{code}")
    } else {
        code.to_string()
    };
    let fence_lang = if lang.is_empty() { "text" } else { lang };
    format!("```{fence_lang}\n{body}\n```")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lang_detection() {
        assert_eq!(lang_for_path("src/main.rs"), "rust");
        assert_eq!(lang_for_path("a/b.py"), "python");
        assert_eq!(lang_for_path("go.mod"), "go");
        assert_eq!(lang_for_path("Dockerfile"), "dockerfile");
        assert_eq!(lang_for_path("notes.unknown"), "");
    }

    #[test]
    fn mostly_text_rejects_binary() {
        assert!(is_mostly_text("fn main() {}"));
        assert!(!is_mostly_text("ab\0cd")); // NUL byte
    }

    #[test]
    fn fenced_block_adds_path_comment() {
        let out = format_code_block("fn main() {}", "rust", "src/main.rs");
        assert_eq!(out, "```rust\n// src/main.rs\nfn main() {}\n```");
    }

    #[test]
    fn fenced_block_unknown_lang_uses_text_fence_and_hash_prefix() {
        let out = format_code_block("data: 1", "", "x.unknown");
        assert_eq!(out, "```text\n# x.unknown\ndata: 1\n```");
    }

    #[test]
    fn fenced_block_keeps_existing_leading_comment() {
        // first line already starts with the prefix → no extra path line
        let out = format_code_block("// src/main.rs\nfn main() {}", "rust", "src/main.rs");
        assert_eq!(out, "```rust\n// src/main.rs\nfn main() {}\n```");
    }
}
