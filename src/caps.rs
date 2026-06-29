use std::path::Path;
use serde::{Serialize, Deserialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SkillEntry {
    pub name: String,
    pub description: String,
    pub source: String,
    pub path: String,
    pub sha256: String,
}

#[derive(Debug, Default, Serialize, Deserialize)]
pub struct Registry {
    #[serde(default)]
    pub skills: Vec<SkillEntry>,
}

pub fn load_registry(root: &Path) -> Registry {
    let p = root.join("registry.json");
    match std::fs::read_to_string(&p) {
        Ok(s) => serde_json::from_str(&s).unwrap_or_default(),
        Err(_) => Registry::default(),
    }
}

pub fn save_registry(root: &Path, reg: &Registry) -> std::io::Result<()> {
    std::fs::create_dir_all(root)?;
    let body = serde_json::to_string_pretty(reg)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    let tmp = root.join("registry.json.tmp");
    std::fs::write(&tmp, body)?;
    std::fs::rename(&tmp, root.join("registry.json"))
}

use std::path::PathBuf;

pub fn sanitize_name(raw: &str) -> Option<String> {
    let mut out = String::new();
    let mut prev_dash = false;
    for ch in raw.to_lowercase().chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            out.push(ch);
            prev_dash = false;
        } else {
            if !prev_dash {
                out.push('-');
                prev_dash = true;
            }
        }
    }
    let trimmed = out.trim_matches(|c| c == '-' || c == '.').to_string();
    if trimmed.is_empty() { None } else { Some(trimmed) }
}

pub fn parse_frontmatter(skill_md: &str) -> (Option<String>, Option<String>) {
    let trimmed = skill_md.trim_start();
    if !trimmed.starts_with("---") {
        return (None, None);
    }
    // take lines between the first "---" and the next "---"
    let mut lines = trimmed.lines();
    lines.next(); // opening ---
    let (mut name, mut desc) = (None, None);
    for line in lines {
        let l = line.trim();
        if l == "---" { break; }
        if let Some(v) = l.strip_prefix("name:") {
            name = Some(v.trim().trim_matches('"').to_string());
        } else if let Some(v) = l.strip_prefix("description:") {
            desc = Some(v.trim().trim_matches('"').to_string());
        }
    }
    let clean = |o: Option<String>| o.filter(|s| !s.is_empty());
    (clean(name), clean(desc))
}

#[derive(Debug)]
pub struct DetectedSkill {
    pub name: String,
    pub description: String,
    pub dir: PathBuf,
}

fn walk_skill_md(dir: &Path, out: &mut Vec<PathBuf>) {
    if let Ok(rd) = std::fs::read_dir(dir) {
        for entry in rd.flatten() {
            let p = entry.path();
            if p.is_dir() {
                walk_skill_md(&p, out);
            } else if p.file_name().and_then(|n| n.to_str()) == Some("SKILL.md") {
                out.push(p);
            }
        }
    }
}

pub fn detect_skills(src: &Path) -> Vec<DetectedSkill> {
    let mut md_files = Vec::new();
    walk_skill_md(src, &mut md_files);
    let mut skills = Vec::new();
    for md in md_files {
        let dir = match md.parent() { Some(d) => d.to_path_buf(), None => continue };
        let body = std::fs::read_to_string(&md).unwrap_or_default();
        let (fm_name, fm_desc) = parse_frontmatter(&body);
        let dir_name = dir.file_name().and_then(|n| n.to_str()).unwrap_or("skill");
        let raw_name = fm_name.unwrap_or_else(|| dir_name.to_string());
        let name = match sanitize_name(&raw_name) { Some(n) => n, None => continue };
        skills.push(DetectedSkill { name, description: fm_desc.unwrap_or_default(), dir });
    }
    skills
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitize_name_rules() {
        assert_eq!(sanitize_name("pdf-tools").as_deref(), Some("pdf-tools"));
        assert_eq!(sanitize_name("My Skill!").as_deref(), Some("my-skill"));
        assert_eq!(sanitize_name("../evil").as_deref(), Some("evil"));
        assert_eq!(sanitize_name("a/../b").as_deref(), Some("a-b"));
        assert_eq!(sanitize_name("..."), None);
        assert_eq!(sanitize_name(""), None);
    }

    #[test]
    fn parse_frontmatter_extracts_name_desc() {
        let md = "---\nname: pdf-tools\ndescription: Work with PDFs\n---\n# body\n";
        let (n, d) = parse_frontmatter(md);
        assert_eq!(n.as_deref(), Some("pdf-tools"));
        assert_eq!(d.as_deref(), Some("Work with PDFs"));
        let (n2, _) = parse_frontmatter("no frontmatter here");
        assert!(n2.is_none());
    }

    #[test]
    fn detect_skills_finds_top_and_nested() {
        let src = std::env::temp_dir().join(format!("kirby_det_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&src);
        // top-level skill
        std::fs::create_dir_all(&src).unwrap();
        std::fs::write(src.join("SKILL.md"), "---\nname: top\ndescription: T\n---\n").unwrap();
        // nested skills/ dir with two
        std::fs::create_dir_all(src.join("skills/alpha")).unwrap();
        std::fs::write(src.join("skills/alpha/SKILL.md"), "---\nname: alpha\ndescription: A\n---\n").unwrap();
        std::fs::create_dir_all(src.join("skills/beta")).unwrap();
        std::fs::write(src.join("skills/beta/SKILL.md"), "---\ndescription: no name\n---\n").unwrap(); // name from dir
        let mut got: Vec<String> = detect_skills(&src).into_iter().map(|s| s.name).collect();
        got.sort();
        assert_eq!(got, vec!["alpha", "beta", "top"]);
    }

    #[test]
    fn registry_round_trip() {
        let root = std::env::temp_dir().join(format!("kirby_reg_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let reg = Registry { skills: vec![SkillEntry {
            name: "pdf-tools".into(), description: "d".into(), source: "s".into(),
            path: "skills/pdf-tools".into(), sha256: "abc".into(),
        }]};
        save_registry(&root, &reg).unwrap();
        let back = load_registry(&root);
        assert_eq!(back.skills.len(), 1);
        assert_eq!(back.skills[0].name, "pdf-tools");
        // missing file → empty
        let empty = load_registry(&root.join("nope"));
        assert!(empty.skills.is_empty());
    }
}
