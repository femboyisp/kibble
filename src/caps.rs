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

#[cfg(test)]
mod tests {
    use super::*;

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
