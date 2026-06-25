use serde_json::Value;
use std::path::Path;

pub struct Prompt {
    pub id: String,
    pub user: String,
}

pub struct Sample {
    pub id: String,
    pub prompt: String,
    pub completion: String,
}

pub fn load_prompts(path: &Path) -> std::io::Result<Vec<Prompt>> {
    let text = std::fs::read_to_string(path)?;
    let v: Value = serde_json::from_str(&text)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    let mut out = Vec::new();
    if let Some(map) = v.as_object() {
        for arr in map.values() {
            if let Some(items) = arr.as_array() {
                for it in items {
                    let id = it.get("id").and_then(|x| x.as_str()).unwrap_or("").to_string();
                    let user = it.get("user").and_then(|x| x.as_str()).unwrap_or("").to_string();
                    if !user.is_empty() {
                        out.push(Prompt { id, user });
                    }
                }
            }
        }
    }
    Ok(out)
}

pub fn load_samples(path: &Path) -> std::io::Result<Vec<Sample>> {
    let text = std::fs::read_to_string(path)?;
    let mut out = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let v: Value = match serde_json::from_str(line) {
            Ok(v) => v,
            Err(_) => continue,
        };
        let completion = v.get("completion").and_then(|x| x.as_str()).unwrap_or("");
        if completion.is_empty() {
            continue;
        }
        out.push(Sample {
            id: v.get("id").and_then(|x| x.as_str()).unwrap_or("").to_string(),
            prompt: v.get("prompt").and_then(|x| x.as_str()).unwrap_or("").to_string(),
            completion: completion.to_string(),
        });
    }
    Ok(out)
}

pub fn load_reference(path: &Path, max: usize) -> std::io::Result<Vec<String>> {
    let text = std::fs::read_to_string(path)?;
    let mut out = Vec::new();
    for line in text.lines() {
        if out.len() >= max {
            break;
        }
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let v: Value = match serde_json::from_str(line) {
            Ok(v) => v,
            Err(_) => continue,
        };
        let source = v.get("meta").and_then(|m| m.get("source")).and_then(|s| s.as_str());
        if source == Some("mythos") {
            continue;
        }
        let last_assistant = v
            .get("messages")
            .and_then(|m| m.as_array())
            .and_then(|arr| {
                arr.iter().rev().find(|m| m.get("role").and_then(|r| r.as_str()) == Some("assistant"))
            })
            .and_then(|m| m.get("content").and_then(|c| c.as_str()));
        if let Some(content) = last_assistant {
            if !content.trim().is_empty() {
                out.push(content.to_string());
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn loads_prompts_flattened() {
        let dir = std::env::temp_dir().join(format!("kirby_ev_p_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let p = dir.join("prompts.json");
        fs::write(&p, r#"{"voice":[{"id":"v1","user":"u1"}],"cap":[{"id":"c1","user":"u2"}]}"#).unwrap();
        let prompts = load_prompts(&p).unwrap();
        assert_eq!(prompts.len(), 2);
        assert!(prompts.iter().any(|x| x.id == "v1" && x.user == "u1"));
    }

    #[test]
    fn loads_samples_jsonl() {
        let dir = std::env::temp_dir().join(format!("kirby_ev_s_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let p = dir.join("s.jsonl");
        fs::write(&p, "{\"id\":\"a\",\"prompt\":\"q\",\"completion\":\"c\"}\n\n").unwrap();
        let s = load_samples(&p).unwrap();
        assert_eq!(s.len(), 1);
        assert_eq!(s[0].completion, "c");
    }

    #[test]
    fn loads_reference_skips_mythos() {
        let dir = std::env::temp_dir().join(format!("kirby_ev_r_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let p = dir.join("ref.jsonl");
        let real = r#"{"messages":[{"role":"user","content":"q"},{"role":"assistant","content":"my real voice"}]}"#;
        let myth = r#"{"messages":[{"role":"user","content":"q"},{"role":"assistant","content":"mythos text"}],"meta":{"source":"mythos"}}"#;
        fs::write(&p, format!("{real}\n{myth}\n")).unwrap();
        let refs = load_reference(&p, 10).unwrap();
        assert_eq!(refs, vec!["my real voice".to_string()]);
    }
}
