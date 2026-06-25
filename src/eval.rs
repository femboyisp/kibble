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

pub struct VoiceProfile {
    pub metrics: Vec<f64>,
}

pub struct RefProfile {
    pub mean: Vec<f64>,
    pub std: Vec<f64>,
}

fn words(text: &str) -> Vec<&str> {
    text.split_whitespace().collect()
}

fn sentences(text: &str) -> Vec<String> {
    text.split(['.', '!', '?'])
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect()
}

pub fn profile(text: &str) -> VoiceProfile {
    let w = words(text);
    let nwords = w.len().max(1) as f64;
    let sents = sentences(text);
    let nsents = sents.len().max(1) as f64;

    let sent_lens: Vec<f64> = sents.iter().map(|s| words(s).len() as f64).collect();
    let mean_sent = sent_lens.iter().sum::<f64>() / nsents;
    let var_sent = sent_lens.iter().map(|x| (x - mean_sent).powi(2)).sum::<f64>() / nsents;
    let std_sent = var_sent.sqrt();

    let per100 = |count: usize| (count as f64) / nwords * 100.0;
    let commas = per100(text.matches(',').count());
    let dashes = per100(text.matches('—').count() + text.matches(" - ").count());
    let ellipses = per100(text.matches('…').count() + text.matches("...").count());
    let parens = per100(text.matches('(').count());

    // emoji / non-ascii symbol rate
    let symbols = per100(text.chars().filter(|c| !c.is_ascii() && !c.is_alphanumeric()).count());

    // lowercase-sentence-start rate
    let lc_starts = sents
        .iter()
        .filter(|s| s.chars().next().map(|c| c.is_lowercase()).unwrap_or(false))
        .count() as f64
        / nsents;

    // list-line rate
    let lines: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty()).collect();
    let nlines = lines.len().max(1) as f64;
    let list_rate = lines
        .iter()
        .filter(|l| {
            let t = l.trim_start();
            t.starts_with("- ") || t.starts_with("* ") || t.starts_with("1.")
        })
        .count() as f64
        / nlines;

    VoiceProfile {
        metrics: vec![
            mean_sent, std_sent, commas, dashes, ellipses, parens, symbols, lc_starts, list_rate,
        ],
    }
}

pub fn reference_profile(texts: &[String]) -> RefProfile {
    let profiles: Vec<Vec<f64>> = texts.iter().map(|t| profile(t).metrics).collect();
    let n = profiles.len().max(1) as f64;
    let dims = profiles.first().map(|p| p.len()).unwrap_or(9);
    let mut mean = vec![0.0; dims];
    for p in &profiles {
        for (i, v) in p.iter().enumerate() {
            mean[i] += v / n;
        }
    }
    let mut std = vec![0.0; dims];
    for p in &profiles {
        for (i, v) in p.iter().enumerate() {
            std[i] += (v - mean[i]).powi(2) / n;
        }
    }
    for s in &mut std {
        *s = s.sqrt();
    }
    RefProfile { mean, std }
}

pub fn heuristic_score(p: &VoiceProfile, r: &RefProfile) -> f64 {
    let mut total_z = 0.0;
    let mut counted = 0.0;
    for (i, v) in p.metrics.iter().enumerate() {
        let std = r.std.get(i).copied().unwrap_or(0.0);
        let mean = r.mean.get(i).copied().unwrap_or(0.0);
        if std > 1e-6 {
            total_z += ((v - mean) / std).abs();
            counted += 1.0;
        } else {
            // std ≈ 0: all reference samples agree; use absolute deviation
            // normalise by mean (or 1.0 if mean is near zero) so scale-free
            let scale = if mean.abs() > 1e-6 { mean.abs() } else { 1.0 };
            total_z += (v - mean).abs() / scale;
            counted += 1.0;
        }
    }
    if counted == 0.0 {
        return 1.0;
    }
    (-(total_z / counted)).exp()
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
    fn profile_has_fixed_metric_count() {
        let p = profile("Hello world. This is me — writing.\n\n- a list item");
        assert_eq!(p.metrics.len(), 9);
    }

    #[test]
    fn identical_style_scores_near_one() {
        let corpus: Vec<String> = (0..5)
            .map(|_| "i write lowercase. short sentences. with dashes — like this.".to_string())
            .collect();
        let r = reference_profile(&corpus);
        let p = profile("i write lowercase. short sentences. with dashes — like this.");
        let s = heuristic_score(&p, &r);
        assert!(s > 0.8, "expected near-1, got {s}");
    }

    #[test]
    fn very_different_style_scores_lower() {
        let corpus: Vec<String> = (0..5)
            .map(|_| "i write lowercase. short. terse.".to_string())
            .collect();
        let r = reference_profile(&corpus);
        let formal = profile("Furthermore, the aforementioned enterprise-grade synergistic paradigm necessitates comprehensive stakeholder alignment across all organizational verticals.");
        let casual = profile("i write lowercase. short. terse.");
        assert!(heuristic_score(&formal, &r) < heuristic_score(&casual, &r));
    }

    #[test]
    fn discriminates_with_varied_reference_corpus() {
        // A realistic reference corpus has natural variance, so this exercises the
        // std>1e-6 z-score path (the other heuristic tests use a degenerate identical corpus).
        let corpus: Vec<String> = vec![
            "i write lowercase. terse stuff.".to_string(),
            "short note here. yeah ok.".to_string(),
            "another quick one. brief, done.".to_string(),
            "no caps for me. just plain.".to_string(),
            "lowercase always — quick hits.".to_string(),
        ];
        let r = reference_profile(&corpus);
        // confirm at least one metric actually has non-trivial reference variance
        assert!(r.std.iter().any(|s| *s > 1e-6), "fixture must have variance");
        let formal = profile("Furthermore, the aforementioned enterprise-grade synergistic paradigm necessitates comprehensive stakeholder alignment across all organizational verticals, ensuring holistic value delivery.");
        let casual = profile("short note. lowercase, terse.");
        assert!(heuristic_score(&formal, &r) < heuristic_score(&casual, &r));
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
