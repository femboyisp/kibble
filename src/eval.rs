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

use crate::config::{GenerateConfig, JudgeConfig};

pub struct JudgeScores {
    pub cadence: u8,
    pub openings_closings: u8,
    pub humor: u8,
    pub structure: u8,
    pub no_corporate_filler: u8,
    pub overall: u8,
    pub rationale: String,
}

pub fn build_judge_prompt(anchors: &[String], completion: &str) -> String {
    let mut s = String::new();
    s.push_str("You are scoring how well a piece of writing matches an author's voice.\n");
    s.push_str("Here are real samples of the author's actual voice:\n\n");
    for (i, a) in anchors.iter().enumerate() {
        s.push_str(&format!("--- sample {} ---\n{}\n\n", i + 1, a));
    }
    s.push_str("Now score THIS candidate completion against that voice:\n\n");
    s.push_str(&format!("--- candidate ---\n{completion}\n\n"));
    s.push_str(
        "Return ONLY a JSON object with integer 1-5 fields: cadence, openings_closings, \
         humor, structure, no_corporate_filler, overall, and a short string field rationale. \
         No prose outside the JSON.",
    );
    s
}

pub fn extract_json(text: &str) -> Option<serde_json::Value> {
    let start = text.find('{')?;
    let end = text.rfind('}')?;
    if end < start {
        return None;
    }
    serde_json::from_str(&text[start..=end]).ok()
}

fn dim(v: &serde_json::Value, key: &str) -> u8 {
    v.get(key).and_then(|x| x.as_i64()).unwrap_or(0).clamp(0, 5) as u8
}

pub async fn judge_sample(
    client: &reqwest::Client,
    judge: &JudgeConfig,
    api_key: &str,
    anchors: &[String],
    completion: &str,
) -> std::io::Result<JudgeScores> {
    let prompt = build_judge_prompt(anchors, completion);
    let (url, body, req) = if judge.backend == "openai" {
        let base = if judge.base_url.is_empty() { "https://api.openai.com" } else { &judge.base_url };
        let body = serde_json::json!({
            "model": judge.model,
            "messages": [{ "role": "user", "content": prompt }],
        })
        .to_string();
        (
            format!("{base}/chat/completions"),
            body.clone(),
            client.post(format!("{base}/chat/completions"))
                .header("authorization", format!("Bearer {api_key}")),
        )
    } else {
        let base = if judge.base_url.is_empty() { "https://api.anthropic.com" } else { &judge.base_url };
        let body = serde_json::json!({
            "model": judge.model,
            "max_tokens": 1024,
            "messages": [{ "role": "user", "content": prompt }],
        })
        .to_string();
        (
            format!("{base}/v1/messages"),
            body.clone(),
            client.post(format!("{base}/v1/messages"))
                .header("x-api-key", api_key)
                .header("anthropic-version", "2023-06-01"),
        )
    };
    let _ = url;

    let text = req
        .header("content-type", "application/json")
        .body(body)
        .send()
        .await
        .and_then(|r| r.error_for_status())
        .map_err(|e| std::io::Error::other(format!("judge request failed: {e}")))?
        .text()
        .await
        .map_err(|e| std::io::Error::other(format!("judge read failed: {e}")))?;

    let resp: serde_json::Value = serde_json::from_str(&text)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    // pull the model's content string out of either shape
    let content = resp
        .get("choices")
        .and_then(|c| c.get(0))
        .and_then(|c| c.get("message"))
        .and_then(|m| m.get("content"))
        .and_then(|c| c.as_str())
        .or_else(|| {
            resp.get("content")
                .and_then(|c| c.get(0))
                .and_then(|c| c.get("text"))
                .and_then(|t| t.as_str())
        })
        .unwrap_or(&text);

    let obj = extract_json(content).ok_or_else(|| {
        std::io::Error::new(std::io::ErrorKind::InvalidData, "judge returned no JSON")
    })?;

    Ok(JudgeScores {
        cadence: dim(&obj, "cadence"),
        openings_closings: dim(&obj, "openings_closings"),
        humor: dim(&obj, "humor"),
        structure: dim(&obj, "structure"),
        no_corporate_filler: dim(&obj, "no_corporate_filler"),
        overall: dim(&obj, "overall"),
        rationale: obj.get("rationale").and_then(|r| r.as_str()).unwrap_or("").to_string(),
    })
}

pub async fn generate_completion(
    client: &reqwest::Client,
    gen: &GenerateConfig,
    api_key: &str,
    prompt: &str,
) -> std::io::Result<String> {
    let body = serde_json::json!({
        "model": gen.model,
        "messages": [{ "role": "user", "content": prompt }],
    })
    .to_string();
    let text = client
        .post(format!("{}/chat/completions", gen.base_url))
        .header("authorization", format!("Bearer {api_key}"))
        .header("content-type", "application/json")
        .body(body)
        .send()
        .await
        .and_then(|r| r.error_for_status())
        .map_err(|e| std::io::Error::other(format!("generate request failed: {e}")))?
        .text()
        .await
        .map_err(|e| std::io::Error::other(format!("generate read failed: {e}")))?;
    let resp: serde_json::Value = serde_json::from_str(&text)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    let content = resp
        .get("choices")
        .and_then(|c| c.get(0))
        .and_then(|c| c.get("message"))
        .and_then(|m| m.get("content"))
        .and_then(|c| c.as_str())
        .unwrap_or("")
        .to_string();
    Ok(content)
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
    fn extract_json_from_prose() {
        let v = extract_json("sure! {\"overall\": 4} hope that helps").unwrap();
        assert_eq!(v.get("overall").unwrap().as_i64(), Some(4));
    }

    #[tokio::test]
    async fn judge_openai_backend_parses_scores() {
        use crate::config::JudgeConfig;
        use std::io::{Read, Write};
        use std::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = std::thread::spawn(move || {
            if let Ok((mut s, _)) = listener.accept() {
                let mut b = [0u8; 2048];
                let _ = s.read(&mut b);
                // OpenAI chat shape with a JSON judge object in the content
                let judge = r#"{\"cadence\":4,\"openings_closings\":3,\"humor\":5,\"structure\":4,\"no_corporate_filler\":5,\"overall\":4,\"rationale\":\"good\"}"#;
                let body = format!("{{\"choices\":[{{\"message\":{{\"content\":\"{judge}\"}}}}]}}");
                let resp = format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\nContent-Type: application/json\r\n\r\n{}", body.len(), body);
                let _ = s.write_all(resp.as_bytes());
                let _ = s.flush();
            }
        });

        let client = crate::net::build_client(None).unwrap();
        let judge = JudgeConfig {
            backend: "openai".into(),
            model: "m".into(),
            base_url: format!("http://127.0.0.1:{port}"),
        };
        let scores = judge_sample(&client, &judge, "k", &["anchor".to_string()], "completion")
            .await
            .unwrap();
        server.join().unwrap();
        assert_eq!(scores.overall, 4);
        assert_eq!(scores.humor, 5);
        assert_eq!(scores.rationale, "good");
    }

    #[tokio::test]
    async fn generate_completion_calls_openai_endpoint() {
        use crate::config::GenerateConfig;
        use std::io::{Read, Write};
        use std::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = std::thread::spawn(move || {
            if let Ok((mut s, _)) = listener.accept() {
                let mut b = [0u8; 2048];
                let _ = s.read(&mut b);
                let body = r#"{"choices":[{"message":{"content":"generated text"}}]}"#;
                let resp = format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\nContent-Type: application/json\r\n\r\n{}", body.len(), body);
                let _ = s.write_all(resp.as_bytes());
                let _ = s.flush();
            }
        });

        let client = crate::net::build_client(None).unwrap();
        let gen = GenerateConfig { base_url: format!("http://127.0.0.1:{port}"), model: "m".into() };
        let out = generate_completion(&client, &gen, "k", "write something").await.unwrap();
        server.join().unwrap();
        assert_eq!(out, "generated text");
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
