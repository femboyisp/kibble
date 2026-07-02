use std::path::Path;
use serde::Serialize;
use serde_json::Value;
use std::time::Instant;
use crate::config::{load_config, BenchConfig};
use crate::net::{build_client, resolve_proxy};

pub struct Case {
    #[allow(dead_code)] // parsed from the case file; kept for future reporting/debugging use
    pub id: String,
    pub prompt: String,
    pub expected: Vec<String>,
    pub choices: Vec<String>,
    pub answer: Option<String>,
    pub rubric: Option<String>,
}

pub fn parse_cases(path: &Path) -> Vec<Case> {
    let text = match std::fs::read_to_string(path) { Ok(t) => t, Err(_) => return Vec::new() };
    let mut out = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() { continue; }
        let v: Value = match serde_json::from_str(line) { Ok(v) => v, Err(_) => continue };
        let prompt = v.get("prompt").and_then(|x| x.as_str()).unwrap_or("").to_string();
        if prompt.is_empty() { continue; }
        let strs = |key: &str| v.get(key).and_then(|x| x.as_array())
            .map(|a| a.iter().filter_map(|s| s.as_str().map(String::from)).collect())
            .unwrap_or_default();
        // `expected` may be a string or a list
        let expected = match v.get("expected") {
            Some(Value::String(s)) => vec![s.clone()],
            Some(Value::Array(_)) => strs("expected"),
            _ => Vec::new(),
        };
        out.push(Case {
            id: v.get("id").and_then(|x| x.as_str()).unwrap_or("").to_string(),
            prompt,
            expected,
            choices: strs("choices"),
            answer: v.get("answer").and_then(|x| x.as_str()).map(String::from),
            rubric: v.get("rubric").and_then(|x| x.as_str()).map(String::from),
        });
    }
    out
}

pub fn contains_pass(output: &str, expected: &[String]) -> bool {
    if expected.is_empty() { return false; }
    let lo = output.to_lowercase();
    expected.iter().any(|e| lo.contains(&e.to_lowercase()))
}

/// The first standalone A–Z letter in the output that indexes a valid choice, compared to `answer`.
pub fn mcq_pass(output: &str, choices: &[String], answer: &str) -> bool {
    let want = answer.trim().to_uppercase();
    let n = choices.len().max(1);
    for tok in output.split(|c: char| !c.is_ascii_alphabetic()) {
        if tok.len() == 1 {
            let up = tok.to_uppercase();
            let idx = (up.as_bytes()[0] as i32) - b'A' as i32;
            if idx >= 0 && (idx as usize) < n {
                return up == want;
            }
        }
    }
    false
}

pub fn parse_judge_score(text: &str) -> Option<f64> {
    // find "score" : <number> anywhere in the text
    let key = text.find("\"score\"")?;
    let after = &text[key + "\"score\"".len()..];
    let after = after.trim_start().strip_prefix(':')?.trim_start();
    let num: String = after.chars().take_while(|c| c.is_ascii_digit() || *c == '.' || *c == '-').collect();
    let v: f64 = num.parse().ok()?;
    Some(if v > 1.0 { (v / 5.0).min(1.0) } else { v.max(0.0) })
}

pub fn tokens_per_sec(tokens: usize, elapsed_ms: u128) -> f64 {
    if elapsed_ms == 0 { return 0.0; }
    tokens as f64 / (elapsed_ms as f64 / 1000.0)
}

#[derive(Serialize)]
pub struct BenchResult {
    pub name: String,
    pub method: String,
    pub score: f64,
    pub threshold: f64,
    pub n_cases: usize,
    pub mean_tok_s: f64,
    pub mean_latency_ms: f64,
    pub ok: bool,
}

#[derive(Serialize)]
pub struct BenchReport {
    pub model: String,
    pub benchmarks: Vec<BenchResult>,
    pub quality_score: u32,
    pub overall: bool,
}

#[allow(clippy::too_many_arguments)] // mirrors the single OpenAI chat/completions request shape
async fn chat_complete(
    client: &reqwest::Client, base_url: &str, model: &str, key: &str,
    system: Option<&str>, prompt: &str, temperature: f64, max_tokens: usize,
) -> std::io::Result<(String, usize, u128)> {
    let mut messages = Vec::new();
    if let Some(s) = system { messages.push(serde_json::json!({"role":"system","content":s})); }
    messages.push(serde_json::json!({"role":"user","content":prompt}));
    let body = serde_json::json!({"model":model,"messages":messages,"temperature":temperature,"max_tokens":max_tokens});
    let url = format!("{}/chat/completions", base_url.trim_end_matches('/'));
    let start = Instant::now();
    let mut req = client.post(&url).header("content-type","application/json").body(body.to_string());
    if !key.is_empty() { req = req.header("authorization", format!("Bearer {key}")); }
    let resp = req.send().await.map_err(|e| std::io::Error::other(format!("bench request: {e}")))?;
    let text = resp.text().await.map_err(|e| std::io::Error::other(format!("bench body: {e}")))?;
    let elapsed = start.elapsed().as_millis();
    let v: serde_json::Value = serde_json::from_str(&text)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, format!("bench json: {e}")))?;
    let content = v["choices"][0]["message"]["content"].as_str().unwrap_or("").to_string();
    let tokens = v["usage"]["completion_tokens"].as_u64()
        .unwrap_or_else(|| content.split_whitespace().count() as u64) as usize;
    Ok((content, tokens, elapsed))
}

fn env_key(names: &[&str]) -> String {
    for n in names { if let Ok(v) = std::env::var(n) { if !v.is_empty() { return v; } } }
    String::new()
}

pub async fn run_bench(repo_root: &Path, _strict: bool) -> std::io::Result<BenchReport> {
    let cfg = load_config(&repo_root.join("kirby.toml"));
    let bench: BenchConfig = cfg.bench.ok_or_else(|| std::io::Error::new(
        std::io::ErrorKind::InvalidInput, "no [bench] table in kirby.toml"))?;
    if bench.benchmark.is_empty() {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, "no [[bench.benchmark]] configured"));
    }
    let proxy = resolve_proxy(cfg.network.proxy.as_deref(), |k| std::env::var(k).ok());
    let client = build_client(proxy.as_deref())
        .map_err(|e| std::io::Error::other(format!("http client: {e}")))?;
    let model_key = env_key(&["BENCH_API_KEY", "OPENAI_API_KEY"]);
    let judge_key = env_key(&["JUDGE_API_KEY", "OPENAI_API_KEY"]);

    let mut results = Vec::new();
    for b in &bench.benchmark {
        let cases = parse_cases(&repo_root.join(&b.path));
        let (mut passed_sum, mut tok_s_sum, mut ms_sum) = (0.0f64, 0.0f64, 0.0f64);
        let n = cases.len();
        for c in &cases {
            let prompt = if b.method == "mcq" && !c.choices.is_empty() {
                let opts: String = c.choices.iter().enumerate()
                    .map(|(i, ch)| format!("{}. {}", (b'A' + i as u8) as char, ch)).collect::<Vec<_>>().join("\n");
                format!("{}\n{}\nAnswer with the letter only.", c.prompt, opts)
            } else { c.prompt.clone() };
            let (out, tokens, ms) = chat_complete(&client, &bench.model.base_url, &bench.model.model,
                &model_key, b.system_prompt.as_deref(), &prompt, bench.model.temperature, bench.model.max_tokens).await?;
            tok_s_sum += tokens_per_sec(tokens, ms);
            ms_sum += ms as f64;
            let case_score = match b.method.as_str() {
                "contains" => if contains_pass(&out, &c.expected) { 1.0 } else { 0.0 },
                "mcq" => if mcq_pass(&out, &c.choices, c.answer.as_deref().unwrap_or("")) { 1.0 } else { 0.0 },
                "judge" => {
                    let judge = bench.judge.as_ref().ok_or_else(|| std::io::Error::new(
                        std::io::ErrorKind::InvalidInput, format!("benchmark '{}' uses method=judge but no [bench.judge]", b.name)))?;
                    let rubric = c.rubric.clone().unwrap_or_else(|| "Rate the answer's quality.".to_string());
                    let jp = format!("Question:\n{}\n\nAnswer:\n{}\n\nRubric: {}\nReply with ONLY JSON: {{\"score\": <0.0-1.0>}}.", c.prompt, out, rubric);
                    let (jout, _, _) = chat_complete(&client, &judge.base_url, &judge.model, &judge_key, None, &jp, 0.0, 64).await?;
                    parse_judge_score(&jout).unwrap_or(0.0)
                }
                other => return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, format!("unknown method '{other}'"))),
            };
            passed_sum += case_score;
        }
        let score = if n == 0 { 0.0 } else { passed_sum / n as f64 };
        let mean_tok_s = if n == 0 { 0.0 } else { tok_s_sum / n as f64 };
        let mean_latency_ms = if n == 0 { 0.0 } else { ms_sum / n as f64 };
        let ok = n > 0 && score >= b.threshold
            && b.min_tokens_per_sec.map(|m| mean_tok_s >= m).unwrap_or(true);
        results.push(BenchResult { name: b.name.clone(), method: b.method.clone(), score,
            threshold: b.threshold, n_cases: n, mean_tok_s, mean_latency_ms, ok });
    }
    let ok_count = results.iter().filter(|r| r.ok).count();
    let overall = !results.is_empty() && ok_count == results.len();
    let quality_score = if results.is_empty() { 0 } else { (100.0 * ok_count as f64 / results.len() as f64).round() as u32 };
    let report = BenchReport { model: bench.model.model.clone(), benchmarks: results, quality_score, overall };

    let out_dir = repo_root.join(&bench.out);
    std::fs::create_dir_all(&out_dir)?;
    std::fs::write(out_dir.join("report.json"), serde_json::to_string_pretty(&report)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?)?;
    std::fs::write(out_dir.join("report.md"), render_md(&report))?;
    Ok(report)
}

fn render_md(r: &BenchReport) -> String {
    let mut s = format!("# Benchmarks — {} / 100 — {} (model `{}`)\n\n", r.quality_score,
        if r.overall { "PASS" } else { "FAIL" }, r.model);
    s.push_str("| benchmark | method | score | threshold | tok/s | latency ms | status |\n|---|---|---|---|---|---|---|\n");
    for b in &r.benchmarks {
        s.push_str(&format!("| {} | {} | {:.3} | {:.3} | {:.1} | {:.0} | {} |\n",
            b.name, b.method, b.score, b.threshold, b.mean_tok_s, b.mean_latency_ms, if b.ok { "ok" } else { "FAIL" }));
    }
    let fails: Vec<&str> = r.benchmarks.iter().filter(|b| !b.ok).map(|b| b.name.as_str()).collect();
    if !fails.is_empty() { s.push_str(&format!("\n## Failing\n{}\n", fails.iter().map(|f| format!("- {f}")).collect::<Vec<_>>().join("\n"))); }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;

    // Serve `n` canned chat-completion responses whose message content = `content`.
    fn mock_openai(content: &str, n: usize) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let body = format!(
            "{{\"choices\":[{{\"message\":{{\"content\":{}}}}}],\"usage\":{{\"completion_tokens\":5}}}}",
            serde_json::to_string(content).unwrap()
        );
        std::thread::spawn(move || {
            for _ in 0..n {
                if let Ok((mut s, _)) = listener.accept() {
                    let mut buf = [0u8; 4096]; let _ = s.read(&mut buf);
                    let resp = format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\nContent-Type: application/json\r\n\r\n{}", body.len(), body);
                    let _ = s.write_all(resp.as_bytes());
                }
            }
        });
        format!("http://{addr}/v1")
    }

    #[tokio::test]
    async fn run_bench_scores_and_gates() {
        let root = std::env::temp_dir().join(format!("kirby_bench_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("benchmarks")).unwrap();
        std::fs::write(root.join("benchmarks/qa.jsonl"),
            "{\"id\":\"1\",\"prompt\":\"capital of france\",\"expected\":[\"Paris\"]}\n").unwrap();
        // model always answers "Paris is the capital." → the one case passes
        let base = mock_openai("Paris is the capital.", 4);
        std::fs::write(root.join("kirby.toml"), format!(
            "[bench]\n[bench.model]\nbase_url=\"{base}\"\nmodel=\"m\"\n[[bench.benchmark]]\nname=\"qa\"\npath=\"benchmarks/qa.jsonl\"\nmethod=\"contains\"\nthreshold=0.5\n")).unwrap();
        let rep = run_bench(&root, false).await.unwrap();
        assert_eq!(rep.benchmarks.len(), 1);
        assert!((rep.benchmarks[0].score - 1.0).abs() < 1e-9);
        assert!(rep.benchmarks[0].ok && rep.overall);
        assert!(root.join("bench/report/report.json").is_file());

        // now a threshold that fails: model answers wrong
        let base2 = mock_openai("London.", 4);
        std::fs::write(root.join("kirby.toml"), format!(
            "[bench]\n[bench.model]\nbase_url=\"{base2}\"\nmodel=\"m\"\n[[bench.benchmark]]\nname=\"qa\"\npath=\"benchmarks/qa.jsonl\"\nmethod=\"contains\"\nthreshold=0.5\n")).unwrap();
        let rep2 = run_bench(&root, false).await.unwrap();
        assert!(!rep2.benchmarks[0].ok && !rep2.overall);
    }

    #[test]
    fn contains_pass_is_case_insensitive_any() {
        assert!(contains_pass("The capital is Paris.", &["paris".into()]));
        assert!(contains_pass("Answer: 42", &["nope".into(), "42".into()]));
        assert!(!contains_pass("nope", &["paris".into()]));
        assert!(!contains_pass("x", &[]));
    }

    #[test]
    fn mcq_pass_extracts_letter() {
        let choices = vec!["3".to_string(), "4".to_string(), "5".to_string()];
        assert!(mcq_pass("The answer is B.", &choices, "B"));
        assert!(mcq_pass("B", &choices, "B"));
        assert!(!mcq_pass("A", &choices, "B"));
        assert!(!mcq_pass("no letter here", &choices, "B"));
    }

    #[test]
    fn parse_judge_score_reads_and_normalizes() {
        assert_eq!(parse_judge_score(r#"{"score": 0.8}"#), Some(0.8));
        assert_eq!(parse_judge_score(r#"here is my rating {"score": 4} out of 5"#), Some(0.8)); // 4/5
        assert_eq!(parse_judge_score("no json"), None);
    }

    #[test]
    fn tokens_per_sec_math() {
        assert!((tokens_per_sec(100, 1000) - 100.0).abs() < 1e-9);
        assert_eq!(tokens_per_sec(10, 0), 0.0); // guard divide-by-zero
    }

    #[test]
    fn parse_cases_reads_jsonl() {
        let dir = std::env::temp_dir().join(format!("kirby_cases_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir); std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("c.jsonl");
        std::fs::write(&p, "{\"id\":\"1\",\"prompt\":\"q\",\"expected\":[\"a\"]}\nnot json\n{\"prompt\":\"m\",\"choices\":[\"x\",\"y\"],\"answer\":\"B\"}\n").unwrap();
        let cases = parse_cases(&p);
        assert_eq!(cases.len(), 2);          // malformed line skipped
        assert_eq!(cases[0].expected, vec!["a".to_string()]);
        assert_eq!(cases[1].answer.as_deref(), Some("B"));
    }
}
