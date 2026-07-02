use std::path::Path;
use serde_json::Value;

pub struct Case {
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

#[cfg(test)]
mod tests {
    use super::*;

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
