//! `kirby ask` — grounded, cited RAG over the indexed corpus (agentic search loop).

use crate::config::AskConfig;
use std::io;

/// A retrieved passage, numbered across all search rounds.
#[derive(Clone)]
#[allow(dead_code)]
pub struct Passage {
    pub n: usize,
    pub source: String,
    pub title: String,
    pub text: String,
    pub score: f32,
}

/// A cited source in the final answer.
#[allow(dead_code)]
pub struct Source {
    pub n: usize,
    pub source: String,
    pub title: String,
    pub score: f32,
}

/// The result of an ask loop.
#[allow(dead_code)]
pub enum Outcome {
    Answered { answer: String, sources: Vec<Source>, retrieved: Vec<Passage>, searches: usize },
    NotFound { searches: usize },
}

/// The user's choice at the not-found prompt.
#[allow(dead_code)]
pub enum Choice {
    Provide,
    Detail,
    Chance,
    Quit,
    Unknown,
}

/// One chat turn: content + any tool calls. Abstracts the LLM for tests.
#[allow(async_fn_in_trait, dead_code)]
pub trait Chat {
    async fn turn(&self, messages: &[serde_json::Value], tools: Option<&serde_json::Value>)
        -> io::Result<(Option<String>, Vec<crate::llm::ToolCall>)>;
}

/// Real chat backend (the served LLM at `[ask].base_url`).
#[allow(dead_code)]
pub struct EndpointChat {
    client: reqwest::Client,
    base_url: String,
    model: String,
    key: String,
    temperature: f64,
    max_tokens: usize,
}
#[allow(dead_code)]
impl EndpointChat {
    pub fn new(cfg: &AskConfig, proxy: Option<&str>) -> io::Result<Self> {
        let client = crate::net::build_client(proxy).map_err(|e| io::Error::other(e.to_string()))?;
        Ok(EndpointChat {
            client,
            base_url: cfg.base_url.clone(),
            model: cfg.model.clone(),
            key: crate::llm::env_key(&["ASK_API_KEY", "OPENAI_API_KEY"]),
            temperature: cfg.temperature,
            max_tokens: cfg.max_tokens,
        })
    }
}
impl Chat for EndpointChat {
    async fn turn(&self, messages: &[serde_json::Value], tools: Option<&serde_json::Value>)
        -> io::Result<(Option<String>, Vec<crate::llm::ToolCall>)> {
        let (content, calls, _tok, _ms) = crate::llm::chat_turn(
            &self.client, &self.base_url, &self.model, &self.key, messages, tools, self.temperature, self.max_tokens,
        ).await?;
        Ok((content, calls))
    }
}

/// The single tool exposed to the model.
#[allow(dead_code)]
pub fn search_tool() -> serde_json::Value {
    serde_json::json!([{
        "type": "function",
        "function": {
            "name": "search_corpus",
            "description": "Search the local knowledge corpus for passages relevant to a query. Call again with a refined query if the passages don't answer the question.",
            "parameters": { "type": "object", "properties": { "query": { "type": "string" } }, "required": ["query"] }
        }
    }])
}

/// Extract `[n]` citation numbers from the answer, deduped, in first-seen order.
#[allow(dead_code)]
pub fn parse_citations(text: &str) -> Vec<usize> {
    let bytes = text.as_bytes();
    let mut out = Vec::new();
    let mut seen = std::collections::HashSet::new();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'[' {
            let mut j = i + 1;
            while j < bytes.len() && bytes[j].is_ascii_digit() { j += 1; }
            if j > i + 1 && j < bytes.len() && bytes[j] == b']' {
                if let Ok(n) = text[i + 1..j].parse::<usize>() {
                    if seen.insert(n) { out.push(n); }
                }
                i = j + 1;
                continue;
            }
        }
        i += 1;
    }
    out
}

/// Map cited numbers to their passages (skipping unknown numbers).
#[allow(dead_code)]
pub fn cited_sources(cited: &[usize], registry: &[Passage]) -> Vec<Source> {
    cited.iter().filter_map(|&n| {
        registry.iter().find(|p| p.n == n).map(|p| Source { n, source: p.source.clone(), title: p.title.clone(), score: p.score })
    }).collect()
}

/// Parse the not-found prompt choice.
#[allow(dead_code)]
pub fn parse_choice(input: &str) -> Choice {
    match input.trim().to_lowercase().as_str() {
        "1" => Choice::Provide,
        "2" => Choice::Detail,
        "3" => Choice::Chance,
        "q" | "quit" => Choice::Quit,
        _ => Choice::Unknown,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_citations_dedups_in_order() {
        assert_eq!(parse_citations("Foo [1] bar [3] baz [1] and [2]."), vec![1, 3, 2]);
        assert_eq!(parse_citations("no cites here"), Vec::<usize>::new());
        assert_eq!(parse_citations("[10] then [2]"), vec![10, 2]);
    }

    #[test]
    fn cited_sources_maps_and_skips_unknown() {
        let reg = vec![
            Passage { n: 1, source: "a.md".into(), title: "A".into(), text: "x".into(), score: 0.9 },
            Passage { n: 2, source: "b.md".into(), title: "B".into(), text: "y".into(), score: 0.5 },
        ];
        let s = cited_sources(&[2, 9], &reg); // 9 doesn't exist → skipped
        assert_eq!(s.len(), 1);
        assert_eq!(s[0].n, 2);
        assert_eq!(s[0].source, "b.md");
    }

    #[test]
    fn parse_choice_maps_inputs() {
        assert!(matches!(parse_choice(" 1 "), Choice::Provide));
        assert!(matches!(parse_choice("2"), Choice::Detail));
        assert!(matches!(parse_choice("3"), Choice::Chance));
        assert!(matches!(parse_choice("Q"), Choice::Quit));
        assert!(matches!(parse_choice("wat"), Choice::Unknown));
    }
}
