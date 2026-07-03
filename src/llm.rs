//! Shared OpenAI-compatible chat helper (used by `bench` and `ask`).

use std::time::Instant;

/// A tool/function call the model requested.
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

/// One `/chat/completions` turn. Returns (message content, tool calls,
/// completion tokens, elapsed ms). Sends `tools` with `tool_choice:"auto"` when present.
#[allow(clippy::too_many_arguments)]
pub async fn chat_turn(
    client: &reqwest::Client, base_url: &str, model: &str, key: &str,
    messages: &[serde_json::Value], tools: Option<&serde_json::Value>,
    temperature: f64, max_tokens: usize,
) -> std::io::Result<(Option<String>, Vec<ToolCall>, usize, u128)> {
    let mut body = serde_json::json!({"model":model,"messages":messages,"temperature":temperature,"max_tokens":max_tokens});
    if let Some(t) = tools {
        body["tools"] = t.clone();
        body["tool_choice"] = serde_json::json!("auto");
    }
    let url = format!("{}/chat/completions", base_url.trim_end_matches('/'));
    let start = Instant::now();
    let mut req = client.post(&url).header("content-type","application/json").body(body.to_string());
    if !key.is_empty() { req = req.header("authorization", format!("Bearer {key}")); }
    let resp = req.send().await.map_err(|e| std::io::Error::other(format!("chat request: {e}")))?;
    let text = resp.text().await.map_err(|e| std::io::Error::other(format!("chat body: {e}")))?;
    let elapsed = start.elapsed().as_millis();
    let v: serde_json::Value = serde_json::from_str(&text)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, format!("chat json: {e}")))?;
    let msg = &v["choices"][0]["message"];
    let content = msg.get("content").and_then(|c| c.as_str()).filter(|s| !s.is_empty()).map(String::from);
    let mut calls = Vec::new();
    if let Some(tcs) = msg.get("tool_calls").and_then(|t| t.as_array()) {
        for tc in tcs {
            calls.push(ToolCall {
                id: tc.get("id").and_then(|x| x.as_str()).unwrap_or("").to_string(),
                name: tc["function"]["name"].as_str().unwrap_or("").to_string(),
                arguments: tc["function"]["arguments"].as_str().unwrap_or("{}").to_string(),
            });
        }
    }
    let tokens = v["usage"]["completion_tokens"].as_u64()
        .unwrap_or_else(|| content.as_deref().unwrap_or("").split_whitespace().count() as u64) as usize;
    Ok((content, calls, tokens, elapsed))
}

/// First non-empty env var among `names`, else empty string.
pub fn env_key(names: &[&str]) -> String {
    for n in names {
        if let Ok(v) = std::env::var(n) {
            if !v.is_empty() { return v; }
        }
    }
    String::new()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn env_key_picks_first_present() {
        std::env::set_var("KIRBY_LLM_TEST_A", "");
        std::env::set_var("KIRBY_LLM_TEST_B", "beta");
        assert_eq!(env_key(&["KIRBY_LLM_TEST_A", "KIRBY_LLM_TEST_B"]), "beta");
        assert_eq!(env_key(&["KIRBY_LLM_TEST_MISSING"]), "");
        std::env::remove_var("KIRBY_LLM_TEST_A");
        std::env::remove_var("KIRBY_LLM_TEST_B");
    }

    #[tokio::test]
    async fn chat_turn_parses_content_and_tool_calls() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut s, _) = listener.accept().await.unwrap();
            use tokio::io::{AsyncReadExt, AsyncWriteExt};
            let mut b = [0u8; 4096]; let _ = s.read(&mut b).await.unwrap();
            let json = r#"{"choices":[{"message":{"content":null,"tool_calls":[{"id":"c1","type":"function","function":{"name":"search_corpus","arguments":"{\"query\":\"fox\"}"}}]}}],"usage":{"completion_tokens":3}}"#;
            let resp = format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", json.len(), json);
            s.write_all(resp.as_bytes()).await.unwrap();
        });
        let client = reqwest::Client::new();
        let (content, calls, _tok, _ms) = chat_turn(&client, &format!("http://{addr}/v1"), "m", "", &[serde_json::json!({"role":"user","content":"hi"})], None, 0.0, 64).await.unwrap();
        server.await.unwrap();
        assert!(content.is_none());
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "search_corpus");
        assert!(calls[0].arguments.contains("fox"));
    }
}
