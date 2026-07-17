//! Detect an SFT dataset's schema and map each record to a `{messages}` `Row`.

use serde_json::Value;

#[derive(Debug, Clone, PartialEq)]
pub enum Schema {
    Messages,
    ShareGpt,
    Alpaca,
    PromptResponse,
    QuestionAnswer,
    TextOnly,
    Unknown(Vec<String>),
}

impl Schema {
    #[allow(dead_code)]
    pub fn label(&self) -> &'static str {
        match self {
            Schema::Messages => "messages",
            Schema::ShareGpt => "sharegpt",
            Schema::Alpaca => "alpaca",
            Schema::PromptResponse => "prompt-response",
            Schema::QuestionAnswer => "question-answer",
            Schema::TextOnly => "text-only",
            Schema::Unknown(_) => "unknown",
        }
    }
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct ColumnMap {
    pub user: String,
    pub assistant: String,
    pub system: Option<String>,
}

fn has_str_key(v: &Value, key: &str) -> bool {
    v.get(key).and_then(|x| x.as_str()).is_some()
}

fn has_array_of(v: &Value, key: &str, a: &str, b: &str) -> bool {
    v.get(key)
        .and_then(|x| x.as_array())
        .and_then(|arr| arr.first())
        .map(|first| first.get(a).is_some() && first.get(b).is_some())
        .unwrap_or(false)
}

fn column_names(v: &Value) -> Vec<String> {
    v.as_object().map(|o| o.keys().cloned().collect()).unwrap_or_default()
}

/// Inspect the first record of `sample` and decide the schema. An `override_map` short-circuits
/// detection to the generic user/assistant shape (`PromptResponse`), letting the caller map exotic
/// columns explicitly.
#[allow(dead_code)]
pub fn detect_schema(sample: &[Value], override_map: Option<&ColumnMap>) -> Schema {
    if override_map.is_some() {
        return Schema::PromptResponse;
    }
    let Some(first) = sample.first() else {
        return Schema::Unknown(vec![]);
    };
    if has_array_of(first, "messages", "role", "content") {
        return Schema::Messages;
    }
    if has_array_of(first, "conversations", "from", "value") {
        return Schema::ShareGpt;
    }
    if has_str_key(first, "instruction") && has_str_key(first, "output") {
        return Schema::Alpaca;
    }
    if has_str_key(first, "prompt") && has_str_key(first, "response") {
        return Schema::PromptResponse;
    }
    if has_str_key(first, "question") && has_str_key(first, "answer") {
        return Schema::QuestionAnswer;
    }
    // A lone text/content string with no chat shape is a completion blob, not chat.
    let cols = column_names(first);
    let text_only = (has_str_key(first, "text") || has_str_key(first, "content"))
        && cols.iter().all(|c| c == "text" || c == "content");
    if text_only {
        return Schema::TextOnly;
    }
    Schema::Unknown(cols)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn detects_messages() {
        let s = vec![json!({"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"yo"}]})];
        assert_eq!(detect_schema(&s, None), Schema::Messages);
    }

    #[test]
    fn detects_sharegpt() {
        let s = vec![json!({"conversations":[{"from":"human","value":"hi"},{"from":"gpt","value":"yo"}]})];
        assert_eq!(detect_schema(&s, None), Schema::ShareGpt);
    }

    #[test]
    fn detects_alpaca() {
        let s = vec![json!({"instruction":"do x","input":"","output":"done"})];
        assert_eq!(detect_schema(&s, None), Schema::Alpaca);
    }

    #[test]
    fn detects_prompt_response() {
        let s = vec![json!({"prompt":"q","response":"a"})];
        assert_eq!(detect_schema(&s, None), Schema::PromptResponse);
    }

    #[test]
    fn detects_question_answer() {
        let s = vec![json!({"question":"q","answer":"a"})];
        assert_eq!(detect_schema(&s, None), Schema::QuestionAnswer);
    }

    #[test]
    fn detects_text_only() {
        let s = vec![json!({"text":"just a blob of prose"})];
        assert_eq!(detect_schema(&s, None), Schema::TextOnly);
    }

    #[test]
    fn detects_unknown_carries_columns() {
        let s = vec![json!({"foo":1,"bar":2})];
        match detect_schema(&s, None) {
            Schema::Unknown(cols) => {
                assert!(cols.contains(&"foo".to_string()));
                assert!(cols.contains(&"bar".to_string()));
            }
            other => panic!("expected Unknown, got {other:?}"),
        }
    }

    #[test]
    fn override_forces_prompt_response_shape() {
        let s = vec![json!({"q":"x","a":"y"})];
        let m = ColumnMap { user: "q".into(), assistant: "a".into(), system: None };
        // With an override, detection returns PromptResponse (the generic user/assistant mapping).
        assert_eq!(detect_schema(&s, Some(&m)), Schema::PromptResponse);
    }

    #[test]
    fn label_strings() {
        assert_eq!(Schema::Messages.label(), "messages");
        assert_eq!(Schema::ShareGpt.label(), "sharegpt");
        assert_eq!(Schema::Unknown(vec![]).label(), "unknown");
        assert_eq!(Schema::TextOnly.label(), "text-only");
    }
}
