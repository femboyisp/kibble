use crate::corpus::Document;
use crate::text::{chunk_text, pick_template, split_bucket, topic_from_title};
use serde::Serialize;

pub const SYSTEM_PROMPT: &str = "Write in my voice: direct, technical, slightly irreverent, like my blog posts and short posts — clear structure, no corporate filler.";

pub const USER_PROMPT_TEMPLATES: &[&str] = &[
    "Write this in my voice for a blog post: {topic}",
    "Turn this idea into something I'd actually publish: {topic}",
    "Explain the following the way I would write it: {topic}",
    "Draft a short post about: {topic}",
];

pub const REFERENCE_USER_TEMPLATES: &[&str] = &[
    "Match this BBS/hacker-text cadence (vocabulary and tone only, not facts): {topic}",
    "Write a paragraph in old-school textfile voice about: {topic}",
];

pub const MAX_CHUNK_CHARS: usize = 3500;
pub const MIN_LONGFORM_CHARS: usize = 120;

#[derive(Serialize)]
pub struct Msg {
    pub role: String,
    pub content: String,
}

#[derive(Serialize)]
pub struct Row {
    pub messages: Vec<Msg>,
}

fn make_row(user: String, assistant: String) -> Row {
    Row {
        messages: vec![
            Msg { role: "system".to_string(), content: SYSTEM_PROMPT.to_string() },
            Msg { role: "user".to_string(), content: user },
            Msg { role: "assistant".to_string(), content: assistant },
        ],
    }
}

pub fn doc_to_rows(doc: &Document, role: &str) -> Vec<Row> {
    let templates: &[&str] = if role == "reference" {
        REFERENCE_USER_TEMPLATES
    } else {
        USER_PROMPT_TEMPLATES
    };

    if doc.source == "twitter" {
        if doc.text.chars().count() < 20 {
            return vec![];
        }
        let topic: String = doc.text.chars().take(200).collect();
        let user = pick_template(&doc.doc_id, 0, templates).replace("{topic}", &topic);
        return vec![make_row(user, doc.text.clone())];
    }

    let mut rows = Vec::new();
    for (i, chunk) in chunk_text(&doc.text, MAX_CHUNK_CHARS).into_iter().enumerate() {
        if chunk.chars().count() < MIN_LONGFORM_CHARS {
            continue;
        }
        let topic = topic_from_title(&doc.title);
        let user = pick_template(&doc.doc_id, i, templates).replace("{topic}", &topic);
        rows.push(make_row(user, chunk));
    }
    rows
}

pub fn split_rows(rows_with_id: Vec<(String, Row)>) -> (Vec<Row>, Vec<Row>, Vec<Row>) {
    let (mut train, mut valid, mut test) = (Vec::new(), Vec::new(), Vec::new());
    for (doc_id, row) in rows_with_id {
        let b = split_bucket(&doc_id);
        if b < 78 {
            train.push(row);
        } else if b < 90 {
            valid.push(row);
        } else {
            test.push(row);
        }
    }
    (train, valid, test)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::corpus::Document;

    fn doc(source: &str, text: &str) -> Document {
        Document {
            doc_id: format!("{source}:x"),
            text: text.to_string(),
            source: source.to_string(),
            title: "my_post".to_string(),
            is_reference: source == "textfile",
        }
    }

    #[test]
    fn twitter_makes_one_row_with_system_user_assistant() {
        let rows = doc_to_rows(&doc("twitter", "this is a long enough tweet body"), "style");
        assert_eq!(rows.len(), 1);
        let m = &rows[0].messages;
        assert_eq!(m.len(), 3);
        assert_eq!(m[0].role, "system");
        assert_eq!(m[0].content, SYSTEM_PROMPT);
        assert_eq!(m[1].role, "user");
        assert_eq!(m[2].role, "assistant");
        assert_eq!(m[2].content, "this is a long enough tweet body");
    }

    #[test]
    fn short_twitter_is_skipped() {
        let rows = doc_to_rows(&doc("twitter", "too short"), "style");
        assert!(rows.is_empty());
    }

    #[test]
    fn reference_uses_reference_templates() {
        let long = "word ".repeat(40); // > 120 chars
        let rows = doc_to_rows(&doc("textfile", &long), "reference");
        assert_eq!(rows.len(), 1);
        // user content must come from a REFERENCE template (contains "textfile voice" or "BBS")
        let u = &rows[0].messages[1].content;
        assert!(u.contains("BBS") || u.contains("textfile voice"));
    }

    #[test]
    fn split_rows_buckets_by_doc_id() {
        let r = Row { messages: vec![] };
        let (tr, va, te) = split_rows(vec![("twitter:111".to_string(), r)]);
        assert_eq!(tr.len() + va.len() + te.len(), 1);
    }
}
