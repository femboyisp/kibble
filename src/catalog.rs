use crate::corpus::Document;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::Path;
use std::sync::OnceLock;

#[derive(Debug, Deserialize)]
pub struct TopicDef {
    #[serde(default)]
    pub keywords: Vec<String>,
}

#[derive(Debug, Deserialize)]
pub struct SourceDefault {
    #[serde(default = "default_role")]
    pub role: String,
    #[serde(default)]
    pub topics: Vec<String>,
}

fn default_role() -> String {
    "style".to_string()
}

#[derive(Debug, Deserialize)]
pub struct Taxonomy {
    #[serde(default)]
    pub topics: HashMap<String, TopicDef>,
    #[serde(default)]
    pub source_defaults: HashMap<String, SourceDefault>,
}

#[derive(Debug, Deserialize, Default)]
pub struct Override {
    pub role: Option<String>,
    pub topics: Option<Vec<String>>,
    pub lora_bucket: Option<String>,
    pub rag: Option<bool>,
}

#[derive(Debug, Default)]
pub struct Overrides(pub HashMap<String, Override>);

#[derive(Serialize)]
pub struct CatalogEntry {
    pub doc_id: String,
    pub source: String,
    pub title: String,
    pub role: String,
    pub topics: Vec<String>,
    pub lora_bucket: String,
    pub rag: bool,
    pub is_reference: bool,
    pub chars: usize,
    #[serde(skip_serializing_if = "Option::is_none", default)] pub auto_topic: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", default)] pub topic_confidence: Option<f32>,
}

fn lora_bucket_for(role: &str) -> String {
    match role {
        "code" => "code",
        "knowledge" => "knowledge",
        "capability" => "capability",
        "craft" => "reference",
        other => other, // style, reference
    }
    .to_string()
}

pub fn load_taxonomy(path: &Path) -> Taxonomy {
    std::fs::read_to_string(path)
        .ok()
        .and_then(|s| serde_yaml::from_str(&s).ok())
        .unwrap_or(Taxonomy { topics: HashMap::new(), source_defaults: HashMap::new() })
}

pub fn load_overrides(path: &Path) -> Overrides {
    std::fs::read_to_string(path)
        .ok()
        .and_then(|s| serde_json::from_str::<HashMap<String, Override>>(&s).ok())
        .map(Overrides)
        .unwrap_or_default()
}

/// Classify `doc` with no fallback role. Thin wrapper over [`classify_with_fallback`].
pub fn classify(doc: &Document, taxonomy: &Taxonomy, overrides: &Overrides) -> CatalogEntry {
    classify_with_fallback(doc, taxonomy, overrides, None)
}

// Lowercase once per build and probe each distinct keyword width in the document.
// Complete UTF-8 needles can only match on character boundaries, even in byte windows.
struct KeywordIndex<'a> {
    active_topics: usize,
    first_bytes: [bool; 256],
    widths: BTreeSet<usize>,
    words: HashMap<Vec<u8>, Vec<&'a String>>,
}

impl<'a> KeywordIndex<'a> {
    fn new(taxonomy: &'a Taxonomy) -> Option<Self> {
        // Direct matching may need only one check per active topic. Each indexed
        // width costs a full document pass, even with many keywords per topic.
        let active_topics = taxonomy
            .topics
            .values()
            .filter(|def| !def.keywords.is_empty())
            .count();
        let max_widths = active_topics / 256;
        if max_widths == 0 {
            return None;
        }
        // Budget per-key overhead and input bytes, and cap bytes hashed per position.
        let mut budget = 16 * 1024 * 1024usize;
        let mut first_bytes = [false; 256];
        let mut widths = BTreeSet::new();
        let mut words: HashMap<_, Vec<_>> = HashMap::new();
        for (topic, def) in &taxonomy.topics {
            for keyword in &def.keywords {
                budget = budget.checked_sub(64 + keyword.len())?;
                let key = keyword.to_lowercase().into_bytes();
                if let Some(&first) = key.first() {
                    first_bytes[usize::from(first)] = true;
                }
                if widths.insert(key.len())
                    && (widths.len() > max_widths || widths.iter().sum::<usize>() > 512)
                {
                    return None;
                }
                let hits = words.entry(key).or_default();
                if hits.last() != Some(&topic) {
                    hits.push(topic);
                }
            }
        }
        // Don't pay for width scans when most of the supplied terms are copies.
        if words.len() < 32 * widths.len() {
            return None;
        }
        Some(Self {
            active_topics,
            first_bytes,
            widths,
            words,
        })
    }

    fn matches(&self, hay: &str) -> BTreeSet<&'a String> {
        let mut matched = BTreeSet::new();
        let mut seen = HashSet::new();
        for &width in &self.widths {
            if width == 0 {
                // str::contains("") is always true.
                matched.extend(self.words[b"".as_slice()].iter().copied());
                if matched.len() == self.active_topics {
                    break;
                }
                continue;
            }
            for window in hay.as_bytes().windows(width) {
                if !self.first_bytes[usize::from(window[0])] {
                    continue;
                }
                if let Some(topics) = self.words.get(window) {
                    // A common word can belong to many topics. Expand it only once.
                    if seen.insert(window) {
                        matched.extend(topics.iter().copied());
                        if matched.len() == self.active_topics {
                            return matched;
                        }
                    }
                }
            }
        }
        matched
    }
}

pub(crate) struct Classifier<'a> {
    taxonomy: &'a Taxonomy,
    overrides: &'a Overrides,
    index: OnceLock<Option<KeywordIndex<'a>>>,
}

impl<'a> Classifier<'a> {
    pub(crate) fn new(taxonomy: &'a Taxonomy, overrides: &'a Overrides) -> Self {
        Self {
            taxonomy,
            overrides,
            index: OnceLock::new(),
        }
    }

    pub(crate) fn classify(&self, doc: &Document, fallback_role: Option<&str>) -> CatalogEntry {
        let default = self.taxonomy.source_defaults.get(&doc.source);
        let doc_override = self.overrides.0.get(&doc.doc_id);
        let topics = classify_topics(doc, self, default, doc_override);
        make_entry(doc, default, doc_override, topics, fallback_role)
    }
}

fn classify_topics(
    doc: &Document,
    classifier: &Classifier<'_>,
    default: Option<&SourceDefault>,
    doc_override: Option<&Override>,
) -> Vec<String> {
    // An explicit list replaces both source defaults and keyword matches, even when empty.
    if let Some(topics) = doc_override.and_then(|ov| ov.topics.as_ref()) {
        return topics.clone();
    }
    let mut topics = default.map(|d| d.topics.clone()).unwrap_or_default();
    let taxonomy = classifier.taxonomy;
    if taxonomy.topics.is_empty() {
        return topics;
    }

    // Keyword scan over title + first 8000 chars of text.
    let hay = {
        let mut s = doc.title.to_lowercase();
        s.push(' ');
        let body: String = doc.text.chars().take(8000).collect();
        s.push_str(&body.to_lowercase());
        s
    };
    if let Some(index) = classifier.index.get_or_init(|| KeywordIndex::new(taxonomy)) {
        let defaults = topics.len();
        for topic in index.matches(&hay) {
            if !topics[..defaults].contains(topic) {
                topics.push(topic.clone());
            }
        }
        return topics;
    }
    // Sorted so keyword-matched topics land in a deterministic order (taxonomy.topics is a HashMap).
    let mut matched: Vec<&String> = taxonomy
        .topics
        .iter()
        .filter(|(topic, def)| {
            def.keywords.iter().any(|k| hay.contains(&k.to_lowercase())) && !topics.contains(*topic)
        })
        .map(|(topic, _)| topic)
        .collect();
    matched.sort();
    for topic in matched {
        topics.push(topic.clone());
    }
    topics
}

/// Classify `doc`, using `fallback_role` as the role when the taxonomy has no source_default
/// for `doc.source` (per-doc overrides and source_defaults still take precedence).
pub fn classify_with_fallback(
    doc: &Document,
    taxonomy: &Taxonomy,
    overrides: &Overrides,
    fallback_role: Option<&str>,
) -> CatalogEntry {
    // A one-shot call cannot amortise building an index.
    Classifier {
        taxonomy,
        overrides,
        index: OnceLock::from(None),
    }
    .classify(doc, fallback_role)
}

fn make_entry(
    doc: &Document,
    default: Option<&SourceDefault>,
    doc_override: Option<&Override>,
    topics: Vec<String>,
    fallback_role: Option<&str>,
) -> CatalogEntry {
    let mut role = default
        .map(|d| d.role.clone())
        .or_else(|| fallback_role.map(|r| r.to_string()))
        .unwrap_or_else(|| if doc.is_reference { "reference".to_string() } else { "style".to_string() });
    let mut lora_bucket = lora_bucket_for(&role);
    let mut rag = matches!(role.as_str(), "reference" | "code" | "knowledge" | "craft" | "style");

    if let Some(ov) = doc_override {
        if let Some(r) = &ov.role {
            role = r.clone();
            lora_bucket = lora_bucket_for(&role);
            rag = matches!(role.as_str(), "reference" | "code" | "knowledge" | "craft" | "style");
        }
        if let Some(lb) = &ov.lora_bucket {
            lora_bucket = lb.clone();
        }
        if let Some(rg) = ov.rag {
            rag = rg;
        }
    }

    CatalogEntry {
        doc_id: doc.doc_id.clone(),
        source: doc.source.clone(),
        title: doc.title.clone(),
        role,
        topics,
        lora_bucket,
        rag,
        is_reference: doc.is_reference,
        chars: doc.text.chars().count(),
        auto_topic: None,
        topic_confidence: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::corpus::Document;

    fn doc(source: &str, is_ref: bool, text: &str) -> Document {
        Document {
            doc_id: format!("{source}:x"),
            text: text.to_string(),
            source: source.to_string(),
            title: "x".to_string(),
            is_reference: is_ref,
        }
    }

    #[test]
    fn source_default_role_and_lora_bucket() {
        let tax = Taxonomy {
            topics: HashMap::new(),
            source_defaults: HashMap::from([(
                "twitter".to_string(),
                SourceDefault { role: "style".to_string(), topics: vec!["humor".to_string()] },
            )]),
        };
        let overrides = Overrides(HashMap::new());
        let entry = classify(&doc("twitter", false, "lol meme"), &tax, &overrides);
        assert_eq!(entry.role, "style");
        assert_eq!(entry.topics, ["humor"]);
        assert_eq!(entry.lora_bucket, "style");
        assert!(entry.rag);
    }

    #[test]
    fn keyword_adds_topic_and_craft_maps_to_reference_bucket() {
        let tax = Taxonomy {
            topics: HashMap::from([(
                "security".to_string(),
                TopicDef { keywords: vec!["ransomware".to_string()] },
            )]),
            source_defaults: HashMap::from([(
                "web".to_string(),
                SourceDefault { role: "craft".to_string(), topics: vec![] },
            )]),
        };
        let overrides = Overrides(HashMap::new());
        let entry = classify(&doc("web", false, "a ransomware writeup"), &tax, &overrides);
        assert_eq!(entry.lora_bucket, "reference"); // craft -> reference
        assert!(entry.topics.contains(&"security".to_string()));
    }

    #[test]
    fn explicit_topics_replace_defaults_and_matches_even_when_empty() {
        let tax = Taxonomy {
            topics: HashMap::from([(
                "match".into(),
                TopicDef {
                    keywords: vec!["猫".into()],
                },
            )]),
            source_defaults: HashMap::from([(
                "web".into(),
                SourceDefault {
                    role: "style".into(),
                    topics: vec!["default".into()],
                },
            )]),
        };
        let document = doc("web", false, "猫");
        for (topics, expected) in [
            (None, vec!["default", "match"]),
            (Some(vec![]), vec![]),
            (Some(vec!["manual".into()]), vec!["manual"]),
        ] {
            let ov = Override {
                role: Some("code".into()),
                topics,
                ..Override::default()
            };
            let overrides = Overrides(HashMap::from([(document.doc_id.clone(), ov)]));
            let entry = classify(&document, &tax, &overrides);
            assert_eq!(entry.topics, expected);
            assert_eq!(entry.role, "code");
            assert_eq!(entry.chars, 1);
        }
    }

    #[test]
    fn indexed_topics_match_direct_scan_and_preserve_precedence() {
        let mut tax = Taxonomy {
            topics: (0..2048)
                .map(|i| {
                    let keywords = vec!["never".into(), format!("term{i:04}")];
                    (format!("unused-{i}"), TopicDef { keywords })
                })
                .collect(),
            source_defaults: HashMap::from([(
                "web".into(),
                SourceDefault {
                    role: "craft".into(),
                    topics: vec!["z".into(), "z".into()],
                },
            )]),
        };
        for (topic, terms) in [
            ("z", vec!["A"]),
            ("nested", vec!["aa", "AA", "aaa"]),
            ("shared", vec!["Aa"]),
            ("empty", vec![""]),
            ("accent", vec!["CAFÉ"]),
            ("boundary", vec!["x 猫"]),
            ("cat", vec!["猫"]),
            ("expands", vec!["İ"]),
        ] {
            let keywords = terms.into_iter().map(String::from).collect();
            tax.topics.insert(topic.into(), TopicDef { keywords });
        }
        let mut overrides = Overrides::default();
        let manual = doc("manual", false, "AAA");
        overrides.0.insert(
            manual.doc_id.clone(),
            Override {
                topics: Some(vec![]),
                ..Override::default()
            },
        );
        let classifier = Classifier::new(&tax, &overrides);
        assert!(classifier.classify(&manual, None).topics.is_empty());
        assert!(classifier.index.get().is_none());
        let first = doc("web", false, "猫 aaa Café i\u{307}");
        let entry = classifier.classify(&first, Some("code"));
        assert_eq!(entry.role, "craft");
        assert_eq!(
            entry.topics,
            ["z", "z", "accent", "boundary", "cat", "empty", "expands", "nested", "shared"]
        );
        assert!(matches!(classifier.index.get(), Some(Some(_))));
        for text in [
            String::new(),
            "a".repeat(8000),
            "猫".repeat(7998) + "Aa",
            "猫".repeat(7999) + "Aa",
            "never ".repeat(1000),
        ] {
            let d = doc("other", false, &text);
            let indexed = classifier.classify(&d, Some("code"));
            assert_eq!(indexed.role, "code");
            assert_eq!(indexed.topics, classify(&d, &tax, &overrides).topics);
        }

        drop(classifier);
        tax.topics.get_mut("nested").unwrap().keywords = vec!["a".repeat(513)];
        let classifier = Classifier::new(&tax, &overrides);
        let actual = classifier.classify(&first, None);
        assert_eq!(actual.topics, classify(&first, &tax, &overrides).topics);
        assert!(matches!(classifier.index.get(), Some(None)));
    }

    #[test]
    fn sparse_widths_and_repeated_terms_use_the_direct_scan() {
        let mut tax = Taxonomy {
            topics: (0..256)
                .map(|i| {
                    let keywords = vec!["z".repeat(1 + i % 27), format!("sku{i:06}")];
                    (format!("product-{i}"), TopicDef { keywords })
                })
                .collect(),
            source_defaults: HashMap::new(),
        };
        let overrides = Overrides::default();
        let d = doc("web", false, "SKU000001 abc");
        let check = |tax: &Taxonomy| {
            let classifier = Classifier::new(tax, &overrides);
            let entry = classifier.classify(&d, None);
            assert_eq!(entry.topics, classify(&d, tax, &overrides).topics);
            assert!(matches!(classifier.index.get(), Some(None)));
        };
        check(&tax);
        for def in tax.topics.values_mut() {
            def.keywords = vec!["ABC".into(), "abc".into()];
        }
        check(&tax);
        for def in tax.topics.values_mut() {
            def.keywords.clear();
        }
        check(&tax);
        tax.topics.clear();
        let empty = Classifier::new(&tax, &overrides);
        assert!(empty.classify(&d, None).topics.is_empty());
        assert!(empty.index.get().is_none());
    }

    #[test]
    fn early_hits_need_enough_topics_per_width() {
        let d = doc("web", false, &format!("delivery {}", "x".repeat(7991)));
        let overrides = Overrides::default();
        for (count, terms, widths, indexed) in [
            (1, 256, 1, false),
            (128, 16, 1, false),
            (1024, 16, 8, false),
            (2048, 16, 8, true),
        ] {
            let mut tax = Taxonomy {
                topics: HashMap::new(),
                source_defaults: HashMap::new(),
            };
            for i in 0..count {
                let mut keywords = vec!["delivery".into()];
                keywords
                    .extend((1..terms).map(|j| format!("{i:05}{j:03}{}", "x".repeat(j % widths))));
                tax.topics
                    .insert(format!("topic-{i}"), TopicDef { keywords });
            }
            let classifier = Classifier::new(&tax, &overrides);
            let entry = classifier.classify(&d, None);
            assert_eq!(entry.topics.len(), count);
            assert_eq!(entry.topics, classify(&d, &tax, &overrides).topics);
            assert_eq!(matches!(classifier.index.get(), Some(Some(_))), indexed);
        }
    }

    #[test]
    fn empty_keyword_can_match_every_active_topic() {
        let mut tax = Taxonomy {
            topics: (0..512)
                .map(|i| {
                    let keywords = vec![String::new(), format!("term{i:03}")];
                    (format!("topic-{i}"), TopicDef { keywords })
                })
                .collect(),
            source_defaults: HashMap::new(),
        };
        tax.topics
            .insert("inactive".into(), TopicDef { keywords: vec![] });
        let index = KeywordIndex::new(&tax).unwrap();
        let matches = index.matches("no named terms");
        assert_eq!(matches.len(), 512);
        assert_eq!(matches.len(), index.active_topics);
    }

    #[test]
    fn override_wins() {
        let tax = Taxonomy { topics: HashMap::new(), source_defaults: HashMap::new() };
        let overrides = Overrides(HashMap::from([(
            "twitter:x".to_string(),
            Override { role: Some("code".to_string()), topics: None, lora_bucket: None, rag: None },
        )]));
        let entry = classify(&doc("twitter", false, "hi"), &tax, &overrides);
        assert_eq!(entry.role, "code");
        assert_eq!(entry.lora_bucket, "code");
    }

    #[test]
    fn classify_leaves_auto_topic_none() {
        let d = doc("me", false, "some text");
        let e = classify(&d, &Taxonomy { topics: Default::default(), source_defaults: Default::default() }, &Overrides::default());
        assert!(e.auto_topic.is_none() && e.topic_confidence.is_none());
    }
}
