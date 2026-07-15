//! `kirby` auto-topics (Spec B) — assign each catalog document a hierarchical topic from the
//! train answer-cluster space. See docs/CATALOG.md. Opt-in via `[classify].enabled`.

use crate::catalog::CatalogEntry;
use std::collections::HashMap;

#[derive(Debug, serde::Serialize, PartialEq)]
#[allow(dead_code)]
pub struct TopicSummary {
    pub path: String,
    pub size: usize,
    pub samples: Vec<String>,
}

#[allow(dead_code)]
pub fn assign_doc_topics(
    assign: &[usize],
    doc_ids: &[String],
    labels: &[String],
    n_clusters: usize,
    entries: &mut [CatalogEntry],
) -> Vec<TopicSummary> {
    // Per-document cluster counts.
    let mut per_doc: HashMap<&str, HashMap<usize, usize>> = HashMap::new();
    for (i, &c) in assign.iter().enumerate() {
        *per_doc.entry(doc_ids[i].as_str()).or_default().entry(c).or_default() += 1;
    }
    // Majority cluster per document (ties → lowest cluster index; deterministic regardless of map order).
    let mut doc_topic: HashMap<&str, (usize, f32)> = HashMap::new();
    for (doc, counts) in &per_doc {
        let total: usize = counts.values().sum();
        let mut best_c = usize::MAX;
        let mut best_n = 0usize;
        for (&c, &n) in counts {
            if n > best_n || (n == best_n && c < best_c) {
                best_n = n;
                best_c = c;
            }
        }
        doc_topic.insert(doc, (best_c, best_n as f32 / total as f32));
    }
    // Write onto entries; accumulate the topics.json summary.
    let mut sizes = vec![0usize; n_clusters];
    let mut samples: Vec<Vec<String>> = vec![Vec::new(); n_clusters];
    for e in entries.iter_mut() {
        if let Some(&(c, conf)) = doc_topic.get(e.doc_id.as_str()) {
            e.auto_topic = Some(labels.get(c).cloned().unwrap_or_default());
            e.topic_confidence = Some(conf);
            if c < n_clusters {
                sizes[c] += 1;
                if samples[c].len() < 3 {
                    samples[c].push(e.title.clone());
                }
            }
        }
    }
    (0..n_clusters)
        .map(|c| TopicSummary {
            path: labels.get(c).cloned().unwrap_or_default(),
            size: sizes[c],
            samples: std::mem::take(&mut samples[c]),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog::CatalogEntry;

    fn entry(doc_id: &str, title: &str) -> CatalogEntry {
        CatalogEntry {
            doc_id: doc_id.into(), source: "s".into(), title: title.into(), role: "style".into(),
            topics: vec![], lora_bucket: "style".into(), rag: false, is_reference: false, chars: 1,
            auto_topic: None, topic_confidence: None,
        }
    }

    #[test]
    fn majority_and_confidence() {
        // doc A: rows in clusters [0,0,1] -> majority 0, conf 2/3. doc B: [1] -> 1, conf 1.
        let assign = vec![0, 0, 1, 1];
        let doc_ids = vec!["A".into(), "A".into(), "A".into(), "B".into()];
        let labels = vec!["T0".into(), "T1".into()];
        let mut es = vec![entry("A", "Atitle"), entry("B", "Btitle")];
        let topics = assign_doc_topics(&assign, &doc_ids, &labels, 2, &mut es);
        assert_eq!(es[0].auto_topic.as_deref(), Some("T0"));
        assert_eq!(es[0].topic_confidence, Some(2.0 / 3.0));
        assert_eq!(es[1].auto_topic.as_deref(), Some("T1"));
        assert_eq!(es[1].topic_confidence, Some(1.0));
        // topics.json summary: T0 has 1 doc (A), T1 has 1 doc (B)
        assert_eq!(topics[0], TopicSummary { path: "T0".into(), size: 1, samples: vec!["Atitle".into()] });
        assert_eq!(topics[1].size, 1);
    }

    #[test]
    fn tie_breaks_to_lowest_cluster_index() {
        // doc A: one row cluster 1, one row cluster 0 -> tie -> lowest index 0.
        let assign = vec![1, 0];
        let doc_ids = vec!["A".into(), "A".into()];
        let labels = vec!["T0".into(), "T1".into()];
        let mut es = vec![entry("A", "t")];
        assign_doc_topics(&assign, &doc_ids, &labels, 2, &mut es);
        assert_eq!(es[0].auto_topic.as_deref(), Some("T0"));
        assert_eq!(es[0].topic_confidence, Some(0.5));
    }

    #[test]
    fn zero_row_document_stays_none() {
        // entry "Z" has no rows in assign -> stays None.
        let assign = vec![0];
        let doc_ids = vec!["A".into()];
        let labels = vec!["T0".into()];
        let mut es = vec![entry("A", "a"), entry("Z", "z")];
        assign_doc_topics(&assign, &doc_ids, &labels, 1, &mut es);
        assert!(es[1].auto_topic.is_none() && es[1].topic_confidence.is_none());
    }
}
