//! Build-side topic rebalancing: cap over-represented topics by dropping their
//! fringe (farthest-from-centroid) rows, using the existing clusters.json centroids.

use std::path::Path;

/// Indices to drop so no topic exceeds `cap` rows. For each topic in `0..k` whose
/// member count exceeds `cap`, drops the `(count - cap)` members with the lowest
/// `sims` (cosine of a row to its assigned centroid); within a topic, members rank
/// by `sims` descending, ties broken by index ascending (lowest index kept). Returns
/// drop indices sorted ascending. `cap >= 1` (the async caller clamps with `max(1, …)`).
pub fn topic_cap_drops(assign: &[usize], sims: &[f32], k: usize, cap: usize) -> Vec<usize> {
    debug_assert!(cap >= 1, "cap must be >= 1");
    let mut members: Vec<Vec<usize>> = vec![Vec::new(); k];
    for (i, &t) in assign.iter().enumerate() {
        if t < k {
            members[t].push(i);
        }
    }
    let mut drops: Vec<usize> = Vec::new();
    for m in members.iter_mut() {
        if m.len() <= cap {
            continue;
        }
        m.sort_by(|&a, &b| {
            sims[b].partial_cmp(&sims[a]).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b))
        });
        drops.extend_from_slice(&m[cap..]);
    }
    drops.sort_unstable();
    drops
}

/// Compute the train-row indices to drop for topic rebalancing. `train_answers` is
/// the full written-train answer list in on-disk order (each clean row's cleaned
/// answer, then each raw row's verbatim answer). Fail-soft: returns an empty vec when
/// rebalance is off, there's no clusters.json / embed backend, a model or dimension
/// mismatch, or an embed error — never errors the caller.
#[allow(dead_code)]
pub async fn rebalance_drops(repo_root: &Path, train_answers: &[String]) -> std::io::Result<Vec<usize>> {
    let cfg = crate::config::load_config(&repo_root.join("kirby.toml"));
    if !cfg.cluster.rebalance || train_answers.is_empty() || cfg.understand.embed.base_url.is_empty() {
        return Ok(Vec::new());
    }
    let cr = match crate::cluster::load_clusters(&repo_root.join(&cfg.cluster.out), &cfg.understand.embed.model) {
        Some(cr) => cr,
        None => return Ok(Vec::new()),
    };
    let store_dir = repo_root.join(&cfg.understand.embed.store);
    let vecs = match crate::embed::EndpointEmbedder::new(&cfg.understand.embed, cfg.network.proxy.as_deref()) {
        Ok(e) => match crate::vectors::get_or_embed(&e, &store_dir, &cfg.understand.embed.model, train_answers, cfg.understand.embed.batch_size).await {
            Ok(v) => v,
            Err(err) => { eprintln!("kirby: rebalance skipped (embed failed): {err}"); return Ok(Vec::new()); }
        },
        Err(err) => { eprintln!("kirby: rebalance skipped (embed init failed): {err}"); return Ok(Vec::new()); }
    };
    if vecs.is_empty() || cr.centroids[0].len() != vecs[0].len() {
        if !vecs.is_empty() {
            eprintln!("kirby: rebalance skipped — centroid dim {} != embedding dim {}", cr.centroids[0].len(), vecs[0].len());
        }
        return Ok(Vec::new());
    }
    let assign = crate::cluster::assign_topics(&cr.centroids, &vecs);
    let sims: Vec<f32> = assign.iter().enumerate()
        .map(|(i, &t)| crate::vectors::cosine(&vecs[i], &cr.centroids[t]))
        .collect();
    let cap = ((cfg.cluster.max_topic_share * train_answers.len() as f64).floor() as usize).max(1);
    Ok(topic_cap_drops(&assign, &sims, cr.centroids.len(), cap))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drops_lowest_sim_over_cap() {
        // topic 0: rows 0,1,2 sims 0.9,0.5,0.7 ; topic 1: row 3 ; cap 2
        let assign = vec![0, 0, 0, 1];
        let sims = vec![0.9, 0.5, 0.7, 0.99];
        assert_eq!(topic_cap_drops(&assign, &sims, 2, 2), vec![1]);
    }

    #[test]
    fn multi_topic_only_over_cap_dropped() {
        // topic 0: 3 rows (over cap 2) ; topic 1: 2 rows (== cap, untouched)
        let assign = vec![0, 0, 0, 1, 1];
        let sims = vec![0.8, 0.6, 0.9, 0.7, 0.65];
        assert_eq!(topic_cap_drops(&assign, &sims, 2, 2), vec![1]);
    }

    #[test]
    fn tie_break_keeps_lower_index() {
        // topic 0: rows 0,1,2 all sim 0.5 ; cap 2 → keep indices 0,1, drop 2
        let assign = vec![0, 0, 0];
        let sims = vec![0.5, 0.5, 0.5];
        assert_eq!(topic_cap_drops(&assign, &sims, 1, 2), vec![2]);
    }

    #[test]
    fn no_drops_when_under_cap() {
        let assign = vec![0, 1, 0, 1];
        let sims = vec![0.5, 0.5, 0.5, 0.5];
        assert!(topic_cap_drops(&assign, &sims, 2, 10).is_empty());
    }

    #[tokio::test]
    async fn rebalance_drops_failsoft() {
        let dir = std::env::temp_dir().join(format!("kirby_rb_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let ans = vec!["a".to_string(), "b".to_string()];

        // rebalance disabled (default) → empty
        std::fs::write(dir.join("kirby.toml"), "[understand.embed]\nbase_url=\"http://127.0.0.1:1/v1\"\n").unwrap();
        assert!(rebalance_drops(&dir, &ans).await.unwrap().is_empty());

        // enabled but no clusters.json → empty
        std::fs::write(dir.join("kirby.toml"), "[cluster]\nrebalance=true\n[understand.embed]\nbase_url=\"http://127.0.0.1:1/v1\"\nmodel=\"nomic\"\n").unwrap();
        assert!(rebalance_drops(&dir, &ans).await.unwrap().is_empty());

        // enabled + clusters.json but model mismatch → empty (load_clusters guard; no network)
        std::fs::create_dir_all(dir.join("data")).unwrap();
        std::fs::write(dir.join("data/clusters.json"), r#"{"k":1,"model":"other","centroids":[[1.0,0.0]],"labels":["a"],"sizes":[1],"samples":["x"]}"#).unwrap();
        assert!(rebalance_drops(&dir, &ans).await.unwrap().is_empty());

        std::fs::remove_dir_all(&dir).ok();
    }
}
