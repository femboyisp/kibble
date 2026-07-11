//! Build-side topic rebalancing: cap over-represented topics by dropping their
//! fringe (farthest-from-centroid) rows, using the existing clusters.json centroids.

/// Indices to drop so no topic exceeds `cap` rows. For each topic in `0..k` whose
/// member count exceeds `cap`, drops the `(count - cap)` members with the lowest
/// `sims` (cosine of a row to its assigned centroid); within a topic, members rank
/// by `sims` descending, ties broken by index ascending (lowest index kept). Returns
/// drop indices sorted ascending. `cap >= 1` (the async caller clamps with `max(1, …)`).
#[allow(dead_code)]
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
}
