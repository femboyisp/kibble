use std::collections::{HashMap, HashSet};

const N_PERM: usize = 64;
const BANDS: usize = 16;
const ROWS_PER_BAND: usize = 4; // BANDS * ROWS_PER_BAND == N_PERM

fn fnv1a(s: &str) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for byte in s.as_bytes() {
        h ^= *byte as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// Character k-shingles (hashed). Empty → no shingles.
fn shingles(key: &str, k: usize) -> Vec<u64> {
    // Pair UTF-8 boundaries k characters apart. The final boundary also
    // gives a single whole-key shingle when the key is shorter than k.
    let starts = key.char_indices().map(|(i, _)| i);
    let ends = starts.clone().skip(k).chain([key.len()]);
    let mut out: Vec<_> = starts
        .zip(ends)
        .map(|(start, end)| fnv1a(&key[start..end]))
        .collect();
    out.sort_unstable();
    out.dedup();
    out
}

/// MinHash signature, or None when there are no shingles (empty answer).
fn signature(shingle_hashes: &[u64]) -> Option<[u64; N_PERM]> {
    if shingle_hashes.is_empty() {
        return None;
    }
    let mut sig = [u64::MAX; N_PERM];
    for (i, slot) in sig.iter_mut().enumerate() {
        let a = (i as u64).wrapping_mul(0x9E3779B97F4A7C15).wrapping_add(1);
        let b = (i as u64).wrapping_mul(0xC2B2AE3D27D4EB4F).wrapping_add(0x165667B19E3779F9);
        let mut m = u64::MAX;
        for &x in shingle_hashes {
            let h = a.wrapping_mul(x) ^ b;
            if h < m { m = h; }
        }
        *slot = m;
    }
    Some(sig)
}

fn jaccard_est(a: &[u64; N_PERM], b: &[u64; N_PERM]) -> f64 {
    let eq = a.iter().zip(b.iter()).filter(|(x, y)| x == y).count();
    eq as f64 / N_PERM as f64
}

pub(crate) struct UnionFind {
    parent: Vec<usize>,
}
impl UnionFind {
    pub(crate) fn new(n: usize) -> Self {
        UnionFind { parent: (0..n).collect() }
    }
    pub(crate) fn find(&mut self, x: usize) -> usize {
        let mut root = x;
        while self.parent[root] != root {
            root = self.parent[root];
        }
        let mut cur = x;
        while self.parent[cur] != cur {
            let next = self.parent[cur];
            self.parent[cur] = root;
            cur = next;
        }
        root
    }
    pub(crate) fn union(&mut self, a: usize, b: usize) {
        let (ra, rb) = (self.find(a), self.find(b));
        if ra != rb {
            self.parent[ra.max(rb)] = ra.min(rb); // keep the lower index as root
        }
    }
}

pub fn near_dup_drop_indices(keys: &[String], threshold: f64, shingle_size: usize) -> HashSet<usize> {
    if threshold.is_nan() || threshold > 1.0 {
        return HashSet::new();
    }

    let n = keys.len();
    let k = shingle_size.max(1);
    // Identical nonempty answers match each other and have the same neighbours
    // in every band. Only the first needs a signature and a place in the buckets.
    let mut seen = HashSet::new();
    let mut dropped = HashSet::new();
    let mut sigs = Vec::with_capacity(n);
    for (i, key) in keys.iter().enumerate() {
        if !key.is_empty() && !seen.insert(key.as_str()) {
            dropped.insert(i);
            sigs.push(None);
        } else {
            sigs.push(signature(&shingles(key, k)));
        }
    }
    drop(seen);

    // Above the best score with one mismatch, only identical signatures match.
    // They share every band, so the first occurrence is the component root.
    if threshold > (N_PERM - 1) as f64 / N_PERM as f64 {
        let mut unique = HashSet::new();
        for (i, sig) in sigs.iter().enumerate() {
            if sig.as_ref().is_some_and(|sig| !unique.insert(sig)) {
                dropped.insert(i);
            }
        }
        return dropped;
    }

    let mut buckets: HashMap<(usize, [u64; ROWS_PER_BAND]), Vec<usize>> = HashMap::new();
    for (idx, sig) in sigs.iter().enumerate() {
        let Some(sig) = sig else { continue }; // empty answers never cluster
        for band in 0..BANDS {
            let mut bkey = [0u64; ROWS_PER_BAND];
            bkey.copy_from_slice(&sig[band * ROWS_PER_BAND..(band + 1) * ROWS_PER_BAND]);
            buckets.entry((band, bkey)).or_default().push(idx);
        }
    }

    let mut uf = UnionFind::new(n);
    for members in buckets.values() {
        if members.len() < 2 { continue; }
        for a in 0..members.len() {
            for b in (a + 1)..members.len() {
                let (i, j) = (members[a], members[b]);
                if uf.find(i) == uf.find(j) { continue; }
                let (Some(si), Some(sj)) = (&sigs[i], &sigs[j]) else { continue };
                if jaccard_est(si, sj) >= threshold {
                    uf.union(i, j);
                }
            }
        }
    }

    // UnionFind always keeps the lowest index as the root.
    for i in 0..n {
        if uf.find(i) != i {
            dropped.insert(i);
        }
    }
    dropped
}

/// Counts query rows that have at least one near match in the base.
pub fn near_match_count(
    base: &[String],
    query: &[String],
    threshold: f64,
    shingle_size: usize,
) -> usize {
    let k = shingle_size.max(1);
    // Repeated base answers have identical candidates. Each query still counts separately.
    let mut seen = HashSet::new();
    let base_sigs: Vec<_> = base
        .iter()
        .filter(|s| seen.insert(s.as_str()))
        .filter_map(|s| signature(&shingles(s, k)))
        .collect();
    drop(seen);

    // LSH-index base by band buckets.
    let mut buckets: HashMap<(usize, [u64; ROWS_PER_BAND]), Vec<usize>> = HashMap::new();
    for (idx, sig) in base_sigs.iter().enumerate() {
        for band in 0..BANDS {
            let mut bkey = [0u64; ROWS_PER_BAND];
            bkey.copy_from_slice(&sig[band * ROWS_PER_BAND..(band + 1) * ROWS_PER_BAND]);
            buckets.entry((band, bkey)).or_default().push(idx);
        }
    }

    let mut count = 0usize;
    for q in query {
        let Some(qsig) = signature(&shingles(q, k)) else { continue };
        let mut matched = false;
        'bands: for band in 0..BANDS {
            let mut bkey = [0u64; ROWS_PER_BAND];
            bkey.copy_from_slice(&qsig[band * ROWS_PER_BAND..(band + 1) * ROWS_PER_BAND]);
            if let Some(cands) = buckets.get(&(band, bkey)) {
                for &bi in cands {
                    if jaccard_est(&qsig, &base_sigs[bi]) >= threshold {
                        matched = true;
                        break 'bands;
                    }
                }
            }
        }
        if matched { count += 1; }
    }
    count
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(x: &str) -> String { x.to_string() }

    #[test]
    fn shingles_count_characters_across_utf8_boundaries() {
        let mut expected = vec![fnv1a("a猫"), fnv1a("猫🌱"), fnv1a("🌱a")];
        expected.sort_unstable();
        assert_eq!(shingles("a猫🌱a猫", 2), expected);
        assert_eq!(shingles("猫🌱", 3), [fnv1a("猫🌱")]);
        assert!(shingles("", 2).is_empty());
    }

    #[test]
    fn drops_near_identical_keeps_first() {
        // three near-identical long sentences (one word changed) + one distinct
        let a = "the quick brown fox jumps over the lazy dog in the meadow at dawn every single morning";
        let b = "the quick brown fox jumps over the lazy dog in the meadow at dusk every single morning";
        let c = "the quick brown fox jumps over the lazy dog in the meadow at noon every single morning";
        let d = "completely unrelated content about astronomy galaxies nebulae and the expanding universe entirely";
        let keys = vec![s(a), s(b), s(c), s(d)];
        let drop = near_dup_drop_indices(&keys, 0.6, 5);
        // a,b,c cluster → keep index 0, drop 1 and 2; d distinct → kept
        assert!(drop.contains(&1) && drop.contains(&2));
        assert!(!drop.contains(&0) && !drop.contains(&3));

        let repeated = [s(""), s(a), s(a), s(b), s(d), s(b), s(c)];
        assert_eq!(
            near_dup_drop_indices(&repeated, 0.6, 5),
            HashSet::from([2, 3, 5, 6])
        );
    }

    #[test]
    fn distinct_answers_drop_nothing() {
        let keys = vec![
            s("alpha beta gamma delta epsilon zeta eta theta"),
            s("one two three four five six seven eight"),
            s("red orange yellow green blue indigo violet white"),
        ];
        assert!(near_dup_drop_indices(&keys, 0.85, 5).is_empty());
    }

    #[test]
    fn exact_duplicates_dropped() {
        let keys = vec![s("identical answer text here now"), s("identical answer text here now")];
        let drop = near_dup_drop_indices(&keys, 0.85, 5);
        assert_eq!(drop.len(), 1);
        assert!(drop.contains(&1));
    }

    #[test]
    fn repeated_answers_respect_threshold_and_skip_empty_keys() {
        let keys = [s(""), s("猫"), s(""), s("猫"), s("猫")];
        assert_eq!(near_dup_drop_indices(&keys, 1.0, 5), HashSet::from([3, 4]));
        assert!(near_dup_drop_indices(&keys, 1.1, 5).is_empty());
        assert!(near_dup_drop_indices(&keys, f64::NAN, 5).is_empty());
    }

    #[test]
    fn strict_matches_keep_the_first_nonempty_signature() {
        // Reordering characters preserves the set of single-character shingles.
        let keys = [s(""), s("abc"), s("cba"), s("xyz"), s("abc"), s("")];
        assert_eq!(near_dup_drop_indices(&keys, 1.0, 1), HashSet::from([2, 4]));
    }

    #[test]
    fn one_signature_mismatch_matches_at_the_boundary_only() {
        let keys = [s("abcdefghijklmnopq"), s("abcdefghijklmnopqw")];
        let boundary = 63.0 / 64.0;
        assert_eq!(
            near_dup_drop_indices(&keys, boundary, 1),
            HashSet::from([1])
        );
        assert!(
            near_dup_drop_indices(&keys, boundary + f64::EPSILON, 1).is_empty(),
            "one differing position must prevent a strict match"
        );
    }

    #[test]
    fn empty_keys_never_clustered() {
        let keys = vec![s(""), s(""), s("a real distinct sentence with several words present")];
        assert!(near_dup_drop_indices(&keys, 0.5, 5).is_empty());
    }

    #[test]
    fn near_match_count_counts_paraphrase_matches() {
        let base = vec![
            s("the quick brown fox jumps over the lazy dog in the meadow at dawn each morning"),
            s("astronomy galaxies nebulae and the steadily expanding universe across deep cosmic time"),
        ];
        let query = vec![
            s("the quick brown fox jumps over the lazy dog in the meadow at dusk each morning"), // near base[0]
            s("a totally unrelated note about baking sourdough bread with a long cold ferment"),  // no match
            s("astronomy galaxies nebulae and the steadily expanding universe across deep cosmic time"), // exact base[1]
        ];
        assert_eq!(near_match_count(&base, &query, 0.6, 5), 2);
    }

    #[test]
    fn repeated_base_answers_do_not_collapse_query_rows() {
        let text = "the quick brown fox jumps over the lazy dog in the meadow at dawn each morning";
        let near = "the quick brown fox jumps over the lazy dog in the meadow at dusk each morning";
        let base = [s(""), s(text), s("猫"), s(text), s("")];
        let query = [s(""), s(near), s("猫"), s(near), s("unrelated")];
        assert_eq!(near_match_count(&base, &query, 0.6, 5), 3);
        assert_eq!(near_match_count(&base, &query, 1.0, 5), 1);
        assert_eq!(near_match_count(&base, &query, 1.1, 5), 0);
    }

    #[test]
    fn near_match_count_disjoint_is_zero() {
        let base = vec![s("alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu")];
        let query = vec![s("one two three four five six seven eight nine ten eleven twelve")];
        assert_eq!(near_match_count(&base, &query, 0.6, 5), 0);
    }

    #[test]
    fn near_match_count_ignores_empty() {
        let base = vec![s("")];
        let query = vec![s(""), s("a real distinct sentence with several meaningful words present here")];
        assert_eq!(near_match_count(&base, &query, 0.5, 5), 0);
    }

    #[test]
    fn deterministic_across_runs() {
        let keys = vec![
            s("the quick brown fox jumps over the lazy dog today and yesterday and also tomorrow"),
            s("the quick brown fox jumps over the lazy dog today and yesterday and also tonight"),
        ];
        let a = near_dup_drop_indices(&keys, 0.6, 5);
        let b = near_dup_drop_indices(&keys, 0.6, 5);
        assert_eq!(a, b);
    }
}
