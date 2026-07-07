//! Deterministic spherical k-means topic clustering of dataset answers.

#[allow(dead_code)]
const MAX_ITERS: usize = 50;

#[allow(dead_code)]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E3779B97F4A7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}

#[allow(dead_code)]
fn normalize(v: &mut [f32]) {
    let n: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if n > 0.0 {
        for x in v.iter_mut() {
            *x /= n;
        }
    }
}

#[allow(dead_code)]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Spherical k-means over unit-normalized vectors. Deterministic (fixed seed,
/// `pts[0]` as the first centroid). Returns (assignment per input, centroids).
#[allow(dead_code)]
pub fn kmeans(vecs: &[Vec<f32>], k: usize) -> (Vec<usize>, Vec<Vec<f32>>) {
    let n = vecs.len();
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    let k = k.clamp(1, n);
    let dim = vecs[0].len();

    let mut pts: Vec<Vec<f32>> = vecs.to_vec();
    for p in pts.iter_mut() {
        normalize(p);
    }

    // k-means++ seeding with a deterministic PRNG.
    let mut seed = 0x00C0_FFEE_u64;
    let mut centroids: Vec<Vec<f32>> = vec![pts[0].clone()];
    while centroids.len() < k {
        let d2: Vec<f32> = pts.iter().map(|p| {
            let best = centroids.iter().map(|c| dot(p, c)).fold(f32::MIN, f32::max);
            (1.0 - best).max(0.0)
        }).collect();
        let sum: f32 = d2.iter().sum();
        let r = (splitmix64(&mut seed) as f64 / u64::MAX as f64) as f32 * sum;
        let mut acc = 0.0;
        let mut chosen = d2.len() - 1;
        for (i, &d) in d2.iter().enumerate() {
            acc += d;
            if acc >= r {
                chosen = i;
                break;
            }
        }
        centroids.push(pts[chosen].clone());
    }

    let mut assign = vec![0usize; n];
    for _ in 0..MAX_ITERS {
        let mut changed = false;
        for (i, p) in pts.iter().enumerate() {
            let mut best = 0;
            let mut bestsim = f32::MIN;
            for (c, cen) in centroids.iter().enumerate() {
                let s = dot(p, cen);
                if s > bestsim {
                    bestsim = s;
                    best = c;
                }
            }
            if assign[i] != best {
                assign[i] = best;
                changed = true;
            }
        }
        let mut sums = vec![vec![0f32; dim]; k];
        let mut counts = vec![0usize; k];
        for (i, p) in pts.iter().enumerate() {
            let c = assign[i];
            for d in 0..dim {
                sums[c][d] += p[d];
            }
            counts[c] += 1;
        }
        for c in 0..k {
            if counts[c] > 0 {
                for s in &mut sums[c] {
                    *s /= counts[c] as f32;
                }
                normalize(&mut sums[c]);
                centroids[c] = std::mem::take(&mut sums[c]);
            }
        }
        if !changed {
            break;
        }
    }
    (assign, centroids)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kmeans_separates_groups_deterministically() {
        // Three tight groups along the axes.
        let vecs = vec![
            vec![1.0, 0.0, 0.0], vec![0.9, 0.1, 0.0],
            vec![0.0, 1.0, 0.0], vec![0.1, 0.9, 0.0],
            vec![0.0, 0.0, 1.0], vec![0.0, 0.1, 0.9],
        ];
        let (a, cents) = kmeans(&vecs, 3);
        assert_eq!(cents.len(), 3);
        assert_eq!(a[0], a[1]); // group 1 together
        assert_eq!(a[2], a[3]); // group 2 together
        assert_eq!(a[4], a[5]); // group 3 together
        assert_ne!(a[0], a[2]);
        assert_ne!(a[2], a[4]);
        // deterministic across runs
        let (a2, _) = kmeans(&vecs, 3);
        assert_eq!(a, a2);
    }

    #[test]
    fn kmeans_clamps_and_handles_empty() {
        assert_eq!(kmeans(&[], 3), (Vec::new(), Vec::new()));
        let one = vec![vec![1.0, 0.0]];
        let (a, c) = kmeans(&one, 5); // k > n → clamp to 1
        assert_eq!(c.len(), 1);
        assert_eq!(a, vec![0]);
    }
}
