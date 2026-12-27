//! Persistent, model-scoped vector store + cache. Vectors are keyed by
//! `sha256(model ‖ 0x00 ‖ text)` so the same answer text embeds once across
//! `build` and `eval`. On disk: a packed little-endian `f32` blob plus a JSON
//! index (`{dim, entries: {hash: row}}`).

use crate::embed::Embedder;
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::io;
use std::path::Path;

/// Cosine similarity. Zero-norm on either side -> 0.0.
pub fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let (mut dot, mut na, mut nb) = (0f32, 0f32, 0f32);
    for i in 0..n {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    if na == 0.0 || nb == 0.0 {
        return 0.0;
    }
    dot / (na.sqrt() * nb.sqrt())
}

fn content_hash(model: &str, text: &str) -> String {
    let mut h = Sha256::new();
    h.update(model.as_bytes());
    h.update([0u8]);
    h.update(text.as_bytes());
    format!("{:x}", h.finalize())
}

fn load_index(dir: &Path) -> io::Result<Option<(usize, HashMap<String, usize>)>> {
    let idx_path = dir.join("index.json");
    let blob_path = dir.join("vectors.f32");
    let idx_exists = idx_path.is_file();
    let blob_exists = blob_path.is_file();
    if idx_exists != blob_exists {
        eprintln!("kibble: ignoring partial vector store at {} (one of index.json/vectors.f32 is missing)", dir.display());
    }
    if !idx_exists || !blob_exists {
        return Ok(None);
    }
    let idx_raw = std::fs::read_to_string(&idx_path)?;
    let v: serde_json::Value =
        serde_json::from_str(&idx_raw).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    let dim = usize::try_from(v.get("dim").and_then(|d| d.as_u64()).unwrap_or(0))
        .map_err(|_| invalid_row())?;
    let mut index = HashMap::new();
    if let Some(entries) = v.get("entries").and_then(|e| e.as_object()) {
        for (h, row) in entries {
            if let Some(r) = row.as_u64() {
                index.insert(h.clone(), usize::try_from(r).map_err(|_| invalid_row())?);
            }
        }
    }
    Ok(Some((dim, index)))
}

fn invalid_row() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "invalid vector store row")
}

fn decode(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect()
}

fn row_range(row: usize, width: usize) -> io::Result<std::ops::Range<usize>> {
    let start = row.checked_mul(width).ok_or_else(invalid_row)?;
    let end = start.checked_add(width).ok_or_else(invalid_row)?;
    Ok(start..end)
}

fn read_rows(
    dir: &Path,
    dim: usize,
    index: &HashMap<String, usize>,
    hashes: &[String],
) -> io::Result<Vec<Vec<f32>>> {
    use std::io::{Read, Seek, SeekFrom};

    let path = dir.join("vectors.f32");
    let width = dim.checked_mul(4).ok_or_else(invalid_row)?;
    let mut out = Vec::with_capacity(hashes.len());
    // Dense requests benefit from sequential I/O. Decode straight into the output.
    if hashes.len() > index.len() / 16 || dim == 0 {
        let bytes = std::fs::read(path)?;
        for hash in hashes {
            let range = row_range(index[hash], width)?;
            out.push(decode(bytes.get(range).ok_or_else(invalid_row)?));
        }
        return Ok(out);
    }

    let mut file = std::fs::File::open(path)?;
    let len = file.metadata()?.len();
    let mut bytes = Vec::new();
    for hash in hashes {
        let range = row_range(index[hash], width)?;
        if range.end as u64 > len || width > isize::MAX as usize {
            return Err(invalid_row());
        }
        bytes.resize(width, 0);
        file.seek(SeekFrom::Start(range.start as u64))?;
        file.read_exact(&mut bytes)?;
        out.push(decode(&bytes));
    }
    Ok(out)
}

fn save_store(dir: &Path, dim: usize, index: &HashMap<String, usize>, blob: &[f32]) -> io::Result<()> {
    std::fs::create_dir_all(dir)?;
    let mut bytes = Vec::with_capacity(blob.len() * 4);
    for f in blob {
        bytes.extend_from_slice(&f.to_le_bytes());
    }
    std::fs::write(dir.join("vectors.f32"), &bytes)?;
    let entries: serde_json::Map<String, serde_json::Value> =
        index.iter().map(|(h, r)| (h.clone(), serde_json::json!(*r))).collect();
    let idx = serde_json::json!({ "dim": dim, "entries": entries });
    std::fs::write(dir.join("index.json"), serde_json::to_string(&idx).unwrap())?;
    Ok(())
}

/// Return one vector per `texts` entry (in order), embedding only cache misses.
pub async fn get_or_embed<E: Embedder>(
    embedder: &E,
    store_dir: &Path,
    model: &str,
    texts: &[String],
    batch_size: usize,
) -> io::Result<Vec<Vec<f32>>> {
    let store = load_index(store_dir)?;
    let exists = store.is_some();
    let (mut dim, mut index) = store.unwrap_or_default();
    let hashes: Vec<String> = texts.iter().map(|t| content_hash(model, t)).collect();

    // Unique misses, preserving first-seen order.
    let mut miss_texts: Vec<String> = Vec::new();
    let mut miss_hashes: Vec<String> = Vec::new();
    let mut pending: HashSet<String> = HashSet::new();
    for (t, h) in texts.iter().zip(hashes.iter()) {
        if !index.contains_key(h) && pending.insert(h.clone()) {
            miss_texts.push(t.clone());
            miss_hashes.push(h.clone());
        }
    }

    if exists && miss_hashes.is_empty() {
        return read_rows(store_dir, dim, &index, &hashes);
    }
    let mut blob = if exists {
        let bytes = std::fs::read(store_dir.join("vectors.f32"))?;
        // Appending could make a truncated row or a dangling index entry look valid.
        if !bytes.is_empty() || !index.is_empty() {
            let width = dim.checked_mul(4).ok_or_else(invalid_row)?;
            let rows = bytes.len().checked_div(width).ok_or_else(invalid_row)?;
            if !bytes.len().is_multiple_of(width) || index.values().any(|&row| row >= rows) {
                return Err(invalid_row());
            }
        }
        decode(&bytes)
    } else {
        Vec::new()
    };

    // Embed misses in batches.
    let bs = batch_size.max(1);
    let mut new_vecs: Vec<Vec<f32>> = Vec::with_capacity(miss_texts.len());
    for chunk in miss_texts.chunks(bs) {
        let mut vs = embedder.embed_batch(chunk).await?;
        new_vecs.append(&mut vs);
    }

    // Fix / verify dimension.
    for v in &new_vecs {
        if dim == 0 {
            dim = v.len();
        } else if v.len() != dim {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("embedding dim mismatch: store={dim} got={}", v.len()),
            ));
        }
    }

    // Append misses to the blob + index.
    for (h, v) in miss_hashes.iter().zip(new_vecs.iter()) {
        if index.contains_key(h) {
            continue;
        }
        let row = blob.len().checked_div(dim).unwrap_or(0);
        blob.extend_from_slice(v);
        index.insert(h.clone(), row);
    }
    if !miss_hashes.is_empty() {
        save_store(store_dir, dim, &index, &blob)?;
    }

    // Assemble output in input order.
    let mut out = Vec::with_capacity(texts.len());
    for h in &hashes {
        let row = *index
            .get(h)
            .ok_or_else(|| io::Error::other("vector missing after embed"))?;
        let range = row_range(row, dim)?;
        out.push(blob.get(range).ok_or_else(invalid_row)?.to_vec());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embed::{Embedder, StubEmbedder};

    #[test]
    fn cosine_basics() {
        assert!((cosine(&[1.0, 0.0], &[1.0, 0.0]) - 1.0).abs() < 1e-6);
        assert!(cosine(&[1.0, 0.0], &[0.0, 1.0]).abs() < 1e-6);
        assert_eq!(cosine(&[0.0, 0.0], &[1.0, 1.0]), 0.0); // zero-norm -> 0
    }

    /// Counts how many texts it was actually asked to embed.
    struct CountingEmbedder {
        inner: StubEmbedder,
        calls: std::cell::RefCell<usize>,
    }
    impl Embedder for CountingEmbedder {
        async fn embed_batch(&self, texts: &[String]) -> std::io::Result<Vec<Vec<f32>>> {
            *self.calls.borrow_mut() += texts.len();
            self.inner.embed_batch(texts).await
        }
    }

    #[tokio::test]
    async fn sparse_and_dense_hits_preserve_bits_order_and_store() -> io::Result<()> {
        use std::fs;

        let dir = std::env::temp_dir().join(format!("kibble_sparse_{}", std::process::id()));
        fs::create_dir(&dir)?;
        let index: HashMap<_, _> = (0..64)
            .map(|i| (content_hash("m", &i.to_string()), i))
            .collect();
        let mut values = vec![0.0; 64];
        values[1] = -0.0;
        values[63] = f32::from_bits(0x7fc0_1234);
        save_store(&dir, 1, &index, &values)?;
        let path = dir.join("vectors.f32");
        let meta = dir.join("index.json");
        // A rewrite would discard the extra whitespace and trailing byte.
        let json = fs::read_to_string(&meta)? + "\n";
        fs::write(&meta, &json)?;
        let mut bytes = fs::read(&path)?;
        bytes.push(42);
        fs::write(&path, &bytes)?;
        let e = CountingEmbedder {
            inner: StubEmbedder { dim: 1 },
            calls: std::cell::RefCell::new(0),
        };
        let texts = ["63".into(), "1".into(), "63".into()];
        let rows = get_or_embed(&e, &dir, "m", &texts, 1).await?;
        assert_eq!(rows[0][0].to_bits(), 0x7fc0_1234);
        assert_eq!(rows[1][0].to_bits(), (-0.0_f32).to_bits());
        assert_eq!(rows[2][0].to_bits(), 0x7fc0_1234);
        let dense = ["63".into(), "1".into(), "63".into(), "0".into(), "1".into()];
        let rows = get_or_embed(&e, &dir, "m", &dense, 1).await?;
        let bits: Vec<_> = rows.iter().map(|row| row[0].to_bits()).collect();
        assert_eq!(
            bits,
            [0x7fc0_1234, 0x8000_0000, 0x7fc0_1234, 0, 0x8000_0000]
        );
        assert_eq!(*e.calls.borrow(), 0);
        assert_eq!(fs::read_to_string(&meta)?, json);
        assert_eq!(fs::read(&path)?, bytes);
        fs::remove_dir_all(dir)
    }

    #[tokio::test]
    async fn invalid_cached_rows_are_not_embedded() -> io::Result<()> {
        use std::fs;

        let dir = std::env::temp_dir().join(format!("kibble_invalid_{}", std::process::id()));
        fs::create_dir(&dir)?;
        let mut index: HashMap<_, _> = (0..16)
            .map(|i| (content_hash("m", &i.to_string()), i))
            .collect();
        let e = CountingEmbedder {
            inner: StubEmbedder { dim: 2 },
            calls: std::cell::RefCell::new(0),
        };
        let texts = ["15".into()];
        save_store(&dir, 2, &index, &[0.0; 31])?;
        let dense = ["0".into(), "15".into()];
        let err = get_or_embed(&e, &dir, "m", &dense, 1)
            .await
            .expect_err("short row in dense read");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        let err = get_or_embed(&e, &dir, "m", &texts, 1)
            .await
            .expect_err("short row");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        index.insert(content_hash("m", "15"), usize::MAX);
        save_store(&dir, 2, &index, &[0.0; 32])?;
        let err = get_or_embed(&e, &dir, "m", &texts, 1)
            .await
            .expect_err("overflow");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert_eq!(*e.calls.borrow(), 0);
        fs::remove_dir_all(dir)
    }

    #[tokio::test]
    async fn mixed_misses_reject_damaged_store_before_embedding() -> io::Result<()> {
        use std::fs;

        let dir = std::env::temp_dir().join(format!("kibble_mixed_{}", std::process::id()));
        fs::create_dir(&dir)?;
        let path = dir.join("vectors.f32");
        let meta = dir.join("index.json");
        let e = CountingEmbedder {
            inner: StubEmbedder { dim: 2 },
            calls: std::cell::RefCell::new(0),
        };
        let texts = ["hit".into(), "miss".into()];
        // Half a row, partial float, then a dangling entry outside the requested set.
        for (len, other_row) in [(4, None), (7, None), (16, Some(2))] {
            let mut index = HashMap::from([(content_hash("m", "hit"), 0)]);
            if let Some(row) = other_row {
                index.insert(content_hash("m", "other"), row);
            }
            save_store(&dir, 2, &index, &[1.0, 2.0, 3.0, 4.0])?;
            let mut bytes = fs::read(&path)?;
            bytes.truncate(len);
            fs::write(&path, &bytes)?;
            let json = fs::read(&meta)?;
            let err = get_or_embed(&e, &dir, "m", &texts, 1)
                .await
                .expect_err("invalid original store");
            assert_eq!(err.kind(), io::ErrorKind::InvalidData);
            assert_eq!(*e.calls.borrow(), 0);
            assert_eq!(fs::read(&path)?, bytes);
            assert_eq!(fs::read(&meta)?, json);
        }
        fs::remove_dir_all(dir)
    }

    #[tokio::test]
    async fn empty_store_accepts_first_row_then_unique_misses() -> io::Result<()> {
        use std::fs;

        let dir = std::env::temp_dir().join(format!("kibble_empty_{}", std::process::id()));
        fs::create_dir(&dir)?;
        save_store(&dir, 0, &HashMap::new(), &[])?;
        let e = CountingEmbedder {
            inner: StubEmbedder::new(),
            calls: std::cell::RefCell::new(0),
        };
        let first = ["a".into(), "a".into()];
        let rows = get_or_embed(&e, &dir, "m", &first, 1).await?;
        assert_eq!(rows[0], rows[1]);
        assert_eq!(get_or_embed(&e, &dir, "m", &first, 1).await?, rows);
        assert_eq!(*e.calls.borrow(), 1);

        let mixed = ["b".into(), "a".into(), "b".into()];
        let extended = get_or_embed(&e, &dir, "m", &mixed, 1).await?;
        assert_eq!(extended[0], extended[2]);
        assert_eq!(extended[1], rows[0]);
        assert_ne!(extended[0], extended[1]);
        assert_eq!(get_or_embed(&e, &dir, "m", &mixed, 1).await?, extended);
        assert_eq!(*e.calls.borrow(), 2);
        fs::remove_dir_all(dir)
    }

    #[tokio::test]
    async fn partial_store_is_rebuilt_from_unique_misses() -> io::Result<()> {
        use std::fs;

        let dir = std::env::temp_dir().join(format!("kibble_partial_{}", std::process::id()));
        fs::create_dir(&dir)?;
        let e = CountingEmbedder {
            inner: StubEmbedder::new(),
            calls: std::cell::RefCell::new(0),
        };
        let texts = ["a".into(), "b".into(), "b".into()];
        let rows = get_or_embed(&e, &dir, "m", &texts, 1).await?;
        for file in ["vectors.f32", "index.json"] {
            fs::remove_file(dir.join(file))?;
            assert_eq!(get_or_embed(&e, &dir, "m", &texts, 1).await?, rows);
        }
        assert_eq!(*e.calls.borrow(), 6);
        fs::remove_dir_all(dir)
    }

    #[tokio::test]
    async fn store_round_trips_and_caches_misses() {
        let dir = std::env::temp_dir().join(format!("kibble_vec_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let e = CountingEmbedder { inner: StubEmbedder::new(), calls: std::cell::RefCell::new(0) };
        let texts = vec!["alpha".to_string(), "beta".to_string(), "alpha".to_string()];

        let v1 = get_or_embed(&e, &dir, "m", &texts, 64).await.unwrap();
        assert_eq!(v1.len(), 3);
        assert_eq!(v1[0], v1[2]); // same text -> same vector, in order
        assert_eq!(*e.calls.borrow(), 2); // "alpha","beta" embedded once each (dedup misses)

        // second call: everything is cached -> zero new embeds, identical output
        let before = *e.calls.borrow();
        let v2 = get_or_embed(&e, &dir, "m", &texts, 64).await.unwrap();
        assert_eq!(*e.calls.borrow(), before); // no new embeds
        assert_eq!(v1, v2);

        // different model -> different cache namespace -> re-embeds
        let _ = get_or_embed(&e, &dir, "other", &texts, 64).await.unwrap();
        assert!(*e.calls.borrow() > before);

        std::fs::remove_dir_all(&dir).ok();
    }
}
