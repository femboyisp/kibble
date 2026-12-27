use crate::clean::clean_text;
use md5::{Digest as Md5Digest, Md5};
use sha2::{Digest, Sha256};

pub fn topic_from_title(title: &str) -> String {
    // Use the stem; replace separators; collapse whitespace; truncate to 120.
    let stem = std::path::Path::new(title)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(title);
    let replaced = stem.replace(['_', '-'], " ");
    let collapsed = replaced.split_whitespace().collect::<Vec<_>>().join(" ");
    let base = if collapsed.chars().count() > 120 {
        let truncated: String = collapsed.chars().take(117).collect();
        format!("{truncated}...")
    } else {
        collapsed
    };
    if base.is_empty() {
        "this topic".to_string()
    } else {
        base
    }
}

fn chunk_chars(mut text: &str, max_chars: usize) -> Vec<String> {
    if max_chars == 0 {
        return Vec::new();
    }
    let ascii = text.is_ascii();
    let overlap = max_chars / 8;
    let mut chunks = Vec::new();
    while !text.is_empty() {
        let byte_offset = |count: usize| {
            if ascii {
                count.min(text.len())
            } else {
                text.char_indices()
                    .nth(count)
                    .map_or(text.len(), |(i, _)| i)
            }
        };
        let mut end = byte_offset(max_chars);
        if end < text.len() {
            // Prefer the last paragraph break strictly after the halfway point.
            let search_start = byte_offset(max_chars / 2 + 1);
            if let Some(i) = text[search_start..end].rfind("\n\n") {
                end = search_start + i;
            }
        }
        let piece = text[..end].trim();
        if !piece.is_empty() {
            chunks.push(piece.to_owned());
        }
        if end == text.len() {
            break;
        }
        // Count the overlap from the untrimmed end, even at a paragraph break.
        let next = if ascii || overlap == 0 {
            end - overlap
        } else {
            text[..end]
                .char_indices()
                .nth_back(overlap - 1)
                .expect("a non-final chunk contains more than half the limit")
                .0
        };
        text = &text[next..];
    }
    chunks
}

pub fn chunk_text(text: &str, max_chars: usize) -> Vec<String> {
    chunk_chars(&clean_text(text), max_chars)
}

pub fn chunk_text_raw(text: &str, max_chars: usize) -> Vec<String> {
    chunk_chars(text, max_chars)
}

pub fn split_bucket(doc_id: &str) -> u8 {
    let digest = Sha256::digest(doc_id.as_bytes());
    // Replicate Python's int(hexdigest,16) % 100 by reducing mod 100 byte-by-byte.
    let mut acc: u32 = 0;
    for b in digest.iter() {
        acc = (acc * 256 + *b as u32) % 100;
    }
    acc as u8
}

pub fn pick_template<'a>(doc_id: &str, chunk_idx: usize, templates: &'a [&'a str]) -> &'a str {
    let key = format!("{doc_id}:{chunk_idx}");
    let digest = Md5::digest(key.as_bytes());
    let n = u128::from_be_bytes(digest.into());
    templates[(n % templates.len() as u128) as usize]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn topic_from_title_normalizes() {
        assert_eq!(topic_from_title("my_cool-post"), "my cool post");
        assert_eq!(topic_from_title(""), "this topic");
    }

    #[test]
    fn short_text_is_single_chunk() {
        assert_eq!(chunk_text("hello world", 3500), vec!["hello world".to_string()]);
        assert!(chunk_text("   ", 3500).is_empty());
    }

    #[test]
    fn long_text_splits_with_overlap() {
        let para = "x".repeat(2000);
        let text = format!("{para}\n\n{para}"); // ~4002 chars, one paragraph break
        let chunks = chunk_text(&text, 3500);
        assert!(chunks.len() >= 2);
    }

    #[test]
    fn paragraph_break_must_follow_halfway_in_a_nonfinal_window() {
        assert_eq!(chunk_text_raw("abcd\n\nefghi", 8), ["abcd\n\nef", "fghi"]);
        assert_eq!(chunk_text("abcde\n\nfghi", 8), ["abcde", "e\n\nfghi"]);
        assert_eq!(chunk_text_raw("abcde\n\nf", 8), ["abcde\n\nf"]);
    }

    #[test]
    fn overlap_uses_untrimmed_character_boundaries() {
        assert_eq!(chunk_text_raw("abcdefg hij", 8), ["abcdefg", "hij"]);
        assert_eq!(
            chunk_text_raw("🙂bcd\n\ne界ghi", 8),
            ["🙂bcd\n\ne界", "界ghi"]
        );
        assert_eq!(
            chunk_text_raw("abcd界\n\nfghi", 8),
            ["abcd界", "界\n\nfghi"]
        );
    }

    #[test]
    fn tiny_limits_skip_empty_pieces() {
        assert!(
            chunk_text_raw("a 🙂", 0).is_empty(),
            "zero limit emits no chunks"
        );
        assert_eq!(chunk_text_raw("a 🙂", 1), ["a", "🙂"]);
    }

    #[test]
    fn split_bucket_is_deterministic_and_in_range() {
        let b = split_bucket("twitter:111");
        assert_eq!(b, split_bucket("twitter:111"));
        assert!(b < 100);
    }

    #[test]
    fn split_bucket_matches_python_full_sha256_mod_100() {
        // Expected values precomputed in Python:
        //   python3 -c "import hashlib; print(int(hashlib.sha256(b'twitter:111').hexdigest(),16)%100)"
        // twitter:111 -> 46 ; blog:hello -> 56 ; textfile:phrack_1 -> 66
        assert_eq!(split_bucket("twitter:111"), 46);
        assert_eq!(split_bucket("blog:hello"), 56);
        assert_eq!(split_bucket("textfile:phrack_1"), 66);
    }

    #[test]
    fn pick_template_is_deterministic() {
        let templates = ["a {topic}", "b {topic}", "c {topic}"];
        let first = pick_template("doc:1", 0, &templates);
        assert_eq!(first, pick_template("doc:1", 0, &templates));
    }
}
