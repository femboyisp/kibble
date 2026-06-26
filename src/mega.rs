use base64::Engine as _;

pub fn looks_like_mega(url: &str) -> bool {
    let l = url.to_lowercase();
    l.contains("mega.nz") || l.contains("mega.co.nz")
}

pub fn mega_b64decode(s: &str) -> Option<Vec<u8>> {
    // MEGA uses url-safe base64 without padding; tolerate +/ and missing padding.
    let t: String = s.chars().map(|c| match c { '+' => '-', '/' => '_', _ => c }).collect();
    let expected_bytes = t.len() * 6 / 8;
    // Pad to next multiple of 4 with 'A' (zero bits) so decoder accepts it.
    let mut padded = t.clone();
    while padded.len() % 4 != 0 { padded.push('A'); }
    let mut decoded = base64::engine::general_purpose::URL_SAFE_NO_PAD.decode(padded.as_bytes()).ok()?;
    decoded.truncate(expected_bytes);
    Some(decoded)
}

pub enum MegaKind { File, Folder }

pub struct MegaLink {
    pub kind: MegaKind,
    pub id: String,
    pub key: Vec<u8>,
}

pub fn parse_mega_url(url: &str) -> Option<MegaLink> {
    let (frag_id, frag_key, kind) = if let Some((_, rest)) = url.split_once("/folder/") {
        // new folder: /folder/<id>#<key>
        let (id, key) = rest.split_once('#')?;
        (id.to_string(), key.to_string(), MegaKind::Folder)
    } else if let Some((_, rest)) = url.split_once("/file/") {
        let (id, key) = rest.split_once('#')?;
        (id.to_string(), key.to_string(), MegaKind::File)
    } else if let Some((_, rest)) = url.split_once("#F!") {
        // legacy folder: #F!<id>!<key>
        let (id, key) = rest.split_once('!')?;
        (id.to_string(), key.to_string(), MegaKind::Folder)
    } else if let Some((_, rest)) = url.split_once("#!") {
        // legacy file: #!<id>!<key>
        let (id, key) = rest.split_once('!')?;
        (id.to_string(), key.to_string(), MegaKind::File)
    } else {
        return None;
    };
    let id = frag_id.split(['/', '?']).next().unwrap_or(&frag_id).to_string();
    let key = mega_b64decode(frag_key.trim())?;
    let ok_len = matches!(kind, MegaKind::File) && key.len() == 32
        || matches!(kind, MegaKind::Folder) && key.len() == 16;
    if id.is_empty() || !ok_len {
        return None;
    }
    Some(MegaLink { kind, id, key })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn b64decode_urlsafe_nopad() {
        // "AAAA" decodes to 3 zero bytes; url-safe '-_' handled; missing padding ok
        assert_eq!(mega_b64decode("AAAA"), Some(vec![0, 0, 0]));
        assert!(mega_b64decode("AA").is_some()); // length not multiple of 4 → padded
    }

    #[test]
    fn parse_file_links_both_formats() {
        // a 32-byte key → 43 url-safe base64 chars (no pad)
        let key32 = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode([7u8; 32]);
        let new = format!("https://mega.nz/file/ABCID#{key32}");
        let l = parse_mega_url(&new).unwrap();
        assert!(matches!(l.kind, MegaKind::File));
        assert_eq!(l.id, "ABCID");
        assert_eq!(l.key.len(), 32);

        let legacy = format!("https://mega.nz/#!ABCID!{key32}");
        let l2 = parse_mega_url(&legacy).unwrap();
        assert_eq!(l2.id, "ABCID");
        assert_eq!(l2.key.len(), 32);
    }

    #[test]
    fn parse_folder_links_both_formats() {
        let key16 = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode([3u8; 16]);
        let new = format!("https://mega.nz/folder/FID#{key16}");
        let l = parse_mega_url(&new).unwrap();
        assert!(matches!(l.kind, MegaKind::Folder));
        assert_eq!(l.id, "FID");
        assert_eq!(l.key.len(), 16);

        let legacy = format!("https://mega.nz/#F!FID!{key16}");
        assert!(matches!(parse_mega_url(&legacy).unwrap().kind, MegaKind::Folder));
    }

    #[test]
    fn detects_mega_hosts() {
        assert!(looks_like_mega("https://mega.nz/file/x#y"));
        assert!(looks_like_mega("https://mega.co.nz/file/x#y"));
        assert!(!looks_like_mega("https://example.com/x"));
    }
}
