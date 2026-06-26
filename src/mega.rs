use base64::Engine as _;
use aes::Aes128;
use aes::cipher::{Array, BlockCipherDecrypt, BlockCipherEncrypt, KeyInit};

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

fn ecb_decrypt(key: &[u8; 16], data: &[u8]) -> Vec<u8> {
    let cipher = Aes128::new(&Array::from(*key));
    let mut out = Vec::with_capacity(data.len());
    for chunk in data.chunks(16) {
        if chunk.len() < 16 { break; }
        let mut b = Array::from(<[u8; 16]>::try_from(chunk).unwrap());
        cipher.decrypt_block(&mut b);
        out.extend_from_slice(&b);
    }
    out
}

fn cbc_decrypt_zero(key: &[u8; 16], data: &[u8]) -> Vec<u8> {
    let cipher = Aes128::new(&Array::from(*key));
    let mut out = Vec::with_capacity(data.len());
    let mut prev = [0u8; 16];
    for chunk in data.chunks(16) {
        if chunk.len() < 16 { break; }
        let mut b = Array::from(<[u8; 16]>::try_from(chunk).unwrap());
        cipher.decrypt_block(&mut b);
        for i in 0..16 { out.push(b[i] ^ prev[i]); }
        prev.copy_from_slice(chunk);
    }
    out
}

fn ctr_xor(key: &[u8; 16], iv: &[u8; 16], data: &mut [u8]) {
    let cipher = Aes128::new(&Array::from(*key));
    let mut counter = *iv;
    for chunk in data.chunks_mut(16) {
        let mut ks = Array::from(counter);
        cipher.encrypt_block(&mut ks);
        for (b, k) in chunk.iter_mut().zip(ks.iter()) { *b ^= *k; }
        // 128-bit big-endian increment
        for i in (0..16).rev() {
            counter[i] = counter[i].wrapping_add(1);
            if counter[i] != 0 { break; }
        }
    }
}

fn derive_file_key(key32: &[u8]) -> Option<([u8; 16], [u8; 16])> {
    if key32.len() != 32 { return None; }
    let mut aes_key = [0u8; 16];
    for b in 0..16 { aes_key[b] = key32[b] ^ key32[b + 16]; }
    let mut iv = [0u8; 16];
    iv[0..8].copy_from_slice(&key32[16..24]);
    Some((aes_key, iv))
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

    use aes::Aes128;
    use aes::cipher::{Array, BlockCipherEncrypt, KeyInit};

    fn ecb_encrypt(key: &[u8; 16], data: &[u8]) -> Vec<u8> {
        let cipher = Aes128::new(&Array::from(*key));
        let mut out = Vec::new();
        for chunk in data.chunks(16) {
            let mut b = Array::from(<[u8; 16]>::try_from(chunk).unwrap());
            cipher.encrypt_block(&mut b);
            out.extend_from_slice(&b);
        }
        out
    }

    #[test]
    fn ecb_roundtrip() {
        let key = [9u8; 16];
        let pt = [1u8; 32];
        let ct = ecb_encrypt(&key, &pt);
        assert_eq!(ecb_decrypt(&key, &ct), pt.to_vec());
    }

    #[test]
    fn ctr_is_symmetric() {
        let key = [5u8; 16];
        let iv = [0u8; 16];
        let mut buf = b"hello mega world, longer than one block!!".to_vec();
        let orig = buf.clone();
        ctr_xor(&key, &iv, &mut buf); // "encrypt"
        assert_ne!(buf, orig);
        ctr_xor(&key, &iv, &mut buf); // "decrypt"
        assert_eq!(buf, orig);
    }

    #[test]
    fn cbc_decrypt_matches_manual_encrypt() {
        // CBC encrypt with zero IV manually, then assert cbc_decrypt_zero inverts it.
        let key = [2u8; 16];
        let pt = [7u8; 32];
        let cipher = Aes128::new(&Array::from(key));
        let mut ct = Vec::new();
        let mut prev = [0u8; 16];
        for chunk in pt.chunks(16) {
            let mut x = [0u8; 16];
            for i in 0..16 { x[i] = chunk[i] ^ prev[i]; }
            let mut b = Array::from(x);
            cipher.encrypt_block(&mut b);
            ct.extend_from_slice(&b);
            prev.copy_from_slice(&b);
        }
        assert_eq!(cbc_decrypt_zero(&key, &ct), pt.to_vec());
    }

    #[test]
    fn derive_file_key_xors_halves() {
        let mut k = [0u8; 32];
        for i in 0..32 { k[i] = i as u8; }
        let (aes_key, iv) = derive_file_key(&k).unwrap();
        for b in 0..16 { assert_eq!(aes_key[b], k[b] ^ k[b + 16]); }
        assert_eq!(&iv[0..8], &k[16..24]);
        assert_eq!(&iv[8..16], &[0u8; 8]);
    }
}
