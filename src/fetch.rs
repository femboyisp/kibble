use std::io::Write;
use std::path::Path;

pub async fn download_to_file(
    client: &reqwest::Client,
    url: &str,
    dest: &Path,
    max_bytes: u64,
) -> std::io::Result<u64> {
    let mut resp = client
        .get(url)
        .send()
        .await
        .and_then(|r| r.error_for_status())
        .map_err(|e| std::io::Error::other(format!("download failed for {url}: {e}")))?;

    if let Some(len) = resp.content_length() {
        if len > max_bytes {
            return Err(std::io::Error::other(format!(
                "{url}: content-length {len} exceeds max_bytes {max_bytes}"
            )));
        }
    }
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut file = std::fs::File::create(dest)?;
    let mut total: u64 = 0;
    loop {
        let chunk = resp
            .chunk()
            .await
            .map_err(|e| std::io::Error::other(format!("download read failed: {e}")))?;
        let Some(chunk) = chunk else { break };
        total += chunk.len() as u64;
        if total > max_bytes {
            drop(file);
            let _ = std::fs::remove_file(dest);
            return Err(std::io::Error::other(format!(
                "{url}: download exceeded max_bytes {max_bytes}"
            )));
        }
        file.write_all(&chunk)?;
    }
    Ok(total)
}

fn is_safe_rel(path: &Path) -> bool {
    !path.is_absolute()
        && path.components().all(|c| !matches!(c, std::path::Component::ParentDir | std::path::Component::Prefix(_) | std::path::Component::RootDir))
}

fn extract_zip(archive: &Path, dest: &Path) -> std::io::Result<usize> {
    let file = std::fs::File::open(archive)?;
    let mut zip = zip::ZipArchive::new(file).map_err(|e| std::io::Error::other(e.to_string()))?;
    let mut count = 0;
    for i in 0..zip.len() {
        let mut entry = zip.by_index(i).map_err(|e| std::io::Error::other(e.to_string()))?;
        let name = entry.enclosed_name().ok_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::InvalidData, "unsafe zip entry path")
        })?;
        if !is_safe_rel(&name) {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "unsafe zip entry path"));
        }
        let out = dest.join(&name);
        if entry.is_dir() {
            std::fs::create_dir_all(&out)?;
        } else {
            if let Some(p) = out.parent() {
                std::fs::create_dir_all(p)?;
            }
            let mut f = std::fs::File::create(&out)?;
            std::io::copy(&mut entry, &mut f)?;
            count += 1;
        }
    }
    Ok(count)
}

fn extract_tar<R: std::io::Read>(reader: R, dest: &Path) -> std::io::Result<usize> {
    let mut archive = tar::Archive::new(reader);
    archive.set_preserve_permissions(false);
    let mut count = 0;
    for entry in archive.entries()? {
        let mut entry = entry?;
        let etype = entry.header().entry_type();
        if etype.is_symlink() || etype.is_hard_link() {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "unsafe tar link entry"));
        }
        let path = entry.path()?.into_owned();
        if !is_safe_rel(&path) {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "unsafe tar entry path"));
        }
        let is_file = etype.is_file();
        if entry.unpack_in(dest)? && is_file {
            count += 1;
        }
    }
    Ok(count)
}

pub fn extract_archive(archive: &Path, dest: &Path) -> std::io::Result<usize> {
    std::fs::create_dir_all(dest)?;
    let name = archive.file_name().and_then(|n| n.to_str()).unwrap_or("").to_lowercase();
    if name.ends_with(".zip") {
        extract_zip(archive, dest)
    } else if name.ends_with(".tar.gz") || name.ends_with(".tgz") {
        let f = std::fs::File::open(archive)?;
        extract_tar(flate2::read::GzDecoder::new(f), dest)
    } else if name.ends_with(".tar") {
        let f = std::fs::File::open(archive)?;
        extract_tar(f, dest)
    } else {
        Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, format!("not an archive: {name}")))
    }
}

fn is_archive(name: &str) -> bool {
    let n = name.to_lowercase();
    n.ends_with(".zip") || n.ends_with(".tar.gz") || n.ends_with(".tgz") || n.ends_with(".tar")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;

    fn serve_once(body: Vec<u8>, with_len: bool) -> u16 {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        std::thread::spawn(move || {
            if let Ok((mut s, _)) = listener.accept() {
                let mut b = [0u8; 1024];
                let _ = s.read(&mut b);
                let mut head = String::from("HTTP/1.1 200 OK\r\nConnection: close\r\n");
                if with_len {
                    head.push_str(&format!("Content-Length: {}\r\n", body.len()));
                }
                head.push_str("\r\n");
                let _ = s.write_all(head.as_bytes());
                let _ = s.write_all(&body);
                let _ = s.flush();
            }
        });
        port
    }

    #[tokio::test]
    async fn downloads_small_file() {
        let port = serve_once(b"hello world".to_vec(), true);
        let client = crate::net::build_client(None).unwrap();
        let dir = std::env::temp_dir().join(format!("kirby_dl_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let dest = dir.join("f.txt");
        let n = download_to_file(&client, &format!("http://127.0.0.1:{port}/"), &dest, 1000).await.unwrap();
        assert_eq!(n, 11);
        assert_eq!(std::fs::read_to_string(&dest).unwrap(), "hello world");
    }

    #[test]
    fn extracts_zip_and_rejects_zip_slip() {
        use std::io::Write as _;
        let dir = std::env::temp_dir().join(format!("kirby_zip_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // a safe zip
        let zpath = dir.join("ok.zip");
        {
            let f = std::fs::File::create(&zpath).unwrap();
            let mut z = zip::ZipWriter::new(f);
            let o = zip::write::SimpleFileOptions::default();
            z.start_file("a/b.txt", o).unwrap();
            z.write_all(b"hi").unwrap();
            z.finish().unwrap();
        }
        let out = dir.join("out");
        let n = extract_archive(&zpath, &out).unwrap();
        assert_eq!(n, 1);
        assert_eq!(std::fs::read_to_string(out.join("a/b.txt")).unwrap(), "hi");

        // a zip-slip zip
        let evil = dir.join("evil.zip");
        {
            let f = std::fs::File::create(&evil).unwrap();
            let mut z = zip::ZipWriter::new(f);
            let o = zip::write::SimpleFileOptions::default();
            z.start_file("../escape.txt", o).unwrap();
            z.write_all(b"x").unwrap();
            z.finish().unwrap();
        }
        assert!(extract_archive(&evil, &dir.join("out2")).is_err());
    }

    #[test]
    fn extracts_tar_gz() {
        use std::io::Write as _;
        let dir = std::env::temp_dir().join(format!("kirby_tgz_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let tgz = dir.join("a.tar.gz");
        {
            let f = std::fs::File::create(&tgz).unwrap();
            let enc = flate2::write::GzEncoder::new(f, flate2::Compression::default());
            let mut tar = tar::Builder::new(enc);
            let data = b"tarred";
            let mut header = tar::Header::new_gnu();
            header.set_size(data.len() as u64);
            header.set_cksum();
            tar.append_data(&mut header, "dir/file.txt", &data[..]).unwrap();
            tar.into_inner().unwrap().finish().unwrap();
        }
        let out = dir.join("out");
        let n = extract_archive(&tgz, &out).unwrap();
        assert_eq!(n, 1);
        assert_eq!(std::fs::read_to_string(out.join("dir/file.txt")).unwrap(), "tarred");
    }

    #[test]
    fn rejects_tar_symlink_entry() {
        let dir = std::env::temp_dir().join(format!("kirby_tarsym_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // Build a .tar.gz with a symlink entry pointing outside dest
        let tgz = dir.join("evil.tar.gz");
        {
            let f = std::fs::File::create(&tgz).unwrap();
            let enc = flate2::write::GzEncoder::new(f, flate2::Compression::default());
            let mut builder = tar::Builder::new(enc);
            let mut header = tar::Header::new_gnu();
            header.set_entry_type(tar::EntryType::Symlink);
            header.set_size(0);
            header.set_link_name("../escape").unwrap();
            header.set_cksum();
            builder.append_data(&mut header, "evil", std::io::empty()).unwrap();
            builder.into_inner().unwrap().finish().unwrap();
        }

        let out = dir.join("out");
        let res = extract_archive(&tgz, &out);
        assert!(res.is_err(), "symlink tar entry must be rejected");
        let msg = res.unwrap_err().to_string();
        assert!(msg.contains("unsafe tar link entry"), "unexpected error: {msg}");
    }

    #[tokio::test]
    async fn rejects_oversized_via_stream() {
        let port = serve_once(vec![b'x'; 100], false);
        let client = crate::net::build_client(None).unwrap();
        let dir = std::env::temp_dir().join(format!("kirby_dl_stream_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let dest = dir.join("f.bin");
        let res = download_to_file(&client, &format!("http://127.0.0.1:{port}/"), &dest, 10).await;
        assert!(res.is_err(), "oversized streaming download must return Err");
        assert!(!dest.exists(), "partial file must be removed");
    }

    #[tokio::test]
    async fn rejects_oversized_via_content_length() {
        let port = serve_once(vec![b'x'; 100], true);
        let client = crate::net::build_client(None).unwrap();
        let dir = std::env::temp_dir().join(format!("kirby_dl_big_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let dest = dir.join("f.bin");
        let res = download_to_file(&client, &format!("http://127.0.0.1:{port}/"), &dest, 10).await;
        assert!(res.is_err());
        assert!(!dest.exists(), "partial file must be removed");
    }
}
