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
