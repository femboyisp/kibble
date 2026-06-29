use std::path::Path;
use base64::Engine as _;

#[derive(Debug, PartialEq, Clone, Copy)]
pub enum ArtifactKind {
    Image,
    Audio,
    Pdf,
    Video,
    Office,
    Html,
    Text,
}

pub struct ExtractedDoc {
    pub text: String,
    pub kind: ArtifactKind,
}

pub fn detect_artifact(path: &Path) -> ArtifactKind {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_lowercase();
    match ext.as_str() {
        "png" | "jpg" | "jpeg" | "tiff" | "tif" | "webp" | "bmp" | "gif" => ArtifactKind::Image,
        "mp3" | "wav" | "m4a" | "flac" | "ogg" | "opus" => ArtifactKind::Audio,
        "pdf" => ArtifactKind::Pdf,
        "mp4" | "mkv" | "mov" | "webm" | "avi" => ArtifactKind::Video,
        "docx" | "pptx" | "xlsx" | "odt" | "odp" | "ods" => ArtifactKind::Office,
        "html" | "htm" => ArtifactKind::Html,
        _ => ArtifactKind::Text,
    }
}

fn mime_for(path: &Path) -> &'static str {
    match path.extension().and_then(|e| e.to_str()).unwrap_or("").to_lowercase().as_str() {
        "jpg" | "jpeg" => "image/jpeg",
        "webp" => "image/webp",
        "gif" => "image/gif",
        "bmp" => "image/bmp",
        "tiff" | "tif" => "image/tiff",
        _ => "image/png",
    }
}

async fn ocr_endpoint(
    client: &reqwest::Client,
    ocr: &crate::config::OcrConfig,
    path: &Path,
) -> std::io::Result<String> {
    let bytes = std::fs::read(path)?;
    let b64 = base64::engine::general_purpose::STANDARD.encode(&bytes);
    let data_url = format!("data:{};base64,{b64}", mime_for(path));
    let body = serde_json::json!({
        "model": ocr.model,
        "messages": [{ "role": "user", "content": [
            { "type": "text", "text": "Transcribe all text in this image verbatim. Output only the text." },
            { "type": "image_url", "image_url": { "url": data_url } }
        ]}],
    }).to_string();
    let key = std::env::var("OCR_API_KEY").or_else(|_| std::env::var("OPENAI_API_KEY")).unwrap_or_default();
    let mut req = client.post(format!("{}/chat/completions", ocr.base_url))
        .header("content-type", "application/json");
    if !key.is_empty() { req = req.header("authorization", format!("Bearer {key}")); }
    let text = req.body(body).send().await.and_then(|r| r.error_for_status())
        .map_err(|e| std::io::Error::other(format!("ocr endpoint failed: {e}")))?
        .text().await.map_err(|e| std::io::Error::other(format!("ocr read failed: {e}")))?;
    let v: serde_json::Value = serde_json::from_str(&text)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    Ok(v.get("choices").and_then(|c| c.get(0)).and_then(|c| c.get("message"))
        .and_then(|m| m.get("content")).and_then(|c| c.as_str()).unwrap_or("").to_string())
}

fn ocr_cli(cli: &str, path: &Path) -> std::io::Result<String> {
    // Convention: `<cli> <image> stdout` prints recognized text to stdout (tesseract-style).
    let out = std::process::Command::new(cli).arg(path).arg("stdout").output()?;
    if !out.status.success() {
        return Err(std::io::Error::other(format!("ocr cli failed: {}", String::from_utf8_lossy(&out.stderr).trim())));
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

pub async fn ocr_image(
    client: &reqwest::Client,
    ocr: &crate::config::OcrConfig,
    path: &Path,
) -> std::io::Result<String> {
    if !ocr.base_url.is_empty() {
        match ocr_endpoint(client, ocr, path).await {
            Ok(t) => return Ok(t),
            Err(e) => { if ocr.cli.is_empty() { return Err(e); } eprintln!("kirby: ocr endpoint failed, trying cli: {e}"); }
        }
    }
    if !ocr.cli.is_empty() {
        return ocr_cli(&ocr.cli, path);
    }
    Err(std::io::Error::new(std::io::ErrorKind::Unsupported, format!("no OCR backend configured for {}", path.display())))
}

async fn transcribe_endpoint(
    client: &reqwest::Client,
    tr: &crate::config::TranscribeConfig,
    path: &Path,
) -> std::io::Result<String> {
    let bytes = std::fs::read(path)?;
    let fname = path.file_name().and_then(|n| n.to_str()).unwrap_or("audio").to_string();
    let part = reqwest::multipart::Part::bytes(bytes).file_name(fname);
    let form = reqwest::multipart::Form::new().text("model", tr.model.clone()).part("file", part);
    let key = std::env::var("OPENAI_API_KEY").unwrap_or_default();
    let mut req = client.post(format!("{}/audio/transcriptions", tr.base_url));
    if !key.is_empty() { req = req.header("authorization", format!("Bearer {key}")); }
    let text = req.multipart(form).send().await.and_then(|r| r.error_for_status())
        .map_err(|e| std::io::Error::other(format!("transcribe endpoint failed: {e}")))?
        .text().await.map_err(|e| std::io::Error::other(format!("transcribe read failed: {e}")))?;
    let v: serde_json::Value = serde_json::from_str(&text)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    Ok(v.get("text").and_then(|t| t.as_str()).unwrap_or("").to_string())
}

fn transcribe_cli(cli: &str, path: &Path) -> std::io::Result<String> {
    // Convention: `<cli> <audio>` prints the transcript to stdout.
    let out = std::process::Command::new(cli).arg(path).output()?;
    if !out.status.success() {
        return Err(std::io::Error::other(format!("transcribe cli failed: {}", String::from_utf8_lossy(&out.stderr).trim())));
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

pub async fn transcribe_audio(
    client: &reqwest::Client,
    tr: &crate::config::TranscribeConfig,
    path: &Path,
) -> std::io::Result<String> {
    if !tr.base_url.is_empty() {
        match transcribe_endpoint(client, tr, path).await {
            Ok(t) => return Ok(t),
            Err(e) => { if tr.cli.is_empty() { return Err(e); } eprintln!("kirby: transcribe endpoint failed, trying cli: {e}"); }
        }
    }
    if !tr.cli.is_empty() {
        return transcribe_cli(&tr.cli, path);
    }
    Err(std::io::Error::new(std::io::ErrorKind::Unsupported, format!("no transcription backend configured for {}", path.display())))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn ocr_via_endpoint() {
        use std::io::{Read, Write};
        use std::net::TcpListener;
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        std::thread::spawn(move || {
            if let Ok((mut s, _)) = listener.accept() {
                let mut b = [0u8; 4096]; let _ = s.read(&mut b);
                let body = r#"{"choices":[{"message":{"content":"OCR ENDPOINT TEXT"}}]}"#;
                let head = format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len());
                let _ = s.write_all(head.as_bytes()); let _ = s.write_all(body.as_bytes());
            }
        });
        let dir = std::env::temp_dir().join(format!("kirby_ocr_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir); std::fs::create_dir_all(&dir).unwrap();
        let img = dir.join("x.png"); std::fs::write(&img, b"\x89PNG fake bytes").unwrap();
        let ocr = crate::config::OcrConfig { base_url: format!("http://127.0.0.1:{port}/v1"), model: "m".into(), cli: String::new() };
        let client = crate::net::build_client(None).unwrap();
        let text = ocr_image(&client, &ocr, &img).await.unwrap();
        assert_eq!(text, "OCR ENDPOINT TEXT");
    }

    #[tokio::test]
    async fn ocr_via_cli_fallback() {
        let dir = std::env::temp_dir().join(format!("kirby_ocrcli_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir); std::fs::create_dir_all(&dir).unwrap();
        let img = dir.join("y.png"); std::fs::write(&img, b"bytes").unwrap();
        // a stub "ocr" binary that echoes canned text (ignores args)
        let stub = dir.join("stub_ocr.sh");
        std::fs::write(&stub, "#!/bin/sh\necho 'STUB OCR OUT'\n").unwrap();
        std::process::Command::new("chmod").arg("+x").arg(&stub).status().unwrap();
        // no base_url → CLI path
        let ocr = crate::config::OcrConfig { base_url: String::new(), model: String::new(), cli: stub.to_string_lossy().into_owned() };
        let client = crate::net::build_client(None).unwrap();
        let text = ocr_image(&client, &ocr, &img).await.unwrap();
        assert!(text.contains("STUB OCR OUT"));
    }

    #[tokio::test]
    async fn ocr_endpoint_fail_falls_back_to_cli() {
        // base_url points at a dead port (endpoint errors) AND a cli stub is set →
        // the fallback chain must reach the cli, not return the endpoint error.
        let dir = std::env::temp_dir().join(format!("kirby_ocrfb_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir); std::fs::create_dir_all(&dir).unwrap();
        let img = dir.join("z.png"); std::fs::write(&img, b"bytes").unwrap();
        let stub = dir.join("stub_ocr2.sh");
        std::fs::write(&stub, "#!/bin/sh\necho 'FALLBACK OCR'\n").unwrap();
        std::process::Command::new("chmod").arg("+x").arg(&stub).status().unwrap();
        let ocr = crate::config::OcrConfig {
            base_url: "http://127.0.0.1:1/v1".into(), // nothing listening → connection refused
            model: "m".into(),
            cli: stub.to_string_lossy().into_owned(),
        };
        let client = crate::net::build_client(None).unwrap();
        let text = ocr_image(&client, &ocr, &img).await.unwrap();
        assert!(text.contains("FALLBACK OCR"), "expected cli fallback, got: {text}");
    }

    #[tokio::test]
    async fn transcribe_via_endpoint() {
        use std::io::{Read, Write};
        use std::net::TcpListener;
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        std::thread::spawn(move || {
            if let Ok((mut s, _)) = listener.accept() {
                let mut b = [0u8; 4096]; let _ = s.read(&mut b);
                let body = r#"{"text":"TRANSCRIBED ENDPOINT TEXT"}"#;
                let head = format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len());
                let _ = s.write_all(head.as_bytes()); let _ = s.write_all(body.as_bytes());
            }
        });
        let dir = std::env::temp_dir().join(format!("kirby_tr_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir); std::fs::create_dir_all(&dir).unwrap();
        let aud = dir.join("a.mp3"); std::fs::write(&aud, b"audio bytes").unwrap();
        let tr = crate::config::TranscribeConfig { base_url: format!("http://127.0.0.1:{port}/v1"), model: "whisper-1".into(), cli: String::new() };
        let client = crate::net::build_client(None).unwrap();
        let text = transcribe_audio(&client, &tr, &aud).await.unwrap();
        assert_eq!(text, "TRANSCRIBED ENDPOINT TEXT");
    }

    #[tokio::test]
    async fn transcribe_via_cli_fallback() {
        let dir = std::env::temp_dir().join(format!("kirby_trcli_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir); std::fs::create_dir_all(&dir).unwrap();
        let aud = dir.join("a.wav"); std::fs::write(&aud, b"x").unwrap();
        let stub = dir.join("stub_tr.sh");
        std::fs::write(&stub, "#!/bin/sh\necho 'STUB TRANSCRIPT'\n").unwrap();
        std::process::Command::new("chmod").arg("+x").arg(&stub).status().unwrap();
        let tr = crate::config::TranscribeConfig { base_url: String::new(), model: String::new(), cli: stub.to_string_lossy().into_owned() };
        let client = crate::net::build_client(None).unwrap();
        let text = transcribe_audio(&client, &tr, &aud).await.unwrap();
        assert!(text.contains("STUB TRANSCRIPT"));
    }

    #[test]
    fn detects_kinds_by_extension() {
        assert_eq!(detect_artifact(Path::new("a/scan.PNG")), ArtifactKind::Image);
        assert_eq!(detect_artifact(Path::new("a/clip.mp3")), ArtifactKind::Audio);
        assert_eq!(detect_artifact(Path::new("a/doc.pdf")), ArtifactKind::Pdf);
        assert_eq!(detect_artifact(Path::new("a/v.mkv")), ArtifactKind::Video);
        assert_eq!(detect_artifact(Path::new("a/r.docx")), ArtifactKind::Office);
        assert_eq!(detect_artifact(Path::new("a/page.html")), ArtifactKind::Html);
        assert_eq!(detect_artifact(Path::new("a/notes.md")), ArtifactKind::Text);
        assert_eq!(detect_artifact(Path::new("a/unknownext.xyz")), ArtifactKind::Text);
    }
}
