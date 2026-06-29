use std::path::Path;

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

#[cfg(test)]
mod tests {
    use super::*;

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
