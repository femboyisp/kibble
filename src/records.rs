//! Read any supported data file (jsonl or parquet) as a stream of JSON records.
//! Both formats reduce to `Vec<serde_json::Value>` so downstream schema detection
//! is format-agnostic.

use serde_json::Value;
use std::io::{self, BufRead, BufReader};
use std::path::Path;

pub enum RecordFormat {
    Jsonl,
    Parquet,
    Unsupported(String),
}

pub fn detect_format(path: &Path) -> RecordFormat {
    match path.extension().and_then(|e| e.to_str()).map(|s| s.to_lowercase()).as_deref() {
        Some("jsonl") | Some("json") => RecordFormat::Jsonl,
        Some("parquet") => RecordFormat::Parquet,
        Some(other) => RecordFormat::Unsupported(other.to_string()),
        None => RecordFormat::Unsupported(String::new()),
    }
}

/// Read up to `limit` records (None = all) from `path`.
pub fn read_records(path: &Path, limit: Option<usize>) -> std::io::Result<Vec<Value>> {
    let mut out = Vec::new();
    visit_records(path, |record| {
        out.push(record);
        out.len() < limit.unwrap_or(usize::MAX)
    })?;
    Ok(out)
}

/// Return false to stop sampling. Discard all visited records if the file fails.
pub(crate) fn visit_records(path: &Path, visit: impl FnMut(Value) -> bool) -> io::Result<()> {
    match detect_format(path) {
        RecordFormat::Jsonl => read_jsonl(path, visit),
        RecordFormat::Parquet => read_parquet(path, visit),
        RecordFormat::Unsupported(ext) => Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("unsupported record format: .{ext} ({})", path.display()),
        )),
    }
}

fn read_jsonl(path: &Path, mut visit: impl FnMut(Value) -> bool) -> io::Result<()> {
    let mut reader = BufReader::new(std::fs::File::open(path)?);
    let mut buffer = String::new();
    let mut sampling = true;
    let mut result = Ok(());
    loop {
        buffer.clear();
        if reader.read_line(&mut buffer)? == 0 {
            return result;
        }
        // Keep checking I/O and UTF-8 even after a sample ends or a JSON error occurs.
        if !sampling {
            continue;
        }
        let line = buffer.lines().next().expect("read a non-empty buffer");
        if line.trim().is_empty() {
            continue;
        }
        match serde_json::from_str(line) {
            Ok(value) => sampling = visit(value),
            Err(e) => {
                result = Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("{}: {e}", path.display()),
                ));
                sampling = false;
            }
        }
    }
}

fn read_parquet(path: &Path, mut visit: impl FnMut(Value) -> bool) -> io::Result<()> {
    use parquet::file::reader::{FileReader, SerializedFileReader};
    let file = std::fs::File::open(path)?;
    let reader = SerializedFileReader::new(file)
        .map_err(|e| std::io::Error::other(format!("parquet open {}: {e}", path.display())))?;
    let iter = reader
        .get_row_iter(None)
        .map_err(|e| std::io::Error::other(format!("parquet rows {}: {e}", path.display())))?;
    for row in iter {
        let row = row.map_err(|e| std::io::Error::other(format!("parquet row {}: {e}", path.display())))?;
        if !visit(row.to_json_value()) {
            break;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    fn tmp(name: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("kibble_records_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&d);
        d.join(name)
    }

    #[test]
    fn detect_format_by_extension() {
        assert!(matches!(detect_format(Path::new("a.jsonl")), RecordFormat::Jsonl));
        assert!(matches!(detect_format(Path::new("a.json")), RecordFormat::Jsonl));
        assert!(matches!(detect_format(Path::new("a.parquet")), RecordFormat::Parquet));
        assert!(matches!(detect_format(Path::new("a.csv")), RecordFormat::Unsupported(_)));
        assert!(matches!(detect_format(Path::new("noext")), RecordFormat::Unsupported(_)));
    }

    #[test]
    fn reads_jsonl_records_skipping_blank_lines() {
        let p = tmp("d.jsonl");
        std::fs::write(&p, "{\"a\":1}\n\n{\"a\":2}\n").unwrap();
        let recs = read_records(&p, None).unwrap();
        assert_eq!(recs.len(), 2);
        assert_eq!(recs[0]["a"], 1);
        assert_eq!(recs[1]["a"], 2);
    }

    #[test]
    fn jsonl_limit_is_respected() {
        let p = tmp("lim.jsonl");
        std::fs::write(&p, "{\"a\":1}\n{\"a\":2}\n{\"a\":3}\n").unwrap();
        let recs = read_records(&p, Some(2)).unwrap();
        assert_eq!(recs.len(), 2);
    }

    #[test]
    fn sampling_checks_utf8_but_skips_trailing_json() -> io::Result<()> {
        let path = tmp("sample.jsonl");
        std::fs::write(&path, "\r\n1\r\nbroken")?;
        assert_eq!(read_records(&path, Some(0))?, [Value::from(1)]);
        let err = read_records(&path, None).expect_err("invalid JSON");
        let parse = serde_json::from_str::<Value>("broken").expect_err("invalid JSON");
        assert_eq!(err.to_string(), format!("{}: {parse}", path.display()));

        let mut bytes = b"1\n".repeat(50);
        bytes.push(0xff);
        std::fs::write(&path, bytes)?;
        let err = read_records(&path, Some(50)).expect_err("invalid UTF-8 after sample");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        Ok(())
    }

    #[test]
    fn unsupported_format_errors() {
        let p = tmp("x.csv");
        std::fs::write(&p, "a,b\n1,2\n").unwrap();
        assert!(read_records(&p, None).is_err());
    }

    fn write_test_parquet(path: &Path) {
        use parquet::data_type::{ByteArray, ByteArrayType};
        use parquet::file::properties::WriterProperties;
        use parquet::file::writer::SerializedFileWriter;
        use parquet::schema::parser::parse_message_type;
        use std::sync::Arc;
        let schema = parse_message_type(
            "message s { REQUIRED BYTE_ARRAY instruction (UTF8); REQUIRED BYTE_ARRAY output (UTF8); }",
        )
        .unwrap();
        let props = Arc::new(WriterProperties::builder().build());
        let file = std::fs::File::create(path).unwrap();
        let mut w = SerializedFileWriter::new(file, Arc::new(schema), props).unwrap();
        let mut rg = w.next_row_group().unwrap();
        let mut c = rg.next_column().unwrap().unwrap();
        c.typed::<ByteArrayType>()
            .write_batch(&[ByteArray::from("q1"), ByteArray::from("q2")], None, None)
            .unwrap();
        c.close().unwrap();
        let mut c = rg.next_column().unwrap().unwrap();
        c.typed::<ByteArrayType>()
            .write_batch(&[ByteArray::from("a1"), ByteArray::from("a2")], None, None)
            .unwrap();
        c.close().unwrap();
        rg.close().unwrap();
        w.close().unwrap();
    }

    #[test]
    fn reads_parquet_records_as_json_objects() {
        let p = tmp("d.parquet");
        write_test_parquet(&p);
        let recs = read_records(&p, None).unwrap();
        assert_eq!(recs.len(), 2);
        assert_eq!(recs[0]["instruction"], "q1");
        assert_eq!(recs[0]["output"], "a1");
        assert_eq!(recs[1]["instruction"], "q2");
        let sample = read_records(&p, Some(0)).expect("read first parquet record");
        assert_eq!(sample, recs[..1]);
    }
}
