//! The non-negotiable guarantee of the CLI-friendliness feature: when output is
//! piped (non-TTY) or `--json`, kibble emits NO color/emoji decoration — machine
//! consumers see byte-clean data. This shells the real binary with piped stdio
//! (so `is_terminal()` is false) and asserts zero ANSI escapes / bone emoji.

use std::process::Command;

const BIN: &str = env!("CARGO_BIN_EXE_kibble");

/// Run kibble in `dir` with piped stdio (non-TTY), return (stdout, stderr).
fn run(dir: &std::path::Path, args: &[&str]) -> (String, String) {
    let out = Command::new(BIN)
        .args(args)
        .current_dir(dir)
        .output()
        .expect("spawn kibble");
    (
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

fn assert_undecorated(label: &str, s: &str) {
    assert!(!s.contains('\u{1b}'), "{label}: piped output must have no ANSI escape:\n{s:?}");
    assert!(!s.contains('🦴'), "{label}: piped output must have no bone emoji:\n{s:?}");
}

#[test]
fn piped_output_is_undecorated() {
    // Fresh project: init scaffolds config + samples; index builds a BM25 index (no backend).
    let dir = std::env::temp_dir().join(format!("kibble_mach_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let (o, e) = run(&dir, &["init"]);
    assert_undecorated("init/stdout", &o);
    assert_undecorated("init/stderr", &e);

    let (o, e) = run(&dir, &["index", "examples"]);
    assert_undecorated("index/stdout", &o);
    assert_undecorated("index/stderr", &e);

    // Human-readable search: the ranked list on stdout must be plain.
    let (o, e) = run(&dir, &["search", "ownership"]);
    assert_undecorated("search/stdout", &o);
    assert_undecorated("search/stderr", &e);

    // JSON search: must be clean, parseable JSON with no decoration.
    let (o, _e) = run(&dir, &["search", "ownership", "--json"]);
    assert_undecorated("search --json/stdout", &o);
    assert!(o.trim_start().starts_with('['), "search --json must emit a JSON array, got:\n{o:?}");

    // Bare `kibble` (no subcommand): greeting must be emoji-free when piped.
    let (o, e) = run(&dir, &[]);
    assert_undecorated("bare/stdout", &o);
    assert_undecorated("bare/stderr", &e);

    std::fs::remove_dir_all(&dir).ok();
}
