//! Exercises kirby as an external library consumer would (issue #59) — no subprocess.

#[tokio::test]
async fn search_is_callable_as_a_library() {
    // A dir with no built index → search returns a clean Err (missing index),
    // reached as a typed library call rather than by shelling out to the binary.
    let dir = std::env::temp_dir().join(format!("kirby_lib_search_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let res: std::io::Result<Vec<kirby::retrieve::Hit>> =
        kirby::retrieve::search(&dir, "anything", 5).await;
    std::fs::remove_dir_all(&dir).ok();
    assert!(res.is_err(), "expected a missing-index Err, got {res:?}");
}
