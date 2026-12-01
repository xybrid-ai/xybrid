//! Compare the bindings Bazel compiles with Cargo's bindgen output for the pinned headers.

#[test]
fn committed_bindings_match_the_pinned_headers() {
    let generated = include_str!(concat!(env!("OUT_DIR"), "/bindings.rs"));
    let committed = include_str!("../src/bindings.rs");
    assert!(
        generated.replace("\r\n", "\n") == committed.replace("\r\n", "\n"),
        "The committed transcribe.cpp bindings are stale. Review the header changes, then copy {} to {}.",
        concat!(env!("OUT_DIR"), "/bindings.rs"),
        concat!(env!("CARGO_MANIFEST_DIR"), "/src/bindings.rs"),
    );
}
