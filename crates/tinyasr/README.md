# xybrid-tinyasr

The [TinyASR](https://github.com/dkaraush/tinyasr) speech recognition engine,
vendored for xybrid's opt-in `asr-tinyasr` feature. Applications use it through
`xybrid-sdk`, not directly.

- **Source:** `src/` and `LICENSE` are unmodified copies from commit
  `8fe38ebb62eb4a3e20956a19eebe41331d333bcf` (2027-01-02).
- **License:** Apache-2.0, as upstream licenses that commit. The `tinyasr` 0.1.0
  package on crates.io is GPL-3.0-or-later: do not depend on it or copy from it.
- **Models:** not included. Xybrid loads the `.tzf` language packs and Silero
  VAD file that upstream publishes, either gzipped or uncompressed.
- **32-bit ARM:** on Linux and Android the kernels are NEON assembly, and
  Rust's `armv7` targets leave NEON off. Build those with
  `-C target-feature=+neon`, or the assembler rejects the kernels.

## Updating

Do not edit or format `src/`. To move to a newer upstream commit, check that its
`LICENSE` is still Apache-2.0, replace `src/` and `LICENSE`, change the commit
above, then run the tests in `integration-tests/tests/tinyasr_batch.rs` with the
`tinyasr-en-ru-uk` model.
