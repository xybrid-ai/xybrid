# xybrid-tinyasr

The [TinyASR](https://github.com/dkaraush/tinyasr) speech recognition engine,
vendored for xybrid's opt-in `asr-tinyasr` feature. Applications use it through
`xybrid-sdk`, not directly.

- **Source:** `src/` and `LICENSE` are unmodified copies from commit
  `c2e03f26442ab2e4b9e14c3919a85eede2f86d84` (2026-12-29).
- **License:** Apache-2.0, as upstream licenses that commit. The `tinyasr` 0.1.0
  package on crates.io is GPL-3.0-or-later: do not depend on it or copy from it.
- **Models:** not included. Xybrid loads the `.tzf` language packs and Silero
  VAD file that upstream publishes, either gzipped or uncompressed.

## Updating

Do not edit or format `src/`. To move to a newer upstream commit, check that its
`LICENSE` is still Apache-2.0, replace `src/` and `LICENSE`, change the commit
above, then run the tests in `integration-tests/tests/tinyasr_batch.rs` with the
`tinyasr-en-ru-uk` model.
