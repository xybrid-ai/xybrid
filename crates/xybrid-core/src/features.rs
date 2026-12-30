//! Runtime feature-flag introspection.
//!
//! Reports which compiled features are available on this host so callers
//! (e.g. the registry telemetry header) can advertise the active backend set.

use std::sync::OnceLock;

/// The registry serves the `ios-arm64` whisper bundles (Core ML encoder
/// included) only to clients that list this backend.
#[cfg(feature = "asr-whispercpp")]
const WHISPER_COREML: bool = xybrid_whisper::COREML_ENCODER;
#[cfg(not(feature = "asr-whispercpp"))]
const WHISPER_COREML: bool = false;

// Forward-compatible feature names: some entries (`ort-cuda`, `espeak`) are
// not yet declared in Cargo.toml. The `cfg!()` checks resolve to `false`
// for any feature that does not exist, and `#[allow(unexpected_cfgs)]`
// suppresses the corresponding lint so the list can grow without a
// parallel Cargo.toml edit.
#[allow(unexpected_cfgs)]
const ALL_FEATURES: &[(&str, bool)] = &[
    ("asr-tinyasr", cfg!(feature = "asr-tinyasr")),
    ("asr-transcribecpp", cfg!(feature = "asr-transcribecpp")),
    ("asr-whispercpp", cfg!(feature = "asr-whispercpp")),
    ("asr-whispercpp-coreml", WHISPER_COREML),
    ("candle-cuda", cfg!(feature = "candle-cuda")),
    ("candle-metal", cfg!(feature = "candle-metal")),
    ("espeak", cfg!(feature = "espeak")),
    // The registry serves `lfm3-1.7b` only to clients that list
    // `llamacpp-lfm3`, and `lfm3-vl-2b` only to those that list
    // `llamacpp-lfm3vl`. Older builds report `llm-llamacpp` too but can't run
    // LFM3: 0.15.0 and earlier lack the `lfm3` architecture, and 0.16.0 loads
    // it without LFM3's prompt format, tool calls or image-token cap.
    ("llamacpp-lfm3", cfg!(feature = "llm-llamacpp")),
    // `llamacpp-lfm3-d1-text-v1`, the registry capability for Liquid d1
    // decisions, is deliberately absent. The registry serves a decision
    // artifact to every client that lists it, and the comparison against the
    // independent Hugging Face reference is still open. Add it here and to the
    // SDK's `ARTIFACT_BACKENDS` when that closes. A local load needs no
    // capability.
    ("llamacpp-lfm3vl", cfg!(feature = "llm-llamacpp-vision")),
    ("llamacpp-qwen4", cfg!(feature = "llm-llamacpp")),
    ("llamacpp-qwen4vl", cfg!(feature = "llm-llamacpp-vision")),
    ("llm-llamacpp", cfg!(feature = "llm-llamacpp")),
    ("llm-llamacpp-vision", cfg!(feature = "llm-llamacpp-vision")),
    ("llm-mistral", cfg!(feature = "llm-mistral")),
    ("ort-coreml", cfg!(feature = "ort-coreml")),
    ("ort-cuda", cfg!(feature = "ort-cuda")),
    ("ort-download", cfg!(feature = "ort-download")),
    ("ort-dynamic", cfg!(feature = "ort-dynamic")),
    ("tts-zzz", cfg!(feature = "tts-zzz")),
    // Vision (image envelopes + preprocessing pipeline) is always compiled in;
    // the heavy native VLM backend is reported via `llm-llamacpp-vision`.
    ("vision", true),
    // The registry serves `phonon-31m-en` only to clients that list this
    // backend. Every `tts-zzz` build pins a zzz engine that loads it; the
    // rc.6 engine pinned by 0.12.0 rejects it, so `tts-zzz` alone cannot gate it.
    ("zzz-phonon-31m", cfg!(feature = "tts-zzz")),
    // The registry serves Gradium's CC BY-NC checkpoints `phonon-6.8m-en`,
    // `phonon-13.3m-en` and `phonon-4.5m-en-9voices` only to clients that list
    // this backend. Every `tts-zzz` build pins zzz v0.1.0-rc.11 or later, which
    // loads them. 0.23.0 already reports `zzz-phonon-31m`, but its rc.10
    // engine rejects all three, so neither that name nor `tts-zzz` can gate them.
    ("zzz-phonon-small", cfg!(feature = "tts-zzz")),
];

/// Return the sorted list of enabled runtime feature names.
///
/// The result is computed once and cached, so subsequent calls are cheap
/// and return a slice with a stable address.
pub fn enabled() -> &'static [&'static str] {
    static ENABLED: OnceLock<Vec<&'static str>> = OnceLock::new();
    ENABLED
        .get_or_init(|| filter_enabled(ALL_FEATURES, zzz_available()))
        .as_slice()
}

fn zzz_available() -> bool {
    #[cfg(feature = "tts-zzz")]
    {
        xybrid_zzz_sys::availability().is_ok()
            && xybrid_zzz_sys::abi_version() == xybrid_zzz_sys::ZZZ_EMBED_ABI_VERSION
            && xybrid_zzz_sys::supports_model("phonon")
            && xybrid_zzz_sys::supports_model("kitten-tts2")
    }
    #[cfg(not(feature = "tts-zzz"))]
    {
        false
    }
}

fn filter_enabled(items: &[(&'static str, bool)], zzz_available: bool) -> Vec<&'static str> {
    let mut names: Vec<&'static str> = items
        .iter()
        .filter_map(|(name, on)| {
            let available = zzz_available
                || !matches!(*name, "tts-zzz" | "zzz-phonon-31m" | "zzz-phonon-small");
            (*on && available).then_some(*name)
        })
        .collect();
    names.sort();
    names
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_input_yields_empty_slice() {
        let result = filter_enabled(&[], true);
        assert!(result.is_empty());
    }

    #[test]
    fn no_features_enabled_yields_empty_slice() {
        let items: &[(&'static str, bool)] = &[
            ("candle-metal", false),
            ("ort-coreml", false),
            ("llm-llamacpp", false),
        ];
        assert!(filter_enabled(items, true).is_empty());
    }

    #[test]
    fn output_is_sorted() {
        let items: &[(&'static str, bool)] = &[
            ("ort-download", true),
            ("candle-metal", true),
            ("llm-llamacpp", true),
        ];
        assert_eq!(
            filter_enabled(items, true),
            vec!["candle-metal", "llm-llamacpp", "ort-download"]
        );
    }

    #[test]
    fn enabled_is_deterministic_across_calls() {
        let first = enabled();
        let second = enabled();
        assert_eq!(first, second);
        assert_eq!(first.as_ptr(), second.as_ptr());
    }

    #[test]
    fn enabled_is_alphabetically_sorted() {
        let names = enabled();
        for window in names.windows(2) {
            assert!(window[0] <= window[1], "not sorted: {:?}", names);
        }
    }

    #[cfg(feature = "ort-coreml")]
    #[test]
    fn platform_macos_enables_expected_features() {
        // Under --features platform-macos, ort-coreml must be reported.
        assert!(enabled().contains(&"ort-coreml"));
    }

    #[cfg(feature = "ort-download")]
    #[test]
    fn ort_download_branch_is_exercised() {
        assert!(enabled().contains(&"ort-download"));
    }

    #[test]
    fn vision_branch_is_exercised() {
        assert!(enabled().contains(&"vision"));
    }

    #[cfg(feature = "llm-llamacpp-vision")]
    #[test]
    fn llama_cpp_vision_branch_is_exercised() {
        assert!(enabled().contains(&"llm-llamacpp-vision"));
    }

    #[cfg(feature = "llm-llamacpp")]
    #[test]
    fn llamacpp_reports_enabled() {
        assert!(enabled().contains(&"llm-llamacpp"));
    }

    #[test]
    fn lfm3_backends_follow_the_llama_cpp_features() {
        assert_eq!(
            enabled().contains(&"llamacpp-lfm3"),
            cfg!(feature = "llm-llamacpp")
        );
        assert_eq!(
            enabled().contains(&"llamacpp-lfm3vl"),
            cfg!(feature = "llm-llamacpp-vision")
        );
    }

    #[test]
    fn qwen4_backends_follow_the_llama_cpp_features() {
        assert_eq!(
            enabled().contains(&"llamacpp-qwen4"),
            cfg!(feature = "llm-llamacpp")
        );
        assert_eq!(
            enabled().contains(&"llamacpp-qwen4vl"),
            cfg!(feature = "llm-llamacpp-vision")
        );
    }

    #[test]
    fn the_d1_decision_capability_is_not_reported_before_qualification() {
        // Listing it lets the registry serve decision artifacts to this build.
        assert!(!enabled().contains(&"llamacpp-lfm3-d1-text-v1"));
    }

    #[cfg(feature = "asr-whispercpp")]
    #[test]
    fn whisper_coreml_follows_the_encoder_bridge() {
        assert_eq!(
            enabled().contains(&"asr-whispercpp-coreml"),
            xybrid_whisper::COREML_ENCODER
        );
    }

    #[test]
    fn zzz_phonon_31m_follows_tts_zzz() {
        assert_eq!(
            enabled().contains(&"zzz-phonon-31m"),
            cfg!(feature = "tts-zzz") && zzz_available()
        );
    }

    #[test]
    fn zzz_phonon_small_follows_tts_zzz() {
        assert_eq!(
            enabled().contains(&"zzz-phonon-small"),
            cfg!(feature = "tts-zzz") && zzz_available()
        );
        // Both Phonon capabilities come from the same engine pin.
        assert_eq!(
            enabled().contains(&"zzz-phonon-small"),
            enabled().contains(&"zzz-phonon-31m")
        );
    }

    #[test]
    fn every_zzz_capability_is_listed_and_follows_tts_zzz() {
        for name in ["tts-zzz", "zzz-phonon-31m", "zzz-phonon-small"] {
            assert!(
                ALL_FEATURES
                    .iter()
                    .any(|(listed, on)| *listed == name && *on == cfg!(feature = "tts-zzz")),
                "{name}"
            );
        }
    }

    #[test]
    fn unavailable_zzz_is_not_advertised_but_other_backends_are_preserved() {
        let items = &[
            ("tts-zzz", true),
            ("zzz-phonon-31m", true),
            ("zzz-phonon-small", true),
            ("vision", true),
        ];
        assert_eq!(filter_enabled(items, false), vec!["vision"]);
        assert_eq!(
            filter_enabled(items, true),
            vec!["tts-zzz", "vision", "zzz-phonon-31m", "zzz-phonon-small"]
        );
        assert!(filter_enabled(
            &[
                ("tts-zzz", false),
                ("zzz-phonon-31m", false),
                ("zzz-phonon-small", false)
            ],
            true
        )
        .is_empty());
    }
}
