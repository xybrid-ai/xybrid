//! Public SDK regression for a complete audio file, using the pinned Parakeet model.
#![cfg(feature = "asr-transcribecpp")]

use integration_tests::fixtures;
use xybrid_sdk::ir::{Envelope, EnvelopeKind};
use xybrid_sdk::{ModelLoader, TimestampGranularity, TranscriptSpan};

const MODEL: &str = "parakeet-tdt-ctc-110m";
const JFK: &str =
    "and so my fellow americans ask not what your country can do for you ask what you can do for your country";

fn normalize(text: &str) -> String {
    text.split_whitespace()
        .map(|word| {
            word.trim_matches(|c: char| c.is_ascii_punctuation())
                .to_lowercase()
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn assert_spans_in_clip(spans: &[TranscriptSpan]) {
    assert!(!spans.is_empty());
    let mut last_end = 0;
    for span in spans {
        assert!(!span.text.is_empty(), "{span:?}");
        assert!(last_end <= span.start_ms, "{span:?} follows {last_end} ms");
        assert!(span.start_ms < span.end_ms, "{span:?}");
        assert!(
            span.end_ms <= 11_000,
            "{span:?} exceeds the 11-second JFK clip"
        );
        last_end = span.end_ms;
    }
}

#[test]
fn parakeet_returns_text_and_timestamps_for_jfk() {
    let Some(directory) = fixtures::model_for_test(MODEL) else {
        eprintln!("Skipping Parakeet test. Run ./integration-tests/download.sh {MODEL}");
        return;
    };
    let model = ModelLoader::from_directory(directory)
        .unwrap()
        .load()
        .unwrap();
    let wav = std::fs::read(fixtures::input_dir().join("jfk.wav")).unwrap();
    let result = model
        .run(&Envelope::new(EnvelopeKind::Audio(wav)), None)
        .unwrap();
    assert_eq!(normalize(result.text().unwrap()), JFK);
    let timestamps = result
        .transcript_timestamps()
        .expect("read Parakeet alignment")
        .expect("Parakeet supplies timestamps");
    assert_eq!(timestamps.granularity, TimestampGranularity::Token);
    assert_spans_in_clip(&timestamps.segments);
    assert_spans_in_clip(&timestamps.words);
    assert_spans_in_clip(&timestamps.tokens);
    let words: Vec<_> = timestamps
        .words
        .iter()
        .map(|word| word.text.as_str())
        .collect();
    assert_eq!(normalize(&words.join(" ")), JFK);
    // The first “country” starts near 6.1 s in this recording. Check a word
    // inside the clip so a list of uniformly spaced or rescaled times fails.
    let country = &timestamps.words[9];
    assert!((5_700..=6_400).contains(&country.start_ms), "{country:?}");
    assert!((10_400..=11_000).contains(&timestamps.words.last().unwrap().end_ms));
}
