//! Public SDK regression for complete recordings, using the pinned TinyASR pack.
#![cfg(feature = "asr-tinyasr")]

use integration_tests::fixtures;
use xybrid_sdk::ir::{Envelope, EnvelopeKind};
use xybrid_sdk::{ModelLoader, TimestampGranularity, TranscriptSpan, XybridModel};

const MODEL: &str = "tinyasr-en-ru-uk";
const JFK: &str =
    "and so my fellow americans ask not what your country can do for you ask what you can do for your country";

fn load() -> Option<XybridModel> {
    let Some(directory) = fixtures::model_for_test(MODEL) else {
        eprintln!("Skipping TinyASR test. Run ./integration-tests/download.sh {MODEL}");
        return None;
    };
    Some(
        ModelLoader::from_directory(directory)
            .unwrap()
            .load()
            .unwrap(),
    )
}

fn clip(name: &str) -> Envelope {
    let wav = std::fs::read(fixtures::input_dir().join(name)).unwrap();
    Envelope::new(EnvelopeKind::Audio(wav))
}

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
fn returns_text_and_word_timestamps_for_jfk() {
    let Some(model) = load() else { return };
    // Silence, with no language named, runs in the bundle's default.
    model.warmup().unwrap();

    // The second run reuses the loaded weights and must not differ.
    for _ in 0..2 {
        let result = model.run(&clip("jfk.wav"), None).unwrap();
        assert_eq!(normalize(result.text().unwrap()), JFK);
        let timestamps = result
            .transcript_timestamps()
            .expect("read TinyASR alignment")
            .expect("TinyASR times every word");
        assert_eq!(timestamps.granularity, TimestampGranularity::Word);
        assert_spans_in_clip(&timestamps.segments);
        assert_spans_in_clip(&timestamps.words);
        assert!(timestamps.tokens.is_empty());
        let words: Vec<_> = timestamps
            .words
            .iter()
            .map(|word| word.text.as_str())
            .collect();
        assert_eq!(normalize(&words.join(" ")), JFK);
        // The first "country" starts near 6.1 s in this recording. Check a word
        // inside the clip so a list of uniformly spaced or rescaled times fails.
        let country = &timestamps.words[9];
        assert!((5_700..=6_400).contains(&country.start_ms), "{country:?}");
        assert!((10_200..=11_000).contains(&timestamps.words.last().unwrap().end_ms));
    }
}

#[test]
fn a_request_picks_its_language_and_an_unknown_one_lists_the_choices() {
    let Some(model) = load() else { return };
    let in_language = |code: &str| {
        let mut input = clip("question.wav");
        input.metadata.insert("language".into(), code.into());
        model.run(&input, None)
    };

    let english = in_language("en").unwrap();
    assert_eq!(
        normalize(english.text().unwrap()),
        "what is the capital of france"
    );
    in_language("ru").expect("the pack also has Russian");

    // The bundle's default is English, so this can fail only if the request's
    // language reached the engine.
    let error = in_language("fr").unwrap_err();
    let mut cause: &dyn std::error::Error = &error;
    while let Some(source) = cause.source() {
        cause = source;
    }
    let cause = cause.to_string();
    assert!(cause.contains("en, ru, uk"), "{cause}");
}
