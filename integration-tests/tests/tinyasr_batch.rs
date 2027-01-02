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

/// The clip played `times` times without a pause.
fn repeated(name: &str, times: usize) -> Envelope {
    let wav = std::fs::read(fixtures::input_dir().join(name)).unwrap();
    // The fixtures are plain PCM files that end with their samples, which
    // follow the "data" tag and its length.
    let samples = wav.windows(4).position(|tag| tag == b"data").unwrap() + 8;
    let mut long = wav[..samples].to_vec();
    long.extend(wav[samples..].repeat(times));
    let (riff_len, data_len) = (long.len() - 8, long.len() - samples);
    long[4..8].copy_from_slice(&u32::try_from(riff_len).unwrap().to_le_bytes());
    long[samples - 4..samples].copy_from_slice(&u32::try_from(data_len).unwrap().to_le_bytes());
    Envelope::new(EnvelopeKind::Audio(long))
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

/// The JFK clip's length.
const JFK_MS: i64 = 11_000;

fn assert_spans_in_clip(spans: &[TranscriptSpan], clip_ms: i64) {
    assert!(!spans.is_empty());
    let mut last_end = 0;
    for span in spans {
        assert!(!span.text.is_empty(), "{span:?}");
        assert!(last_end <= span.start_ms, "{span:?} follows {last_end} ms");
        assert!(span.start_ms < span.end_ms, "{span:?}");
        assert!(
            span.end_ms <= clip_ms,
            "{span:?} exceeds the {clip_ms} ms recording"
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
        assert_spans_in_clip(&timestamps.segments, JFK_MS);
        assert_spans_in_clip(&timestamps.words, JFK_MS);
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
fn a_recording_longer_than_one_push_keeps_every_sentence_in_order() {
    let Some(model) = load() else { return };
    // The runtime gives the engine 30 s of audio at a time, so these 44 s take
    // two pushes, and the second is a partial one.
    const TIMES: usize = 4;

    let result = model.run(&repeated("jfk.wav", TIMES), None).unwrap();
    let text = normalize(result.text().unwrap());
    assert_eq!(
        text.matches("ask not what your country can do for you")
            .count(),
        TIMES,
        "{text}"
    );
    let timestamps = result
        .transcript_timestamps()
        .expect("read TinyASR alignment")
        .expect("TinyASR times every word");
    let recording_ms = JFK_MS * TIMES as i64;
    assert_spans_in_clip(&timestamps.segments, recording_ms);
    assert_spans_in_clip(&timestamps.words, recording_ms);
    // The last words come from the fourth clip, past the second push's start.
    let last_end = timestamps.words.last().unwrap().end_ms;
    assert!(recording_ms - JFK_MS < last_end, "ends at {last_end} ms");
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
