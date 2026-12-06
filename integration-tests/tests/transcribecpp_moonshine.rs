//! Batch transcription with a model that has no alignment and a fixed audio limit.
#![cfg(feature = "asr-transcribecpp")]

use std::error::Error;

use integration_tests::fixtures;
use xybrid_core::audio::samples_to_wav;
use xybrid_sdk::ir::{Envelope, EnvelopeKind};
use xybrid_sdk::ModelLoader;

#[test]
fn moonshine_returns_text_without_alignment_and_rejects_overlong_audio() {
    let Some(directory) = fixtures::model_for_test("moonshine-streaming-tiny") else {
        eprintln!(
            "Skipping Moonshine test. Run ./integration-tests/download.sh moonshine-streaming-tiny"
        );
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
    assert!(result
        .text()
        .unwrap()
        .to_lowercase()
        .contains("fellow americans"));
    assert!(result.transcript_timestamps().unwrap().is_none());

    // This model's offline limit is 81.9 s. A failing request must not
    // return the preceding transcription or a truncated success.
    let overlong = samples_to_wav(&vec![0.0; 84 * 16_000], 16_000);
    let error = model
        .run(&Envelope::new(EnvelopeKind::Audio(overlong)), None)
        .unwrap_err();
    let cause = error.source().expect("SDK retains the backend error");
    assert!(
        cause.to_string().contains("input audio too long"),
        "{cause}"
    );
}
