//! Spike: whisper.cpp and transcribe.cpp in ONE process on ONE ggml.
//!
//! Links `xybrid-whisper-sys` and `xybrid-transcribe-sys`, both compiled
//! against `xybrid-llama-sys`'s ggml, and transcribes the same audio with each.
//! If two ggml copies were linked, this would fail to link (duplicate symbols)
//! or crash at backend registration.
//!
//! ```text
//! cargo run -p xybrid-transcribe-sys --features coexist --release \
//!     --example coexist -- <whisper.bin> <transcribe.gguf> <audio.wav> [cpu|gpu]
//! ```

use std::ffi::{CStr, CString};
use std::ptr;
use std::time::Instant;

use xybrid_transcribe_sys::bindings as tc;
use xybrid_whisper_sys::bindings as wh;

fn load_wav_16k_mono(path: &str) -> Vec<f32> {
    let mut reader = hound::WavReader::open(path).expect("open wav");
    assert_eq!(reader.spec().sample_rate, 16_000, "audio must be 16 kHz");
    assert_eq!(reader.spec().channels, 1, "audio must be mono");
    assert!(
        reader.spec().sample_format == hound::SampleFormat::Int
            && reader.spec().bits_per_sample == 16,
        "audio must be 16-bit PCM"
    );
    reader
        .samples::<i16>()
        .map(|s| f32::from(s.expect("sample")) / 32768.0)
        .collect()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        eprintln!(
            "usage: {} whisper.bin transcribe.gguf audio.wav [cpu|gpu]",
            args[0]
        );
        std::process::exit(2);
    }
    let gpu = args.get(4).map(String::as_str) == Some("gpu");
    let pcm = load_wav_16k_mono(&args[3]);
    let sample_count = i32::try_from(pcm.len()).expect("audio exceeds the native sample limit");
    let audio_s = pcm.len() as f64 / 16_000.0;

    // SAFETY (whole block): both C APIs are used per their headers; every
    // handle is freed once and the PCM buffer outlives each call.
    unsafe {
        // --- whisper.cpp ------------------------------------------------
        let wpath = CString::new(args[1].as_str()).expect("path");
        let mut cparams = wh::whisper_context_default_params();
        cparams.use_gpu = gpu;
        let wctx = wh::whisper_init_from_file_with_params(wpath.as_ptr(), cparams);
        assert!(!wctx.is_null(), "whisper model failed to load");
        let mut wp =
            wh::whisper_full_default_params(wh::whisper_sampling_strategy_WHISPER_SAMPLING_GREEDY);
        wp.print_progress = false;
        wp.print_realtime = false;
        wp.print_timestamps = false;
        let t = Instant::now();
        let rc = wh::whisper_full(wctx, wp, pcm.as_ptr(), sample_count);
        let whisper_ms = t.elapsed().as_secs_f64() * 1e3;
        assert_eq!(rc, 0, "whisper_full failed");
        let mut wtext = String::new();
        for i in 0..wh::whisper_full_n_segments(wctx) {
            let seg = CStr::from_ptr(wh::whisper_full_get_segment_text(wctx, i));
            wtext.push_str(&seg.to_string_lossy());
        }

        // --- transcribe.cpp (same process, same ggml) -------------------
        let tpath = CString::new(args[2].as_str()).expect("path");
        let mut lp: tc::transcribe_model_load_params = std::mem::zeroed();
        tc::transcribe_model_load_params_init(&mut lp);
        lp.backend = if gpu {
            tc::transcribe_backend_request::TRANSCRIBE_BACKEND_AUTO
        } else {
            tc::transcribe_backend_request::TRANSCRIBE_BACKEND_CPU
        };
        let mut model: *mut tc::transcribe_model = ptr::null_mut();
        let st = tc::transcribe_model_load_file(tpath.as_ptr(), &lp, &mut model);
        assert_eq!(
            st,
            tc::transcribe_status::TRANSCRIBE_OK,
            "transcribe load failed"
        );
        let mut session: *mut tc::transcribe_session = ptr::null_mut();
        let st = tc::transcribe_session_init(model, ptr::null(), &mut session);
        assert_eq!(
            st,
            tc::transcribe_status::TRANSCRIBE_OK,
            "session init failed"
        );
        let t = Instant::now();
        let st = tc::transcribe_run(session, pcm.as_ptr(), sample_count, ptr::null());
        let tc_ms = t.elapsed().as_secs_f64() * 1e3;
        assert_eq!(
            st,
            tc::transcribe_status::TRANSCRIBE_OK,
            "transcribe_run failed"
        );
        let ttext = CStr::from_ptr(tc::transcribe_full_text(session))
            .to_string_lossy()
            .into_owned();

        // --- whisper again, after transcribe touched the shared ggml ------
        let rc = wh::whisper_full(wctx, wp, pcm.as_ptr(), sample_count);
        assert_eq!(rc, 0, "second whisper_full failed");
        let mut wtext2 = String::new();
        for i in 0..wh::whisper_full_n_segments(wctx) {
            let seg = CStr::from_ptr(wh::whisper_full_get_segment_text(wctx, i));
            wtext2.push_str(&seg.to_string_lossy());
        }

        println!(
            "whisper     ({:>7.1} ms, {:>4.0}x): {}",
            whisper_ms,
            audio_s * 1e3 / whisper_ms,
            wtext.trim()
        );
        println!(
            "transcribe  ({:>7.1} ms, {:>4.0}x) [{}]: {}",
            tc_ms,
            audio_s * 1e3 / tc_ms,
            CStr::from_ptr(tc::transcribe_model_backend(model)).to_string_lossy(),
            ttext.trim()
        );
        println!("whisper re-run identical: {}", wtext == wtext2);

        tc::transcribe_session_free(session);
        tc::transcribe_model_free(model);
        wh::whisper_free(wctx);
    }
}
