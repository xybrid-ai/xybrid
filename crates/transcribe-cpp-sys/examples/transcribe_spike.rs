//! Spike driver: run transcribe.cpp through `xybrid-transcribe-sys` and print
//! the result in the same format as upstream's `transcribe-cli`, so the two
//! outputs can be diffed line for line.
//!
//! ```text
//! cargo run -p xybrid-transcribe-sys --features bindings --release \
//!     --example transcribe_spike -- <model.gguf> <audio.wav> [cpu|metal|auto] [stream_chunk_ms]
//! ```
//!
//! With `stream_chunk_ms`, the audio is fed through the streaming API in
//! slices of that length (the model must advertise streaming), exactly as the
//! CLI's `--stream-chunk-ms` does.

use std::ffi::{CStr, CString};
use std::os::raw::c_char;
use std::ptr;
use std::time::Instant;

use xybrid_transcribe_sys::bindings::*;

fn cstr(p: *const c_char) -> String {
    if p.is_null() {
        return String::new();
    }
    // SAFETY: the library returns NUL-terminated strings that stay valid
    // until the next run/feed on the session; each is copied immediately.
    unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
}

fn status_string(st: transcribe_status) -> String {
    // SAFETY: returns a static string for any status value.
    cstr(unsafe { transcribe_status_string(st.0 as i32) })
}

fn check(what: &str, st: transcribe_status) {
    if st != transcribe_status::TRANSCRIBE_OK {
        eprintln!("error: {what}: {}", status_string(st));
        std::process::exit(1);
    }
}

fn load_wav_16k_mono(path: &str) -> Vec<f32> {
    let mut reader = hound::WavReader::open(path).expect("open wav");
    let spec = reader.spec();
    assert_eq!(spec.sample_rate, 16_000, "audio must be 16 kHz");
    let channels = spec.channels as usize;
    let interleaved: Vec<f32> = match spec.sample_format {
        // dr_wav's s16 -> f32 is x * (1 / 32768); dividing by a power of two
        // is exact, so this matches the CLI bit for bit.
        hound::SampleFormat::Int => {
            assert_eq!(spec.bits_per_sample, 16, "integer audio must be 16-bit PCM");
            reader
                .samples::<i16>()
                .map(|s| f32::from(s.expect("sample")) / 32768.0)
                .collect()
        }
        hound::SampleFormat::Float => reader
            .samples::<f32>()
            .map(|s| s.expect("sample"))
            .collect(),
    };
    if channels <= 1 {
        return interleaved;
    }
    interleaved
        .chunks(channels)
        .map(|frame| frame.iter().sum::<f32>() / channels as f32)
        .collect()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!(
            "usage: {} model.gguf audio.wav [cpu|metal|auto] [stream_chunk_ms]",
            args[0]
        );
        std::process::exit(2);
    }
    let model_path = CString::new(args[1].as_str()).expect("path");
    let backend = match args.get(3).map(String::as_str).unwrap_or("auto") {
        "cpu" => transcribe_backend_request::TRANSCRIBE_BACKEND_CPU,
        "metal" => transcribe_backend_request::TRANSCRIBE_BACKEND_METAL,
        _ => transcribe_backend_request::TRANSCRIBE_BACKEND_AUTO,
    };
    let stream_chunk_ms: i32 = args.get(4).map(|s| s.parse().expect("ms")).unwrap_or(0);
    let pcm = load_wav_16k_mono(&args[2]);
    let sample_count = i32::try_from(pcm.len()).expect("audio exceeds the native sample limit");

    // SAFETY (whole block): every call follows transcribe.h's contract —
    // params structs are initialised by their _init function, handles come
    // from the library and are freed exactly once, PCM outlives each call.
    unsafe {
        eprintln!("transcribe.cpp {}", cstr(transcribe_version()));

        let mut lp: transcribe_model_load_params = std::mem::zeroed();
        transcribe_model_load_params_init(&mut lp);
        lp.backend = backend;
        let mut model: *mut transcribe_model = ptr::null_mut();
        let t_load = Instant::now();
        check(
            "transcribe_model_load_file",
            transcribe_model_load_file(model_path.as_ptr(), &lp, &mut model),
        );
        eprintln!(
            "load: {:.1} ms backend={} arch={}",
            t_load.elapsed().as_secs_f64() * 1e3,
            cstr(transcribe_model_backend(model)),
            cstr(transcribe_model_arch_string(model))
        );

        let mut session: *mut transcribe_session = ptr::null_mut();
        check(
            "transcribe_session_init",
            transcribe_session_init(model, ptr::null(), &mut session),
        );

        let mut rp: transcribe_run_params = std::mem::zeroed();
        transcribe_run_params_init(&mut rp);

        let t_run = Instant::now();
        let run_st;
        if stream_chunk_ms > 0 {
            let requested_samples = i64::from(stream_chunk_ms) * 16;
            let chunk = usize::try_from(requested_samples.min(i64::from(sample_count.max(1))))
                .expect("stream chunk fits in the PCM buffer");
            println!("stream: chunk={stream_chunk_ms} ms ({chunk} samples)");
            let mut sp: transcribe_stream_params = std::mem::zeroed();
            transcribe_stream_params_init(&mut sp);
            check(
                "transcribe_stream_begin",
                transcribe_stream_begin(session, &rp, &sp),
            );
            let mut st = transcribe_status::TRANSCRIBE_OK;
            for (n, slice) in pcm.chunks(chunk).enumerate() {
                let mut upd: transcribe_stream_update = std::mem::zeroed();
                transcribe_stream_update_init(&mut upd);
                st = transcribe_stream_feed(session, slice.as_ptr(), slice.len() as i32, &mut upd);
                if st != transcribe_status::TRANSCRIBE_OK {
                    eprintln!("stream_feed[{n}]: {}", status_string(st));
                    break;
                }
                print!(
                    "  feed[{n:2}]: input={} ms buffered={} ms",
                    upd.input_received_ms, upd.buffered_ms
                );
                if upd.result_changed {
                    print!("  partial=\"{}\"", cstr(transcribe_full_text(session)));
                }
                println!();
            }
            if st == transcribe_status::TRANSCRIBE_OK {
                let mut fin: transcribe_stream_update = std::mem::zeroed();
                transcribe_stream_update_init(&mut fin);
                st = transcribe_stream_finalize(session, &mut fin);
                println!(
                    "  finalize: status={} revision={} input={} ms committed={} ms",
                    status_string(st),
                    fin.revision,
                    fin.input_received_ms,
                    fin.audio_committed_ms
                );
            }
            run_st = st;
        } else {
            run_st = transcribe_run(session, pcm.as_ptr(), sample_count, &rp);
        }
        let run_ms = t_run.elapsed().as_secs_f64() * 1e3;

        println!("run: {}", status_string(run_st));
        // Same rule as the CLI: OK, truncated, repeating and aborted runs keep
        // a (partial) result; any other status has none to print.
        let result_present = run_st == transcribe_status::TRANSCRIBE_OK
            || run_st == transcribe_status::TRANSCRIBE_ERR_OUTPUT_TRUNCATED
            || run_st == transcribe_status::TRANSCRIBE_ERR_OUTPUT_REPETITION
            || run_st == transcribe_status::TRANSCRIBE_ERR_ABORTED;
        if !result_present {
            transcribe_session_free(session);
            transcribe_model_free(model);
            return;
        }
        let text = cstr(transcribe_full_text(session));
        println!(
            "text: {}",
            if text.is_empty() {
                "(empty)"
            } else {
                text.as_str()
            }
        );

        let kind = transcribe_returned_timestamp_kind(session);
        let n_seg = transcribe_n_segments(session);
        let has_spk = transcribe_n_speaker_segments(session) > 0;
        let none = transcribe_timestamp_kind::TRANSCRIBE_TIMESTAMPS_NONE;
        if n_seg > 0 && (kind != none || has_spk) {
            println!("segments: {n_seg}");
            for i in 0..n_seg {
                let mut seg: transcribe_segment = std::mem::zeroed();
                transcribe_segment_init(&mut seg);
                let _ = transcribe_get_segment(session, i, &mut seg);
                let spk = if seg.speaker_id > 0 {
                    format!("S{}: ", seg.speaker_id)
                } else {
                    String::new()
                };
                if kind != none {
                    println!(
                        "  [{:7.2} -> {:7.2}] {spk}{}",
                        seg.t0_ms as f64 / 1000.0,
                        seg.t1_ms as f64 / 1000.0,
                        cstr(seg.text)
                    );
                } else {
                    println!("  {spk}{}", cstr(seg.text));
                }
            }
        }
        let word = transcribe_timestamp_kind::TRANSCRIBE_TIMESTAMPS_WORD;
        let token = transcribe_timestamp_kind::TRANSCRIBE_TIMESTAMPS_TOKEN;
        if kind == word || kind == token {
            let n = transcribe_n_words(session);
            println!("words: {n}");
            for i in 0..n {
                let mut w: transcribe_word = std::mem::zeroed();
                transcribe_word_init(&mut w);
                let _ = transcribe_get_word(session, i, &mut w);
                println!(
                    "  [{:7.2} -> {:7.2}] {}",
                    w.t0_ms as f64 / 1000.0,
                    w.t1_ms as f64 / 1000.0,
                    cstr(w.text)
                );
            }
        }
        if kind == token {
            let n = transcribe_n_tokens(session);
            println!("tokens: {n}");
            for i in 0..n {
                let mut t: transcribe_token = std::mem::zeroed();
                transcribe_token_init(&mut t);
                let _ = transcribe_get_token(session, i, &mut t);
                println!(
                    "  [{:7.2} -> {:7.2}] p={:.3} {}",
                    t.t0_ms as f64 / 1000.0,
                    t.t1_ms as f64 / 1000.0,
                    t.p,
                    cstr(t.text)
                );
            }
        }
        let audio_s = pcm.len() as f64 / 16_000.0;
        eprintln!(
            "spike: run {run_ms:.1} ms for {audio_s:.1} s audio ({:.0}x realtime)",
            audio_s * 1e3 / run_ms
        );

        transcribe_session_free(session);
        transcribe_model_free(model);
    }
}
