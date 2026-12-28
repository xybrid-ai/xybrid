//! Real constrained generation required before preparing a llama.cpp update release.
//!
//! Locally this skips without the FunctionGemma fixture. CI downloads it and
//! sets `XYBRID_REQUIRE_MODELS`, so missing weights fail instead of skipping.
//!
//! Greedy decoding under a grammar makes each output below deterministic, so
//! these tests also pin how a generation reports its end. llama.cpp's loop
//! stops on an end-of-generation token, on a stop sequence matched against the
//! last generated tokens, or when the budget runs out, and `finish_reason` is
//! `length` only in the last case.

#![cfg(feature = "llm-llamacpp")]

use std::path::{Path, PathBuf};

use integration_tests::fixtures;
use xybrid_core::{
    execution::{ModelMetadata, TemplateExecutor},
    ir::{Envelope, EnvelopeKind},
    runtime_adapter::{
        grammar::json_schema_str_to_gbnf,
        llama_cpp::LlamaCppBackend,
        llm::{GenerationOutput, LlmBackend},
        ChatMessage, GenerationConfig, LlmConfig, PartialToken, StreamingCallback,
    },
};

const MODEL_ID: &str = "functiongemma-270m-it";
const MODEL_FILE: &str = "functiongemma-270m-it-q8_0.gguf";

/// Under this grammar, greedy decoding of either prompt below writes exactly
/// two tokens, "The" then " rest". (Without the priming, FunctionGemma spells
/// the answer with other tokens, such as "T" "he" " rest".)
const THE_REST: &str = r#"root ::= "The rest""#;
const RAW_PROMPT: &str = "The rest\nThe rest\nThe rest\n";
const CHAT_PROMPT: &str = "Repeat after me: The rest";

/// The FunctionGemma fixture directory, or `None` to skip. Its metadata is
/// committed, so the weights are checked as well.
fn functiongemma_dir() -> Option<PathBuf> {
    let model_dir = fixtures::model_for_test(MODEL_ID)?;
    let model_file = model_dir.join(MODEL_FILE);
    if !model_file.is_file() {
        assert!(
            std::env::var_os(fixtures::REQUIRE_MODELS_ENV).is_none(),
            "required GGUF is missing: {}",
            model_file.display()
        );
        eprintln!("Skipping: FunctionGemma weights are not downloaded");
        return None;
    }
    Some(model_dir)
}

/// A freshly loaded backend, so no KV-cache prefix carries over from another
/// case. `reasoning` primes the `<think>` channel, as a thinking model's
/// metadata does.
fn functiongemma(model_dir: &Path, reasoning: bool) -> LlamaCppBackend {
    let model_file = model_dir.join(MODEL_FILE);
    let mut backend = LlamaCppBackend::new().expect("llama.cpp backend initializes");
    backend
        .load(
            &LlmConfig::new(model_file.to_str().expect("fixture path is UTF-8"))
                .with_context_length(512)
                .with_reasoning(reasoning),
        )
        .expect("FunctionGemma loads");
    backend
}

/// A streaming callback that records every chunk it receives.
fn collect_into(chunks: &mut Vec<PartialToken>) -> StreamingCallback<'_> {
    Box::new(move |chunk| {
        chunks.push(chunk);
        Ok(())
    })
}

/// Greedy decoding under `grammar`, within `max_tokens`, with `stops`.
fn constrained(grammar: &str, max_tokens: usize, stops: &[&str]) -> GenerationConfig {
    let mut config = GenerationConfig::greedy()
        .with_max_tokens(max_tokens)
        .with_grammar(grammar);
    config.stop_sequences = stops.iter().map(|stop| stop.to_string()).collect();
    config
}

#[test]
fn text_generation_obeys_grammar() {
    let Some(model_dir) = functiongemma_dir() else {
        return;
    };
    let metadata: ModelMetadata = serde_json::from_str(
        &std::fs::read_to_string(model_dir.join("model_metadata.json"))
            .expect("fixture metadata is readable"),
    )
    .expect("fixture metadata is valid");
    let mut executor =
        TemplateExecutor::with_base_path(model_dir.to_str().expect("fixture path is UTF-8"));
    let config = GenerationConfig::greedy()
        .with_max_tokens(16)
        .with_grammar("root ::= \"ready\"");
    let output = executor
        .execute(
            &metadata,
            &Envelope::new(EnvelopeKind::Text("Say ready.".to_string())),
            Some(&config),
        )
        .expect("constrained inference succeeds");
    match output.kind {
        EnvelopeKind::Text(text) => assert_eq!(text.trim(), "ready"),
        other => panic!("expected constrained text, got {other:?}"),
    }
}

/// `generate_raw` keeps its text as generated, so its finish reason has to be
/// the native loop's own. It used to report `length` for every case; matching
/// stops against the trimmed text instead got the empty, substring and
/// whitespace cases wrong.
#[test]
fn raw_generation_reports_how_the_native_loop_ended() {
    let Some(model_dir) = functiongemma_dir() else {
        return;
    };
    // (grammar, budget, stops, finish_reason, tokens generated)
    let cases: &[(&str, usize, &[&str], &str, usize)] = &[
        (THE_REST, 2, &[], "length", 2),
        // "" tokenizes to nothing, and the loop ignores such a stop.
        (THE_REST, 2, &[""], "length", 2),
        // "he" is text inside the "The" token, never a token suffix.
        (THE_REST, 2, &["he"], "length", 2),
        (THE_REST, 2, &["The"], "stop", 1),
        // The loop checks for a stop before the budget.
        (THE_REST, 2, &[" rest"], "stop", 2),
        // Trimming the text erases this stop; the token suffix keeps it.
        (r#"root ::= "\n""#, 1, &["\n"], "stop", 1),
        // The grammar is complete after "The", so the second token is an EOG.
        (r#"root ::= "The""#, 2, &[], "stop", 2),
    ];
    for &(grammar, max_tokens, stops, finish_reason, tokens) in cases {
        let output = functiongemma(&model_dir, false)
            .generate_raw(RAW_PROMPT, &constrained(grammar, max_tokens, stops))
            .expect("raw generation succeeds");
        let case = format!(
            "{grammar}, budget {max_tokens}, stops {stops:?}: {:?} in {} tokens",
            output.text, output.tokens_generated
        );
        assert_eq!(output.tokens_generated, tokens, "{case}");
        assert_eq!(output.finish_reason, finish_reason, "{case}");
    }
}

/// The chat and raw-streaming paths cut their text at a stop pattern, but an
/// empty stop is not one: it used to match at offset 0, erase the answer and
/// report `stop`, and a stream emitted nothing at all, not even its terminal
/// token. A partial stop trimmed off the end is not one either, because the
/// budget ran out before the output completed it.
#[test]
fn text_paths_ignore_empty_and_partial_stops() {
    let Some(model_dir) = functiongemma_dir() else {
        return;
    };
    let messages = [ChatMessage::user(CHAT_PROMPT)];
    for (stops, text) in [(&[""][..], "The rest"), (&[" rest."][..], "The")] {
        let config = constrained(THE_REST, 2, stops);
        let ended = |path: &str, output: &GenerationOutput| {
            assert_eq!(
                (output.text.as_str(), output.finish_reason.as_str()),
                (text, "length"),
                "{path}, stops {stops:?}"
            );
        };

        let output = functiongemma(&model_dir, false)
            .generate(&messages, &config)
            .expect("chat generation succeeds");
        ended("generate", &output);

        let mut chunks: Vec<PartialToken> = Vec::new();
        let output = functiongemma(&model_dir, false)
            .generate_streaming(&messages, &config, collect_into(&mut chunks))
            .expect("streaming chat generation succeeds");
        ended("generate_streaming", &output);
        let terminal = chunks
            .last()
            .expect("the stream ends with a terminal token");
        assert_eq!(terminal.finish_reason.as_deref(), Some("length"));
        assert_eq!(terminal.cumulative_text, text);

        let mut chunks: Vec<PartialToken> = Vec::new();
        let output = functiongemma(&model_dir, false)
            .generate_raw_streaming(RAW_PROMPT, &config, collect_into(&mut chunks))
            .expect("streaming raw generation succeeds");
        ended("generate_raw_streaming", &output);
        let terminal = chunks
            .last()
            .expect("the stream ends with a terminal token");
        assert_eq!(terminal.finish_reason.as_deref(), Some("length"));
        assert_eq!(terminal.cumulative_text, text);
    }
}

/// With the `<think>` channel primed, output starts inside the thought and the
/// stream filter suppresses all of it. When the budget ends the turn there, the
/// terminal token is the only chunk left, and it must still arrive carrying
/// `length`. Priming comes from the config, so FunctionGemma runs the path a
/// thinking model does; `reasoning_budget.rs` repeats this on qwen3-0.6b.
#[test]
fn a_fully_suppressed_stream_still_sends_its_terminal_token() {
    let Some(model_dir) = functiongemma_dir() else {
        return;
    };
    let mut chunks: Vec<PartialToken> = Vec::new();
    let output = functiongemma(&model_dir, true)
        .generate_streaming(
            &[ChatMessage::user("Think it over.")],
            &constrained(r#"root ::= "Let""#, 1, &[]),
            collect_into(&mut chunks),
        )
        .expect("streaming chat generation succeeds");

    assert_eq!(output.finish_reason, "length");
    assert_eq!(output.text, "");
    assert_eq!(output.reasoning_content.as_deref(), Some("Let"));
    assert_eq!(chunks.len(), 1, "only the terminal token: {chunks:?}");
    assert_eq!(chunks[0].token, "");
    assert_eq!(chunks[0].finish_reason.as_deref(), Some("length"));
}

/// A grammar-constrained chat answer that the model ends itself comes back
/// whole. The final cleanup used to trim its last `e` as the start of the
/// `end_of_turn>` marker, so "true" came back as "tru" after the stream had
/// shown "true".
#[test]
fn chat_answers_keep_a_final_e() {
    let Some(model_dir) = functiongemma_dir() else {
        return;
    };
    let messages = [ChatMessage::user("Is the sky blue? Answer true or false.")];
    let config = constrained(r#"root ::= "true""#, 4, &[]);

    let output = functiongemma(&model_dir, false)
        .generate(&messages, &config)
        .expect("chat generation succeeds");
    assert_eq!(
        (output.text.as_str(), output.finish_reason.as_str()),
        ("true", "stop")
    );

    let mut chunks: Vec<PartialToken> = Vec::new();
    let output = functiongemma(&model_dir, false)
        .generate_streaming(&messages, &config, collect_into(&mut chunks))
        .expect("streaming chat generation succeeds");
    let streamed: String = chunks.iter().map(|chunk| chunk.token.as_str()).collect();
    assert_eq!(streamed, "true");
    assert_eq!(output.text, "true");
    let terminal = chunks
        .last()
        .expect("the stream ends with a terminal token");
    assert_eq!(terminal.cumulative_text, "true");
}

/// An answer the model ends itself comes back whole, in the text and in the
/// stream, when its last letters could start one of the caller's stops: "It
/// needs a GPU" lost its "U" to the stop "User:". The other stop used to
/// panic, because the cleanup sliced it inside its "é".
#[test]
fn answers_keep_an_end_that_starts_like_a_stop() {
    let Some(model_dir) = functiongemma_dir() else {
        return;
    };
    let answer = "It needs a GPU";
    let messages = [ChatMessage::user("What does it need?")];
    let config = constrained(r#"root ::= "It needs a GPU""#, 16, &["Réponse:", "User:"]);
    let whole = |path: &str, output: &GenerationOutput| {
        assert_eq!(
            (output.text.as_str(), output.finish_reason.as_str()),
            (answer, "stop"),
            "{path}"
        );
    };
    let whole_stream = |path: &str, chunks: &[PartialToken]| {
        let streamed: String = chunks.iter().map(|chunk| chunk.token.as_str()).collect();
        assert_eq!(streamed, answer, "{path}");
        let terminal = chunks
            .last()
            .expect("the stream ends with a terminal token");
        assert_eq!(terminal.cumulative_text, answer, "{path}");
    };

    let output = functiongemma(&model_dir, false)
        .generate(&messages, &config)
        .expect("chat generation succeeds");
    whole("generate", &output);

    let mut chunks: Vec<PartialToken> = Vec::new();
    let output = functiongemma(&model_dir, false)
        .generate_streaming(&messages, &config, collect_into(&mut chunks))
        .expect("streaming chat generation succeeds");
    whole("generate_streaming", &output);
    whole_stream("generate_streaming", &chunks);

    let mut chunks: Vec<PartialToken> = Vec::new();
    let output = functiongemma(&model_dir, false)
        .generate_raw_streaming(RAW_PROMPT, &config, collect_into(&mut chunks))
        .expect("streaming raw generation succeeds");
    whole("generate_raw_streaming", &output);
    whole_stream("generate_raw_streaming", &chunks);
}

/// Wherever the budget cuts an answer short, the stream adds up to the text.
/// Both drop all of a stop it ends inside, and keep the start of a tag: "##"
/// came back as "#", and "<th" was not streamed.
#[test]
fn an_answer_cut_short_is_streamed_as_returned() {
    let Some(model_dir) = functiongemma_dir() else {
        return;
    };
    let backend = functiongemma(&model_dir, false);
    let messages = [ChatMessage::user("Say it.")];
    for (answer, stops, cut_short) in [
        ("Set ##", ["#x", "###"], "Set"),
        ("if x <th", ["User:", "STOP"], "if x <th"),
    ] {
        let grammar = format!(r#"root ::= "{answer}""#);
        for raw in [false, true] {
            // A token writes at least one character, and the last one ends the
            // turn.
            let outputs: Vec<GenerationOutput> = (1..=answer.len() + 1)
                .map(|max_tokens| {
                    let config = constrained(&grammar, max_tokens, &stops);
                    let mut chunks: Vec<PartialToken> = Vec::new();
                    let on_token = collect_into(&mut chunks);
                    let output = if raw {
                        backend.generate_raw_streaming(RAW_PROMPT, &config, on_token)
                    } else {
                        backend.generate_streaming(&messages, &config, on_token)
                    }
                    .expect("streaming generation succeeds");
                    let streamed: String =
                        chunks.iter().map(|chunk| chunk.token.as_str()).collect();
                    assert_eq!(
                        streamed.trim(),
                        output.text,
                        "{answer:?} within {max_tokens} tokens"
                    );
                    output
                })
                .collect();

            let last = outputs.last().expect("a budget of one token ran");
            assert_eq!(
                (last.text.as_str(), last.finish_reason.as_str()),
                (answer, "stop")
            );
            // The longest answer cut short lacks only the token that ends it.
            let longest = outputs
                .iter()
                .rfind(|output| output.finish_reason == "length")
                .expect("a budget of one token cuts the answer short");
            assert_eq!(longest.text, cut_short);
        }
    }
}

/// A grammar converted from a JSON Schema leaves room for the whitespace the
/// model writes. FunctionGemma writes `"day": "Friday"` as `":` then ` "`; when
/// the converter allowed no whitespace at all, that token was banned, greedy
/// decoding picked tokens the model gave almost no probability, and the values
/// filled with junk such as `{"day":": ","task":": "}`, or with special-token
/// text like `<escape>`.
#[test]
fn json_schema_grammar_extracts_fields() {
    let Some(model_dir) = functiongemma_dir() else {
        return;
    };
    let grammar = json_schema_str_to_gbnf(
        r#"{"type":"object","properties":{"task":{"type":"string"},"day":{"type":"string"}}}"#,
    )
    .expect("schema converts");
    let messages = [
        ChatMessage::system(
            r#"Extract the task and the day from the note. Reply with JSON: {"task": string, "day": string}."#,
        ),
        ChatMessage::user("Dentist appointment on Friday"),
    ];

    let output = functiongemma(&model_dir, false)
        .generate(&messages, &constrained(&grammar, 64, &[]))
        .expect("constrained chat generation succeeds");

    assert_eq!(output.finish_reason, "stop", "{:?}", output.text);
    assert!(
        !output.text.contains('<'),
        "special-token text: {:?}",
        output.text
    );
    let fields: serde_json::Value =
        serde_json::from_str(&output.text).expect("the grammar admits only JSON");
    assert_eq!(fields["day"], "Friday", "{}", output.text);
    let task = fields["task"].as_str().expect("task is a string");
    assert!(task.to_lowercase().contains("dentist"), "{}", output.text);
}
