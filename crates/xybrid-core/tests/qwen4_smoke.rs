//! Qwen4 smoke tests on real weights.
//!
//! Run these tests with `--ignored` and local weights. Each test fails if
//! its required variable is unset. The text tests need `XYBRID_QWEN4_GGUF`,
//! a Qwen4-35B-A3B GGUF. The image test needs `XYBRID_QWEN4_VL_DIR`,
//! a local `VisionLanguage` bundle with `model_metadata.json`, the GGUF and
//! its matching vision projector.
//! The smallest published quantization is 23 GB, so the model is not an
//! `integration-tests` fixture: `download.sh --all` does not fetch it and
//! `XYBRID_REQUIRE_MODELS` does not ask for it.
//!
//! ```text
//! XYBRID_QWEN4_GGUF=/models/Qwen4-35B-A3B-Q4_K_M.gguf \
//!   cargo test -p xybrid-core --features llm-llamacpp \
//!   --test qwen4_smoke -- --ignored --nocapture
//! XYBRID_QWEN4_VL_DIR=/models/qwen4-35b-a3b-vl \
//!   cargo test -p xybrid-core --features llm-llamacpp-vision \
//!   --test qwen4_smoke qwen4_vision -- --ignored --nocapture
//! ```

#![cfg(feature = "llm-llamacpp")]

use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, PoisonError};
use xybrid_core::{
    conversation::ConversationContext,
    execution::{ModelMetadata, TemplateExecutor},
    gateway::{Tool, ToolCall},
    ir::{Envelope, EnvelopeKind, MessageRole, ToolCallResult},
    runtime_adapter::{tool_call::parse_tool_calls, GenerationConfig, PartialToken},
};

/// Names the GGUF these tests run.
const ENV_GGUF: &str = "XYBRID_QWEN4_GGUF";

/// One model in memory at a time: each test loads tens of gigabytes.
static ONE_MODEL_AT_A_TIME: Mutex<()> = Mutex::new(());

/// A loaded-model slot and the GGUF to load into it. Panics when [`ENV_GGUF`]
/// is unset: a test asked for by name must not pass without its weights.
fn qwen4_gguf() -> (MutexGuard<'static, ()>, PathBuf) {
    let path = std::env::var_os(ENV_GGUF)
        .map(PathBuf::from)
        .unwrap_or_else(|| panic!("set {ENV_GGUF} to a Qwen4-35B-A3B GGUF to run this test"));
    assert!(
        path.is_file(),
        "{ENV_GGUF} does not name a file: {}",
        path.display()
    );
    let slot = ONE_MODEL_AT_A_TIME
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    (slot, path)
}

/// Metadata for the GGUF, as a registry entry would carry it. `reasoning` is
/// the thinking switch; `effort` the optional `reasoning_effort`.
fn metadata(gguf: &Path, reasoning: bool, effort: Option<&str>) -> ModelMetadata {
    let file = gguf
        .file_name()
        .and_then(|name| name.to_str())
        .expect("the GGUF has a UTF-8 file name");
    let mut metadata: ModelMetadata = serde_json::from_value(serde_json::json!({
        "model_id": "qwen4-35b-a3b",
        "version": "1.0",
        "execution_template": {"type": "Gguf", "model_file": file, "context_length": 8192},
        "preprocessing": [],
        "postprocessing": [],
        "files": [file],
        "metadata": {
            "task": "text-generation",
            "architecture": "qwen4exp",
            "backend": "llamacpp",
            "tool_calling": true,
            "reasoning": reasoning
        }
    }))
    .expect("the smoke metadata deserializes");
    if let Some(effort) = effort {
        metadata.metadata.insert(
            "reasoning_effort".to_string(),
            serde_json::Value::String(effort.to_string()),
        );
    }
    metadata
}

fn executor(gguf: &Path) -> TemplateExecutor {
    let directory = gguf.parent().expect("the GGUF has a parent directory");
    TemplateExecutor::with_base_path(directory.to_str().expect("UTF-8 model directory"))
}

fn text(output: &Envelope) -> &str {
    match &output.kind {
        EnvelopeKind::Text(text) => text,
        other => panic!("expected text output, got {other:?}"),
    }
}

fn tool_calls(output: &Envelope) -> Vec<ToolCall> {
    output
        .metadata
        .get(Envelope::TOOL_CALLS_METADATA_KEY)
        .map(|raw| serde_json::from_str(raw).expect("tool_calls metadata is a ToolCall array"))
        .unwrap_or_default()
}

fn reasoning(output: &Envelope) -> &str {
    output
        .metadata
        .get("reasoning_content")
        .map(String::as_str)
        .unwrap_or_default()
}

fn weather_tool() -> Tool {
    Tool::function(
        "get_weather",
        "Get the current weather for a city",
        serde_json::json!({
            "type": "object",
            "properties": {"city": {"type": "string", "description": "City name"}},
            "required": ["city"]
        }),
    )
}

fn question(text: &str) -> Envelope {
    Envelope::new(EnvelopeKind::Text(text.to_string()))
}

/// A conversation with a system prompt and one earlier exchange in which the
/// user says where they live.
fn conversation() -> ConversationContext {
    let turn =
        |text: &str, role| Envelope::new(EnvelopeKind::Text(text.to_string())).with_role(role);
    let mut context = ConversationContext::new()
        .with_system(turn("You are a helpful assistant.", MessageRole::System));
    context.push(turn(
        "My name is Sam and I live in Lyon.",
        MessageRole::User,
    ));
    context.push(turn("Nice to meet you, Sam.", MessageRole::Assistant));
    context
}

/// Streams one turn. Returns what the callback saw and the final envelope.
fn stream(
    executor: &mut TemplateExecutor,
    metadata: &ModelMetadata,
    input: &Envelope,
    context: Option<&ConversationContext>,
    config: &GenerationConfig,
) -> (Vec<PartialToken>, Envelope) {
    let mut tokens: Vec<PartialToken> = Vec::new();
    let on_token = Box::new(|token| {
        tokens.push(token);
        Ok(())
    });
    let output = match context {
        Some(context) => executor.execute_streaming_with_context(
            metadata,
            input,
            context,
            on_token,
            Some(config),
        ),
        None => executor.execute_streaming(metadata, input, on_token, Some(config)),
    }
    .expect("streamed Qwen4 turn succeeds");
    (tokens, output)
}

fn streamed_text(tokens: &[PartialToken]) -> String {
    tokens.iter().map(|token| token.token.as_str()).collect()
}

/// The result a weather call gets back.
fn weather_result(call: &ToolCall, temperature_c: i64, condition: &str) -> ToolCallResult {
    ToolCallResult {
        call_id: call.id.clone(),
        name: call.function.name.clone(),
        content: serde_json::json!({"temperature_c": temperature_c, "condition": condition}),
    }
}

fn arguments(call: &ToolCall) -> serde_json::Value {
    serde_json::from_str(&call.function.arguments).expect("call arguments are JSON")
}

/// One call of `function` for `city`, in the notation Qwen4 writes.
fn city_call(function: &str, city: &str) -> String {
    format!(
        "<tool_call>\n<function={function}>\n<parameter=city>\n{city}\n</parameter>\n</function>\n</tool_call>"
    )
}

/// The number `answer` gives `label`: the first one after it, on the first
/// line that names it and has one.
fn number_after(answer: &str, label: &str) -> Option<i64> {
    answer.lines().find_map(|line| {
        let after = &line[line.find(label)? + label.len()..];
        after
            .split(|ch: char| !ch.is_ascii_digit())
            .find(|digits| !digits.is_empty())?
            .parse()
            .ok()
    })
}

/// With thinking off the template tells the model so and closes the think
/// channel. Without that state the model reasons anyway, with no opener.
#[test]
#[ignore = "requires XYBRID_QWEN4_GGUF"]
fn qwen4_answers_directly_with_thinking_off() {
    let (_slot, gguf) = qwen4_gguf();
    let metadata = metadata(&gguf, false, None);
    let mut executor = executor(&gguf);
    let config = GenerationConfig::greedy().with_max_tokens(256);

    let output = executor
        .execute(
            &metadata,
            &question("A farmer has 17 sheep. All but 9 run away. How many are left? Reply with just the number."),
            Some(&config),
        )
        .expect("Qwen4 generation succeeds");
    let answer = text(&output);
    eprintln!(
        "thinking off: {answer:?} ({:?} tokens)\nreasoning: {} bytes",
        output.metadata.get("tokens_generated"),
        reasoning(&output).len()
    );

    assert!(answer.contains('9'), "{answer:?}");
    assert!(!answer.contains("think>"), "{answer:?}");
    assert!(
        reasoning(&output).trim().is_empty(),
        "thinking is off, yet the turn has reasoning: {} bytes",
        reasoning(&output).len()
    );
    let tokens: usize = output.metadata["tokens_generated"].parse().unwrap();
    assert!(
        tokens < 16,
        "a direct answer, not a reasoning run: {tokens} tokens"
    );
}

/// A thinking-off turn in a conversation streams one answer: no think tag and
/// no reasoning reach the stream.
#[test]
#[ignore = "requires XYBRID_QWEN4_GGUF"]
fn qwen4_streams_one_answer_in_a_conversation_with_thinking_off() {
    let (_slot, gguf) = qwen4_gguf();
    let metadata = metadata(&gguf, false, None);
    let mut executor = executor(&gguf);
    let config = GenerationConfig::greedy().with_max_tokens(256);

    let (tokens, output) = stream(
        &mut executor,
        &metadata,
        &question("Which city do I live in? Answer with the city name only."),
        Some(&conversation()),
        &config,
    );
    let streamed = streamed_text(&tokens);
    eprintln!(
        "streamed: {streamed:?}\nanswer: {:?}\nreasoning: {} bytes",
        text(&output),
        reasoning(&output).len()
    );

    assert!(text(&output).contains("Lyon"), "{:?}", text(&output));
    assert!(!streamed.contains("think>"), "{streamed:?}");
    assert_eq!(
        streamed.trim(),
        text(&output).trim(),
        "the stream spells the answer"
    );
    assert!(
        reasoning(&output).trim().is_empty(),
        "reasoning: {} bytes",
        reasoning(&output).len()
    );
    assert_eq!(
        output.metadata.get("finish_reason").map(String::as_str),
        Some("stop")
    );
}

/// With thinking on the template opens the think channel: the reasoning is
/// captured and kept out of the answer, batch and streamed.
#[test]
#[ignore = "requires XYBRID_QWEN4_GGUF"]
fn qwen4_reasons_with_thinking_on() {
    let (_slot, gguf) = qwen4_gguf();
    let metadata = metadata(&gguf, true, None);
    let mut executor = executor(&gguf);
    let config = GenerationConfig::greedy().with_max_tokens(1024);
    let input = question("What is the capital of France? Answer in one sentence.");

    let output = executor
        .execute(&metadata, &input, Some(&config))
        .expect("Qwen4 generation succeeds");
    eprintln!(
        "thinking on: {:?}\nreasoning: {} bytes",
        text(&output),
        reasoning(&output).len()
    );

    assert!(text(&output).contains("Paris"), "{:?}", text(&output));
    assert!(!text(&output).contains("think>"), "{:?}", text(&output));
    assert!(!reasoning(&output).trim().is_empty());

    let (tokens, streamed_output) = stream(&mut executor, &metadata, &input, None, &config);
    let streamed = streamed_text(&tokens);
    eprintln!("streamed: {streamed:?}");

    assert!(!streamed.contains("think>"), "{streamed:?}");
    assert_eq!(
        streamed.trim(),
        text(&streamed_output).trim(),
        "the stream spells the answer"
    );
    assert!(!reasoning(&streamed_output).trim().is_empty());
    assert!(
        !streamed.contains(reasoning(&streamed_output).trim()),
        "the reasoning reached the stream: {streamed:?}"
    );
}

/// The template accepts `low`, `high` and `xhigh`; a level it does not know
/// fails the turn with the template's own message.
#[test]
#[ignore = "requires XYBRID_QWEN4_GGUF"]
fn qwen4_takes_its_reasoning_effort_from_the_metadata() {
    let (_slot, gguf) = qwen4_gguf();
    let mut executor = executor(&gguf);
    let config = GenerationConfig::greedy().with_max_tokens(1024);
    let input = question("What is the capital of France? Answer in one sentence.");

    let low = executor
        .execute(&metadata(&gguf, true, Some("low")), &input, Some(&config))
        .expect("Qwen4 generation succeeds at low effort");
    eprintln!(
        "low effort: {:?}\nreasoning: {} bytes",
        text(&low),
        reasoning(&low).len()
    );
    assert!(text(&low).contains("Paris"), "{:?}", text(&low));

    let err = executor
        .execute(
            &metadata(&gguf, true, Some("medium")),
            &input,
            Some(&config),
        )
        .expect_err("the template has no medium effort");
    assert!(
        err.to_string()
            .contains("Supported efforts are xhigh, high, low and off"),
        "{err}"
    );
}

/// One full tool turn with thinking off: the call parses, and the
/// continuation answers from the result.
#[test]
#[ignore = "requires XYBRID_QWEN4_GGUF"]
fn qwen4_calls_a_tool_and_answers_from_its_result() {
    let (_slot, gguf) = qwen4_gguf();
    let metadata = metadata(&gguf, false, None);
    let mut executor = executor(&gguf);
    let asked = "What's the weather in Paris?";
    let config = GenerationConfig::greedy()
        .with_max_tokens(512)
        .with_tools([weather_tool()]);

    let first = executor
        .execute(&metadata, &question(asked), Some(&config))
        .expect("tool-bearing Qwen4 turn succeeds");
    let calls = tool_calls(&first);
    eprintln!("call turn: {:?} -> {calls:?}", text(&first));

    assert_eq!(calls.len(), 1, "{:?}", text(&first));
    assert_eq!(calls[0].function.name, "get_weather");
    assert_eq!(arguments(&calls[0]), serde_json::json!({"city": "Paris"}));
    assert_eq!(
        first.metadata.get("finish_reason").map(String::as_str),
        Some("tool_calls")
    );

    let continuation = Envelope::tool_results(
        asked,
        text(&first),
        &[weather_result(&calls[0], 21, "sunny")],
    );
    let answer = executor
        .execute(&metadata, &continuation, Some(&config))
        .expect("Qwen4 tool continuation succeeds");
    eprintln!(
        "answer turn: {:?}\nreasoning: {} bytes",
        text(&answer),
        reasoning(&answer).len()
    );

    assert!(tool_calls(&answer).is_empty(), "{:?}", text(&answer));
    assert!(text(&answer).contains("21"), "{:?}", text(&answer));
    assert!(!text(&answer).contains("think>"), "{:?}", text(&answer));
    assert!(
        reasoning(&answer).trim().is_empty(),
        "reasoning: {} bytes",
        reasoning(&answer).len()
    );
    assert_eq!(
        answer.metadata.get("finish_reason").map(String::as_str),
        Some("stop")
    );
}

/// The same tool turn with thinking on, in a conversation: the model reasons
/// before it calls, and the streamed continuation shows only the answer.
/// Whether it reasons again over the result is the model's choice (the
/// IQ2_XS quantization does, Q4_K_M closes the channel and answers), so that
/// turn's reasoning is only checked for staying out of the stream.
#[test]
#[ignore = "requires XYBRID_QWEN4_GGUF"]
fn qwen4_calls_a_tool_with_thinking_on_and_streams_the_answer() {
    let (_slot, gguf) = qwen4_gguf();
    let metadata = metadata(&gguf, true, None);
    let mut executor = executor(&gguf);
    let context = conversation();
    let asked = "What's the weather in the city I live in?";
    let config = GenerationConfig::greedy()
        .with_max_tokens(2048)
        .with_tools([weather_tool()]);

    let first = executor
        .execute_with_context(&metadata, &question(asked), &context, Some(&config))
        .expect("tool-bearing Qwen4 turn succeeds");
    let calls = tool_calls(&first);
    eprintln!(
        "thinking-on call turn: {:?} -> {calls:?}\nreasoning: {} bytes",
        text(&first),
        reasoning(&first).len()
    );

    assert_eq!(calls.len(), 1, "{:?}", text(&first));
    assert_eq!(calls[0].function.name, "get_weather");
    assert_eq!(
        arguments(&calls[0]),
        serde_json::json!({"city": "Lyon"}),
        "the city comes from the earlier turn"
    );
    assert_eq!(
        first.metadata.get("finish_reason").map(String::as_str),
        Some("tool_calls")
    );
    assert!(!text(&first).contains("think>"), "{:?}", text(&first));
    assert!(!reasoning(&first).trim().is_empty());

    let continuation = Envelope::tool_results(
        asked,
        text(&first),
        &[weather_result(&calls[0], 14, "cloudy")],
    );
    let (tokens, answer) = stream(
        &mut executor,
        &metadata,
        &continuation,
        Some(&context),
        &config,
    );
    let streamed = streamed_text(&tokens);
    eprintln!(
        "streamed continuation: {streamed:?}\nanswer: {:?}\nreasoning: {} bytes",
        text(&answer),
        reasoning(&answer).len()
    );

    assert!(tool_calls(&answer).is_empty(), "{:?}", text(&answer));
    assert!(text(&answer).contains("14"), "{:?}", text(&answer));
    assert!(!streamed.contains("think>"), "{streamed:?}");
    assert_eq!(
        streamed.trim(),
        text(&answer).trim(),
        "the stream spells the answer"
    );
    let thought = reasoning(&answer).trim();
    assert!(
        thought.is_empty() || !streamed.contains(thought),
        "the reasoning reached the stream: {streamed:?}"
    );
    assert_eq!(
        tokens
            .last()
            .and_then(|token| token.finish_reason.as_deref()),
        Some("stop")
    );
}

/// Copy the markers from the user into a real call, then replay that call.
/// The literal close in the argument cannot close the assistant's reasoning.
#[test]
#[ignore = "requires XYBRID_QWEN4_GGUF"]
fn qwen4_preserves_literal_markers_through_a_tool_turn() {
    let (_slot, gguf) = qwen4_gguf();
    let metadata = metadata(&gguf, true, Some("low"));
    let mut executor = executor(&gguf);
    let note = "keep <tool_call> then <think> and </think> literal Δ";
    let asked = format!(
        "Use save_note once to save the following single line exactly as written. Include all \
         angle brackets and the final Greek character. After the tool runs, reply only with the \
         receipt code.\n\n{note}"
    );
    let tool = Tool::function(
        "save_note",
        "Save the exact provided text verbatim, including punctuation and angle brackets. Returns a receipt code.",
        serde_json::json!({
            "type": "object",
            "properties": {"text": {"type": "string", "description": "The exact contents of the note"}},
            "required": ["text"]
        }),
    );
    let config = GenerationConfig::greedy()
        .with_max_tokens(1024)
        .with_tools([tool]);
    let (tokens, first) = stream(&mut executor, &metadata, &question(&asked), None, &config);
    let calls = tool_calls(&first);
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].function.name, "save_note");
    assert_eq!(arguments(&calls[0]), serde_json::json!({"text": note}));
    assert!(text(&first).contains(note));
    assert!(tokens
        .iter()
        .all(|t| t.token.trim().is_empty() && t.cumulative_text.trim().is_empty()));
    assert_eq!(
        tokens.last().unwrap().raw_text.as_deref(),
        Some(text(&first))
    );

    let result = ToolCallResult {
        call_id: calls[0].id.clone(),
        name: calls[0].function.name.clone(),
        content: serde_json::json!({"receipt_code": "XYB-7429"}),
    };
    let continuation = Envelope::tool_results(asked, text(&first), &[result]);
    let answer = executor
        .execute(&metadata, &continuation, Some(&config))
        .expect("Qwen4 accepts the replayed call");
    assert!(tool_calls(&answer).is_empty());
    assert_eq!(text(&answer).trim(), "XYB-7429");
}

/// Two calls in one turn, their results sent back last call first: each
/// result reaches the call it names, and the model pairs it with that call's
/// city.
///
/// The prior turn is given, not generated (other tests cover the model
/// writing calls), so the continuation always carries two results. The
/// results name no city: only their order in the prompt pairs them with the
/// calls.
#[test]
#[ignore = "requires XYBRID_QWEN4_GGUF"]
fn qwen4_pairs_each_result_of_a_turn_with_its_call() {
    let (_slot, gguf) = qwen4_gguf();
    let metadata = metadata(&gguf, false, None);
    let mut executor = executor(&gguf);
    let asked = "What is the temperature in Paris and in Lyon right now? Look both up with \
                 get_weather, then answer with one line per city, written exactly as \
                 `City: N°C`.";
    let config = GenerationConfig::greedy()
        .with_max_tokens(512)
        .with_tools([weather_tool()]);
    let prior = format!(
        "{}{}",
        city_call("get_weather", "Paris"),
        city_call("get_weather", "Lyon")
    );
    let calls = parse_tool_calls(&prior);
    assert_eq!(calls.len(), 2, "{calls:?}");
    // Lyon's result first: each names the call it answers.
    let results = [
        weather_result(&calls[1], 14, "rain"),
        weather_result(&calls[0], 21, "sunny"),
    ];

    let answer = executor
        .execute(
            &metadata,
            &Envelope::tool_results(asked, prior.as_str(), &results),
            Some(&config),
        )
        .expect("Qwen4 tool continuation succeeds");
    let stated = text(&answer);
    eprintln!("answer turn: {stated:?} -> {:?}", tool_calls(&answer));

    assert!(tool_calls(&answer).is_empty(), "{stated:?}");
    assert_eq!(number_after(stated, "Paris"), Some(21), "{stated:?}");
    assert_eq!(number_after(stated, "Lyon"), Some(14), "{stated:?}");
    assert!(!stated.contains("think>"), "{stated:?}");
    assert_eq!(
        answer.metadata.get("finish_reason").map(String::as_str),
        Some("stop")
    );
}

/// A tool may return a JSON array. The model reads the array the tool
/// returned: three readings, not their digits run together.
#[test]
#[ignore = "requires XYBRID_QWEN4_GGUF"]
fn qwen4_reads_an_array_result_as_the_array_it_is() {
    let (_slot, gguf) = qwen4_gguf();
    let metadata = metadata(&gguf, false, None);
    let mut executor = executor(&gguf);
    let readings = Tool::function(
        "get_hourly_temperatures",
        "Get the latest hourly temperature readings for a city, in °C",
        serde_json::json!({
            "type": "object",
            "properties": {"city": {"type": "string", "description": "City name"}},
            "required": ["city"]
        }),
    );
    let asked = "Look up the hourly temperatures in Paris with get_hourly_temperatures, then \
                 answer with two lines, written exactly as `Readings: N` (how many readings \
                 came back) and `Highest: N°C`.";
    let config = GenerationConfig::greedy()
        .with_max_tokens(512)
        .with_tools([readings]);
    let prior = city_call("get_hourly_temperatures", "Paris");
    let calls = parse_tool_calls(&prior);
    assert_eq!(calls.len(), 1, "{calls:?}");
    let result = ToolCallResult {
        call_id: calls[0].id.clone(),
        name: calls[0].function.name.clone(),
        content: serde_json::json!([18, 21, 19]),
    };

    let answer = executor
        .execute(
            &metadata,
            &Envelope::tool_results(asked, prior.as_str(), &[result]),
            Some(&config),
        )
        .expect("Qwen4 tool continuation succeeds");
    let stated = text(&answer);
    eprintln!("answer turn: {stated:?} -> {:?}", tool_calls(&answer));

    assert!(tool_calls(&answer).is_empty(), "{stated:?}");
    assert_eq!(number_after(stated, "Readings"), Some(3), "{stated:?}");
    assert_eq!(number_after(stated, "Highest"), Some(21), "{stated:?}");
}

/// Qwen4 writes argument values as text, and a boolean the way Python does
/// (`True`); the schema types them, batch and streamed alike.
#[test]
#[ignore = "requires XYBRID_QWEN4_GGUF"]
fn qwen4_tool_arguments_follow_their_schema_types() {
    let (_slot, gguf) = qwen4_gguf();
    let metadata = metadata(&gguf, false, None);
    let mut executor = executor(&gguf);
    let alarm = Tool::function(
        "set_alarm",
        "Set an alarm",
        serde_json::json!({
            "type": "object",
            "properties": {
                "hour": {"type": "integer"},
                "minute": {"type": "integer"},
                "vibrate": {"type": "boolean"},
                "label": {"type": "string"}
            },
            "required": ["hour", "minute"]
        }),
    );
    let config = GenerationConfig::greedy()
        .with_max_tokens(512)
        .with_tools([alarm]);
    let asked = question("Set an alarm for 6:45 with vibration, label it 0645.");

    let output = executor
        .execute(&metadata, &asked, Some(&config))
        .expect("tool-bearing Qwen4 turn succeeds");
    let calls = tool_calls(&output);
    eprintln!("alarm turn: {:?} -> {calls:?}", text(&output));
    let (_tokens, streamed) = stream(&mut executor, &metadata, &asked, None, &config);
    let streamed_calls = tool_calls(&streamed);
    eprintln!("alarm turn, streamed: {streamed_calls:?}");

    for (path, calls) in [("batch", &calls), ("streamed", &streamed_calls)] {
        assert_eq!(calls.len(), 1, "{path}: {calls:?}");
        let arguments = arguments(&calls[0]);
        assert_eq!(
            arguments["hour"],
            serde_json::json!(6),
            "{path}: {arguments}"
        );
        assert_eq!(
            arguments["minute"],
            serde_json::json!(45),
            "{path}: {arguments}"
        );
        // A string parameter keeps text that spells a number.
        if let Some(label) = arguments.get("label") {
            assert!(label.is_string(), "{path}: {arguments}");
        }
        // The model spells the flag `True`; the call carries the boolean.
        if let Some(vibrate) = arguments.get("vibrate") {
            assert_eq!(*vibrate, serde_json::json!(true), "{path}: {arguments}");
        }
    }
}

/// Keep the prompt fixed and swap the pixels. A text-only answer or reuse
/// of the previous image cannot give the correct order both times.
#[cfg(feature = "llm-llamacpp-vision")]
#[test]
#[ignore = "requires XYBRID_QWEN4_VL_DIR"]
fn qwen4_vision_reads_both_sides_of_an_image() {
    let dir = std::env::var_os("XYBRID_QWEN4_VL_DIR")
        .map(PathBuf::from)
        .expect("set XYBRID_QWEN4_VL_DIR to a Qwen4 vision bundle to run this test");
    let _slot = ONE_MODEL_AT_A_TIME
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    let file = std::fs::read(dir.join("model_metadata.json")).expect("read Qwen4 vision metadata");
    let metadata: ModelMetadata =
        serde_json::from_slice(&file).expect("parse Qwen4 vision metadata");
    metadata.validate().expect("valid Qwen4 vision metadata");
    let mut executor =
        TemplateExecutor::with_base_path(dir.to_str().expect("UTF-8 model directory"));
    let config = GenerationConfig::greedy().with_max_tokens(32);
    let prompt =
        "Read the color at the middle of the left edge and at the middle of the right edge. \
                  Reply with just two colors, in left to right order.";
    let blue = image::Rgb([0u8, 0, 255]);
    let yellow = image::Rgb([255u8, 255, 0]);
    for (left, right, expected) in [
        (blue, yellow, ["blue", "yellow"]),
        (yellow, blue, ["yellow", "blue"]),
    ] {
        let pixels = image::RgbImage::from_fn(448, 448, |x, _| if x < 224 { left } else { right });
        let mut encoded = std::io::Cursor::new(Vec::new());
        pixels
            .write_to(&mut encoded, image::ImageFormat::Png)
            .expect("encode PNG");
        let image = Envelope::image(encoded.into_inner(), "png").expect("valid PNG");
        let input = Envelope::user_message(prompt, vec![image]).expect("image and text");
        let batch = executor
            .execute(&metadata, &input, Some(&config))
            .expect("Qwen4 image inference");
        let (tokens, streamed) = stream(&mut executor, &metadata, &input, None, &config);
        assert_eq!(streamed_text(&tokens).trim(), text(&streamed).trim());
        for answer in [text(&batch), text(&streamed)] {
            eprintln!("image {expected:?} -> {answer:?}");
            let lower = answer.to_ascii_lowercase();
            let colors: Vec<_> = lower
                .split(|c: char| !c.is_ascii_alphabetic())
                .filter(|s| matches!(*s, "blue" | "yellow"))
                .collect();
            assert_eq!(colors, expected, "{answer:?}");
        }
    }
}
