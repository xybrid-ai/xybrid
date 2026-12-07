//! Qwen4 smoke tests on real weights.
//!
//! Every test skips unless `XYBRID_QWEN4_GGUF` names a Qwen4-35B-A3B GGUF.
//! The smallest published quantization is 23 GB, so the model is not an
//! `integration-tests` fixture: `download.sh --all` does not fetch it and
//! `XYBRID_REQUIRE_MODELS` does not ask for it.
//!
//! ```text
//! XYBRID_QWEN4_GGUF=/models/Qwen4-35B-A3B-Q4_K_M.gguf \
//!   cargo test -p xybrid-core --features llm-llamacpp --test qwen4_smoke -- --nocapture
//! ```

#![cfg(feature = "llm-llamacpp")]

use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, PoisonError};
use xybrid_core::{
    conversation::ConversationContext,
    execution::{ModelMetadata, TemplateExecutor},
    gateway::{Tool, ToolCall},
    ir::{Envelope, EnvelopeKind, MessageRole, ToolCallResult},
    runtime_adapter::{GenerationConfig, PartialToken},
};

/// Names the GGUF these tests run.
const ENV_GGUF: &str = "XYBRID_QWEN4_GGUF";

/// One model in memory at a time: each test loads tens of gigabytes.
static ONE_MODEL_AT_A_TIME: Mutex<()> = Mutex::new(());

/// A loaded-model slot and the GGUF to load into it, or `None` (with a
/// notice) when [`ENV_GGUF`] is unset.
fn qwen4_gguf() -> Option<(MutexGuard<'static, ()>, PathBuf)> {
    let Some(path) = std::env::var_os(ENV_GGUF).map(PathBuf::from) else {
        eprintln!("Skipping test: set {ENV_GGUF} to a Qwen4-35B-A3B GGUF to run it");
        return None;
    };
    assert!(
        path.is_file(),
        "{ENV_GGUF} does not name a file: {}",
        path.display()
    );
    let slot = ONE_MODEL_AT_A_TIME
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    Some((slot, path))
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

/// With thinking off the template tells the model so and closes the think
/// channel. Without that state the model reasons anyway, with no opener.
#[test]
fn qwen4_answers_directly_with_thinking_off() {
    let Some((_slot, gguf)) = qwen4_gguf() else {
        return;
    };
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
        "thinking off: {answer:?} ({:?} tokens)\nreasoning: {:?}",
        output.metadata.get("tokens_generated"),
        reasoning(&output)
    );

    assert!(answer.contains('9'), "{answer:?}");
    assert!(!answer.contains("think>"), "{answer:?}");
    assert!(
        reasoning(&output).trim().is_empty(),
        "thinking is off, yet the turn has reasoning: {:?}",
        reasoning(&output)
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
fn qwen4_streams_one_answer_in_a_conversation_with_thinking_off() {
    let Some((_slot, gguf)) = qwen4_gguf() else {
        return;
    };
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
        "streamed: {streamed:?}\nanswer: {:?}\nreasoning: {:?}",
        text(&output),
        reasoning(&output)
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
        "{:?}",
        reasoning(&output)
    );
    assert_eq!(
        output.metadata.get("finish_reason").map(String::as_str),
        Some("stop")
    );
}

/// With thinking on the template opens the think channel: the reasoning is
/// captured and kept out of the answer, batch and streamed.
#[test]
fn qwen4_reasons_with_thinking_on() {
    let Some((_slot, gguf)) = qwen4_gguf() else {
        return;
    };
    let metadata = metadata(&gguf, true, None);
    let mut executor = executor(&gguf);
    let config = GenerationConfig::greedy().with_max_tokens(1024);
    let input = question("What is the capital of France? Answer in one sentence.");

    let output = executor
        .execute(&metadata, &input, Some(&config))
        .expect("Qwen4 generation succeeds");
    eprintln!(
        "thinking on: {:?}\nreasoning: {:?}",
        text(&output),
        reasoning(&output)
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
fn qwen4_takes_its_reasoning_effort_from_the_metadata() {
    let Some((_slot, gguf)) = qwen4_gguf() else {
        return;
    };
    let mut executor = executor(&gguf);
    let config = GenerationConfig::greedy().with_max_tokens(1024);
    let input = question("What is the capital of France? Answer in one sentence.");

    let low = executor
        .execute(&metadata(&gguf, true, Some("low")), &input, Some(&config))
        .expect("Qwen4 generation succeeds at low effort");
    eprintln!(
        "low effort: {:?}\nreasoning: {:?}",
        text(&low),
        reasoning(&low)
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
fn qwen4_calls_a_tool_and_answers_from_its_result() {
    let Some((_slot, gguf)) = qwen4_gguf() else {
        return;
    };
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
        "answer turn: {:?}\nreasoning: {:?}",
        text(&answer),
        reasoning(&answer)
    );

    assert!(tool_calls(&answer).is_empty(), "{:?}", text(&answer));
    assert!(text(&answer).contains("21"), "{:?}", text(&answer));
    assert!(!text(&answer).contains("think>"), "{:?}", text(&answer));
    assert!(
        reasoning(&answer).trim().is_empty(),
        "{:?}",
        reasoning(&answer)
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
fn qwen4_calls_a_tool_with_thinking_on_and_streams_the_answer() {
    let Some((_slot, gguf)) = qwen4_gguf() else {
        return;
    };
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
        "thinking-on call turn: {:?} -> {calls:?}\nreasoning: {:?}",
        text(&first),
        reasoning(&first)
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
        "streamed continuation: {streamed:?}\nanswer: {:?}\nreasoning: {:?}",
        text(&answer),
        reasoning(&answer)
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

/// A question that needs two lookups. The model may write both calls in one
/// turn or one at a time; either way each call it wrote is answered from its
/// own result, with the results sent back last call first.
#[test]
fn qwen4_answers_each_call_of_a_turn_from_its_result() {
    let Some((_slot, gguf)) = qwen4_gguf() else {
        return;
    };
    let metadata = metadata(&gguf, false, None);
    let mut executor = executor(&gguf);
    let asked = "What's the weather in Paris and in Lyon? Call get_weather for both cities.";
    let config = GenerationConfig::greedy()
        .with_max_tokens(512)
        .with_tools([weather_tool()]);

    let first = executor
        .execute(&metadata, &question(asked), Some(&config))
        .expect("tool-bearing Qwen4 turn succeeds");
    let calls = tool_calls(&first);
    eprintln!("call turn: {:?} -> {calls:?}", text(&first));

    assert!(!calls.is_empty(), "{:?}", text(&first));
    let cities: Vec<String> = calls
        .iter()
        .map(|call| {
            arguments(call)["city"]
                .as_str()
                .unwrap_or_default()
                .to_string()
        })
        .collect();
    for (call, city) in calls.iter().zip(&cities) {
        assert_eq!(call.function.name, "get_weather");
        assert!(["Paris", "Lyon"].contains(&city.as_str()), "{cities:?}");
    }
    if calls.len() == 1 {
        eprintln!("the model wrote one call for the turn: the continuation answers that one");
    }

    // Results arrive last call first; each names the call it answers.
    let temperature = |city: &str| if city == "Paris" { 21 } else { 14 };
    let results: Vec<ToolCallResult> = calls
        .iter()
        .zip(&cities)
        .rev()
        .map(|(call, city)| weather_result(call, temperature(city), "clear"))
        .collect();
    let answer = executor
        .execute(
            &metadata,
            &Envelope::tool_results(asked, text(&first), &results),
            Some(&config),
        )
        .expect("Qwen4 tool continuation succeeds");
    let follow_up = tool_calls(&answer);
    eprintln!("answer turn: {:?} -> {follow_up:?}", text(&answer));

    // The model has every result it asked for: it states each one, or goes on
    // to the city it has not looked up yet. It never asks again for one it has.
    for city in &cities {
        assert!(
            !follow_up
                .iter()
                .any(|call| arguments(call)["city"] == city.as_str()),
            "asked again for {city}: {:?}",
            text(&answer)
        );
        assert!(
            !follow_up.is_empty() || text(&answer).contains(&temperature(city).to_string()),
            "{city}'s result is missing from the answer: {:?}",
            text(&answer)
        );
    }
    assert!(!text(&answer).contains("think>"), "{:?}", text(&answer));
}

/// Qwen4 writes argument values as text, and a boolean the way Python does
/// (`True`); the schema types them, batch and streamed alike.
#[test]
fn qwen4_tool_arguments_follow_their_schema_types() {
    let Some((_slot, gguf)) = qwen4_gguf() else {
        return;
    };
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
