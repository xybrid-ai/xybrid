//! LFM2-family, LFM3, Qwen4, gemma-4-family, FunctionGemma and Inkling
//! tool-call protocols.
//!
//! LFM2-family GGUF models emit pythonic function-call text between special
//! markers. LFM3 emits one `<tool_call>` block per call, holding a
//! `<function=name>` whose `<parameter=key>` children carry raw-text values
//! (the notation Qwen3-Coder and Qwen3.5 use too). Gemma-4-family GGUF models
//! emit `call:name{args}` blocks inside their model turn. FunctionGemma uses
//! the same structured call grammar with different markers and a different
//! string delimiter. Inkling writes every part of its turn as a message block
//! and a call as a `<|message_model|>NAME<|content_invoke_tool_json|>` block
//! holding JSON; the `inkling` module's decoder splits a turn into the
//! reasoning and the visible text, and Inkling output counts only its own
//! call blocks as calls ([`parse_tool_calls_in`]). This module is always
//! compiled because every protocol is plain text: parsing and continuation
//! composition do not depend on a specific runtime, feature flag, or I/O
//! surface.
//!
//! Qwen4 writes LFM3's call notation and differs in its prompt: an opening
//! system turn states the reasoning effort, and a tool result is a `tool`
//! turn holding the bare content. It also spells a boolean and a null the
//! way Python does (`True`, `False`, `None`), which the llama.cpp backend
//! types where it knows the turn is Qwen4's (`parse_qwen4_turn_tool_calls`).
//!
//! Model output is untrusted. Malformed candidates are skipped instead of
//! surfaced as fatal errors so callers can still use surrounding prose or
//! sibling tool calls. LFM2 nested dictionaries, nested calls, and nested lists
//! are deliberately unsupported in v1 to keep the accepted grammar predictable;
//! both structured Gemma dialects support nested maps and lists with an
//! explicit depth cap. LFM3 values are typed against the request's tool
//! schemas when [`parse_tool_calls_with_tools`] has them.
//!
//! The cross-protocol scanner and continuation dispatcher live here.
//! Grammar-specific parsing and response formatting live in `lfm2`, `lfm3`,
//! `qwen4`, `gemma` and `inkling`, with shared cursor primitives isolated in
//! `cursor`.

mod cursor;
#[cfg(test)]
mod functiongemma_tests;
mod gemma;
mod inkling;
mod lfm2;
mod lfm3;
mod qwen4;

pub(crate) use inkling::{is_inkling_prompt, is_inkling_template};
pub(crate) use qwen4::is_qwen4_template;
// The output decoder and Qwen4's prompt check serve the llama.cpp backend's
// post-processing.
#[cfg(feature = "llm-llamacpp")]
pub(crate) use inkling::{decode_inkling_blocks, InklingBlockDecoder};
#[cfg(feature = "llm-llamacpp")]
pub(crate) use lfm3::starts_argument;
#[cfg(feature = "llm-llamacpp")]
pub(crate) use qwen4::{is_qwen4_prompt, split_replayed_reasoning};

use crate::gateway::{FunctionCall, Tool, ToolCall};
use crate::runtime_adapter::AdapterError;
use serde_json::Value;

const TOOL_CALL_START: &str = "<|tool_call_start|>";
const TOOL_CALL_END: &str = "<|tool_call_end|>";
const TOOL_RESPONSE_START: &str = "<|tool_response_start|>";
const TOOL_RESPONSE_END: &str = "<|tool_response_end|>";
const GEMMA_TOOL_CALL_START: &str = "<|tool_call>";
const GEMMA_TOOL_CALL_END: &str = "<tool_call|>";
const GEMMA_TOOL_RESPONSE_START: &str = "<|tool_response>";
const GEMMA_TOOL_RESPONSE_END: &str = "<tool_response|>";
const FUNCTION_GEMMA_DECLARATION_START: &str = "<start_function_declaration>";
const FUNCTION_GEMMA_DECLARATION_END: &str = "<end_function_declaration>";
const FUNCTION_GEMMA_TOOL_CALL_START: &str = "<start_function_call>";
const FUNCTION_GEMMA_TOOL_CALL_END: &str = "<end_function_call>";
const FUNCTION_GEMMA_TOOL_RESPONSE_START: &str = "<start_function_response>";
const FUNCTION_GEMMA_TOOL_RESPONSE_END: &str = "<end_function_response>";
const FUNCTION_GEMMA_STRING_DELIMITER: &str = "<escape>";
const LFM3_TOOL_CALL_START: &str = "<tool_call>";
const LFM3_TOOL_CALL_END: &str = "</tool_call>";
const LFM3_TOOL_RESPONSE_START: &str = "<tool_response>";
const LFM3_TOOL_RESPONSE_END: &str = "</tool_response>";
// Inkling's role headers, content markers and closes; see `inkling`.
const INKLING_MESSAGE_MODEL: &str = "<|message_model|>";
const INKLING_MESSAGE_USER: &str = "<|message_user|>";
const INKLING_MESSAGE_SYSTEM: &str = "<|message_system|>";
const INKLING_MESSAGE_TOOL: &str = "<|message_tool|>";
const INKLING_CONTENT_THINKING: &str = "<|content_thinking|>";
const INKLING_CONTENT_TEXT: &str = "<|content_text|>";
const INKLING_CONTENT_TOOL_JSON: &str = "<|content_invoke_tool_json|>";
const INKLING_CONTENT_XML: &str = "<|content_xml|>";
const INKLING_CONTENT_IMAGE: &str = "<|content_image|>";
const INKLING_END_MESSAGE: &str = "<|end_message|>";
/// Inkling's end-of-generation token, written after every model turn.
const INKLING_END_SAMPLING: &str = "<|content_model_end_sampling|>";
/// What ends an Inkling model turn: its end-of-sampling token, or another
/// role's header. Its own `<|message_model|>` and `<|end_message|>` do not,
/// since one model turn is several blocks. Stops for Inkling prompts only:
/// other families' output may quote these strings.
pub(crate) const INKLING_TURN_END_MARKERS: &[&str] = &[
    INKLING_END_SAMPLING,
    INKLING_MESSAGE_USER,
    INKLING_MESSAGE_SYSTEM,
    INKLING_MESSAGE_TOOL,
];
/// The tool-call block of decoded Inkling output, where a model header
/// survives only on a named block: the only block Inkling output may
/// suppress or call with (see [`parse_tool_calls_in`]).
pub(crate) const INKLING_TOOL_BLOCK_MARKERS: &[(&str, &str, bool)] =
    &[(INKLING_MESSAGE_MODEL, INKLING_END_MESSAGE, true)];
/// Every Inkling marker a tool result must not smuggle into a continuation,
/// with the plain text it is neutralized to. Applied alongside
/// [`RESERVED_PROTOCOL_MARKERS`].
const INKLING_RESERVED_MARKERS: &[(&str, &str)] = &[
    (INKLING_MESSAGE_MODEL, "message_model"),
    (INKLING_MESSAGE_USER, "message_user"),
    (INKLING_MESSAGE_SYSTEM, "message_system"),
    (INKLING_MESSAGE_TOOL, "message_tool"),
    (INKLING_CONTENT_THINKING, "content_thinking"),
    (INKLING_CONTENT_TEXT, "content_text"),
    (INKLING_CONTENT_TOOL_JSON, "content_invoke_tool_json"),
    (INKLING_CONTENT_XML, "content_xml"),
    (INKLING_CONTENT_IMAGE, "content_image"),
    (INKLING_END_MESSAGE, "end_message"),
    (INKLING_END_SAMPLING, "content_model_end_sampling"),
];
const FAMILY_MARKERS: &[&str] = &[
    TOOL_CALL_START,
    TOOL_CALL_END,
    TOOL_RESPONSE_START,
    TOOL_RESPONSE_END,
    GEMMA_TOOL_CALL_START,
    GEMMA_TOOL_CALL_END,
    GEMMA_TOOL_RESPONSE_START,
    GEMMA_TOOL_RESPONSE_END,
    FUNCTION_GEMMA_DECLARATION_START,
    FUNCTION_GEMMA_DECLARATION_END,
    FUNCTION_GEMMA_TOOL_CALL_START,
    FUNCTION_GEMMA_TOOL_CALL_END,
    FUNCTION_GEMMA_TOOL_RESPONSE_START,
    FUNCTION_GEMMA_TOOL_RESPONSE_END,
    LFM3_TOOL_CALL_START,
    LFM3_TOOL_CALL_END,
    LFM3_TOOL_RESPONSE_START,
    LFM3_TOOL_RESPONSE_END,
    // In decoded Inkling output a model header survives only on a named
    // block, which is a tool call.
    INKLING_MESSAGE_MODEL,
    INKLING_CONTENT_TOOL_JSON,
];
const RESERVED_PROTOCOL_MARKERS: &[&str] = &[
    TOOL_CALL_START,
    TOOL_CALL_END,
    TOOL_RESPONSE_START,
    TOOL_RESPONSE_END,
    GEMMA_TOOL_CALL_START,
    GEMMA_TOOL_CALL_END,
    GEMMA_TOOL_RESPONSE_START,
    GEMMA_TOOL_RESPONSE_END,
    FUNCTION_GEMMA_DECLARATION_START,
    FUNCTION_GEMMA_DECLARATION_END,
    FUNCTION_GEMMA_TOOL_CALL_START,
    FUNCTION_GEMMA_TOOL_CALL_END,
    FUNCTION_GEMMA_TOOL_RESPONSE_START,
    FUNCTION_GEMMA_TOOL_RESPONSE_END,
    FUNCTION_GEMMA_STRING_DELIMITER,
    LFM3_TOOL_CALL_START,
    LFM3_TOOL_CALL_END,
    LFM3_TOOL_RESPONSE_START,
    LFM3_TOOL_RESPONSE_END,
    "<function=",
    "</function>",
    "<parameter=",
    "</parameter>",
    "<tools>",
    "</tools>",
    // LFM3's template lists deferred tools between these, and its vocabulary
    // parses them as tokens even in plain text, so a result carrying them
    // could hand the model new tool definitions.
    "<additional_tools>",
    "</additional_tools>",
    "<think>",
    "</think>",
    "<|\"|>",
    "<|im_end|>",
    "<|im_start|>",
    "<turn|>",
    "<|turn>",
    "<start_of_turn>",
    "<end_of_turn>",
];

/// Shared turn markers used by continuation stop configuration and
/// [`truncate_at_turn_marker`]. Inkling's ([`INKLING_TURN_END_MARKERS`]) are
/// added only for Inkling prompts.
pub(crate) const TURN_MARKERS: &[&str] = &[
    "<|im_end|>",
    "<|im_start|>",
    "<turn|>",
    "<|turn>",
    "<start_of_turn>",
    "<end_of_turn>",
    FUNCTION_GEMMA_TOOL_RESPONSE_START,
];

/// Complete tool-protocol block delimiters as `(start, end, is_call_block)`,
/// for streaming suppression and any consumer that must recognize whole
/// blocks. Includes each family's calls plus structured Gemma and LFM3
/// response blocks and Gemma declarations. Declarations and responses are
/// suppressible protocol traffic but not tool calls, hence the flag. The
/// Inkling entry matches decoded output, where a model header survives only
/// on a tool-call block; Inkling output itself suppresses only that entry
/// ([`INKLING_TOOL_BLOCK_MARKERS`]).
pub(crate) const TOOL_BLOCK_MARKERS: &[(&str, &str, bool)] = &[
    (TOOL_CALL_START, TOOL_CALL_END, true),
    (GEMMA_TOOL_CALL_START, GEMMA_TOOL_CALL_END, true),
    (GEMMA_TOOL_RESPONSE_START, GEMMA_TOOL_RESPONSE_END, false),
    (
        FUNCTION_GEMMA_TOOL_CALL_START,
        FUNCTION_GEMMA_TOOL_CALL_END,
        true,
    ),
    (
        FUNCTION_GEMMA_TOOL_RESPONSE_START,
        FUNCTION_GEMMA_TOOL_RESPONSE_END,
        false,
    ),
    (
        FUNCTION_GEMMA_DECLARATION_START,
        FUNCTION_GEMMA_DECLARATION_END,
        false,
    ),
    (LFM3_TOOL_CALL_START, LFM3_TOOL_CALL_END, true),
    (LFM3_TOOL_RESPONSE_START, LFM3_TOOL_RESPONSE_END, false),
    (INKLING_MESSAGE_MODEL, INKLING_END_MESSAGE, true),
];

/// Which tool-call text protocol a model speaks. Owned here so every
/// dispatch site (tool shape at render time, continuation framing, output
/// scanning) derives it the same way instead of re-sniffing markers ad hoc.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ToolCallProtocol {
    /// LFM2-family: ChatML turns, pythonic calls, bare-function tool lists.
    /// Also the default for unrecognized templates (HF-generic `tojson`
    /// tool lists take the same bare-function shape).
    Lfm2,
    /// LFM3: ChatML turns opening with a thinking state, `<tool_call>` blocks
    /// in XML notation, JSON-line tool lists, results in `tool` turns.
    /// Qwen3-Coder and Qwen3.5 write the same call notation, so their calls
    /// parse through this variant's scanner, but their templates are not
    /// detected as LFM3: they frame tool results differently.
    Lfm3,
    /// Qwen4: ChatML turns behind an opening system turn that states the
    /// reasoning effort, LFM3's `<tool_call>` notation with Python-spelled
    /// booleans and nulls beside JSON's, wrapper-shaped JSON-line tool lists,
    /// results as the bare content of `tool` turns. The cross-family scan
    /// reads its calls as [`Self::Lfm3`] blocks; a turn known to be Qwen4's
    /// is read with [`parse_qwen4_turn_tool_calls`]. See [`qwen4`].
    Qwen4,
    /// Gemma-4-family: `<|turn>` framing, `call:name{...}` notation,
    /// wrapper-shaped tool declarations.
    Gemma,
    /// FunctionGemma: Gemma turns, `call:name{...}` notation with
    /// `<escape>`-delimited strings, wrapper-shaped tool declarations.
    FunctionGemma,
    /// Inkling: message blocks for every part of a turn, JSON calls in
    /// `<|content_invoke_tool_json|>` blocks, JSON tool declarations, results
    /// in `<|message_tool|>` blocks. See [`inkling`].
    Inkling,
}

impl ToolCallProtocol {
    /// Detect from an embedded chat template's source text.
    /// Structured Gemma templates carry distinct declaration markers; the
    /// LFM2/ChatML marker family contains neither marker, Qwen4 is told apart
    /// by [`is_qwen4_template`], LFM3 by [`is_lfm3_template`] and Inkling by
    /// [`is_inkling_template`]. Qwen4 is checked before LFM3, whose notation
    /// it shares: its effort sentence decides, whatever else it pre-fills.
    pub(crate) fn detect_from_template(template: &str) -> Self {
        if template.contains(FUNCTION_GEMMA_DECLARATION_START) {
            Self::FunctionGemma
        } else if template.contains("<|tool>") {
            Self::Gemma
        } else if is_qwen4_template(template) {
            Self::Qwen4
        } else if is_lfm3_template(template) {
            Self::Lfm3
        } else if is_inkling_template(template) {
            Self::Inkling
        } else {
            Self::Lfm2
        }
    }

    /// Detect from a rendered prompt. Inkling and Qwen4 are read from how
    /// the prompt starts, so they are checked first: the others look for
    /// markers anywhere, and a conversation can quote them.
    pub(crate) fn detect_from_prompt(prompt: &str) -> Option<Self> {
        if is_inkling_prompt(prompt) {
            Some(Self::Inkling)
        } else if qwen4::is_qwen4_prompt(prompt) {
            Some(Self::Qwen4)
        } else if prompt.contains(FUNCTION_GEMMA_DECLARATION_START)
            || prompt.contains(FUNCTION_GEMMA_DECLARATION_END)
        {
            Some(Self::FunctionGemma)
        } else if prompt.contains("<|turn>") {
            Some(Self::Gemma)
        } else if lfm3::is_lfm3_prompt(prompt) {
            Some(Self::Lfm3)
        } else if prompt.contains("<|im_start|>") {
            Some(Self::Lfm2)
        } else {
            None
        }
    }

    fn call_start(self) -> &'static str {
        match self {
            Self::Lfm2 => TOOL_CALL_START,
            Self::Lfm3 | Self::Qwen4 => LFM3_TOOL_CALL_START,
            Self::Gemma => GEMMA_TOOL_CALL_START,
            Self::FunctionGemma => FUNCTION_GEMMA_TOOL_CALL_START,
            Self::Inkling => INKLING_MESSAGE_MODEL,
        }
    }

    fn call_end(self) -> &'static str {
        match self {
            Self::Lfm2 => TOOL_CALL_END,
            Self::Lfm3 | Self::Qwen4 => LFM3_TOOL_CALL_END,
            Self::Gemma => GEMMA_TOOL_CALL_END,
            Self::FunctionGemma => FUNCTION_GEMMA_TOOL_CALL_END,
            Self::Inkling => INKLING_END_MESSAGE,
        }
    }
}

/// Whether `template` is LiquidAI's LFM3 chat template.
///
/// LFM3 writes calls in the `<tool_call>` / `<function=…>` / `<parameter=…>`
/// notation it shares with Qwen3-Coder and Qwen3.5, and it alone in that
/// family pre-fills a literal `<think></think>` when thinking is off (Qwen3.5
/// writes the empty block with newlines inside). The chat formatter keys on
/// this to render LFM3 prompts through the template, because the generation
/// prompt carries that thinking state and llama.cpp's native matcher, which
/// reads LFM3's template as plain ChatML, drops it.
pub(crate) fn is_lfm3_template(template: &str) -> bool {
    [
        LFM3_TOOL_CALL_START,
        "<function=",
        "<parameter=",
        "<think></think>",
    ]
    .iter()
    .all(|marker| template.contains(marker))
}

/// Parses supported tool-call blocks from model output.
///
/// Complete marker blocks are scanned in left-to-right order across all
/// protocols. Malformed call candidates are skipped silently; successfully
/// parsed calls are numbered across the full response as `call_0`, `call_1`,
/// and so on. LFM3 argument values are typed without schemas here: text
/// that spells a non-string JSON value is decoded. Use
/// [`parse_tool_calls_with_tools`] when the request's tools are at hand.
///
/// # Examples
///
/// ```
/// use xybrid_core::runtime_adapter::tool_call::parse_tool_calls;
///
/// let calls = parse_tool_calls(
///     r#"<|tool_call_start|>[weather(city="Paris")]<|tool_call_end|>"#,
/// );
///
/// assert_eq!(calls.len(), 1);
/// assert_eq!(calls[0].function.name, "weather");
/// assert_eq!(calls[0].function.arguments, r#"{"city":"Paris"}"#);
///
/// let gemma = parse_tool_calls(
///     r#"<|tool_call>call:get_temperature{room:<|"|>bedroom<|"|>}<tool_call|>"#,
/// );
///
/// assert_eq!(gemma[0].function.name, "get_temperature");
/// assert_eq!(gemma[0].function.arguments, r#"{"room":"bedroom"}"#);
/// ```
pub fn parse_tool_calls(text: &str) -> Vec<ToolCall> {
    parse_tool_calls_with_tools(text, &[])
}

/// Parses supported tool-call blocks from model output, typing LFM3
/// argument values against `tools`, the tools the request offered.
///
/// LFM3 writes every value as raw text. A parameter whose schema admits only
/// strings keeps the text; any other parameter takes the JSON value the text
/// spells when its schema admits that type, the rule llama.cpp's parser for
/// this notation follows. A value that fits none of its parameter's types
/// keeps the text. A parameter without a schema (its tool is not in `tools`,
/// or the schema names no type) gets [`parse_tool_calls`]'s schema-free
/// decoding. Other protocols spell their own types and parse exactly as with
/// [`parse_tool_calls`].
///
/// Qwen4 writes this notation with Python's `True`, `False` and `None`. The
/// text alone does not say a turn is Qwen4's, so they stay text here; the
/// llama.cpp backend, which rendered the prompt, types them in the tool
/// calls it returns. A caller that knows the turn is Qwen4's reads it with
/// [`parse_qwen4_turn_tool_calls`].
///
/// # Examples
///
/// ```
/// use xybrid_core::gateway::Tool;
/// use xybrid_core::runtime_adapter::tool_call::parse_tool_calls_with_tools;
///
/// let tools = [Tool::function(
///     "set_postcode",
///     "Store a postcode",
///     serde_json::json!({
///         "type": "object",
///         "properties": {
///             "postcode": { "type": "string" },
///             "verified": { "type": "boolean" }
///         }
///     }),
/// )];
/// let output = "<tool_call>\n<function=set_postcode>\n\
///               <parameter=postcode>\n75001\n</parameter>\n\
///               <parameter=verified>\ntrue\n</parameter>\n\
///               </function>\n</tool_call>";
///
/// let calls = parse_tool_calls_with_tools(output, &tools);
///
/// assert_eq!(calls[0].function.name, "set_postcode");
/// assert_eq!(calls[0].function.arguments, r#"{"postcode":"75001","verified":true}"#);
/// ```
pub fn parse_tool_calls_with_tools(text: &str, tools: &[Tool]) -> Vec<ToolCall> {
    scan_tool_calls(text, tools, ALL_PROTOCOLS)
        .into_iter()
        .map(|(_, call)| call)
        .collect()
}

/// [`parse_tool_calls_with_tools`] limited to one protocol's call blocks.
///
/// Inkling output uses it: its text blocks may quote another family's call
/// notation, which is answer text, not a call.
pub(crate) fn parse_tool_calls_in(
    protocol: ToolCallProtocol,
    text: &str,
    tools: &[Tool],
) -> Vec<ToolCall> {
    scan_tool_calls(text, tools, &[protocol])
        .into_iter()
        .map(|(_, call)| call)
        .collect()
}

/// [`parse_tool_calls_with_tools`] for a turn a Qwen4 model wrote.
///
/// Every family's blocks are read, as there, and the `<tool_call>` blocks as
/// Qwen4's own: `True`, `False` and `None` are typed as the boolean and the
/// null they spell, under the same schema rules as `true`, `false` and
/// `null`. A parameter whose schema admits only strings keeps them as text.
/// The text alone does not say which family wrote it, so this is for
/// callers that know the model: the llama.cpp backend, which rendered the
/// prompt, and code that reads a Qwen4 turn back from its text.
///
/// # Examples
///
/// ```
/// use xybrid_core::gateway::Tool;
/// use xybrid_core::runtime_adapter::tool_call::parse_qwen4_turn_tool_calls;
///
/// let tools = [Tool::function(
///     "set_lamp",
///     "Switch a lamp",
///     serde_json::json!({
///         "type": "object",
///         "properties": {
///             "label": { "type": "string" },
///             "on": { "type": "boolean" }
///         }
///     }),
/// )];
/// let output = "<tool_call>\n<function=set_lamp>\n\
///               <parameter=label>\nTrue\n</parameter>\n\
///               <parameter=on>\nTrue\n</parameter>\n\
///               </function>\n</tool_call>";
///
/// let calls = parse_qwen4_turn_tool_calls(output, &tools);
///
/// assert_eq!(calls[0].function.name, "set_lamp");
/// assert_eq!(calls[0].function.arguments, r#"{"label":"True","on":true}"#);
/// ```
pub fn parse_qwen4_turn_tool_calls(text: &str, tools: &[Tool]) -> Vec<ToolCall> {
    scan_tool_calls(text, tools, QWEN4_TURN_PROTOCOLS)
        .into_iter()
        .map(|(_, call)| call)
        .collect()
}

/// Every protocol the cross-family scan reads. Qwen4 is not listed: its
/// calls are `<tool_call>` blocks, which the scan reads as LFM3's.
const ALL_PROTOCOLS: &[ToolCallProtocol] = &[
    ToolCallProtocol::Lfm2,
    ToolCallProtocol::Lfm3,
    ToolCallProtocol::Gemma,
    ToolCallProtocol::FunctionGemma,
    ToolCallProtocol::Inkling,
];

/// [`ALL_PROTOCOLS`] for a turn known to be Qwen4's: its `<tool_call>` blocks
/// are read as Qwen4's instead of LFM3's.
const QWEN4_TURN_PROTOCOLS: &[ToolCallProtocol] = &[
    ToolCallProtocol::Lfm2,
    ToolCallProtocol::Qwen4,
    ToolCallProtocol::Gemma,
    ToolCallProtocol::FunctionGemma,
    ToolCallProtocol::Inkling,
];

/// The calls in `text` from `protocols`' blocks, each with the protocol whose
/// block it came from, numbered `call_0`, `call_1`, … in order.
fn scan_tool_calls(
    text: &str,
    tools: &[Tool],
    protocols: &[ToolCallProtocol],
) -> Vec<(ToolCallProtocol, ToolCall)> {
    let mut parsed = Vec::new();
    let mut rest = text;

    while let Some((protocol, start)) = find_next_call_marker(rest, protocols) {
        let after_start = &rest[start + protocol.call_start().len()..];
        let Some(end) = after_start.find(protocol.call_end()) else {
            break;
        };

        let calls = match protocol {
            ToolCallProtocol::Lfm2 => lfm2::parse_lfm2_block(after_start[..end].trim()),
            ToolCallProtocol::Lfm3 => lfm3::parse_lfm3_block(after_start[..end].trim(), tools)
                .into_iter()
                .collect(),
            ToolCallProtocol::Qwen4 => qwen4::parse_qwen4_block(after_start[..end].trim(), tools)
                .into_iter()
                .collect(),
            ToolCallProtocol::Gemma => gemma::parse_gemma_block(after_start[..end].trim())
                .into_iter()
                .collect(),
            ToolCallProtocol::FunctionGemma => {
                gemma::parse_function_gemma_block(after_start[..end].trim())
                    .into_iter()
                    .collect()
            }
            // Untrimmed: the name hint runs up to the JSON marker. Reasoning
            // and text blocks of raw (undecoded) output land here too and
            // parse to nothing.
            ToolCallProtocol::Inkling => inkling::parse_inkling_block(&after_start[..end])
                .into_iter()
                .collect(),
        };

        for call in calls {
            let id = format!("call_{}", parsed.len());
            parsed.push((
                protocol,
                ToolCall {
                    id,
                    tool_type: "function".into(),
                    function: FunctionCall {
                        name: call.name,
                        arguments: call.arguments,
                    },
                },
            ));
        }

        rest = &after_start[end + protocol.call_end().len()..];
    }

    parsed
}

/// Strips supported tool-call and tool-response protocol blocks.
///
/// Complete blocks are removed with both markers. A trailing start marker
/// with no end marker is display garbage, so everything from that marker to
/// the end of the text is removed. Response blocks are stripped too because
/// models only emit response markers as protocol scaffolding — gemma-4 in
/// particular is trained to end a call turn with a bare `<|tool_response>`
/// opener for the runtime to fill in — never as answer text.
///
/// Inkling output is expected decoded, as xybrid returns it: there a model
/// header survives only on a tool-call block. Raw Inkling blocks would be
/// stripped whole, answer text included.
///
/// # Examples
///
/// ```
/// use xybrid_core::runtime_adapter::tool_call::strip_tool_calls;
///
/// let visible = strip_tool_calls(
///     "answer <|tool_call_start|>[weather(city='Paris')]<|tool_call_end|> done",
/// );
///
/// assert_eq!(visible, "answer  done");
///
/// let visible = strip_tool_calls(
///     r#"answer <|tool_call>call:weather{city:<|"|>Paris<|"|>}<tool_call|><|tool_response>"#,
/// );
///
/// assert_eq!(visible, "answer");
/// ```
pub fn strip_tool_calls(text: &str) -> String {
    const BLOCK_MARKERS: &[(&str, &str)] = &[
        (TOOL_CALL_START, TOOL_CALL_END),
        (TOOL_RESPONSE_START, TOOL_RESPONSE_END),
        (GEMMA_TOOL_CALL_START, GEMMA_TOOL_CALL_END),
        (GEMMA_TOOL_RESPONSE_START, GEMMA_TOOL_RESPONSE_END),
        (
            FUNCTION_GEMMA_DECLARATION_START,
            FUNCTION_GEMMA_DECLARATION_END,
        ),
        (FUNCTION_GEMMA_TOOL_CALL_START, FUNCTION_GEMMA_TOOL_CALL_END),
        (
            FUNCTION_GEMMA_TOOL_RESPONSE_START,
            FUNCTION_GEMMA_TOOL_RESPONSE_END,
        ),
        (LFM3_TOOL_CALL_START, LFM3_TOOL_CALL_END),
        (LFM3_TOOL_RESPONSE_START, LFM3_TOOL_RESPONSE_END),
        (INKLING_MESSAGE_MODEL, INKLING_END_MESSAGE),
    ];

    let mut output = String::new();
    let mut rest = text;

    loop {
        let next = BLOCK_MARKERS
            .iter()
            .filter_map(|(start, end)| rest.find(start).map(|index| (index, *start, *end)))
            .min_by_key(|(index, _, _)| *index);
        let Some((index, start, end)) = next else {
            break;
        };
        output.push_str(&rest[..index]);
        let after_start = &rest[index + start.len()..];
        let Some(end_index) = after_start.find(end) else {
            // Unclosed opener: everything from here on is protocol garbage.
            return output.trim().to_string();
        };
        rest = &after_start[end_index + end.len()..];
    }

    output.push_str(rest);
    output.trim().to_string()
}

/// Returns whether text contains any tool-family protocol marker.
///
/// Use this to distinguish "the model made no tool call" from "the model
/// attempted a tool call that failed to parse" when [`parse_tool_calls`]
/// returns an empty vector. Generic turn markers such as `<|im_end|>` are not
/// counted.
///
/// # Examples
///
/// ```
/// use xybrid_core::runtime_adapter::tool_call::has_tool_markers;
///
/// assert!(has_tool_markers("<|tool_call_start|>[weather()]"));
/// assert!(!has_tool_markers("plain assistant prose"));
/// ```
pub fn has_tool_markers(text: &str) -> bool {
    FAMILY_MARKERS.iter().any(|marker| text.contains(marker))
}

/// Composes a raw tool-call continuation prompt with tool responses.
///
/// ChatML/LFM2 prompts keep the legacy scaffold. LFM3 prompts, detected from
/// their tool list and thinking state, get one `tool` turn per response and
/// a fresh assistant turn in the base's thinking state. Qwen4 prompts,
/// detected from their opening reasoning-effort turn, get the same with the
/// bare content in each `tool` turn. Structured Gemma
/// prompts are detected from their declaration or turn markers; their tool
/// responses are appended directly after `prior_assistant_text` because
/// their templates emit no new model-turn header after a tool response.
/// Inkling prompts, detected from their opening system block, get the prior
/// turn written back as blocks, its end-of-sampling token and one
/// `<|message_tool|>` block per response; the model opens its next block
/// itself.
///
/// Crate-internal on purpose: callers drive continuations through
/// [`Envelope::tool_results`](crate::ir::Envelope::tool_results), not by
/// hand-composing raw prompts.
///
/// # Errors
///
/// Returns [`AdapterError::InvalidInput`] when responses do not exactly answer
/// the prior calls, `base_prompt` has no supported protocol markers, the
/// prior calls use LFM3's notation on a prompt that is neither LFM3's nor
/// Qwen4's (Qwen3.5 writes the same notation but frames tool results
/// differently), or the prior calls are Inkling's on a prompt that is not.
/// An Inkling prompt counts only Inkling call blocks. A Qwen4 turn replayed
/// with its reasoning counts only the calls after that reasoning.
pub(crate) fn compose_tool_continuation(
    base_prompt: &str,
    prior_assistant_text: &str,
    tool_responses_json: &str,
) -> Result<String, AdapterError> {
    let value: Value = serde_json::from_str(tool_responses_json).map_err(|err| {
        AdapterError::InvalidInput(format!("tool_responses_json must be valid json: {err}"))
    })?;
    let protocol = ToolCallProtocol::detect_from_prompt(base_prompt);
    let after_reasoning = match protocol {
        Some(ToolCallProtocol::Qwen4) => {
            qwen4::answer_after_reasoning(base_prompt, prior_assistant_text)
        }
        _ => None,
    };
    // An Inkling turn's calls are its own call blocks only: its text blocks
    // may quote another family's notation.
    let scanned = scan_tool_calls(
        after_reasoning.unwrap_or(prior_assistant_text),
        &[],
        match protocol {
            Some(ToolCallProtocol::Inkling) => &[ToolCallProtocol::Inkling],
            _ => ALL_PROTOCOLS,
        },
    );
    let call_protocols: Vec<ToolCallProtocol> = scanned.iter().map(|(p, _)| *p).collect();
    let calls: Vec<ToolCall> = scanned.into_iter().map(|(_, call)| call).collect();
    let responses = validate_tool_responses(&value, &calls)?;

    let protocol = protocol.ok_or_else(|| {
        AdapterError::InvalidInput(
            "could not detect a supported tool-call protocol in the rendered prompt; refusing \
             to substitute a ChatML continuation"
                .to_string(),
        )
    })?;
    // Which family wrote a call is read from the block it parsed from, not
    // from marker text the turn may quote (in an argument, say). Qwen4's
    // calls are `<tool_call>` blocks, which the scan reads as LFM3's.
    let frames_xml_calls = matches!(protocol, ToolCallProtocol::Lfm3 | ToolCallProtocol::Qwen4);
    if !frames_xml_calls && call_protocols.contains(&ToolCallProtocol::Lfm3) {
        return Err(AdapterError::InvalidInput(
            "the prior turn's <tool_call> calls come from a template whose tool-result framing \
             xybrid does not implement (only LFM3's and Qwen4's); refusing to substitute \
             another family's continuation"
                .to_string(),
        ));
    }
    if protocol != ToolCallProtocol::Inkling && call_protocols.contains(&ToolCallProtocol::Inkling)
    {
        return Err(AdapterError::InvalidInput(
            "the prior turn's calls are Inkling's but the rendered prompt is not; refusing to \
             substitute another family's continuation"
                .to_string(),
        ));
    }

    match protocol {
        ToolCallProtocol::Lfm2 => {
            lfm2::compose_chatml_continuation(base_prompt, prior_assistant_text, &responses)
        }
        ToolCallProtocol::Lfm3 => {
            lfm3::compose_lfm3_continuation(base_prompt, prior_assistant_text, &responses)
        }
        ToolCallProtocol::Qwen4 => qwen4::compose_qwen4_continuation(
            base_prompt,
            prior_assistant_text,
            after_reasoning.is_some(),
            &responses,
        ),
        ToolCallProtocol::Gemma => {
            gemma::compose_gemma_continuation(base_prompt, prior_assistant_text, &responses)
        }
        ToolCallProtocol::FunctionGemma => gemma::compose_function_gemma_continuation(
            base_prompt,
            prior_assistant_text,
            &responses,
        ),
        ToolCallProtocol::Inkling => {
            inkling::compose_inkling_continuation(base_prompt, prior_assistant_text, &responses)
        }
    }
}

fn validate_tool_responses(value: &Value, calls: &[ToolCall]) -> Result<Vec<Value>, AdapterError> {
    let responses = value.as_array().ok_or_else(|| {
        AdapterError::InvalidInput("tool_responses_json must be a json array".to_string())
    })?;

    if responses.is_empty() {
        return Err(AdapterError::InvalidInput(
            "tool_responses_json must contain at least one response".to_string(),
        ));
    }
    if calls.is_empty() {
        return Err(AdapterError::InvalidInput(
            "prior assistant text must contain tool calls".to_string(),
        ));
    }
    if responses.len() != calls.len() {
        return Err(AdapterError::InvalidInput(format!(
            "tool response count {} must match tool call count {}",
            responses.len(),
            calls.len()
        )));
    }

    let mut ordered = vec![None; calls.len()];
    for (response_index, response) in responses.iter().enumerate() {
        let object = response.as_object().ok_or_else(|| {
            AdapterError::InvalidInput(format!(
                "tool response at index {response_index} must be an object"
            ))
        })?;
        if !object.contains_key("content") {
            return Err(AdapterError::InvalidInput(format!(
                "tool response at index {response_index} must include content"
            )));
        }

        let explicit_call_id = object
            .get("call_id")
            .and_then(Value::as_str)
            .filter(|id| !id.is_empty());
        let call_index = if let Some(call_id) = explicit_call_id {
            calls
                .iter()
                .position(|call| call.id == call_id)
                .ok_or_else(|| {
                    AdapterError::InvalidInput(format!(
                        "tool response at index {response_index} references unknown call id {call_id}"
                    ))
                })?
        } else {
            response_index
        };
        let call = &calls[call_index];

        if ordered[call_index].is_some() {
            return Err(AdapterError::InvalidInput(format!(
                "tool call {} has duplicate responses",
                call.id
            )));
        }
        if let Some(name) = object
            .get("name")
            .and_then(Value::as_str)
            .filter(|name| !name.is_empty())
        {
            if name != call.function.name {
                return Err(AdapterError::InvalidInput(format!(
                    "tool response at index {response_index} names {name} but call {} names {}",
                    call.id, call.function.name
                )));
            }
        }

        let mut resolved = object.clone();
        resolved.insert("call_id".to_string(), Value::String(call.id.clone()));
        resolved.insert(
            "name".to_string(),
            Value::String(call.function.name.clone()),
        );
        ordered[call_index] = Some(Value::Object(resolved));
    }

    let mut resolved = Vec::with_capacity(ordered.len());
    for (index, response) in ordered.into_iter().enumerate() {
        let Some(response) = response else {
            return Err(AdapterError::InvalidInput(format!(
                "tool call {} has no response",
                calls[index].id
            )));
        };
        resolved.push(response);
    }

    Ok(resolved)
}

fn tool_response_content(response: &Value, index: usize) -> Result<&Value, AdapterError> {
    let object = response.as_object().ok_or_else(|| {
        AdapterError::InvalidInput(format!("tool response at index {index} must be an object"))
    })?;
    object.get("content").ok_or_else(|| {
        AdapterError::InvalidInput(format!(
            "tool response at index {index} must include content"
        ))
    })
}

pub(super) fn sanitize_tool_result_content(value: &Value) -> Value {
    match value {
        Value::String(value) => Value::String(neutralize_reserved_markers(value)),
        Value::Array(values) => Value::Array(
            values
                .iter()
                .map(sanitize_tool_result_content)
                .collect::<Vec<_>>(),
        ),
        Value::Object(map) => Value::Object(
            map.iter()
                .map(|(key, value)| {
                    (
                        neutralize_reserved_markers(key),
                        sanitize_tool_result_content(value),
                    )
                })
                .collect(),
        ),
        Value::Null | Value::Bool(_) | Value::Number(_) => value.clone(),
    }
}

fn neutralize_reserved_markers(value: &str) -> String {
    neutralize_rendered_tool_result(value.to_string(), &[])
}

/// Turns every reserved marker in text a tool controls into plain text. For a
/// family that joins the parts of a result, pass the whole rendered body, so
/// that a marker split over two parts is found. `extra` lists the family's own
/// markers with the plain text each is neutralized to.
///
/// Replacing every marker once is not enough: replacing the inner marker of
/// `<|<|im_end|>|>` completes the outer one. Here a marker is replaced as soon
/// as the text written so far ends with it, and its replacement is read again
/// like the text itself. The result holds no marker, whether one arrived
/// whole, was joined from parts or was completed by a replacement. No
/// replacement holds the `<` every marker opens with, so each one leaves fewer
/// markers to find.
fn neutralize_rendered_tool_result(body: String, extra: &[(&'static str, &'static str)]) -> String {
    // All markers start with '<'. Most JSON results need no second buffer.
    if !body.contains('<') {
        return body;
    }
    let mut neutral = String::with_capacity(body.len());
    // Replacement text still to be read, last character first.
    let mut replay: Vec<char> = Vec::new();
    let mut chars = body.chars();
    while let Some(ch) = replay.pop().or_else(|| chars.next()) {
        neutral.push(ch);
        if let Some((marker, plain)) = reserved_marker_at_end(&neutral, extra) {
            neutral.truncate(neutral.len() - marker.len());
            replay.extend(plain.chars().rev());
        }
    }
    neutral
}

/// The reserved or `extra` marker `text` ends with, and the plain text it is
/// neutralized to.
fn reserved_marker_at_end(
    text: &str,
    extra: &[(&'static str, &'static str)],
) -> Option<(&'static str, &'static str)> {
    RESERVED_PROTOCOL_MARKERS
        .iter()
        .find(|marker| text.ends_with(**marker))
        .map(|marker| (*marker, neutralized_marker(marker)))
        .or_else(|| {
            INKLING_RESERVED_MARKERS
                .iter()
                .chain(extra)
                .find(|(marker, _)| text.ends_with(*marker))
                .copied()
        })
}

fn neutralized_marker(marker: &str) -> &'static str {
    if marker == TOOL_CALL_START {
        "tool_call_start"
    } else if marker == TOOL_CALL_END {
        "tool_call_end"
    } else if marker == TOOL_RESPONSE_START {
        "tool_response_start"
    } else if marker == TOOL_RESPONSE_END {
        "tool_response_end"
    } else if marker == GEMMA_TOOL_CALL_START || marker == GEMMA_TOOL_CALL_END {
        "tool_call"
    } else if marker == GEMMA_TOOL_RESPONSE_START || marker == GEMMA_TOOL_RESPONSE_END {
        "tool_response"
    } else if marker == FUNCTION_GEMMA_DECLARATION_START || marker == FUNCTION_GEMMA_DECLARATION_END
    {
        "function_declaration"
    } else if marker == FUNCTION_GEMMA_TOOL_CALL_START || marker == FUNCTION_GEMMA_TOOL_CALL_END {
        "function_call"
    } else if marker == FUNCTION_GEMMA_TOOL_RESPONSE_START
        || marker == FUNCTION_GEMMA_TOOL_RESPONSE_END
    {
        "function_response"
    } else if marker == FUNCTION_GEMMA_STRING_DELIMITER || marker == "<|\"|>" {
        "string_delimiter"
    } else if marker == LFM3_TOOL_CALL_START || marker == LFM3_TOOL_CALL_END {
        "tool_call"
    } else if marker == LFM3_TOOL_RESPONSE_START || marker == LFM3_TOOL_RESPONSE_END {
        "tool_response"
    } else if marker == "<function=" {
        "function="
    } else if marker == "</function>" {
        "function"
    } else if marker == "<parameter=" {
        "parameter="
    } else if marker == "</parameter>" {
        "parameter"
    } else if marker == "<tools>" || marker == "</tools>" {
        "tools"
    } else if marker == "<additional_tools>" || marker == "</additional_tools>" {
        "additional_tools"
    } else if marker == "<think>" || marker == "</think>" {
        "think"
    } else if marker == "<|im_end|>" {
        "im_end"
    } else if marker == "<|im_start|>" {
        "im_start"
    } else if marker == "<turn|>"
        || marker == "<|turn>"
        || marker == "<start_of_turn>"
        || marker == "<end_of_turn>"
    {
        "turn"
    } else {
        "protocol_marker"
    }
}

/// Truncates `text` at the first supported turn marker and trims the tail.
///
/// The raw continuation path stops generation on protocol turn markers but,
/// unlike the chat path's stop-pattern cleanup, the backend's raw output keeps
/// the marker text. Cutting it here keeps response text clean and keeps the
/// next continuation protocol-faithful. Supported families do not legitimately
/// emit each other's turn markers as assistant content, so the combined marker
/// set is safe.
pub(crate) fn truncate_at_turn_marker(text: &mut String) {
    let cut = TURN_MARKERS
        .iter()
        .filter_map(|marker| text.find(marker))
        .min();
    if let Some(pos) = cut {
        text.truncate(pos);
        text.truncate(text.trim_end().len());
    }
}

fn find_next_call_marker(
    text: &str,
    protocols: &[ToolCallProtocol],
) -> Option<(ToolCallProtocol, usize)> {
    protocols
        .iter()
        .filter_map(|&protocol| {
            text.find(protocol.call_start())
                .map(|index| (protocol, index))
        })
        .min_by_key(|(_, index)| *index)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wrapped(content: &str) -> String {
        format!("{TOOL_CALL_START}{content}{TOOL_CALL_END}")
    }

    fn gemma_wrapped(content: &str) -> String {
        format!("{GEMMA_TOOL_CALL_START}{content}{GEMMA_TOOL_CALL_END}")
    }

    fn assert_invalid_input(result: Result<String, AdapterError>) {
        assert!(matches!(result, Err(AdapterError::InvalidInput(_))));
    }

    #[test]
    fn detect_from_template_returns_gemma_when_template_has_tool_block() {
        let template = "{% for tool in tools %}<|tool>{{ tool['function']['name'] }}";

        assert_eq!(
            ToolCallProtocol::detect_from_template(template),
            ToolCallProtocol::Gemma
        );
    }

    #[test]
    fn detect_from_template_returns_lfm2_for_chatml_tool_list_template() {
        let template = "List of tools: {{ tools | tojson }}";

        assert_eq!(
            ToolCallProtocol::detect_from_template(template),
            ToolCallProtocol::Lfm2
        );
    }

    #[test]
    fn detect_from_prompt_returns_lfm2_for_chatml_prompt() {
        let prompt = "<|im_start|>user
hi<|im_end|>
<|im_start|>assistant
";

        assert_eq!(
            ToolCallProtocol::detect_from_prompt(prompt),
            Some(ToolCallProtocol::Lfm2)
        );
    }

    #[test]
    fn detect_from_prompt_returns_gemma_for_turn_prompt() {
        let prompt = "<|turn>user
hi<turn|>
<|turn>model
";

        assert_eq!(
            ToolCallProtocol::detect_from_prompt(prompt),
            Some(ToolCallProtocol::Gemma)
        );
    }

    #[test]
    fn continuation_rejects_an_unrecognized_prompt_protocol() {
        let prior = wrapped("[weather(city='Paris')]");
        let responses = r#"[{"call_id":"call_0","name":"weather","content":{"temperature_c":21}}]"#;

        let result = compose_tool_continuation("plain prompt", &prior, responses);

        assert_invalid_input(result);
    }

    #[test]
    fn parse_mixed_protocols_number_calls_by_position() {
        let text = format!(
            "{}{}",
            wrapped("[first(x=1)]"),
            gemma_wrapped("call:second{y:2}")
        );

        let calls = parse_tool_calls(&text);

        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].id, "call_0");
        assert_eq!(calls[0].function.name, "first");
        assert_eq!(calls[1].id, "call_1");
        assert_eq!(calls[1].function.name, "second");
    }

    #[test]
    fn strip_removes_lfm2_and_gemma_blocks_in_one_text() {
        let text = format!(
            "before {} middle {} after",
            wrapped("[first(x=1)]"),
            gemma_wrapped("call:second{y:2}")
        );

        assert_eq!(strip_tool_calls(&text), "before  middle  after");
    }

    #[test]
    fn has_tool_markers_returns_true_for_lfm2_call_block() {
        let text = wrapped("[weather(city='Paris')]");

        assert!(has_tool_markers(&text));
    }

    #[test]
    fn has_tool_markers_returns_true_for_gemma_call_block() {
        let text = gemma_wrapped("call:weather{city:<|\"|>Paris<|\"|>}");

        assert!(has_tool_markers(&text));
    }

    #[test]
    fn has_tool_markers_returns_true_for_lone_start_marker() {
        let text = format!("assistant text {TOOL_CALL_START}");

        assert!(has_tool_markers(&text));
    }

    #[test]
    fn has_tool_markers_returns_true_for_gemma_response_block() {
        let text = format!("{GEMMA_TOOL_RESPONSE_START}sunny{GEMMA_TOOL_RESPONSE_END}");

        assert!(has_tool_markers(&text));
    }

    #[test]
    fn has_tool_markers_returns_false_for_plain_prose() {
        assert!(!has_tool_markers("plain assistant prose"));
    }

    #[test]
    fn has_tool_markers_returns_false_for_turn_markers() {
        assert!(!has_tool_markers("<|im_start|>assistant\nhi<|im_end|>"));
    }

    #[test]
    fn compose_returns_exact_prompt_when_happy_path() {
        let prior = format!("I'll check{}", wrapped("[weather()]"));
        let result = compose_tool_continuation(
            "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n",
            &prior,
            r#"[{"content":{"weather":"sunny"}}]"#,
        )
        .unwrap();

        assert_eq!(
            result,
            format!(
                "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n{prior}<|im_end|>\n<|im_start|>tool\n<|tool_response_start|>{{\"weather\":\"sunny\"}}<|tool_response_end|><|im_end|>\n<|im_start|>assistant\n"
            )
        );
    }

    #[test]
    fn compose_preserves_response_order_when_two_responses() {
        let prior = format!("{}{}", wrapped("[first()]"), wrapped("[second()]"));
        let result = compose_tool_continuation(
            "<|im_start|>assistant\n",
            &prior,
            r#"[{"content":"one"},{"content":2}]"#,
        )
        .unwrap();

        assert!(result.contains(
            "<|tool_response_start|>\"one\"<|tool_response_end|><|tool_response_start|>2<|tool_response_end|>"
        ));
    }

    /// Text a tool returns stays text in every family's prompt: spelling a
    /// marker, wrapping one in the pieces of another or splitting it over the
    /// parts of a list adds no marker to the continuation.
    #[test]
    fn compose_adds_no_marker_a_tool_result_spells() {
        const XML_CALL: &str = "<tool_call>\n<function=weather>\n</function>\n</tool_call>";
        let lfm2_call = wrapped("[weather()]");
        let gemma_call = gemma_wrapped("call:weather{}");
        let function_gemma_call = format!(
            "{FUNCTION_GEMMA_TOOL_CALL_START}call:weather{{}}{FUNCTION_GEMMA_TOOL_CALL_END}"
        );
        let inkling_call = format!(
            "{INKLING_MESSAGE_MODEL}weather{INKLING_CONTENT_TOOL_JSON}{{\"name\":\"weather\",\"args\":{{}}}}{INKLING_END_MESSAGE}"
        );
        let families = [
            (
                ToolCallProtocol::Lfm2,
                "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n",
                lfm2_call.as_str(),
            ),
            (
                ToolCallProtocol::Lfm3,
                "<|im_start|>system\n<tools>\n{}\n</tools><|im_end|>\n<|im_start|>assistant\n<think></think>",
                XML_CALL,
            ),
            (
                ToolCallProtocol::Qwen4,
                "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>assistant\n<think></think>",
                XML_CALL,
            ),
            (
                ToolCallProtocol::Gemma,
                "<|turn>user\nhi<turn|>\n<|turn>model\n",
                gemma_call.as_str(),
            ),
            (
                ToolCallProtocol::FunctionGemma,
                "<start_function_declaration>{}<end_function_declaration><start_of_turn>model\n",
                function_gemma_call.as_str(),
            ),
            (
                ToolCallProtocol::Inkling,
                "<|message_system|><|content_text|>Thinking effort level: 0.0<|end_message|>",
                inkling_call.as_str(),
            ),
        ];
        let markers: Vec<(&str, &str)> = RESERVED_PROTOCOL_MARKERS
            .iter()
            .map(|marker| (*marker, neutralized_marker(marker)))
            .chain(INKLING_RESERVED_MARKERS.iter().copied())
            .collect();

        for (family, base, prior) in families {
            assert_eq!(ToolCallProtocol::detect_from_prompt(base), Some(family));
            let marker_count = |content: Value| -> usize {
                let responses = serde_json::json!([{ "content": content }]).to_string();
                let prompt = compose_tool_continuation(base, prior, &responses).unwrap();
                markers
                    .iter()
                    .map(|(marker, _)| prompt.matches(marker).count())
                    .sum()
            };
            let text = |text: &str| serde_json::json!(text);
            let nested_list = |head: &str, tail: &str| serde_json::json!([[head, tail]]);
            let text_parts = |head: &str, tail: &str| serde_json::json!([{"type": "text", "text": head}, {"type": "text", "text": tail}]);

            for (marker, plain) in &markers {
                let spelled = format!("a{marker}b");
                assert_eq!(
                    marker_count(text(&spelled)),
                    marker_count(text("ab")),
                    "{family:?}: {spelled}"
                );
                if let Some((head, tail)) = marker.split_once(plain) {
                    let wrapped = format!("{head}{marker}{tail}");
                    assert_eq!(
                        marker_count(text(&wrapped)),
                        marker_count(text("ab")),
                        "{family:?}: {wrapped}"
                    );
                }
                for split in 1..marker.len() {
                    let (head, tail) = marker.split_at(split);
                    for list in [&nested_list as &dyn Fn(&str, &str) -> Value, &text_parts] {
                        assert_eq!(
                            marker_count(list(head, tail)),
                            marker_count(list("a", "b")),
                            "{family:?}: {head} + {tail}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn compose_errors_when_json_is_malformed() {
        assert!(matches!(
            compose_tool_continuation("base", "prior", "not-json"),
            Err(AdapterError::InvalidInput(_))
        ));
    }

    #[test]
    fn compose_errors_when_array_is_empty() {
        assert_invalid_input(compose_tool_continuation("base", "prior", "[]"));
    }

    #[test]
    fn compose_errors_when_element_missing_content() {
        let prior = wrapped("[weather()]");
        assert_invalid_input(compose_tool_continuation(
            "base",
            &prior,
            r#"[{"other":1}]"#,
        ));
    }

    #[test]
    fn compose_errors_when_prior_has_no_tool_calls() {
        assert_invalid_input(compose_tool_continuation(
            "base",
            "plain prior",
            r#"[{"content":1}]"#,
        ));
    }

    #[test]
    fn compose_errors_when_response_count_mismatches_calls() {
        let prior = format!("{}{}", wrapped("[first()]"), wrapped("[second()]"));

        assert_invalid_input(compose_tool_continuation(
            "base",
            &prior,
            r#"[{"content":"one"}]"#,
        ));
    }

    #[test]
    fn compose_errors_when_response_call_id_is_unknown() {
        let prior = wrapped("[weather()]");

        assert_invalid_input(compose_tool_continuation(
            "base",
            &prior,
            r#"[{"call_id":"call_99","content":"sunny"}]"#,
        ));
    }

    #[test]
    fn compose_errors_when_response_call_id_is_duplicate() {
        let prior = format!("{}{}", wrapped("[first()]"), wrapped("[second()]"));

        assert_invalid_input(compose_tool_continuation(
            "base",
            &prior,
            r#"[
                {"call_id":"call_0","content":"one"},
                {"call_id":"call_0","content":"two"}
            ]"#,
        ));
    }

    #[test]
    fn compose_errors_when_response_name_mismatches_call() {
        let prior = wrapped("[weather()]");

        assert_invalid_input(compose_tool_continuation(
            "base",
            &prior,
            r#"[{"call_id":"call_0","name":"wrong","content":"sunny"}]"#,
        ));
    }

    #[test]
    fn compose_orders_explicit_call_ids_by_prior_call_order() {
        let prior = format!("{}{}", wrapped("[first()]"), wrapped("[second()]"));
        let result = compose_tool_continuation(
            "<|im_start|>assistant\n",
            &prior,
            r#"[
                {"call_id":"call_1","name":"second","content":"two"},
                {"call_id":"call_0","name":"first","content":"one"}
            ]"#,
        )
        .unwrap();

        assert!(result.contains(
            "<|tool_response_start|>\"one\"<|tool_response_end|><|tool_response_start|>\"two\"<|tool_response_end|>"
        ));
    }

    #[test]
    fn truncate_cuts_at_first_turn_marker_and_trims() {
        let mut text = "the answer is 21 <|im_end|>\n<|im_start|>user\nmore".to_string();
        truncate_at_turn_marker(&mut text);
        assert_eq!(text, "the answer is 21");
    }

    #[test]
    fn truncate_leaves_marker_free_text_untouched() {
        let mut text = "plain answer".to_string();
        truncate_at_turn_marker(&mut text);
        assert_eq!(text, "plain answer");
    }

    #[test]
    fn truncate_keeps_tool_call_block_before_marker() {
        let mut text = format!("{}<|im_end|>", wrapped("[f(x=1)]"));
        truncate_at_turn_marker(&mut text);
        assert_eq!(text, wrapped("[f(x=1)]"));
        assert_eq!(parse_tool_calls(&text).len(), 1);
    }

    #[test]
    fn truncate_cuts_at_gemma_turn_markers() {
        let mut end_marker = "answer <turn|>\n<|turn>user\nnext".to_string();
        truncate_at_turn_marker(&mut end_marker);
        assert_eq!(end_marker, "answer");

        let mut start_marker = "answer <|turn>user\nnext".to_string();
        truncate_at_turn_marker(&mut start_marker);
        assert_eq!(start_marker, "answer");
    }
}
