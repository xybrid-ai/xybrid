//! Streaming-text post-processing shared across LLM backends.
//!
//! Pulls stop-pattern detection, `<think>...</think>` stripping, and
//! the safe-prefix buffer logic out of the individual backends so any
//! future engine (MLX, CoreML, ...) can reuse them. These concerns
//! are intrinsic to **chat-style model output**, not to any specific
//! engine — they belong above the engine layer.
//!
//! # Usage
//!
//! - Non-streaming path: call [`cut_at_stop`] and
//!   [`strip_thinking_tags`] on the full output text.
//! - Streaming path: instantiate [`StreamingTextFilter`] once, feed
//!   raw chunk text in via [`StreamingTextFilter::push`], end the turn
//!   with [`StreamingTextFilter::finish`], and emit whatever they
//!   return to the user callback.
//!
//! Engines that strip these internally (e.g. mistralrs) don't use
//! this module.
//!
//! Output framed differently (Inkling writes every part of its turn as a
//! message block) is split by its own blocks instead; see [`OutputFraming`].

use std::borrow::Cow;

use crate::gateway::{Tool, ToolCall};
use crate::runtime_adapter::tool_call::{
    decode_inkling_blocks, is_inkling_prompt, is_qwen4_prompt, parse_qwen4_turn_tool_calls,
    parse_tool_calls, parse_tool_calls_in, parse_tool_calls_with_tools, strip_tool_calls,
    InklingBlockDecoder, ToolCallProtocol, INKLING_TOOL_BLOCK_MARKERS, INKLING_TURN_END_MARKERS,
    TOOL_BLOCK_MARKERS, TURN_MARKERS,
};

/// Stop markers emitted by common chat templates:
/// - `<|im_end|>` / `<|im_start|>` / `<|endoftext|>`: ChatML (Qwen, Phi)
/// - `</s>`: Llama 2 style
/// - `<end_of_turn>`: Gemma 3 / Gemma 3n
/// - `<turn|>`: Gemma 4. The Gemma 4 GGUFs published as
///   `ggml-org/gemma-4-E2B-it-GGUF` decode the chat end-of-turn
///   special token to the literal string `<turn|>` rather than
///   `<end_of_turn>`. Confirmed against llama.cpp's own vocab table —
///   `vendor/llama.cpp/src/llama-vocab.cpp` lists `<turn|>` as a
///   `gemma4` EOG marker. Without this entry the marker leaks as the
///   trailing tail of caption text.
/// - `<end_of_utterance>`: SmolVLM / Idefics-style VLM chat templates
///   use this marker for user and assistant message boundaries. llama.cpp
///   detects SmolVLM templates from this marker and also treats it as an
///   EOT token, so Xybrid must filter the decoded literal as well.
///
/// Always check for these in addition to user-supplied stop sequences —
/// they're emitted by the chat template, not by the user. A framing adds its
/// own ([`OutputFraming::stop_patterns`]).
pub(crate) const CHAT_STOP_PATTERNS: &[&str] = &[
    "<|im_end|>",
    "<|im_start|>",
    "<|endoftext|>",
    "</s>",
    "<end_of_turn>",
    "<start_function_response>",
    "<turn|>",
    "<end_of_utterance>",
];

/// Fallback variants without the leading `<`, for models whose
/// tokenizer breaks the angle bracket off from the marker body.
///
/// Only safe to use in **final-text cleanup** — during streaming
/// these would false-positive on legitimate text that happens to
/// start with `|`. [`StreamingTextFilter`] does NOT include them.
/// Only a complete match counts: [`trim_partial_stop_suffix`] skips
/// them, because without the `<` their prefixes are ordinary text
/// (`end_of_turn>` starts with `e`).
///
/// NOTE: deliberately omits a `turn|>` entry. The marker body starts
/// with the very common letter `t`, and `trim_partial_stop_suffix`
/// would then trim any final answer ending in `t`, `tu`, `tur`, or
/// `turn` — see the test
/// `trim_partial_stop_suffix_does_not_chop_short_words_with_turn_marker`
/// below for the regression guard.
pub(crate) const CHAT_STOP_PATTERNS_BROKEN: &[&str] =
    &["|im_end|>", "|im_start|>", "|endoftext|>", "end_of_turn>"];

/// Whether `pattern` is a marker a chat template writes. Any other stop is
/// the caller's own, and its start is ordinary text (the "U" of "User:").
fn is_chat_marker(pattern: &str) -> bool {
    [CHAT_STOP_PATTERNS, TURN_MARKERS, INKLING_TURN_END_MARKERS]
        .iter()
        .any(|markers| markers.contains(&pattern))
}

/// How a chat turn's raw output is framed, read off the prompt it follows.
///
/// Every family but Inkling writes its turn as answer text, with reasoning in
/// a [`REASONING_BLOCK_MARKERS`] block and tool calls inline in any supported
/// notation. Inkling writes each part as its own message block: its turn is
/// split by those blocks ([`InklingBlockDecoder`]), so `<think>` or another
/// family's call notation inside a block is plain text, and only its own call
/// blocks are calls. A Qwen4 turn is plain output whose call blocks need the
/// family to be read in full, and the prompt says it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OutputFraming {
    /// Answer text with inline reasoning and tool-call blocks.
    Plain,
    /// A Qwen4 turn can call a tool from thinking it never closes. Its
    /// arguments can use Python spellings for booleans and null (`True`,
    /// `False`, `None`).
    Qwen4,
    /// Inkling message blocks.
    Inkling,
}

impl OutputFraming {
    /// The framing of the output generated after `prompt`.
    pub(crate) fn of_prompt(prompt: &str) -> Self {
        if is_inkling_prompt(prompt) {
            Self::Inkling
        } else if is_qwen4_prompt(prompt) {
            Self::Qwen4
        } else {
            Self::Plain
        }
    }

    /// Whether output in this framing can start inside a primed `<think>`.
    /// Inkling opens its own thinking blocks and is never primed.
    pub(crate) fn allows_think_priming(self) -> bool {
        self != Self::Inkling
    }

    /// Stop patterns this framing adds to [`CHAT_STOP_PATTERNS`]: Inkling's
    /// end-of-turn markers, which other families' output may quote.
    pub(crate) fn stop_patterns(self) -> &'static [&'static str] {
        match self {
            Self::Plain | Self::Qwen4 => &[],
            Self::Inkling => INKLING_TURN_END_MARKERS,
        }
    }

    /// The streaming filter for a turn in this framing. Feed it the output of
    /// [`Self::decoder`].
    ///
    /// Plain output is filtered for every recognized reasoning block,
    /// starting inside one when `primed`, and, with `suppress_tools`, for
    /// every family's tool-call blocks. So is Qwen4 output, where
    /// [`StreamingTextFilter::finish`] also settles thinking the turn never
    /// closed. Inkling's reasoning never reaches the filter (the decoder keeps
    /// it apart), and only its own call blocks are suppressed.
    pub(crate) fn streaming_filter(
        self,
        stop_patterns: Vec<String>,
        primed: bool,
        suppress_tools: bool,
    ) -> StreamingTextFilter {
        let filter = match self {
            Self::Plain | Self::Qwen4 if primed => {
                StreamingTextFilter::new_reasoning_primed(stop_patterns)
            }
            Self::Plain | Self::Qwen4 => StreamingTextFilter::new(stop_patterns),
            Self::Inkling => StreamingTextFilter::new(stop_patterns).for_inkling_blocks(),
        };
        let filter = if matches!(self, Self::Qwen4) {
            filter.for_qwen4_thinking()
        } else {
            filter
        };
        if suppress_tools {
            filter.with_tool_call_suppression()
        } else {
            filter
        }
    }

    /// Split a finished turn, already cut at its stop patterns, into the
    /// answer and the reasoning.
    ///
    /// Plain output goes through [`strip_and_capture_thinking_tags_primed`],
    /// Qwen4 output through [`split_qwen4_reasoning`].
    /// Inkling output is split by its blocks: the answer is its text and
    /// tool-call blocks, the reasoning its thinking blocks.
    pub(crate) fn split_reasoning(
        self,
        text: &str,
        primed: bool,
        truncated_by_budget: bool,
    ) -> (String, Option<String>) {
        match self {
            Self::Plain => {
                strip_and_capture_thinking_tags_primed(text, primed, truncated_by_budget)
            }
            Self::Qwen4 => split_qwen4_reasoning(text, primed, truncated_by_budget),
            Self::Inkling => {
                let turn = decode_inkling_blocks(text);
                let reasoning = turn.reasoning.trim();
                let reasoning = (!reasoning.is_empty()).then(|| reasoning.to_string());
                (turn.visible, reasoning)
            }
        }
    }

    /// The tool calls in an answer from [`Self::split_reasoning`]: every
    /// family's for plain output (a Qwen4 turn's with the scalars it spells
    /// Python's way typed), only Inkling's call blocks for Inkling's.
    pub(crate) fn parse_tool_calls(self, text: &str, tools: &[Tool]) -> Vec<ToolCall> {
        match self {
            Self::Plain => parse_tool_calls_with_tools(text, tools),
            Self::Qwen4 => parse_qwen4_turn_tool_calls(text, tools),
            Self::Inkling => parse_tool_calls_in(ToolCallProtocol::Inkling, text, tools),
        }
    }

    /// The calls to record on the turn's output for callers that only see
    /// its text (`GenerationOutput::tool_calls`). `None` for plain output,
    /// whose text any caller can parse; Inkling's are parsed here, where the
    /// framing is known. So are a Qwen4 turn's, whose text does not say that
    /// `True` is a boolean, when the request offered tools: without tools no
    /// caller reads calls, and the output stays what plain output is.
    pub(crate) fn output_tool_calls(self, text: &str, tools: &[Tool]) -> Option<Vec<ToolCall>> {
        match self {
            Self::Plain => None,
            Self::Qwen4 => (!tools.is_empty()).then(|| self.parse_tool_calls(text, tools)),
            Self::Inkling => Some(self.parse_tool_calls(text, tools)),
        }
    }

    /// A decoder for one streamed turn.
    pub(crate) fn decoder(self) -> FramingDecoder {
        FramingDecoder(match self {
            Self::Plain | Self::Qwen4 => None,
            Self::Inkling => Some(InklingBlockDecoder::new()),
        })
    }
}

/// Turns a streamed turn's raw chunks into the text its
/// [`OutputFraming::streaming_filter`] reads: plain output unchanged, an
/// Inkling turn's visible text (its reasoning is kept apart).
pub(crate) struct FramingDecoder(Option<InklingBlockDecoder>);

impl FramingDecoder {
    /// Decode the next raw chunk.
    pub(crate) fn push<'a>(&mut self, chunk: &'a str) -> Cow<'a, str> {
        match &mut self.0 {
            None => Cow::Borrowed(chunk),
            Some(decoder) => Cow::Owned(decoder.push(chunk).visible),
        }
    }

    /// The text still held back once the turn has ended.
    pub(crate) fn finish(&mut self) -> String {
        self.0
            .as_mut()
            .map(|decoder| decoder.finish().visible)
            .unwrap_or_default()
    }
}

/// Merge caller-supplied patterns with defaults, de-duplicated while
/// preserving caller order first.
pub(crate) fn merge_stop_patterns<S: AsRef<str>>(user: &[S], extras: &[&str]) -> Vec<String> {
    let mut out: Vec<String> = user.iter().map(|s| s.as_ref().to_string()).collect();
    for e in extras {
        if !out.iter().any(|s| s == e) {
            out.push((*e).to_string());
        }
    }
    out
}

/// The reasoning opener xybrid primes onto the assistant turn (see the
/// llama.cpp adapter's `THINK_PRIME`). The primed / dangling-close capture path
/// is keyed specifically on this pair — `<think>` is the only form xybrid primes.
const PRIMED_OPEN: &str = "<think>";
const PRIMED_CLOSE: &str = "</think>";

/// Delimit a Qwen4 tool call.
pub(super) const QWEN4_CALL_OPEN: &str = "<tool_call>";
pub(super) const QWEN4_CALL_CLOSE: &str = "</tool_call>";

/// A `</think>` that closes nothing, as an `(open, close)` pair: a block that
/// ends where it starts. Qwen4 output drops the tag and keeps the text around
/// it.
const STRAY_THINK_CLOSE: &[(&str, &str)] = &[(PRIMED_CLOSE, "")];

/// `(open, close)` delimiter pairs recognized as chain-of-thought / reasoning
/// blocks. A balanced block in any of these forms is captured into
/// `reasoning_content` and stripped from the answer, in both the non-streaming
/// final-cleanup pass ([`strip_and_capture_thinking_tags`]) and the streaming
/// filter ([`StreamingTextFilter`]). This is the single place to add a format.
///
/// - `<think>` — Qwen3 / DeepSeek-R1 / LFM2.5-thinking (the form xybrid primes).
/// - `<thinking>` — Anthropic-style reasoning.
/// - `<|channel>thought` … `<channel|>` — gemma-4's thought channel. Forward
///   coverage: xybrid runs gemma-4 with thinking disabled today (the raw-decode
///   backend has no channel parser), so these are derived from gemma-4's
///   template shape and are not yet exercised against a real reasoning-emitting
///   gemma-4 run. They won't false-positive on ordinary text; correct them here
///   once verified against a real channel-emitting model.
pub(crate) const REASONING_BLOCK_MARKERS: &[(&str, &str)] = &[
    (PRIMED_OPEN, PRIMED_CLOSE),
    ("<thinking>", "</thinking>"),
    ("<|channel>thought", "<channel|>"),
];

/// Strip every recognized reasoning block (see [`REASONING_BLOCK_MARKERS`])
/// from `text`.
///
/// An unclosed opening tag strips from the opener to end of string —
/// this is the partial-stream safety case for Qwen 3.5 and similar
/// models that emit reasoning blocks before the final answer.
///
/// This discards the reasoning text. Use [`strip_and_capture_thinking_tags`]
/// when the caller wants to surface the chain-of-thought (e.g. populate
/// `GenerationOutput::reasoning_content`).
pub(crate) fn strip_thinking_tags(text: &str) -> String {
    strip_and_capture_thinking_tags(text).0
}

/// Like [`strip_thinking_tags`], but also returns the captured reasoning
/// text instead of discarding it.
///
/// Returns `(clean, reasoning)` where `clean` is `text` with every
/// `<think>...</think>` block removed and `reasoning` is the concatenated
/// inner text of those blocks (multiple blocks joined by `\n`), or `None`
/// when the input contained no reasoning block. The `<think>` / `</think>`
/// delimiters themselves are not included in `reasoning`.
///
/// An unclosed opening tag contributes everything after `<think>` to
/// `reasoning` and strips it from `clean` — matching the partial-stream
/// truncation behavior of [`strip_thinking_tags`].
///
/// A **dangling close** — a `</think>` with no `<think>` before it — is also
/// captured: everything up to that `</think>` becomes reasoning. This is the
/// shape a thinking model produces when the opening `<think>` was primed into
/// the prompt (see the llama.cpp adapter's `THINK_PRIME`), so the model's
/// output is `reasoning</think>answer`. Handling it here means every caller —
/// streaming and non-streaming — recovers reasoning without knowing whether the
/// tag was primed.
pub(crate) fn strip_and_capture_thinking_tags(text: &str) -> (String, Option<String>) {
    let mut clean = text.to_string();
    let mut reasoning = String::new();

    // Dangling close(es): a primed `</think>` with no `<think>` before it (the
    // opening tag was primed into the prompt). Keyed specifically on the primed
    // pair — `<think>` is the only form xybrid primes. Peel each leading
    // reasoning segment before the balanced-block pass. Looping handles a model
    // that emits more than one dangling close (repetition / multiple primed
    // turns) — each would otherwise leak into the answer.
    while let Some(close) = clean.find(PRIMED_CLOSE) {
        // Stop once a `<think>` opens before the next close: that's a balanced
        // block, handled by the pass below.
        if clean.find(PRIMED_OPEN).is_some_and(|open| open < close) {
            break;
        }
        push_reasoning(&mut reasoning, &clean[..close]);
        clean.replace_range(..close + PRIMED_CLOSE.len(), "");
    }

    // Balanced blocks in any recognized marker form: repeatedly strip the
    // earliest opener across all markers together with its matching close.
    loop {
        let Some((start, open, close)) = REASONING_BLOCK_MARKERS
            .iter()
            .filter_map(|&(open, close)| clean.find(open).map(|pos| (pos, open, close)))
            .min_by_key(|&(pos, ..)| pos)
        else {
            break;
        };

        let inner_start = start + open.len();
        if let Some(end_rel) = clean[inner_start..].find(close) {
            let inner_end = inner_start + end_rel;
            push_reasoning(&mut reasoning, &clean[inner_start..inner_end]);
            clean.replace_range(start..inner_end + close.len(), "");
        } else {
            // Unclosed opener — everything after it is reasoning (partial-stream
            // safety; the model is still mid-thought).
            push_reasoning(&mut reasoning, &clean[inner_start..]);
            clean.truncate(start);
            break;
        }
    }

    // A whitespace-only block (e.g. a thinking model that opened and closed with
    // nothing in between) is not reasoning — surface `None` so callers don't show
    // an empty reasoning section.
    let reasoning = reasoning.trim();
    let reasoning = (!reasoning.is_empty()).then(|| reasoning.to_string());
    (clean, reasoning)
}

/// Whether output generated after `prompt` starts inside a reasoning block:
/// the prompt ends in the `<think>` opener, primed by the llama.cpp adapter
/// (`THINK_PRIME`) or written by the chat template itself (LFM3 with thinking
/// on, including its tool continuations). The model's reasoning then carries
/// no opener of its own.
///
/// The chat paths' double-prime guard applies the same test before appending
/// `THINK_PRIME`. LFM3's thinking-off state (`<think></think>`) is closed, and
/// raw codec-TTS prompts never end in `<think>`.
pub(crate) fn is_reasoning_primed(prompt: &str) -> bool {
    prompt.trim_end().ends_with(PRIMED_OPEN)
}

/// Like [`strip_and_capture_thinking_tags`], for output generated from a
/// reasoning-primed prompt (the llama.cpp adapter's `THINK_PRIME`). The opener
/// lives in the prompt, so output whose budget ran out before `</think>` is
/// mid-thought prose with no marker at all — indistinguishable from an answer
/// without the priming bit. Reconstructing the opener only for budget-truncated
/// output keeps marker-bearing behavior identical to the unprimed pass while
/// preserving a naturally terminated markerless answer. A rare true
/// mid-thought EOS is therefore surfaced as answer text rather than silently
/// hiding it, which is the safer failure mode for callers.
pub(crate) fn strip_and_capture_thinking_tags_primed(
    text: &str,
    primed: bool,
    truncated_by_budget: bool,
) -> (String, Option<String>) {
    if !primed || !truncated_by_budget {
        return strip_and_capture_thinking_tags(text);
    }
    let mut reconstructed = String::with_capacity(PRIMED_OPEN.len() + text.len());
    reconstructed.push_str(PRIMED_OPEN);
    reconstructed.push_str(text);
    strip_and_capture_thinking_tags(&reconstructed)
}

/// Split a finished Qwen4 turn into the answer and the reasoning.
///
/// The model may call a tool without closing its thinking first, so a call in
/// thinking the turn never closes is one it makes, and stays in the answer for
/// the tool parser. In thinking that does close, a call is one the model only
/// quotes, say from a page that asks for it, and must not run. llama.cpp ends
/// the thinking at the `<tool_call>` token itself. The text here cannot tell
/// that token from a model spelling the tag, so the end of the turn decides.
///
/// The streaming filter does the splitting, so batch and streamed output
/// agree. A turn with neither a `</think>` nor a call is split like plain
/// output, which keeps the markerless-answer and budget-truncation rules of
/// [`strip_and_capture_thinking_tags_primed`].
fn split_qwen4_reasoning(
    text: &str,
    primed: bool,
    truncated_by_budget: bool,
) -> (String, Option<String>) {
    let close = text.find(PRIMED_CLOSE);
    if close.is_none() && qwen4_call_starts(text).next().is_none() {
        return strip_and_capture_thinking_tags_primed(text, primed, truncated_by_budget);
    }

    // As for plain output, a `</think>` ahead of every other marker closes
    // reasoning even if the prompt was not seen to open it. Only a finished
    // turn can tell: a stream has already shown that text.
    let dangling = close.is_some_and(|close| {
        let before = &text[..close];
        !before.contains(PRIMED_OPEN) && !in_qwen4_call(before)
    });
    let mut filter = OutputFraming::Qwen4.streaming_filter(Vec::new(), primed || dangling, false);
    filter.push_qwen4(text);
    filter.finish_qwen4(truncated_by_budget);
    let reasoning = filter.reasoning;
    let reasoning = (!reasoning.is_empty()).then_some(reasoning);
    (filter.cumulative_text, reasoning)
}

/// Where the Qwen4 tool calls in `text` start: at each `<tool_call>` a
/// function block follows. Any other `<tool_call>` is text about the tag.
pub(super) fn qwen4_call_starts(text: &str) -> impl Iterator<Item = usize> + '_ {
    text.match_indices(QWEN4_CALL_OPEN)
        .filter(|(start, open)| {
            text[start + open.len()..]
                .trim_start()
                .starts_with("<function=")
        })
        .map(|(start, _)| start)
}

/// Whether the text ahead of a reasoning marker leaves the marker inside an
/// open Qwen4 tool call. There it is an argument the model wrote, and the call
/// must reach the tool parser unchanged.
fn in_qwen4_call(before: &str) -> bool {
    qwen4_call_starts(before)
        .last()
        .is_some_and(|start| !before[start..].contains(QWEN4_CALL_CLOSE))
}

/// [`in_qwen4_call`] for the marker at `at` in a finished turn, where it is
/// known whether the call around the marker came together.
fn in_finished_qwen4_call(text: &str, at: usize) -> bool {
    qwen4_call_starts(&text[..at]).any(|start| {
        text[start..].find(QWEN4_CALL_CLOSE).is_some_and(|close| {
            let end = start + close + QWEN4_CALL_CLOSE.len();
            end > at
                && !parse_tool_calls_in(ToolCallProtocol::Qwen4, &text[start..end], &[]).is_empty()
        })
    })
}

/// Where a reasoning block that is still open when its Qwen4 turn ends stops
/// being reasoning: the end of the reasoning in `text` and the start of what
/// follows it. `None` when it is reasoning to the end.
fn unclosed_qwen4_thinking_end(
    text: &str,
    close: &str,
    truncated_by_budget: bool,
) -> Option<(usize, usize)> {
    // The filter passed over this tag inside a call that never came together,
    // so it was the close.
    let closed = text
        .match_indices(close)
        .map(|(at, _)| at)
        .find(|&at| !in_finished_qwen4_call(text, at));
    if let Some(at) = closed {
        return Some((at, at + close.len()));
    }
    if close != PRIMED_CLOSE {
        return None;
    }

    let mut calls = qwen4_call_starts(text);
    let call = if truncated_by_budget {
        // The thinking may have gone on to close, past a call it quotes. Only
        // a turn cut off in its calls was making them.
        calls.find(|&start| strip_tool_calls(&text[start..]).is_empty())
    } else {
        calls.next()
    };
    call.map(|start| (start, start))
}

/// Append one reasoning block, separating consecutive blocks with a newline.
fn push_reasoning(buf: &mut String, block: &str) {
    if !buf.is_empty() {
        buf.push('\n');
    }
    buf.push_str(block);
}

/// Truncate `text` at its first stop. Returns `true` if a stop was found and
/// truncated.
///
/// The first stop to complete ends the text, whatever follows it: a stream has
/// to end there too. If it completes inside what may be a longer stop, that one
/// goes as well: with the stops `"END"` and `"[END]"`, `"x[END"` is cut to `"x"`.
///
/// An empty pattern is skipped, as the native llama.cpp loop skips one:
/// it would match at offset 0 and erase the whole text.
pub(crate) fn truncate_at_first_stop<S: AsRef<str>>(text: &mut String, patterns: &[S]) -> bool {
    let patterns = || patterns.iter().map(AsRef::as_ref);
    let first = patterns()
        .filter(|pattern| !pattern.is_empty())
        .filter_map(|pattern| {
            text.find(pattern)
                .map(|start| (start + pattern.len(), start))
        })
        .min();
    let Some((end, start)) = first else {
        return false;
    };
    let longer = patterns().filter(|pattern| !CHAT_STOP_PATTERNS_BROKEN.contains(pattern));
    let longer = find_potential_stop_start(&text[..end], longer);
    text.truncate(longer.map_or(start, |longer| longer.min(start)));
    true
}

/// Cut a finished turn's `text` where its answer ends: in front of its first
/// complete stop or, without one, of a stop it ends inside (see
/// [`trim_partial_stop_suffix`]). Returns whether it held a complete stop.
///
/// The final text and the end of a stream both go through here, so that they
/// agree.
pub(crate) fn cut_at_stop<S: AsRef<str>>(
    text: &mut String,
    patterns: &[S],
    truncated_by_budget: bool,
) -> bool {
    let stopped = truncate_at_first_stop(text, patterns);
    if !stopped {
        trim_partial_stop_suffix(text, patterns, truncated_by_budget);
    }
    stopped
}

/// Trim a trailing partial-stop suffix from `text` — e.g. remove
/// `<|im_` when the full pattern is `<|im_end|>`. Complete matches
/// are the job of [`truncate_at_first_stop`].
///
/// A caller's stop is trimmed only when `truncated_by_budget`: the budget may
/// have cut the stop short. A turn that ended any other way was not going to
/// complete it, so its text is kept: with the stop `"User:"`,
/// `"It needs a GPU"` came back as `"It needs a GP"`. Chat markers are trimmed
/// however the turn ended.
///
/// [`CHAT_STOP_PATTERNS_BROKEN`] entries are skipped: their prefixes are
/// ordinary text, and `end_of_turn>` trimmed the `e` off every answer
/// ending in one (`"true"` came back as `"tru"`).
///
/// Returns whether it trimmed anything.
fn trim_partial_stop_suffix<S: AsRef<str>>(
    text: &mut String,
    patterns: &[S],
    truncated_by_budget: bool,
) -> bool {
    let patterns = patterns.iter().map(AsRef::as_ref).filter(|pattern| {
        !CHAT_STOP_PATTERNS_BROKEN.contains(pattern)
            && (truncated_by_budget || is_chat_marker(pattern))
    });
    let Some(start) = find_potential_stop_start(text, patterns) else {
        return false;
    };
    text.truncate(start);
    true
}

/// Stateful text filter for a streaming generation loop.
///
/// Feed raw chunk text in via [`Self::push`]; the filter returns the
/// portion that's safe to emit to the user callback, holding back
/// any trailing bytes that could turn into a stop pattern once more
/// chunks arrive. It also transparently suppresses reasoning blocks in any
/// recognized form (see [`REASONING_BLOCK_MARKERS`]) and stops emitting once a
/// complete stop pattern is observed (see [`Self::is_stopped`]).
///
/// After [`Self::is_stopped`] returns `true`, further `push` calls
/// are no-ops and return `None`. The backend should still drain the
/// engine's stream, but nothing further will be emitted upward.
pub(crate) struct StreamingTextFilter {
    stop_patterns: Vec<String>,
    cumulative_text: String,
    last_emitted_len: usize,
    /// The close marker of the reasoning block currently being suppressed, or
    /// `None` when not inside a block. Holds the specific closer to wait for so
    /// mixed marker forms (`</think>`, `</thinking>`, `<channel|>`) don't confuse
    /// each other.
    active_reasoning_close: Option<&'static str>,
    hit_stop_pattern: bool,
    reasoning: String,
    suppress_tool_call_blocks: bool,
    saw_tool_call_block: bool,
    /// The reasoning delimiters recognized in the text:
    /// [`REASONING_BLOCK_MARKERS`], or none for Inkling, whose reasoning
    /// never reaches the filter.
    reasoning_markers: &'static [(&'static str, &'static str)],
    /// The tool-call blocks suppressed, and the one protocol whose calls they
    /// must parse as (`None`: every family's).
    tool_block_markers: &'static [(&'static str, &'static str, bool)],
    tool_protocol: Option<ToolCallProtocol>,
    /// Whether this is a Qwen4 turn (see [`Self::for_qwen4_thinking`]).
    qwen4_thinking: bool,
    /// Qwen4 only: the text of the reasoning block still open. It never enters
    /// `cumulative_text`, so nothing there is private.
    open_reasoning: String,
}

impl StreamingTextFilter {
    pub fn new(mut stop_patterns: Vec<String>) -> Self {
        // An empty pattern is not a stop (the native llama.cpp loop drops one
        // too); every text contains it, so it would end the stream before the
        // first chunk.
        stop_patterns.retain(|pattern| !pattern.is_empty());
        Self {
            stop_patterns,
            cumulative_text: String::new(),
            last_emitted_len: 0,
            active_reasoning_close: None,
            hit_stop_pattern: false,
            reasoning: String::new(),
            suppress_tool_call_blocks: false,
            saw_tool_call_block: false,
            reasoning_markers: REASONING_BLOCK_MARKERS,
            tool_block_markers: TOOL_BLOCK_MARKERS,
            tool_protocol: None,
            qwen4_thinking: false,
            open_reasoning: String::new(),
        }
    }

    /// Construct a filter for a turn whose `<think>` channel was primed into
    /// the prompt (thinking models — see the llama.cpp adapter's `THINK_PRIME`).
    ///
    /// The model's output begins with reasoning and *no* opening tag, so the
    /// filter starts already inside the think block: it suppresses the reasoning
    /// from the emit stream and captures it, resuming emission after the model's
    /// `</think>`.
    pub fn new_reasoning_primed(stop_patterns: Vec<String>) -> Self {
        Self {
            // Start inside the primed `<think>` block, waiting for its close.
            active_reasoning_close: Some(PRIMED_CLOSE),
            ..Self::new(stop_patterns)
        }
    }

    /// Suppress complete tool-protocol blocks (and hold back potential
    /// marker prefixes) from the emitted stream. Enabled only for requests
    /// that offered tools.
    pub fn with_tool_call_suppression(mut self) -> Self {
        self.suppress_tool_call_blocks = true;
        self
    }

    /// Filter an Inkling turn's visible text: recognize no reasoning
    /// delimiters (`<think>` there is answer text) and, with tool
    /// suppression, only Inkling's own call blocks.
    pub fn for_inkling_blocks(mut self) -> Self {
        self.reasoning_markers = &[];
        self.tool_block_markers = INKLING_TOOL_BLOCK_MARKERS;
        self.tool_protocol = Some(ToolCallProtocol::Inkling);
        self
    }

    /// Filter a Qwen4 turn: the push that closes a block also emits the text
    /// after it, and [`Self::finish`] settles a block nothing closed.
    fn for_qwen4_thinking(mut self) -> Self {
        self.qwen4_thinking = true;
        self
    }

    /// Whether a complete stop pattern has been observed.
    pub fn is_stopped(&self) -> bool {
        self.hit_stop_pattern
    }

    /// Whether a complete tool-*call* block was suppressed. Response blocks
    /// don't count: they are protocol scaffolding, not calls.
    pub fn saw_tool_call_block(&self) -> bool {
        self.saw_tool_call_block
    }

    /// The reasoning text captured from recognized reasoning blocks (see
    /// [`REASONING_BLOCK_MARKERS`]) seen so far, or `None` if the stream emitted
    /// no closed reasoning block.
    ///
    /// Only blocks that have been *closed* (their close marker arrived) are
    /// captured here — an unclosed trailing block is suppressed from the
    /// emit stream but not surfaced as reasoning, since the streaming filter
    /// can't tell a still-open block from a malformed one. Backends that run
    /// a final [`strip_and_capture_thinking_tags`] pass over the full decoded
    /// text recover the unclosed tail there.
    pub fn reasoning(&self) -> Option<&str> {
        (!self.reasoning.is_empty()).then_some(self.reasoning.as_str())
    }

    /// Cumulative text up to the last emission point. Use this to
    /// populate `PartialToken.cumulative_text` on user callbacks —
    /// it always ends where the last emitted chunk ended.
    pub fn cumulative_emitted(&self) -> &str {
        &self.cumulative_text[..self.last_emitted_len]
    }

    /// Push a raw chunk. Returns `Some(safe_text)` if new content is
    /// ready for the user callback; `None` if the chunk is fully
    /// held back (partial stop prefix, inside a reasoning block, or
    /// after a stop has been observed).
    pub fn push(&mut self, chunk: &str) -> Option<String> {
        if self.hit_stop_pattern {
            return None;
        }

        if self.qwen4_thinking {
            self.push_qwen4(chunk);
            return self.emit_pending();
        }

        self.cumulative_text.push_str(chunk);

        // Enter a reasoning block? Detect the earliest opener among the
        // recognized marker forms and remember its matching close.
        if self.active_reasoning_close.is_none() {
            let scan_start = self.last_emitted_len;
            if let Some((pos, close)) = self
                .reasoning_markers
                .iter()
                .filter_map(|&(open, close)| {
                    self.cumulative_text[scan_start..]
                        .find(open)
                        .map(|rel| (scan_start + rel, close))
                })
                .min_by_key(|&(pos, _)| pos)
            {
                self.active_reasoning_close = Some(close);
                self.last_emitted_len = pos;
            }
        }

        if let Some(close) = self.active_reasoning_close {
            if self.cumulative_text.contains(close) {
                self.active_reasoning_close = None;
                let (clean, reasoning) = strip_and_capture_thinking_tags(&self.cumulative_text);
                if let Some(block) = reasoning {
                    push_reasoning(&mut self.reasoning, &block);
                }
                self.cumulative_text = clean;
                // After stripping, last_emitted_len may point past end.
                self.last_emitted_len = self.last_emitted_len.min(self.cumulative_text.len());
            }
            return None;
        }

        self.emit_pending()
    }

    /// End the turn. Returns the text that only its end releases: what more
    /// text could have turned into a tag or a stop, as far as [`cut_at_stop`]
    /// keeps it, and what follows thinking a Qwen4 turn never closed (see
    /// [`split_qwen4_reasoning`]).
    pub fn finish(&mut self, truncated_by_budget: bool) -> Option<String> {
        if self.hit_stop_pattern {
            return None;
        }
        if self.qwen4_thinking {
            self.finish_qwen4(truncated_by_budget);
        }
        if self.active_reasoning_close.is_some() {
            return None;
        }
        if self.suppress_tool_call_blocks {
            self.suppress_complete_tool_blocks();
        }
        let mut pending = self.cumulative_text.split_off(self.last_emitted_len);
        self.hit_stop_pattern = cut_at_stop(&mut pending, &self.stop_patterns, truncated_by_budget);
        self.cumulative_text.push_str(&pending);
        self.emit_up_to(self.cumulative_text.len())
    }

    /// Emit the pending text that is safe to show while the turn goes on:
    /// complete tool blocks are suppressed, a stop pattern ends the text, and a
    /// tail that could still become a tag or a stop is held back.
    fn emit_pending(&mut self) -> Option<String> {
        if self.suppress_tool_call_blocks {
            self.suppress_complete_tool_blocks();
        }

        // Complete stop pattern observed? Cut at the first one, as the
        // final-text cleanup does. The chunk that completes a stop can carry
        // text ahead of it ("The" completes the stop "he"), and all of that
        // text is emitted. Later pushes return nothing.
        //
        // Only pending text is searched. Emitted text starts no stop: it was
        // not held back, or a block followed it that has been taken out since.
        let mut pending = self.cumulative_text.split_off(self.last_emitted_len);
        self.hit_stop_pattern = truncate_at_first_stop(&mut pending, &self.stop_patterns);
        let stops = self.stop_patterns.iter().map(String::as_str);
        let potential_stop_start = find_potential_stop_start(&pending, stops);
        self.cumulative_text.push_str(&pending);

        // A thought opened after all of this text, so none of it can still
        // become a stop or a tag.
        if self.hit_stop_pattern || self.active_reasoning_close.is_some() {
            return self.emit_up_to(self.cumulative_text.len());
        }

        let held = [
            potential_stop_start.map(|start| self.last_emitted_len + start),
            self.potential_tag_start(),
        ];
        let safe_end = held.into_iter().flatten().min();
        self.emit_up_to(safe_end.unwrap_or(self.cumulative_text.len()))
    }

    /// Emit the pending text in front of `end` and of a tool block that is
    /// still open.
    fn emit_up_to(&mut self, mut end: usize) -> Option<String> {
        if self.suppress_tool_call_blocks {
            if let Some(start) = self.open_tool_block_start() {
                end = end.min(start);
            }
        }
        if end > self.last_emitted_len {
            let safe = self.cumulative_text[self.last_emitted_len..end].to_string();
            self.last_emitted_len = end;
            Some(safe)
        } else {
            None
        }
    }

    /// Add a Qwen4 chunk: its reasoning to `reasoning`, once the block holding
    /// it closes, and all other text to `cumulative_text`. One chunk can open
    /// and close several blocks, up to the whole turn.
    fn push_qwen4(&mut self, chunk: &str) {
        let mut text = Cow::Borrowed(chunk);
        loop {
            if let Some(close) = self.active_reasoning_close {
                // A new closer can only start in the new text or in a partial
                // marker at the old tail. Never rescan a long thought per token.
                let overlap = close.len().saturating_sub(1);
                let start = self.open_reasoning.len().saturating_sub(overlap);
                let start = self.open_reasoning.floor_char_boundary(start);
                self.open_reasoning.push_str(&text);
                let end = self.open_reasoning[start..]
                    .match_indices(close)
                    .map(|(at, _)| start + at)
                    .find(|&at| !in_qwen4_call(&self.open_reasoning[..at]));
                let Some(end) = end else {
                    return;
                };
                text = Cow::Owned(self.end_open_reasoning(end, end + close.len()));
            } else {
                self.cumulative_text.push_str(&text);
                let Some((start, open, close)) = self.next_qwen4_marker() else {
                    return;
                };
                text = Cow::Owned(self.cumulative_text.split_off(start + open.len()));
                self.cumulative_text.truncate(start);
                self.active_reasoning_close = Some(close);
            }
        }
    }

    /// The first reasoning marker in the pending Qwen4 text, as
    /// `(start, open, close)`.
    fn next_qwen4_marker(&self) -> Option<(usize, &'static str, &'static str)> {
        let text = self.cumulative_text.as_str();
        self.reasoning_markers
            .iter()
            .chain(STRAY_THINK_CLOSE)
            .flat_map(|&(open, close)| {
                text[self.last_emitted_len..]
                    .match_indices(open)
                    .map(move |(start, _)| (self.last_emitted_len + start, open, close))
            })
            .filter(|&(start, ..)| !in_qwen4_call(&text[..start]))
            .min_by_key(|&(start, ..)| start)
    }

    /// Settle a Qwen4 turn that ended inside a reasoning block. What follows
    /// the reasoning can open a block that the turn did not close either.
    fn finish_qwen4(&mut self, truncated_by_budget: bool) {
        while let Some(close) = self.active_reasoning_close {
            match unclosed_qwen4_thinking_end(&self.open_reasoning, close, truncated_by_budget) {
                Some((end, rest)) => {
                    let rest = self.end_open_reasoning(end, rest);
                    self.push_qwen4(&rest);
                }
                None => self.capture_open_reasoning(),
            }
        }
    }

    /// Close the open Qwen4 block at `end` and return its text from `rest` on,
    /// which is not reasoning.
    fn end_open_reasoning(&mut self, end: usize, rest: usize) -> String {
        let rest = self.open_reasoning.split_off(rest);
        self.open_reasoning.truncate(end);
        self.capture_open_reasoning();
        rest
    }

    /// Close the open Qwen4 block and keep its text as reasoning, without the
    /// `<think>` a primed turn may repeat.
    fn capture_open_reasoning(&mut self) {
        self.active_reasoning_close = None;
        let block = std::mem::take(&mut self.open_reasoning);
        let block = block.trim();
        let block = block
            .strip_prefix(PRIMED_OPEN)
            .unwrap_or(block)
            .trim_start();
        if !block.is_empty() {
            push_reasoning(&mut self.reasoning, block);
        }
    }

    fn suppress_complete_tool_blocks(&mut self) {
        let mut scan_start = self.last_emitted_len;
        loop {
            let search = &self.cumulative_text[scan_start..];
            let Some((relative_start, start, end, is_call_block)) =
                find_next_tool_block(search, self.tool_block_markers)
            else {
                break;
            };
            let start_index = scan_start + relative_start;
            let after_start_index = start_index + start.len();
            let Some(relative_end) = self.cumulative_text[after_start_index..].find(end) else {
                break;
            };
            let remove_end = after_start_index + relative_end + end.len();

            if is_call_block && !self.parses_as_call(&self.cumulative_text[start_index..remove_end])
            {
                scan_start = remove_end;
                continue;
            }

            self.cumulative_text
                .replace_range(start_index..remove_end, "");
            // `last_emitted_len <= start_index` holds by construction here
            // (`scan_start` begins at the emit boundary and only advances),
            // so the removal can't strand the boundary past the end — and it
            // must NOT advance to `start_index` either: text between the
            // boundary and the removed block is still pending emission.
            if is_call_block {
                self.saw_tool_call_block = true;
            }
            scan_start = start_index;
        }
    }

    /// Where a tag this filter splits the turn by could begin at the tail, so
    /// one split across chunks isn't emitted before it is recognized.
    fn potential_tag_start(&self) -> Option<usize> {
        let text = self.cumulative_text.as_str();
        let tools = if self.suppress_tool_call_blocks {
            self.tool_block_markers
        } else {
            &[]
        };
        let stray_close = if self.qwen4_thinking {
            STRAY_THINK_CLOSE
        } else {
            &[]
        };
        [
            find_potential_tool_start(text, tools),
            find_potential_reasoning_start(text, self.reasoning_markers),
            find_potential_reasoning_start(text, stray_close),
        ]
        .into_iter()
        .flatten()
        .min()
    }

    /// Whether a complete call block holds a call this filter suppresses.
    fn parses_as_call(&self, block: &str) -> bool {
        match self.tool_protocol {
            Some(protocol) => !parse_tool_calls_in(protocol, block, &[]).is_empty(),
            None => !parse_tool_calls(block).is_empty(),
        }
    }

    fn open_tool_block_start(&self) -> Option<usize> {
        let mut scan_start = self.last_emitted_len;
        loop {
            let search = &self.cumulative_text[scan_start..];
            let (relative_start, start, end, _) =
                find_next_tool_block(search, self.tool_block_markers)?;
            let start_index = scan_start + relative_start;
            let after_start_index = start_index + start.len();
            let Some(relative_end) = self.cumulative_text[after_start_index..].find(end) else {
                return Some(start_index);
            };
            scan_start = after_start_index + relative_end + end.len();
        }
    }
}

/// Find the position where a potential partial-stop prefix begins at
/// the tail of `text`, if any. Kept internal — callers use
/// [`StreamingTextFilter`] or [`cut_at_stop`] instead.
///
/// Per pattern the LONGEST matching tail prefix wins, and across patterns the
/// earliest hold position wins: holding less than the longest match emits
/// text that a later chunk can complete into a stop pattern *behind* the
/// emission boundary (the user sees the start of the stop, and the stream runs
/// past it: only pending text is searched). Comparison is
/// byte-wise so a multi-byte UTF-8 stop pattern can't slice mid-char; the
/// returned hold is then rounded down to a char boundary (holding more is
/// always safe, and callers slice `text` at this position).
fn find_potential_stop_start<'a>(
    text: &str,
    patterns: impl Iterator<Item = &'a str>,
) -> Option<usize> {
    let text_bytes = text.as_bytes();
    patterns
        .filter_map(|pattern| {
            let pattern = pattern.as_bytes();
            (1..=pattern.len())
                .rev()
                .find(|&prefix_len| text_bytes.ends_with(&pattern[..prefix_len]))
                .map(|prefix_len| text.len() - prefix_len)
        })
        .min()
        .map(|mut start| {
            while start > 0 && !text.is_char_boundary(start) {
                start -= 1;
            }
            start
        })
}

fn find_next_tool_block(
    text: &str,
    markers: &'static [(&'static str, &'static str, bool)],
) -> Option<(usize, &'static str, &'static str, bool)> {
    markers
        .iter()
        .filter_map(|(start, end, is_call_block)| {
            text.find(start)
                .map(|position| (position, *start, *end, *is_call_block))
        })
        .min_by_key(|(position, _, _, _)| *position)
}

fn find_potential_tool_start(text: &str, markers: &[(&str, &str, bool)]) -> Option<usize> {
    markers
        .iter()
        .filter_map(|(start, _, _)| potential_suffix_start(text, start))
        .min()
}

/// Position where a partial reasoning-opener prefix begins at the tail of
/// `text`, if any — so a reasoning marker split across chunks is held back
/// rather than leaked to the emit stream. Mirrors [`find_potential_tool_start`].
fn find_potential_reasoning_start(text: &str, markers: &[(&str, &str)]) -> Option<usize> {
    markers
        .iter()
        .filter_map(|(open, _)| potential_suffix_start(text, open))
        .min()
}

fn potential_suffix_start(text: &str, pattern: &str) -> Option<usize> {
    let mut start = None;
    for prefix_len in 1..=pattern.len() {
        let prefix = &pattern[..prefix_len];
        if text.ends_with(prefix) {
            start = Some(text.len() - prefix_len);
        }
    }
    start
}

/// Where the thinking in a Qwen4 turn ends, batch and streamed.
#[cfg(test)]
mod qwen4_thinking_tests {
    use super::*;

    const CALL: &str = "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>";

    /// An argument that spells the markers a turn is split by.
    const MARKED: &str = "keep <tool_call> then <think> and </think> literal Δ";

    /// Checks one finished turn: its chunks as given, joined into one, and one
    /// character at a time. `answer` is the final text, call XML included, and
    /// `shown` what the stream emits when tools were offered. `reasoning` is
    /// empty for a turn without any.
    fn check(primed: bool, chunks: &[&str], answer: &str, shown: &str, reasoning: &str) {
        check_turn(primed, false, chunks, answer, shown, reasoning);
    }

    /// [`check`] for a turn the budget may have cut short.
    fn check_turn(
        primed: bool,
        truncated: bool,
        chunks: &[&str],
        answer: &str,
        shown: &str,
        reasoning: &str,
    ) {
        let turn = chunks.concat();
        let reasoning = (!reasoning.is_empty()).then_some(reasoning);
        assert_eq!(
            OutputFraming::Qwen4.split_reasoning(&turn, primed, truncated),
            (answer.to_string(), reasoning.map(str::to_string))
        );
        // A streamed continuation splits its answer a second time.
        assert_eq!(
            OutputFraming::Qwen4.split_reasoning(answer, false, truncated),
            (answer.to_string(), None)
        );
        let characters: Vec<&str> = turn.split_inclusive(|_: char| true).collect();
        for chunks in [chunks, &[turn.as_str()], characters.as_slice()] {
            for (suppress_tools, shown) in [(false, answer), (true, shown)] {
                let mut filter =
                    OutputFraming::Qwen4.streaming_filter(Vec::new(), primed, suppress_tools);
                let mut emitted: String = chunks
                    .iter()
                    .filter_map(|chunk| filter.push(chunk))
                    .collect();
                emitted.extend(filter.finish(truncated));
                assert_eq!(emitted, shown, "{chunks:?}");
                assert_eq!(filter.cumulative_emitted(), shown, "{chunks:?}");
                assert_eq!(filter.reasoning(), reasoning, "{chunks:?}");
                assert_eq!(filter.saw_tool_call_block(), shown != answer, "{chunks:?}");
            }
        }
    }

    /// With no visible delta, the backend relies on the suppression flag
    /// to keep the raw call out of the recovered answer and terminal text.
    #[test]
    fn a_call_only_turn_prevents_answer_recovery() {
        check(true, &["thinking Δ", CALL], CALL, "", "thinking Δ");
        check(true, &["thinking Δ</think>", CALL], CALL, "", "thinking Δ");
    }

    /// The block opens in the prompt or in the output, and ends at `</think>`
    /// or, when the turn never writes one, at the call itself.
    #[test]
    fn a_tool_call_ends_thinking_the_turn_never_closes() {
        let call = &CALL["<tool_".len()..];
        for (primed, chunks) in [
            (
                true,
                vec!["weighing", " it</thi", "nk><tool_", call, "Done."],
            ),
            (true, vec!["weighing", " it<tool_", call, "Done."]),
            (
                false,
                vec!["<thi", "nk>weighing it</thi", "nk><tool_", call, "Done."],
            ),
            (false, vec!["<thi", "nk>weighing it<tool_", call, "Done."]),
        ] {
            check(
                primed,
                &chunks,
                &format!("{CALL}Done."),
                "Done.",
                "weighing it",
            );
        }
    }

    /// Text before, between and after the calls is answer text, and a second
    /// block is reasoning again.
    #[test]
    fn text_around_the_calls_is_answer_text() {
        check(
            false,
            &[
                "Let me look. <think>first",
                CALL,
                " And ",
                "<think>second",
                CALL,
                " Done.",
            ],
            &format!("Let me look. {CALL} And {CALL} Done."),
            "Let me look.  And  Done.",
            "first\nsecond",
        );
    }

    /// A call the model quotes while it thinks is not one it makes. It must
    /// not reach the tool parser, and the thinking after it must not reach the
    /// user.
    #[test]
    fn a_call_in_thinking_that_closes_is_only_quoted() {
        let thinks_in_arguments = CALL.replace("Paris", "a </think> b <think> c");
        let marked = CALL.replace("Paris", MARKED);
        for call in [CALL, thinks_in_arguments.as_str(), marked.as_str()] {
            for after in ["", " but nobody asked for that, so I will not."] {
                check(
                    true,
                    &["The page wants ", call, after, "</thi", "nk>It is late."],
                    "It is late.",
                    "It is late.",
                    &format!("The page wants {call}{after}"),
                );
            }
        }
        // The turn's own call still counts.
        check(
            true,
            &["Not this one: ", CALL, "</think>", CALL],
            CALL,
            "",
            &format!("Not this one: {CALL}"),
        );
    }

    /// Thinking that talks about the notation goes on to its `</think>`.
    #[test]
    fn mentioning_the_notation_does_not_end_thinking() {
        for thought in [
            "They ask what <tool_call> means. I will guess.",
            "It looks like <tool_call>\n<function=name> and so on.",
            "It ends with </tool_call>, I think.",
        ] {
            check(
                true,
                &[thought, "</think>It opens a call."],
                "It opens a call.",
                "It opens a call.",
                thought,
            );
        }
        // Also when the prompt was not seen to open the thinking.
        assert_eq!(
            OutputFraming::Qwen4.split_reasoning(
                "They ask what <tool_call> means.</think>It opens a call.",
                false,
                false
            ),
            (
                "It opens a call.".to_string(),
                Some("They ask what <tool_call> means.".to_string())
            )
        );
    }

    /// Think tags in the arguments of the turn's calls are the model's text,
    /// also behind a `<tool_call>` the argument spells itself. With thinking on
    /// or off, the calls reach the tool parser with their arguments unchanged.
    #[test]
    fn think_tags_in_an_argument_stay_in_the_call() {
        for value in [
            "a </think> b <think> c",
            "<tool_call> then </think> <think>",
            MARKED,
        ] {
            let calls = format!("{}{CALL}", CALL.replace("Paris", value));
            for close in ["", "</think>"] {
                check(true, &["weighing", close, &calls], &calls, "", "weighing");
            }
            check(false, &[&calls], &calls, "", "");

            let arguments: Vec<String> = OutputFraming::Qwen4
                .parse_tool_calls(&calls, &[])
                .into_iter()
                .map(|call| call.function.arguments)
                .collect();
            assert_eq!(
                arguments,
                [value, "Paris"].map(|city| serde_json::json!({ "city": city }).to_string())
            );
        }
    }

    /// The start of a tag is text in a turn that ended without the rest of it,
    /// whatever ended the turn.
    #[test]
    fn a_finished_answer_shows_the_start_of_a_tag() {
        for answer in ["if x <th", "a </thi", "a <tool_"] {
            for truncated in [false, true] {
                check_turn(false, truncated, &[answer], answer, answer, "");
                let thinking = ["weighing</think>", answer];
                check_turn(true, truncated, &thinking, answer, answer, "weighing");
            }
        }
    }

    /// The budget can cut a thought short after a quoted call, so there a call
    /// counts only when nothing but calls follows it.
    #[test]
    fn a_thought_the_budget_cut_short_makes_no_call() {
        let cut = format!("The page wants {CALL} but nobody ask");
        check_turn(true, true, &[&cut], "", "", &cut);

        let unfinished = "<tool_call>\n<function=get";
        for calls in [
            CALL.to_string(),
            format!("{CALL}\n{CALL}"),
            format!("{CALL}{unfinished}"),
        ] {
            let split =
                OutputFraming::Qwen4.split_reasoning(&format!("weighing{calls}"), true, true);
            assert_eq!(split, (calls, Some("weighing".to_string())));
        }
    }

    /// Without a close the stream shows nothing, and how the turn ended
    /// decides: the text is the answer, or reasoning the budget cut short.
    #[test]
    fn thinking_without_a_close_keeps_its_fallback() {
        let split = |turn, truncated| OutputFraming::Qwen4.split_reasoning(turn, true, truncated);
        for turn in ["weighing <tool_ca", "They ask what <tool_call> means."] {
            for truncated in [false, true] {
                let mut filter = OutputFraming::Qwen4.streaming_filter(Vec::new(), true, true);
                assert_eq!(filter.push(turn), None);
                assert_eq!(filter.reasoning(), None);
                assert_eq!(filter.finish(truncated), None);
                assert!(!filter.saw_tool_call_block());
            }
            assert_eq!(split(turn, false), (turn.to_string(), None));
            assert_eq!(split(turn, true), (String::new(), Some(turn.to_string())));
        }

        // A call the budget or a stop sequence cut short has still ended the
        // thinking.
        for truncated in [false, true] {
            assert_eq!(
                split("weighing<tool_call>\n<function=get", truncated),
                (
                    "<tool_call>\n<function=get".to_string(),
                    Some("weighing".to_string())
                )
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn primed_strip_captures_markerless_mid_thought_as_reasoning() {
        // Budget exhausted before `</think>`: the whole output is still inside
        // the primed think channel, so none of it is answer text.
        let (clean, reasoning) =
            strip_and_capture_thinking_tags_primed("Okay, so I need to count rooks", true, true);
        assert_eq!(clean, "");
        assert_eq!(reasoning.as_deref(), Some("Okay, so I need to count rooks"));
    }

    #[test]
    fn primed_strip_matches_dangling_close_behavior_for_completed_thoughts() {
        let (clean, reasoning) =
            strip_and_capture_thinking_tags_primed("first the plan</think>the answer", true, true);
        assert_eq!(clean, "the answer");
        assert_eq!(reasoning.as_deref(), Some("first the plan"));
    }

    #[test]
    fn primed_strip_matches_dangling_close_behavior_after_natural_termination() {
        let (clean, reasoning) =
            strip_and_capture_thinking_tags_primed("first the plan</think>the answer", true, false);
        assert_eq!(clean, "the answer");
        assert_eq!(reasoning.as_deref(), Some("first the plan"));
    }

    #[test]
    fn primed_strip_whitespace_only_thought_is_not_reasoning() {
        let (clean, reasoning) = strip_and_capture_thinking_tags_primed("   \n ", true, true);
        assert_eq!(clean, "");
        assert_eq!(reasoning, None);
    }

    #[test]
    fn prompt_ending_in_an_open_think_is_reasoning_primed() {
        // xybrid's own prime, and the channel an LFM3 continuation with
        // thinking on reopens.
        assert!(is_reasoning_primed(
            "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n"
        ));
        assert!(is_reasoning_primed(
            "</tool_response><|im_end|>\n<|im_start|>assistant\n<think>"
        ));
    }

    #[test]
    fn prompt_without_an_open_think_is_not_reasoning_primed() {
        for prompt in [
            // LFM3 with thinking off pre-fills a closed channel.
            "<|im_start|>assistant\n<think></think>",
            // A ChatML continuation opens a fresh turn.
            "<|im_start|>tool\n<|tool_response_start|>{}<|tool_response_end|><|im_end|>\n<|im_start|>assistant\n",
            // A replayed thought earlier in the prompt does not count.
            "<|im_start|>assistant\n<think>plan</think>answer<|im_end|>\n<|im_start|>user\n",
            // A codec-TTS raw prompt.
            "user: Convert the text to speech:<|TEXT_PROMPT_START|>hi<|TEXT_PROMPT_END|>\nassistant:<|SPEECH_GENERATION_START|>",
            "",
        ] {
            assert!(!is_reasoning_primed(prompt), "{prompt:?}");
        }
    }

    #[test]
    fn unprimed_strip_leaves_markerless_text_as_answer() {
        let (clean, reasoning) =
            strip_and_capture_thinking_tags_primed("just an answer", false, false);
        assert_eq!(clean, "just an answer");
        assert_eq!(reasoning, None);
    }

    #[test]
    fn strip_thinking_tags_removes_closed_blocks() {
        assert_eq!(
            strip_thinking_tags("before<think>hidden</think>after"),
            "beforeafter"
        );
    }

    #[test]
    fn strip_thinking_tags_removes_multiple_blocks() {
        assert_eq!(
            strip_thinking_tags("a<think>x</think>b<think>y</think>c"),
            "abc"
        );
    }

    #[test]
    fn strip_thinking_tags_truncates_unclosed_block() {
        assert_eq!(
            strip_thinking_tags("visible<think>still reasoning"),
            "visible"
        );
    }

    #[test]
    fn strip_thinking_tags_passthrough_no_tags() {
        assert_eq!(strip_thinking_tags("nothing to see"), "nothing to see");
    }

    #[test]
    fn capture_thinking_tags_returns_inner_reasoning() {
        let (clean, reasoning) =
            strip_and_capture_thinking_tags("before<think>hidden</think>after");
        assert_eq!(clean, "beforeafter");
        assert_eq!(reasoning.as_deref(), Some("hidden"));
    }

    #[test]
    fn capture_thinking_tags_joins_multiple_blocks() {
        let (clean, reasoning) =
            strip_and_capture_thinking_tags("a<think>x</think>b<think>y</think>c");
        assert_eq!(clean, "abc");
        assert_eq!(reasoning.as_deref(), Some("x\ny"));
    }

    #[test]
    fn capture_thinking_tags_unclosed_block_captured() {
        let (clean, reasoning) = strip_and_capture_thinking_tags("visible<think>still reasoning");
        assert_eq!(clean, "visible");
        assert_eq!(reasoning.as_deref(), Some("still reasoning"));
    }

    #[test]
    fn capture_thinking_tags_none_when_absent() {
        let (clean, reasoning) = strip_and_capture_thinking_tags("plain answer");
        assert_eq!(clean, "plain answer");
        assert_eq!(reasoning, None);
    }

    #[test]
    fn capture_anthropic_thinking_block() {
        // Anthropic-style `<thinking>...</thinking>`.
        let (clean, reasoning) =
            strip_and_capture_thinking_tags("<thinking>step by step</thinking>The answer is 4.");
        assert_eq!(clean, "The answer is 4.");
        assert_eq!(reasoning.as_deref(), Some("step by step"));
    }

    #[test]
    fn capture_gemma4_thought_channel() {
        // gemma-4's flipped-pipe thought channel `<|channel>thought ... <channel|>`.
        let (clean, reasoning) = strip_and_capture_thinking_tags(
            "<|channel>thought\nchecking divisors<channel|>97 is prime.",
        );
        assert_eq!(clean, "97 is prime.");
        assert_eq!(reasoning.as_deref(), Some("checking divisors"));
    }

    #[test]
    fn capture_think_and_thinking_are_distinct_markers() {
        // `<think>` is not a false prefix of `<thinking>` (the `>` disambiguates),
        // so a `<thinking>` block is captured whole, not mis-split.
        let (clean, reasoning) =
            strip_and_capture_thinking_tags("<thinking>outer <think> mention</thinking>done");
        assert_eq!(clean, "done");
        assert_eq!(reasoning.as_deref(), Some("outer <think> mention"));
    }

    #[test]
    fn capture_thinking_tags_dangling_close_is_primed_reasoning() {
        // Shape a thinking model produces when `<think>` was primed into the
        // prompt: reasoning, a closing tag, then the answer — no opening tag.
        let (clean, reasoning) =
            strip_and_capture_thinking_tags("let me work it out</think>The answer is 8.");
        assert_eq!(clean, "The answer is 8.");
        assert_eq!(reasoning.as_deref(), Some("let me work it out"));
    }

    #[test]
    fn capture_thinking_tags_multiple_dangling_closes_all_stripped() {
        // A model that repeats `</think>` must not leak the later ones into the
        // answer — every leading dangling close is peeled as reasoning.
        let (clean, reasoning) =
            strip_and_capture_thinking_tags("first</think>second</think>answer");
        assert_eq!(clean, "answer");
        assert_eq!(reasoning.as_deref(), Some("first\nsecond"));
    }

    #[test]
    fn capture_thinking_tags_empty_block_is_none() {
        // A thinking model can open and immediately close the block with only
        // whitespace inside — that's not reasoning worth surfacing.
        let (clean, reasoning) = strip_and_capture_thinking_tags("<think>\n\n</think>\n\nHello!");
        assert_eq!(clean.trim(), "Hello!");
        assert_eq!(reasoning, None);

        // Same, primed/dangling shape.
        let (clean, reasoning) = strip_and_capture_thinking_tags("\n</think>\nHello!");
        assert_eq!(clean.trim(), "Hello!");
        assert_eq!(reasoning, None);
    }

    #[test]
    fn capture_thinking_tags_no_close_keeps_answer() {
        // Primed but the model never closed `</think>` (e.g. answered directly).
        // The answer must NOT be eaten as reasoning.
        let (clean, reasoning) =
            strip_and_capture_thinking_tags_primed("The answer is 8.", true, false);
        assert_eq!(clean, "The answer is 8.");
        assert_eq!(reasoning, None);
    }

    #[test]
    fn streaming_filter_reasoning_primed_suppresses_and_captures() {
        let mut f = StreamingTextFilter::new_reasoning_primed(vec![]);
        // Reasoning streams in with no opening tag — all suppressed.
        assert_eq!(f.push("checking divisors "), None);
        assert_eq!(f.push("none divide it"), None);
        // Closing tag ends the reasoning; the answer streams normally after.
        assert_eq!(f.push("</think>"), None);
        assert_eq!(f.push("97 is prime."), Some("97 is prime.".to_string()));
        assert_eq!(f.reasoning(), Some("checking divisors none divide it"));
    }

    #[test]
    fn streaming_filter_suppresses_complete_lfm2_tool_block_mid_stream() {
        let (start, end, _) = TOOL_BLOCK_MARKERS[0];
        let mut f = StreamingTextFilter::new(vec![]).with_tool_call_suppression();

        assert_eq!(f.push("I will check "), Some("I will check ".to_string()));
        assert_eq!(f.push(start), None);
        assert_eq!(f.push("[get_weather(city=\"Paris\")]"), None);
        assert_eq!(f.push(end), None);
        assert_eq!(f.push(" now."), Some(" now.".to_string()));

        assert_eq!(f.cumulative_emitted(), "I will check  now.");
        assert!(f.saw_tool_call_block());
    }

    #[test]
    fn streaming_filter_suppresses_complete_valid_tool_call_block() {
        let (start, end, _) = TOOL_BLOCK_MARKERS[0];
        let mut f = StreamingTextFilter::new(vec![]).with_tool_call_suppression();

        assert_eq!(
            f.push(&format!(
                "before {start}[get_weather(city=\"Paris\")]{end} after"
            )),
            Some("before  after".to_string())
        );

        assert_eq!(f.cumulative_emitted(), "before  after");
        assert!(f.saw_tool_call_block());
    }

    #[test]
    fn streaming_filter_emits_complete_invalid_tool_call_block() {
        let (start, end, _) = TOOL_BLOCK_MARKERS[0];
        let mut f = StreamingTextFilter::new(vec![]).with_tool_call_suppression();
        let block = format!("{start}not a real call{end}");

        assert_eq!(
            f.push(&format!("before {block} after")),
            Some(format!("before {block} after"))
        );

        assert_eq!(f.cumulative_emitted(), format!("before {block} after"));
        assert!(!f.saw_tool_call_block());
    }

    #[test]
    fn streaming_filter_suppresses_complete_gemma_tool_call_block() {
        let (start, end, _) = TOOL_BLOCK_MARKERS[1];
        let mut f = StreamingTextFilter::new(vec![]).with_tool_call_suppression();

        assert_eq!(f.push("Checking "), Some("Checking ".to_string()));
        assert_eq!(
            f.push(&format!(
                "{start}call:get_weather{{city:<|\"|>Paris<|\"|>}}{end}"
            )),
            None
        );
        assert_eq!(f.push("done"), Some("done".to_string()));

        assert_eq!(f.cumulative_emitted(), "Checking done");
        assert!(f.saw_tool_call_block());
    }

    /// LFM3's call block, streamed in the token pieces the model produces:
    /// nothing of it reaches the callback, prose on either side does.
    #[test]
    fn streaming_filter_suppresses_lfm3_tool_block_split_across_tokens() {
        let mut f = StreamingTextFilter::new(vec![]).with_tool_call_suppression();

        assert_eq!(f.push("Checking."), Some("Checking.".to_string()));
        for piece in [
            "<tool_call>",
            "\n",
            "<function=",
            "get",
            "_weather",
            ">\n",
            "<parameter=",
            "city",
            ">\nParis\n",
            "</parameter>",
            "\n",
            "</function>",
            "\n",
            "</tool_call>",
        ] {
            assert_eq!(f.push(piece), None, "{piece:?} must not reach the callback");
        }
        assert_eq!(f.push(" Done."), Some(" Done.".to_string()));

        assert_eq!(f.cumulative_emitted(), "Checking. Done.");
        assert!(f.saw_tool_call_block());
    }

    /// A reasoning-primed LFM3 stream closes its thinking before the call:
    /// neither the reasoning nor the call block is emitted.
    #[test]
    fn streaming_filter_hides_lfm3_reasoning_and_tool_block() {
        let mut f = StreamingTextFilter::new_reasoning_primed(vec![]).with_tool_call_suppression();

        assert_eq!(f.push("The user wants the weather."), None);
        assert_eq!(f.push("</think>"), None);
        assert_eq!(
            f.push("<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>"),
            None
        );

        assert_eq!(f.cumulative_emitted(), "");
        assert_eq!(f.reasoning(), Some("The user wants the weather."));
        assert!(f.saw_tool_call_block());
    }

    #[test]
    fn streaming_filter_holds_back_split_tool_start_marker() {
        let (start, end, _) = TOOL_BLOCK_MARKERS[0];
        let mut f = StreamingTextFilter::new(vec![]).with_tool_call_suppression();

        assert_eq!(f.push("before "), Some("before ".to_string()));
        assert_eq!(f.push(&start[..5]), None);
        assert_eq!(f.cumulative_emitted(), "before ");
        assert_eq!(
            f.push(&format!("{}[f()]{}", &start[5..], end)),
            None,
            "held marker head and complete block must stay suppressed"
        );
        assert_eq!(f.push(" after"), Some(" after".to_string()));

        assert_eq!(f.cumulative_emitted(), "before  after");
    }

    #[test]
    fn streaming_filter_holds_partial_tool_start_marker_until_stream_end() {
        let (start, _, _) = TOOL_BLOCK_MARKERS[0];
        let mut f = StreamingTextFilter::new(vec![]).with_tool_call_suppression();

        assert_eq!(f.push("before "), Some("before ".to_string()));
        assert_eq!(f.push(&start[..8]), None);
        assert_eq!(f.cumulative_emitted(), "before ");

        // The final text keeps it too: no tool call follows.
        assert_eq!(f.finish(true), Some(start[..8].to_string()));
        assert!(!f.saw_tool_call_block());
    }

    #[test]
    fn streaming_filter_drops_unclosed_gemma_tool_response_opener() {
        let (start, _, _) = TOOL_BLOCK_MARKERS[2];
        let mut f = StreamingTextFilter::new(vec![]).with_tool_call_suppression();

        assert_eq!(f.push("answer"), Some("answer".to_string()));
        assert_eq!(f.push(start), None);
        assert_eq!(f.push("response:get_weather{"), None);
        assert_eq!(f.finish(false), None);

        assert_eq!(f.cumulative_emitted(), "answer");
        assert!(!f.saw_tool_call_block());
    }

    #[test]
    fn streaming_filter_without_tool_suppression_emits_call_block_verbatim() {
        let (start, end, _) = TOOL_BLOCK_MARKERS[0];
        let mut f = StreamingTextFilter::new(vec![]);

        let block = format!("{start}[get_weather(city=\"Paris\")]{end}");
        assert_eq!(f.push("before "), Some("before ".to_string()));
        assert_eq!(f.push(&block), Some(block.clone()));
        assert_eq!(f.push(" after"), Some(" after".to_string()));

        assert_eq!(f.cumulative_emitted(), format!("before {block} after"));
        assert!(!f.saw_tool_call_block());
    }

    #[test]
    fn streaming_filter_saw_tool_call_block_excludes_response_blocks() {
        let (call_start, call_end, _) = TOOL_BLOCK_MARKERS[1];
        let (response_start, response_end, _) = TOOL_BLOCK_MARKERS[2];

        let mut response_only = StreamingTextFilter::new(vec![]).with_tool_call_suppression();
        assert_eq!(
            response_only.push(&format!(
                "{response_start}response:get_weather{{ok:true}}{response_end}"
            )),
            None
        );
        assert!(!response_only.saw_tool_call_block());

        let mut with_call = StreamingTextFilter::new(vec![]).with_tool_call_suppression();
        assert_eq!(
            with_call.push(&format!("{call_start}call:get_weather{{}}{call_end}")),
            None
        );
        assert!(with_call.saw_tool_call_block());
    }

    #[test]
    fn streaming_filter_reasoning_primed_and_tool_suppression_compose() {
        let (start, end, _) = TOOL_BLOCK_MARKERS[0];
        let mut f = StreamingTextFilter::new_reasoning_primed(vec![]).with_tool_call_suppression();

        assert_eq!(f.push("thinking"), None);
        assert_eq!(f.push("</think>"), None);
        assert_eq!(f.push(" visible "), Some(" visible ".to_string()));
        assert_eq!(f.push(&format!("{start}[f()]{end}")), None);
        assert_eq!(f.push("done"), Some("done".to_string()));

        assert_eq!(f.reasoning(), Some("thinking"));
        assert_eq!(f.cumulative_emitted(), " visible done");
        assert!(f.saw_tool_call_block());
    }

    #[test]
    fn merge_stop_patterns_deduplicates() {
        let user = ["<|im_end|>".to_string(), "CUSTOM".to_string()];
        let got = merge_stop_patterns(&user, CHAT_STOP_PATTERNS);
        assert_eq!(got[0], "<|im_end|>");
        assert_eq!(got[1], "CUSTOM");
        assert!(got.contains(&"<end_of_turn>".to_string()));
        assert_eq!(got.iter().filter(|s| *s == "<|im_end|>").count(), 1);
    }

    #[test]
    fn truncate_at_first_stop_picks_earliest() {
        let mut text = String::from("hello <end_of_turn> world <|im_end|>");
        let patterns = ["<|im_end|>", "<end_of_turn>"];
        assert!(truncate_at_first_stop(&mut text, &patterns));
        assert_eq!(text, "hello ");
    }

    #[test]
    fn truncate_at_first_stop_no_match() {
        let mut text = String::from("no stops here");
        assert!(!truncate_at_first_stop(&mut text, &["<|im_end|>"]));
        assert_eq!(text, "no stops here");
    }

    /// `""` occurs at offset 0 of every text. Counting it erased the whole
    /// answer and reported a stop.
    #[test]
    fn truncate_at_first_stop_ignores_an_empty_pattern() {
        let mut text = String::from("The rest");
        assert!(!truncate_at_first_stop(&mut text, &[""]));
        assert_eq!(text, "The rest");

        // A real stop in the same list still applies.
        assert!(truncate_at_first_stop(&mut text, &["", " rest"]));
        assert_eq!(text, "The");
    }

    /// `end_of_turn>` counts only when it is complete: its "en" in "Then" is
    /// text, and the stop "n" leaves the "e".
    #[test]
    fn truncate_at_first_stop_ignores_the_start_of_a_broken_marker() {
        let mut text = String::from("Then");
        let patterns = merge_stop_patterns(&["n"], CHAT_STOP_PATTERNS_BROKEN);
        assert!(truncate_at_first_stop(&mut text, &patterns));
        assert_eq!(text, "The");
    }

    #[test]
    fn trim_partial_stop_suffix_removes_partial_prefix() {
        let mut text = String::from("response tail <|im_");
        let patterns = ["<|im_end|>"];
        assert!(trim_partial_stop_suffix(&mut text, &patterns, false));
        assert_eq!(text, "response tail ");
    }

    #[test]
    fn trim_partial_stop_suffix_ignores_clean_end() {
        let mut text = String::from("clean response");
        assert!(!trim_partial_stop_suffix(&mut text, &["<|im_end|>"], true));
        assert_eq!(text, "clean response");
    }

    /// A caller's stop can hold characters of several bytes.
    #[test]
    fn trim_partial_stop_suffix_reads_a_stop_by_character() {
        for (text, trimmed) in [("answer", "answer"), ("answer→", "answer"), ("é", "é")] {
            let mut out = text.to_string();
            assert_eq!(
                trim_partial_stop_suffix(&mut out, &["→x"], true),
                text != trimmed
            );
            assert_eq!(out, trimmed);
        }
    }

    /// Checks that a finished turn keeps `kept` of its `text`, in the final text
    /// and in the stream: in one chunk or one character at a time, with tools
    /// offered or not.
    fn check_finished_turn(text: &str, stops: &[&str], truncated_by_budget: bool, kept: &str) {
        let patterns = merge_stop_patterns(stops, CHAT_STOP_PATTERNS);
        let case = format!("{text:?} with the stops {stops:?}");

        let mut cut = text.to_string();
        let stopped = cut_at_stop(&mut cut, &patterns, truncated_by_budget);
        assert_eq!(cut, kept, "{case}");

        let characters: Vec<&str> = text.split_inclusive(|_: char| true).collect();
        for chunks in [&[text], characters.as_slice()] {
            for suppress_tools in [false, true] {
                let mut filter =
                    OutputFraming::Plain.streaming_filter(patterns.clone(), false, suppress_tools);
                let mut streamed: String = chunks
                    .iter()
                    .filter_map(|chunk| filter.push(chunk))
                    .collect();
                assert_eq!(filter.is_stopped(), stopped, "{case}");
                streamed.extend(filter.finish(truncated_by_budget));
                assert_eq!(streamed, kept, "{case}, streamed as {chunks:?}");
                assert_eq!(filter.cumulative_emitted(), kept, "{case}");
            }
        }
    }

    /// The start of a caller's stop is ordinary text in a turn the model ended
    /// itself: with the stop "User:", "It needs a GPU" lost its "U", in the
    /// final text and in the stream.
    #[test]
    fn a_finished_turn_keeps_text_that_starts_like_a_custom_stop() {
        for (text, stop) in [
            ("It needs a GPU", "User:"),
            ("C#", "###"),
            ("Oui, c'est la Ré", "Réponse:"),
            ("x<thin", "<think>"),
        ] {
            check_finished_turn(text, &[stop], false, text);
        }
    }

    /// A turn the budget cut short can end inside a caller's stop, and any
    /// turn inside a chat marker. Neither is part of the text.
    #[test]
    fn a_stop_cut_short_is_not_text() {
        for (text, stops, truncated_by_budget) in [
            ("Hello.\nUs", ["\nUser:"].as_slice(), true),
            ("Hello.<thin", &["<think>"], true),
            ("Hello.<|im_", &["\nUser:"], true),
            ("Hello.<|im_", &["\nUser:"], false),
            // Even when the caller lists the marker too.
            ("Hello.<|im_", &["<|im_end|>"], false),
            // All of it, though "#" alone starts a stop as well.
            ("Hello.##", &["###"], true),
            ("Hello.##", &["#x", "###"], true),
            ("Hello.##", &["###", "#x"], true),
        ] {
            check_finished_turn(text, stops, truncated_by_budget, "Hello.");
        }
    }

    /// Text in front of a complete stop is whole, also where it starts like a
    /// stop or a marker: the turn went on, and not with the rest of it.
    #[test]
    fn a_complete_stop_leaves_the_text_before_it_whole() {
        for (text, stop, kept) in [
            ("YESSTOP", "STOP", "YES"),
            ("xaab", "ab", "xa"),
            ("if x <thSTOP", "STOP", "if x <th"),
            ("template <\n", "\n", "template <"),
            ("x<|im_ab", "ab", "x<|im_"),
        ] {
            check_finished_turn(text, &[stop], false, kept);
        }
    }

    /// The first stop to complete ends the text, whatever follows it: a stream
    /// cannot wait and see. The start of a longer stop around it is not text.
    #[test]
    fn the_first_stop_to_complete_ends_the_text() {
        for (text, stops, kept) in [
            ("The rest", ["The rest", "he"], ""),
            ("The cat", ["The rest", "he"], ""),
            ("Hello.[END]", ["END", "[END]"], "Hello."),
            ("Hello.[ENDING", ["END", "[END]"], "Hello."),
            ("Hello. THE END.", ["END", "[END]"], "Hello. THE "),
        ] {
            check_finished_turn(text, &stops, false, kept);
        }
    }

    /// A hidden call or thought stands between the text ahead of it and the text
    /// after it, so the two make no stop, whole or cut short.
    #[test]
    fn a_stop_does_not_reach_across_a_hidden_block() {
        let call = "\n<function=f>\n<parameter=x>\n1\n</parameter>\n</function>\n";
        for (framing, block) in [
            (OutputFraming::Plain, ["<tool_call>", call, "</tool_call>"]),
            (OutputFraming::Qwen4, ["<tool_call>", call, "</tool_call>"]),
            (OutputFraming::Qwen4, ["<think>", "thought", "</think>"]),
        ] {
            for (stop, after, truncated_by_budget) in [
                ("ab", "b", false),
                ("abc", "b", false),
                ("abc", "b", true),
                ("ab", "", true),
            ] {
                let patterns = merge_stop_patterns(&[stop], CHAT_STOP_PATTERNS);
                let chunks = [["xa"].as_slice(), &block, &[after]].concat();
                let kept = format!("xa{after}");
                let case = format!("{chunks:?} with the stop {stop:?}");

                let mut text = chunks.concat();
                assert!(!cut_at_stop(&mut text, &patterns, truncated_by_budget));
                let (answer, _) = framing.split_reasoning(&text, false, truncated_by_budget);
                assert_eq!(strip_tool_calls(&answer), kept, "{case}");

                let mut filter = framing.streaming_filter(patterns, false, true);
                let mut streamed: String = chunks
                    .iter()
                    .filter_map(|chunk| filter.push(chunk))
                    .collect();
                streamed.extend(filter.finish(truncated_by_budget));
                assert_eq!(streamed, kept, "{case}, streamed");
                assert_eq!(filter.cumulative_emitted(), kept, "{case}");
            }
        }
    }

    /// The start of a tag is text once the turn is over, whatever ended it. The
    /// stream used to drop it, and the final text did not.
    #[test]
    fn a_finished_turn_keeps_the_start_of_a_tag() {
        for text in ["if x <th", "Hello.<|channel>tho", "Hello.<tool_"] {
            check_finished_turn(text, &["User:"], false, text);
            check_finished_turn(text, &["User:"], true, text);
        }
    }

    #[test]
    fn streaming_filter_emits_safe_chunks() {
        let mut f = StreamingTextFilter::new(vec!["<|im_end|>".to_string()]);
        assert_eq!(f.push("Hello "), Some("Hello ".to_string()));
        assert_eq!(f.push("world"), Some("world".to_string()));
        assert_eq!(f.cumulative_emitted(), "Hello world");
        assert!(!f.is_stopped());
    }

    #[test]
    fn streaming_filter_holds_back_partial_stop_prefix() {
        let mut f = StreamingTextFilter::new(vec!["<|im_end|>".to_string()]);
        assert_eq!(f.push("Hello "), Some("Hello ".to_string()));
        // `<|im_` is a prefix of the stop pattern — must be held back.
        assert_eq!(f.push("<|im_"), None);
        // Non-matching continuation releases the held bytes. Cumulative is
        // now "Hello <|im_portant!", nothing matches as a suffix prefix, so
        // the whole held segment + new bytes are safe to emit.
        assert_eq!(f.push("portant!"), Some("<|im_portant!".to_string()));
    }

    #[test]
    fn streaming_filter_stops_on_complete_pattern() {
        let mut f = StreamingTextFilter::new(vec!["<|im_end|>".to_string()]);
        f.push("hello ");
        f.push("<|im_end|>");
        assert!(f.is_stopped());
        // Further pushes are no-ops.
        assert_eq!(f.push(" ignored"), None);
    }

    /// Every text contains `""`, so counting it stopped the stream before
    /// its first chunk and nothing was ever emitted.
    #[test]
    fn streaming_filter_ignores_an_empty_stop_pattern() {
        let mut f = StreamingTextFilter::new(vec![String::new(), "<|im_end|>".to_string()]);
        assert_eq!(f.push("The"), Some("The".to_string()));
        assert_eq!(f.push(" rest"), Some(" rest".to_string()));
        assert!(!f.is_stopped());

        f.push("<|im_end|>");
        assert!(f.is_stopped(), "the real stop in the list still applies");

        let mut primed = StreamingTextFilter::new_reasoning_primed(vec![String::new()]);
        primed.push("thought</think>");
        assert_eq!(primed.push("answer"), Some("answer".to_string()));
    }

    #[test]
    fn streaming_filter_suppresses_think_block() {
        let mut f = StreamingTextFilter::new(vec![]);
        assert_eq!(f.push("visible "), Some("visible ".to_string()));
        assert_eq!(f.push("<think>"), None);
        assert_eq!(f.push("reasoning"), None);
        assert_eq!(f.push("</think>"), None);
        // After closing </think>, emission resumes on next chunk.
        assert_eq!(f.push("answer"), Some("answer".to_string()));
    }

    #[test]
    fn streaming_filter_captures_closed_think_reasoning() {
        let mut f = StreamingTextFilter::new(vec![]);
        assert_eq!(f.reasoning(), None);
        assert_eq!(f.push("<think>"), None);
        assert_eq!(f.push("step one "), None);
        assert_eq!(f.push("step two</think>"), None);
        assert_eq!(f.push("answer"), Some("answer".to_string()));
        assert_eq!(f.reasoning(), Some("step one step two"));
    }

    #[test]
    fn streaming_filter_suppresses_and_captures_anthropic_thinking() {
        // The filter recognizes `<thinking>` too, waiting for its own close.
        let mut f = StreamingTextFilter::new(vec![]);
        assert_eq!(f.push("visible "), Some("visible ".to_string()));
        assert_eq!(f.push("<thinking>"), None);
        assert_eq!(f.push("reasoning</thinking>"), None);
        assert_eq!(f.push("answer"), Some("answer".to_string()));
        assert_eq!(f.reasoning(), Some("reasoning"));
    }

    #[test]
    fn streaming_filter_holds_back_split_reasoning_marker() {
        // A `<thinking>` opener split across chunks must not leak its prefix.
        let mut f = StreamingTextFilter::new(vec![]);
        assert_eq!(f.push("answer<thin"), Some("answer".to_string()));
        // The held-back `<thin` completes into `<thinking>` → suppressed.
        assert_eq!(f.push("king>hidden</thinking>"), None);
        assert_eq!(f.push("done"), Some("done".to_string()));
        assert_eq!(f.reasoning(), Some("hidden"));
    }

    #[test]
    fn streaming_filter_unclosed_think_not_captured() {
        // An unclosed block is suppressed from emission but NOT surfaced as
        // reasoning — the backend's final-text pass recovers it instead.
        let mut f = StreamingTextFilter::new(vec![]);
        assert_eq!(f.push("<think>"), None);
        assert_eq!(f.push("still going"), None);
        assert_eq!(f.reasoning(), None);
    }

    /// An unclosed `<think>` must never leak its body upward. The final
    /// cleanup's `strip_thinking_tags` would also handle this, but the
    /// streaming contract promises the user never sees reasoning text —
    /// so the filter must withhold it even if `</think>` never arrives.
    #[test]
    fn streaming_filter_unclosed_think_stays_suppressed() {
        let mut f = StreamingTextFilter::new(vec![]);
        assert_eq!(f.push("<think>"), None);
        assert_eq!(f.push("still reasoning"), None);
        assert_eq!(f.push(" forever"), None);
        assert!(!f.is_stopped());
        assert_eq!(f.cumulative_emitted(), "");
    }

    /// `<think>` can arrive mid-chunk with user-visible text preceding
    /// it in the same chunk (e.g. a model that emits
    /// `scratch<think>hidden</think>final`). The `push` return stream
    /// correctly withholds `scratch` — it was never safe to emit
    /// before the block opened, so the consumer never sees it as a
    /// delta.
    ///
    /// Known quirk: `cumulative_emitted()` still reports `"scratchfinal"`
    /// here, because it returns `cumulative_text[..last_emitted_len]`
    /// and `strip_thinking_tags` only removes the `<think>...</think>`
    /// span — the pre-block bytes remain in the buffer. The emitted
    /// **delta** stream is what consumers actually see, and that is
    /// correct. If a future change tightens `cumulative_emitted()` to
    /// reflect only actually-emitted bytes, this assertion should
    /// change to `"final"`.
    #[test]
    fn streaming_filter_think_block_swallows_preceding_unemitted_text() {
        let mut f = StreamingTextFilter::new(vec![]);
        assert_eq!(f.push("scratch<think>"), None);
        assert_eq!(f.push("hidden</think>"), None);
        // The consumer-visible delta stream is just `final` — `scratch`
        // was never emitted.
        assert_eq!(f.push("final"), Some("final".to_string()));
        // Documents the cumulative_emitted() leakage described above.
        assert_eq!(f.cumulative_emitted(), "scratchfinal");
    }

    /// Regression guard: stop-pattern prefix math computes byte offsets
    /// like `text.len() - pattern.len()`. With multi-byte UTF-8 content
    /// in the cumulative buffer, a naive implementation could slice on
    /// a non-char boundary and panic. Reaching the assertion without a
    /// panic IS the assertion.
    #[test]
    fn streaming_filter_utf8_text_does_not_panic_on_ascii_stop_patterns() {
        let mut f = StreamingTextFilter::new(vec!["<|im_end|>".to_string()]);
        let _ = f.push("héllo ");
        let _ = f.push("wörld");
        let _ = f.push("<|im_");
        let _ = f.push("end|>");
        assert!(f.is_stopped());
    }

    /// Gemma 4 E2B VLM regression: the Q8 GGUF at
    /// `ggml-org/gemma-4-E2B-it-GGUF` decodes its chat end-of-turn
    /// special token to the literal string `<turn|>` (rather than the
    /// expected `<end_of_turn>` from Gemma 3 / 3n). Without this
    /// pattern, the marker leaks as the trailing tail of the VLM
    /// caption. Confirmed against `vendor/llama.cpp/src/llama-vocab.cpp`
    /// which lists `<turn|>` as a `gemma4` EOG marker.
    #[test]
    fn truncate_at_first_stop_handles_gemma4_turn_marker() {
        let mut text =
            String::from("A simple graphic is composed of three colored squares.<turn|>");
        assert!(truncate_at_first_stop(&mut text, CHAT_STOP_PATTERNS));
        assert_eq!(
            text,
            "A simple graphic is composed of three colored squares."
        );
    }

    /// Gemma 4 streaming regression: the `<turn|>` marker should hold
    /// back the `<` byte until the next chunk arrives, then suppress
    /// the rest of the stream once the complete marker is seen.
    #[test]
    fn streaming_filter_stops_on_gemma4_turn_marker() {
        let mut f = StreamingTextFilter::new(vec!["<turn|>".to_string()]);
        assert_eq!(f.push("Three colors. "), Some("Three colors. ".to_string()));
        // `<turn` is a prefix of `<turn|>` — must be held back.
        assert_eq!(f.push("<turn"), None);
        // Completing the marker stops the stream; nothing further emits.
        assert_eq!(f.push("|>"), None);
        assert!(f.is_stopped());
        assert_eq!(f.cumulative_emitted(), "Three colors. ");
    }

    /// Vision-model catalog regression: each Studio VLM family has a
    /// chat-template stop marker that must be removed in final text and
    /// withheld from streaming callbacks.
    #[test]
    fn vision_chat_stop_patterns_do_not_leak() {
        let cases = [
            ("lfm2-vl-450m", "<|im_end|>"),
            ("qwen3-vl-2b-instruct", "<|im_end|>"),
            ("qwen3-vl-4b-instruct", "<|im_end|>"),
            ("qwen3.5-2b", "<|im_end|>"),
            ("qwen2.5-vl-3b-instruct", "<|im_end|>"),
            ("internvl3-2b-instruct", "<|im_end|>"),
            ("gemma-4-e2b", "<turn|>"),
            ("gemma-4-e4b", "<turn|>"),
            ("smolvlm-500m-instruct", "<end_of_utterance>"),
            ("smolvlm-instruct", "<end_of_utterance>"),
        ];

        for (model_id, marker) in cases {
            assert!(
                CHAT_STOP_PATTERNS.contains(&marker),
                "{model_id} stop marker {marker:?} must be registered"
            );

            let mut text = format!("A concise image description.{marker} trailing");
            assert!(
                truncate_at_first_stop(&mut text, CHAT_STOP_PATTERNS),
                "{model_id} final output should stop at {marker:?}"
            );
            assert_eq!(text, "A concise image description.");

            let split_at = marker.len() / 2;
            let mut f = StreamingTextFilter::new(
                CHAT_STOP_PATTERNS.iter().map(|s| s.to_string()).collect(),
            );
            assert_eq!(
                f.push("A concise image description."),
                Some("A concise image description.".to_string())
            );
            assert_eq!(&f.push(&marker[..split_at]), &None);
            assert_eq!(&f.push(&marker[split_at..]), &None);
            assert!(
                f.is_stopped(),
                "{model_id} streaming output should stop at {marker:?}"
            );
            assert_eq!(f.cumulative_emitted(), "A concise image description.");
        }
    }

    /// Inkling's raw turn, the way the native loop streams it: one special
    /// token per chunk, text in pieces.
    const INKLING_TURN: &[&str] = &[
        "<|message_model|>",
        "<|content_thinking|>",
        "84 * 3 = 252",
        ", halved: 126.",
        "<|end_message|>",
        "<|message_model|>",
        "<|content_text|>",
        "The answer",
        " is 126.",
        "<|end_message|>",
    ];

    /// LFM3's call notation, which an Inkling answer may quote.
    const LFM3_EXAMPLE: &str = "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>";

    /// The stop patterns a chat turn in `framing` runs with.
    fn chat_stops(framing: OutputFraming) -> Vec<String> {
        CHAT_STOP_PATTERNS
            .iter()
            .chain(framing.stop_patterns())
            .map(|s| s.to_string())
            .collect()
    }

    /// Stream `chunks` through `framing`'s decoder and filter, the way the
    /// llama.cpp backend's streaming paths do, returning the emitted deltas
    /// and the filter.
    fn stream(
        framing: OutputFraming,
        suppress_tools: bool,
        chunks: &[&str],
    ) -> (Vec<String>, StreamingTextFilter) {
        let mut filter = framing.streaming_filter(chat_stops(framing), false, suppress_tools);
        let mut decoder = framing.decoder();
        let mut emitted: Vec<String> = chunks
            .iter()
            .filter_map(|chunk| filter.push(&decoder.push(chunk)))
            .collect();
        emitted.extend(filter.push(&decoder.finish()));
        (emitted, filter)
    }

    /// Finish a raw Inkling turn the way the backend does: cut it at its
    /// stops, then split it by its blocks.
    fn finish_inkling(raw: &str, truncated_by_budget: bool) -> (String, Option<String>) {
        let mut text = raw.to_string();
        truncate_at_first_stop(&mut text, &chat_stops(OutputFraming::Inkling));
        OutputFraming::Inkling.split_reasoning(&text, false, truncated_by_budget)
    }

    #[test]
    fn output_framing_is_read_off_the_prompt() {
        let inkling = "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|><|message_user|><|content_text|>Hi<|end_message|>";
        let chatml = "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n";

        assert_eq!(OutputFraming::of_prompt(inkling), OutputFraming::Inkling);
        assert!(!OutputFraming::Inkling.allows_think_priming());
        assert_eq!(
            OutputFraming::Inkling.stop_patterns(),
            INKLING_TURN_END_MARKERS
        );
        assert_eq!(OutputFraming::of_prompt(chatml), OutputFraming::Plain);
        assert!(OutputFraming::Plain.allows_think_priming());
        assert!(OutputFraming::Plain.stop_patterns().is_empty());
        assert_eq!(
            OutputFraming::Plain.split_reasoning("<think>a</think>b", false, false),
            ("b".to_string(), Some("a".to_string()))
        );
        assert_eq!(
            OutputFraming::Plain
                .output_tool_calls(LFM3_EXAMPLE, &[])
                .map(|calls| calls.len()),
            None,
            "plain output is parsed by whoever reads its text"
        );
    }

    /// With an explicit close Qwen4 and plain framing show the same text.
    /// In Qwen4 calls `True` is a boolean.
    #[test]
    fn qwen4_framing_is_plain_output_that_types_its_own_calls() {
        let prompt = "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>";
        let framing = OutputFraming::of_prompt(prompt);

        assert_eq!(framing, OutputFraming::Qwen4);
        assert!(framing.allows_think_priming());
        assert!(framing.stop_patterns().is_empty());
        let turn = "weighing it</think>Done.";
        assert_eq!(
            framing.split_reasoning(turn, true, false),
            OutputFraming::Plain.split_reasoning(turn, true, false)
        );
        let chunks = ["<think>weighing", " it</think>Do", "ne.", LFM3_EXAMPLE];
        for suppress_tools in [false, true] {
            assert_eq!(
                stream(framing, suppress_tools, &chunks).0.concat(),
                stream(OutputFraming::Plain, suppress_tools, &chunks)
                    .0
                    .concat()
            );
        }

        let tools = [Tool::function(
            "set_alarm",
            "Set an alarm",
            serde_json::json!({
                "type": "object",
                "properties": {"vibrate": {"type": "boolean"}}
            }),
        )];
        let answer = "<tool_call>\n<function=set_alarm>\n<parameter=vibrate>\nTrue\n</parameter>\n</function>\n</tool_call>";
        let arguments = |calls: &[ToolCall]| calls[0].function.arguments.clone();

        assert_eq!(
            arguments(&framing.parse_tool_calls(answer, &tools)),
            r#"{"vibrate":true}"#
        );
        assert_eq!(
            framing
                .output_tool_calls(answer, &tools)
                .as_deref()
                .map(arguments),
            Some(r#"{"vibrate":true}"#.to_string())
        );
        assert!(
            framing.output_tool_calls(answer, &[]).is_none(),
            "without tools no caller reads calls"
        );
        // Any other plain turn keeps the text and records nothing.
        assert_eq!(
            arguments(&OutputFraming::Plain.parse_tool_calls(answer, &tools)),
            r#"{"vibrate":"True"}"#
        );
        assert!(OutputFraming::Plain
            .output_tool_calls(answer, &tools)
            .is_none());
    }

    /// Other families' output may quote Inkling's role markers as plain
    /// text; only an Inkling turn stops on them.
    #[test]
    fn inkling_role_markers_stop_only_inkling_turns() {
        for marker in INKLING_TURN_END_MARKERS {
            assert!(!CHAT_STOP_PATTERNS.contains(marker), "{marker}");
        }
        let quoted = "The placeholder is <|message_user|> in this example.";

        let (emitted, filter) = stream(OutputFraming::Plain, false, &[quoted]);
        assert_eq!(emitted.concat(), quoted);
        assert!(!filter.is_stopped());
        let mut text = quoted.to_string();
        assert!(!truncate_at_first_stop(&mut text, CHAT_STOP_PATTERNS));
    }

    #[test]
    fn inkling_stream_hides_the_thought_and_emits_only_the_answer() {
        let (emitted, filter) = stream(OutputFraming::Inkling, false, INKLING_TURN);

        assert_eq!(emitted.concat(), "The answer is 126.");
        assert!(!filter.is_stopped());
        assert_eq!(
            finish_inkling(&INKLING_TURN.concat(), false),
            (
                "The answer is 126.".to_string(),
                Some("84 * 3 = 252, halved: 126.".to_string())
            )
        );
    }

    /// `<think>` and `</think>` inside Inkling blocks are payload: a literal
    /// close in the thought does not leak it, and a literal opener in the
    /// answer does not hide it.
    #[test]
    fn inkling_think_tags_are_payload_in_the_stream_and_the_final_text() {
        let chunks = [
            "<|message_model|>",
            "<|content_thinking|>",
            "Mention the ",
            "</think>",
            " tag, then more.",
            "<|end_message|>",
            "<|message_model|>",
            "<|content_text|>",
            "Print ",
            "<think>",
            " exactly.",
            "<|end_message|>",
        ];

        let (emitted, _) = stream(OutputFraming::Inkling, false, &chunks);
        assert_eq!(emitted.concat(), "Print <think> exactly.");
        assert_eq!(
            finish_inkling(&chunks.concat(), false),
            (
                "Print <think> exactly.".to_string(),
                Some("Mention the </think> tag, then more.".to_string())
            )
        );
    }

    /// An Inkling answer that quotes another family's call notation is
    /// answer text: not suppressed from the stream, and not a call.
    #[test]
    fn inkling_quoted_call_notation_is_answer_text_not_a_call() {
        let chunks = [
            "<|message_model|>",
            "<|content_text|>",
            "LFM3 writes ",
            LFM3_EXAMPLE,
            "<|end_message|>",
        ];

        let (emitted, filter) = stream(OutputFraming::Inkling, true, &chunks);
        assert_eq!(emitted.concat(), format!("LFM3 writes {LFM3_EXAMPLE}"));
        assert!(!filter.saw_tool_call_block());
        let (answer, _) = finish_inkling(&chunks.concat(), false);
        assert!(OutputFraming::Inkling
            .parse_tool_calls(&answer, &[])
            .is_empty());
        assert_eq!(
            OutputFraming::Inkling
                .output_tool_calls(&answer, &[])
                .map(|calls| calls.len()),
            Some(0)
        );
        // The cross-family scan reads it as a call; Inkling's must not.
        assert_eq!(OutputFraming::Plain.parse_tool_calls(&answer, &[]).len(), 1);
    }

    #[test]
    fn inkling_stream_suppresses_its_own_tool_call_block() {
        let chunks = [
            "<|message_model|>",
            "<|content_text|>",
            "Let me check.",
            "<|end_message|>",
            "<|message_model|>",
            "get",
            "_weather",
            "<|content_invoke_tool_json|>",
            "{\"name\":\"get_weather\",",
            "\"args\":{\"city\":\"Paris\"}}",
            "<|end_message|>",
        ];

        let (emitted, filter) = stream(OutputFraming::Inkling, true, &chunks);

        assert_eq!(emitted.concat(), "Let me check.");
        assert!(filter.saw_tool_call_block());
        let (answer, _) = finish_inkling(&chunks.concat(), false);
        let calls = OutputFraming::Inkling.parse_tool_calls(&answer, &[]);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.arguments, r#"{"city":"Paris"}"#);
    }

    #[test]
    fn inkling_turn_end_markers_stop_the_stream() {
        let chunks = [
            "<|message_model|>",
            "<|content_text|>",
            "Hi.",
            "<|end_message|>",
            "<|message_user|>",
            "<|content_text|>",
            "and another question",
        ];

        let (emitted, filter) = stream(OutputFraming::Inkling, false, &chunks);

        assert_eq!(emitted.concat(), "Hi.");
        assert!(filter.is_stopped());
        assert_eq!(
            finish_inkling(&chunks.concat(), false),
            ("Hi.".to_string(), None)
        );
    }

    /// Split raw Inkling output the way the native loop streams it: every
    /// special token alone, text in three-char pieces.
    fn inkling_chunks(raw: &str) -> Vec<String> {
        const SPECIALS: &[&str] = &[
            "<|message_model|>",
            "<|content_thinking|>",
            "<|content_text|>",
            "<|content_invoke_tool_json|>",
            "<|end_message|>",
        ];
        let mut chunks = Vec::new();
        let mut rest = raw;
        while !rest.is_empty() {
            let next = SPECIALS
                .iter()
                .filter_map(|special| rest.find(special).map(|at| (at, *special)))
                .min_by_key(|(at, _)| *at);
            let text_end = next.map_or(rest.len(), |(at, _)| at);
            let text: Vec<char> = rest[..text_end].chars().collect();
            chunks.extend(text.chunks(3).map(|piece| piece.iter().collect::<String>()));
            match next {
                Some((at, special)) => {
                    chunks.push(special.to_string());
                    rest = &rest[at + special.len()..];
                }
                None => rest = "",
            }
        }
        chunks
    }

    /// llama.cpp's own Inkling 2 parser cases (`tests/test-chat.cpp` at
    /// master, 2026-11-23): a finished turn must split into the same answer,
    /// reasoning and tool calls, and the stream must show the same answer.
    /// llama.cpp keeps a call's argument text as written; xybrid re-encodes
    /// it compactly, so arguments compare as JSON.
    #[test]
    fn inkling_output_splits_like_llama_cpp_parser() {
        use crate::runtime_adapter::tool_call::strip_tool_calls;

        const H: &str = "<|message_model|>";
        const E: &str = "<|end_message|>";
        let call = format!(
            "special_function<|content_invoke_tool_json|>{{\"name\":\"special_function\",\"args\":{{\"arg1\":1}}}}{E}"
        );
        struct Case {
            name: &'static str,
            raw: String,
            content: &'static str,
            reasoning: Option<&'static str>,
            calls: Vec<(&'static str, serde_json::Value)>,
        }
        let case = |name, raw, content, reasoning, calls| Case {
            name,
            raw,
            content,
            reasoning,
            calls,
        };
        let special = |args: serde_json::Value| ("special_function", args);
        let cases = vec![
            case(
                "content only",
                format!("{H}<|content_text|>Hello, world!\nWhat's up?{E}"),
                "Hello, world!\nWhat's up?",
                None,
                vec![],
            ),
            case(
                "thinking, then content",
                format!("{H}<|content_thinking|>I'm thinking{E}{H}<|content_text|>Hello, world!\nWhat's up?{E}"),
                "Hello, world!\nWhat's up?",
                Some("I'm thinking"),
                vec![],
            ),
            case(
                "cut off in thinking",
                format!("{H}<|content_thinking|>I was still thinking"),
                "",
                Some("I was still thinking"),
                vec![],
            ),
            case(
                "cut off in content",
                format!("{H}<|content_thinking|>I'm thinking{E}{H}<|content_text|>Hello, wor"),
                "Hello, wor",
                Some("I'm thinking"),
                vec![],
            ),
            case(
                "single tool call",
                format!("{H}{call}"),
                "",
                None,
                vec![special(serde_json::json!({"arg1": 1}))],
            ),
            case(
                "thinking, content, then a tool call",
                format!("{H}<|content_thinking|>I should call it{E}{H}<|content_text|>On it.{E}{H}{call}"),
                "On it.",
                Some("I should call it"),
                vec![special(serde_json::json!({"arg1": 1}))],
            ),
            case(
                "parallel tool calls",
                format!(
                    "{H}{call}{H}special_function_with_opt<|content_invoke_tool_json|>{{\"name\":\"special_function_with_opt\",\"args\":{{\"arg1\":1,\"arg2\":2}}}}{E}"
                ),
                "",
                None,
                vec![
                    special(serde_json::json!({"arg1": 1})),
                    ("special_function_with_opt", serde_json::json!({"arg1": 1, "arg2": 2})),
                ],
            ),
            case(
                "no name before the tool token",
                format!(
                    "{H}<|content_invoke_tool_json|>{{\"name\":\"special_function\",\"args\":{{\"arg1\":1}}}}{E}"
                ),
                "",
                None,
                vec![special(serde_json::json!({"arg1": 1}))],
            ),
            case(
                "unknown tool, spaces in the JSON",
                format!(
                    "{H}unknown_tool<|content_invoke_tool_json|>{{\"name\": \"unknown_tool\", \"args\": {{\"arg1\": 1}}}}{E}"
                ),
                "",
                None,
                vec![("unknown_tool", serde_json::json!({"arg1": 1}))],
            ),
            case(
                "the JSON names the tool, not the hint",
                format!(
                    "{H}special<|content_invoke_tool_json|>{{\"name\":\"special_function\",\"args\":{{\"arg1\":1}}}}{E}"
                ),
                "",
                None,
                vec![special(serde_json::json!({"arg1": 1}))],
            ),
            case(
                "response format",
                format!("{H}<|content_thinking|>I'm thinking{E}{H}<|content_text|>{{\"amount\": 123.45}}{E}"),
                "{\"amount\": 123.45}",
                Some("I'm thinking"),
                vec![],
            ),
        ];

        for Case {
            name,
            raw,
            content,
            reasoning,
            calls,
        } in cases
        {
            let (answer, captured) = finish_inkling(&raw, false);
            assert_eq!(strip_tool_calls(&answer), content, "{name}: answer");
            assert_eq!(captured.as_deref(), reasoning, "{name}: reasoning");
            let parsed: Vec<(String, serde_json::Value)> = OutputFraming::Inkling
                .parse_tool_calls(&answer, &[])
                .into_iter()
                .map(|call| {
                    let arguments = serde_json::from_str(&call.function.arguments)
                        .unwrap_or_else(|e| panic!("{name}: arguments: {e}"));
                    (call.function.name, arguments)
                })
                .collect();
            let expected: Vec<(String, serde_json::Value)> = calls
                .into_iter()
                .map(|(tool, arguments)| (tool.to_string(), arguments))
                .collect();
            assert_eq!(parsed, expected, "{name}: tool calls");

            let chunks = inkling_chunks(&raw);
            let chunks: Vec<&str> = chunks.iter().map(String::as_str).collect();
            let (emitted, _) = stream(OutputFraming::Inkling, true, &chunks);
            assert_eq!(emitted.concat(), content, "{name}: streamed answer");
        }
    }

    /// A budget that runs out mid-thought leaves the reasoning and no answer.
    #[test]
    fn inkling_thought_cut_off_by_the_budget_is_reasoning() {
        let chunks = [
            "<|message_model|>",
            "<|content_thinking|>",
            "Let me work through",
        ];

        let (emitted, _) = stream(OutputFraming::Inkling, false, &chunks);

        assert!(emitted.concat().is_empty());
        assert_eq!(
            finish_inkling(&chunks.concat(), true),
            (String::new(), Some("Let me work through".to_string()))
        );
    }

    /// The chat paths clean their final text with every pattern, the broken
    /// variants included. `end_of_turn>` is one, so a partial match on its
    /// `e` cut the last letter off any answer ending in `e`, even one the
    /// model ended itself. The real markers' prefixes are still trimmed.
    #[test]
    fn trim_partial_stop_suffix_keeps_words_ending_in_broken_marker_prefixes() {
        let mut patterns: Vec<&str> = CHAT_STOP_PATTERNS.to_vec();
        patterns.extend_from_slice(CHAT_STOP_PATTERNS_BROKEN);
        for answer in ["true", "The", "the end", "Ready to send", "| a | b |"] {
            let mut text = answer.to_string();
            assert!(
                !trim_partial_stop_suffix(&mut text, &patterns, true),
                "{answer:?} was trimmed to {text:?}"
            );
            assert_eq!(text, answer);
        }

        let mut text = String::from("done <|im_");
        assert!(trim_partial_stop_suffix(&mut text, &patterns, true));
        assert_eq!(text, "done ");
    }

    /// Regression guard: `CHAT_STOP_PATTERNS_BROKEN` must NOT contain
    /// `turn|>`. The body starts with the common letter `t`, and
    /// `trim_partial_stop_suffix` would then trim any final answer
    /// ending in `t`, `tu`, `tur`, or `turn`. The full marker is in
    /// `CHAT_STOP_PATTERNS` (`<turn|>`) which is enough — the broken
    /// variant is too dangerous to ship.
    #[test]
    fn trim_partial_stop_suffix_does_not_chop_short_words_with_turn_marker() {
        for tail in ["yes it is t", "the next turn", "tu", "the answer is tur"] {
            let mut text = tail.to_string();
            let trimmed = trim_partial_stop_suffix(&mut text, CHAT_STOP_PATTERNS_BROKEN, true);
            assert!(
                !trimmed,
                "broken-variant trim must not fire on benign suffix {tail:?} \
                 — got trimmed text {text:?}"
            );
            assert_eq!(text, tail, "broken-variant trim must leave {tail:?} intact");
        }
    }

    /// Regression: a multi-char stop pattern completing across chunks used to
    /// (a) over-emit — only the SHORTEST matching tail prefix was held, so
    /// `"x``"` with stop `"```"` emitted `"x`"` — and then (b) panic: the
    /// completion truncated `cumulative_text` below `last_emitted_len` and
    /// `cumulative_emitted()` sliced out of bounds.
    #[test]
    fn streaming_filter_stop_completing_across_chunks_holds_longest_prefix() {
        let mut f = StreamingTextFilter::new(vec!["```".to_string()]);
        // Longest-prefix hold: both trailing backticks are withheld.
        assert_eq!(f.push("x``").as_deref(), Some("x"));
        // Completing the stop truncates cleanly at the held boundary.
        assert_eq!(f.push("`"), None);
        assert!(f.is_stopped());
        // Pre-fix this call panicked (byte index past the truncated text).
        assert_eq!(f.cumulative_emitted(), "x");
    }

    /// Tool suppression can join the text around a block into a stop the model
    /// never wrote. It does not end the stream.
    #[test]
    fn streaming_filter_reads_no_stop_across_a_suppressed_block() {
        let (start, end, _) = TOOL_BLOCK_MARKERS[2];
        let mut f = StreamingTextFilter::new(vec!["ab".to_string()]);
        f = f.with_tool_call_suppression();

        assert_eq!(f.push(&format!("a{start}")).as_deref(), Some("a"));
        assert_eq!(f.push(&format!("payload{end}b")).as_deref(), Some("b"));
        assert!(!f.is_stopped());
        assert_eq!(f.cumulative_emitted(), "ab");
    }

    /// Across patterns the EARLIEST hold position must win — holding for the
    /// first pattern only can under-hold a longer match of another pattern.
    #[test]
    fn streaming_filter_multi_pattern_hold_takes_earliest() {
        let mut f = StreamingTextFilter::new(vec!["b!".to_string(), "abc".to_string()]);
        // Tail "ab": "b" is a 1-byte prefix of "b!" (hold at 1), but "ab" is
        // a 2-byte prefix of "abc" (hold at 0) — the earlier hold must win,
        // so nothing is emitted yet.
        assert_eq!(f.push("ab"), None);
        assert_eq!(f.push("c"), None); // completes "abc" at pos 0
        assert!(f.is_stopped());
        assert_eq!(f.cumulative_emitted(), "");
    }

    /// Multi-byte UTF-8 stop patterns must not panic: the old prefix loop
    /// sliced the pattern at byte offsets (`&pattern[..1]` on `"→x"` panics
    /// on a non-char boundary). Byte-wise comparison handles it.
    #[test]
    fn streaming_filter_multibyte_stop_pattern_does_not_panic() {
        let mut f = StreamingTextFilter::new(vec!["→x".to_string()]);
        assert_eq!(f.push("hello ").as_deref(), Some("hello "));
        // Tail ends with the full first char of the pattern: held.
        assert_eq!(f.push("→").as_deref(), None);
        assert_eq!(f.push("x"), None); // completes the stop
        assert!(f.is_stopped());
        assert_eq!(f.cumulative_emitted(), "hello ");
    }

    /// A chunk can carry text ahead of the stop it completes: the token "The"
    /// completes the stop "he". That text is part of the answer, which the
    /// final text keeps, so the stream emits it before it stops.
    #[test]
    fn streaming_filter_emits_the_text_before_a_stop_inside_a_chunk() {
        let mut f = StreamingTextFilter::new(vec!["he".to_string()]);
        assert_eq!(f.push("The"), Some("T".to_string()));
        assert!(f.is_stopped());
        assert_eq!(f.cumulative_emitted(), "T");

        let mut f = StreamingTextFilter::new(vec!["<|im_end|>".to_string()]);
        assert_eq!(f.push("Hello wor"), Some("Hello wor".to_string()));
        assert_eq!(f.push("ld.<|im_end|>tail"), Some("ld.".to_string()));
        assert_eq!(f.push(" more"), None);
        assert_eq!(f.cumulative_emitted(), "Hello world.");
    }

    /// Two stops in one chunk: the stream cuts at the earlier one, wherever
    /// it sits in the pattern list, as `truncate_at_first_stop` cuts the
    /// final text.
    #[test]
    fn streaming_filter_cuts_at_the_earliest_stop_in_a_chunk() {
        let mut f = StreamingTextFilter::new(vec!["B".to_string(), "A".to_string()]);
        assert_eq!(f.push("xAyBz"), Some("x".to_string()));
        assert_eq!(f.cumulative_emitted(), "x");
    }
}
