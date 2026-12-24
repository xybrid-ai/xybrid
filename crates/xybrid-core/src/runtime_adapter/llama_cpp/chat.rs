//! Chat prompt formatting policy for the llama.cpp adapter.
//!
//! Tool-less prompts prefer llama.cpp's native `llama_chat_apply_template`,
//! falling back to built-in ChatML when the model has no template, or to a
//! minijinja render of the model's own embedded template when llama.cpp's
//! non-Jinja matcher rejects it. LFM3's template skips the native path: the
//! matcher reads it as plain ChatML and drops the thinking state the model
//! needs at the start of its turn, so it always renders through minijinja.
//! Inkling's skips it too: its thinking switch is a template variable
//! (`reasoning_effort`) the native path cannot pass. Qwen4's skips it for
//! both reasons: its template states the reasoning effort in an opening
//! system turn and leaves a thinking state at the start of the model's turn.
//! Tool-bearing prompts skip
//! the native path entirely —
//! `llama_chat_apply_template` takes only role/content pairs and cannot carry
//! tool definitions — and render the embedded template directly with the
//! definitions in the Jinja context. Label scoring renders through the
//! embedded template only ([`render_scoring_prompt`]). In every case the
//! policy is the same: never silently substitute a different prompt family.

mod functiongemma;

use super::jinja_template::{JinjaChatTemplate, JinjaTemplateError, RenderOptions};
use crate::gateway::Tool;
use crate::runtime_adapter::llm::LlmResult;
use crate::runtime_adapter::streaming_postprocess::is_reasoning_primed;
use crate::runtime_adapter::tool_call::{
    is_inkling_prompt, is_inkling_template, is_lfm3_template, is_qwen4_template, ToolCallProtocol,
};
use crate::runtime_adapter::{AdapterError, ChatMessage, ReasoningEffort};
use xybrid_llama::LlamaError;

/// The reasoning-channel opener primed onto the assistant turn for
/// thinking models. The model continues from here, emitting its
/// chain-of-thought and a closing `</think>` before the final answer.
///
/// Kept in sync with [`THINK_OPEN`](crate::runtime_adapter::streaming_postprocess)
/// semantics: the backend reconstructs the opening tag around the output so
/// the standard `<think>...</think>` capture path applies.
pub(super) const THINK_PRIME: &str = "<think>\n";

/// The loaded model's thinking settings, from its metadata.
#[derive(Debug, Clone, Default)]
pub(super) struct Thinking {
    /// Whether the model reasons before it answers (metadata `reasoning`).
    pub(super) enabled: bool,
    /// How long it reasons, for templates that take a `reasoning_effort`
    /// (metadata `reasoning_effort`). `None` leaves the template's default.
    pub(super) effort: Option<ReasoningEffort>,
}

/// Format `messages` (plus any tool definitions) into the raw prompt string
/// this model expects.
///
/// Tool-less requests take the native-template → ChatML → minijinja-fallback
/// chain, except LFM3, Inkling and Qwen4, which render through
/// [`render_template_only`]. Tool-bearing requests render through
/// [`render_with_tools`] instead, because the native path physically cannot
/// carry tool definitions. Every branch shares the `<think>` priming
/// post-processing for reasoning models.
pub(super) fn format_chat_prompt(
    model: &xybrid_llama::LlamaModel,
    messages: &[ChatMessage],
    thinking: &Thinking,
    tools: &[Tool],
) -> LlmResult<String> {
    let mut prompt = if !tools.is_empty() {
        render_with_tools(model, messages, tools, thinking)?
    } else if let Some(template) = model
        .chat_template()
        .filter(|t| is_lfm3_template(t) || is_inkling_template(t) || is_qwen4_template(t))
    {
        render_template_only(model, &template, messages, thinking)?
    } else {
        let roles: Vec<&str> = messages.iter().map(|m| m.role.as_str()).collect();
        let contents: Vec<&str> = messages.iter().map(|m| m.content.as_str()).collect();

        // Base prompt: the model's native template via llama.cpp, the built-in
        // ChatML fallback when the model has no template, or a minijinja render of
        // the model's own embedded template when llama.cpp's non-Jinja matcher
        // rejects it (e.g. gemma-4 returns code -1).
        match xybrid_llama::format_chat(model, &roles, &contents) {
            Ok(Some(prompt)) => prompt,
            Ok(None) => format_chat_chatml(messages),
            Err(err @ LlamaError::ChatTemplateFailed { .. }) => {
                render_embedded_fallback(model, messages, err, thinking)?
            }
            Err(err) => return Err(err.into()),
        }
    };

    if primes_think_channel(&prompt, thinking) {
        prompt.push_str(THINK_PRIME);
    }

    Ok(prompt)
}

/// Whether [`THINK_PRIME`] goes onto `prompt`, rendered for a model with
/// these thinking settings.
///
/// Thinking models (metadata `reasoning: true`) gate their `<think>` block
/// behind the chat template's thinking flag, which llama.cpp's legacy
/// `llama_chat_apply_template` does not render. Prime the channel ourselves so
/// the model emits its chain-of-thought; the backend reconstructs the opening
/// tag for capture. See `.context/reasoning-content-surfacing.md`.
///
/// Guard against a doubled tag: a minijinja render with thinking on already
/// ends in an opening `<think>` for templates that open the channel
/// themselves (LFM3, Qwen3.5, Qwen4), so don't prime a second one. Inkling is never
/// primed: it opens a thinking block of its own after the prompt, and the
/// backend decodes that block into `<think>` (see
/// [`decode_inkling_blocks`](crate::runtime_adapter::tool_call::decode_inkling_blocks)).
fn primes_think_channel(prompt: &str, thinking: &Thinking) -> bool {
    thinking.enabled && !is_reasoning_primed(prompt) && !is_inkling_prompt(prompt)
}

/// Render the model's own embedded chat template through minijinja and return
/// it as a raw prompt. This is the fallback for when llama.cpp's non-Jinja
/// matcher rejects an otherwise-valid embedded template (e.g. gemma-4, which
/// returns code -1) — the same engine the MLX path uses.
///
/// Policy: never substitute a different prompt family. If minijinja also fails,
/// surface an error chaining both causes (the original llama rejection and the
/// minijinja failure) rather than silently swapping templates.
///
/// `model.chat_template()` is re-read here and is expected to be `Some`:
/// `format_chat` only returns `ChatTemplateFailed` when a template is present
/// (it returns `Ok(None)` otherwise). The `None` guard is defensive — if that
/// cross-crate invariant ever changed it re-surfaces the original `err` rather
/// than panicking.
fn render_embedded_fallback(
    model: &xybrid_llama::LlamaModel,
    messages: &[ChatMessage],
    err: LlamaError,
    thinking: &Thinking,
) -> LlmResult<String> {
    let Some(template) = model.chat_template() else {
        return Err(err.into());
    };

    match render_embedded(model, &template, messages, None, thinking) {
        Ok(prompt) => Ok(prompt),
        Err(render_err) => {
            tracing::warn!(
                target: "xybrid_core",
                "minijinja chat template fallback failed: {render_err}"
            );
            Err(AdapterError::RuntimeError(format!(
                "llama.cpp did not recognize the embedded chat template ({err}); minijinja fallback also failed ({render_err})"
            )))
        }
    }
}

/// Render a tool-less prompt through the model's own embedded chat template,
/// for templates the native path would mangle (see [`is_lfm3_template`],
/// [`is_inkling_template`] and [`is_qwen4_template`]).
///
/// llama.cpp's non-Jinja matcher accepts LFM3's template as plain ChatML, so
/// the native path "succeeds" but drops the thinking state the template puts
/// after `<|im_start|>assistant\n` (`<think>` to reason, `<think></think>` to
/// answer directly). Without one the model writes reasoning with no opener
/// and can answer a question nobody asked. Inkling's thinking switch is its
/// `reasoning_effort` variable, which only a template render can pass; the
/// pinned matcher does not know Inkling, so this also keeps the prompt from
/// depending on whether a future one does. Qwen4 has both: the matcher reads
/// it as plain ChatML and drops the opening system turn that states the
/// reasoning effort along with the thinking state, so the model reasons
/// whatever the settings say. Same no-substitution policy as
/// [`render_embedded_fallback`]: a render failure surfaces as an error rather
/// than a native ChatML prompt.
fn render_template_only(
    model: &xybrid_llama::LlamaModel,
    template: &str,
    messages: &[ChatMessage],
    thinking: &Thinking,
) -> LlmResult<String> {
    render_embedded(model, template, messages, None, thinking).map_err(|render_err| {
        AdapterError::RuntimeError(format!(
            "embedded chat template failed to render ({render_err})"
        ))
    })
}

/// Render a tool-bearing prompt through the model's own embedded chat
/// template, exposing the definitions as the `tools` context array.
///
/// The native path is skipped by design — `llama_chat_apply_template` takes
/// only role/content pairs, so tool definitions can only reach the model
/// through a real Jinja render. Same no-substitution policy as
/// [`render_embedded_fallback`]: a model without an embedded template is an
/// invalid-input error (we will not guess a prompt family and paste tools
/// into it), and a render failure surfaces as an error.
fn render_with_tools(
    model: &xybrid_llama::LlamaModel,
    messages: &[ChatMessage],
    tools: &[Tool],
    thinking: &Thinking,
) -> LlmResult<String> {
    let Some(template) = model.chat_template() else {
        return Err(AdapterError::InvalidInput(
            "model has no embedded chat template, so tool definitions cannot be rendered \
             into the prompt; load a GGUF whose chat template supports tools or drop \
             `tools` from the request"
                .to_string(),
        ));
    };

    // The tool shape is template-dependent, keyed on the template's own
    // protocol markers:
    //
    // - Structured Gemma templates index `tool['function']['name']` — they
    //   need the FULL OpenAI wrapper
    //   ({"type": "function", "function": {...}}).
    // - LFM2-family (and HF-generic `tojson`-the-entry) templates get the
    //   BARE function objects ({name, description, parameters}): they inline
    //   each entry verbatim into their system-prompt tool list, and the
    //   wrapper shape is not what those models were trained on (verified
    //   against the LFM2.5-230M/350M GGUF templates).
    // - LFM3's template unwraps `tool.function` when present and lists the
    //   function object either way, so it takes the bare shape too.
    // - Inkling's template also unwraps `tool.function`, reading the `type`
    //   from the wrapper, so it gets the wrapper: the shape Hugging Face and
    //   llama.cpp hand it.
    // - Qwen4's template lists a wrapper as given and wraps a bare function
    //   object itself, so both shapes render the same line; it gets the
    //   wrapper, the shape it lists verbatim.
    let protocol = ToolCallProtocol::detect_from_template(&template);
    let entries = match protocol {
        ToolCallProtocol::Gemma
        | ToolCallProtocol::FunctionGemma
        | ToolCallProtocol::Inkling
        | ToolCallProtocol::Qwen4 => tools
            .iter()
            .map(serde_json::to_value)
            .collect::<Result<Vec<_>, _>>(),
        ToolCallProtocol::Lfm2 | ToolCallProtocol::Lfm3 => tools
            .iter()
            .map(|tool| serde_json::to_value(&tool.function))
            .collect::<Result<Vec<_>, _>>(),
    };
    let entries = entries.map_err(|e| {
        AdapterError::InvalidInput(format!("tool definition failed to serialize: {e}"))
    })?;
    let messages = functiongemma::messages_for_tool_protocol(protocol, messages);

    let prompt = render_embedded(
        model,
        &template,
        messages.as_ref(),
        Some(serde_json::Value::Array(entries)),
        thinking,
    )
    .map_err(|render_err| {
        AdapterError::RuntimeError(format!(
            "embedded chat template failed to render tool definitions ({render_err})"
        ))
    })?;
    ensure_tool_names_rendered(&prompt, tools)?;
    Ok(prompt)
}

fn ensure_tool_names_rendered(prompt: &str, tools: &[Tool]) -> LlmResult<()> {
    let mut names = tools
        .iter()
        .map(|tool| tool.function.name.as_str())
        .filter(|name| !name.is_empty());
    let all_names_rendered = match names.next() {
        Some(first_name) => prompt.contains(first_name) && names.all(|name| prompt.contains(name)),
        None => false,
    };

    if all_names_rendered {
        Ok(())
    } else {
        Err(AdapterError::InvalidInput(
            "model's embedded chat template does not render tool definitions, so tool-bearing \
             requests cannot be honored; load a tool-capable gguf or drop `tools` from the request"
                .to_string(),
        ))
    }
}

/// Shared minijinja plumbing for every embedded-template entry point
/// ([`render_embedded_fallback`], [`render_template_only`] and
/// [`render_with_tools`]), so their BOS/EOS handling and thinking policy
/// cannot drift.
///
/// BOS follows llama.cpp's own chat-template rule: the template renders the
/// BOS text only when tokenization will not add it. `tokenize_chat_prompt`
/// tokenizes with `add_special = true`, so for a vocabulary that adds BOS
/// (most of them) a template's literal `{{ bos_token }}` would become a
/// *second* BOS once `parse_special` maps it — and gemma degrades badly on a
/// doubled BOS. There `bos_token` is passed empty, matching llama.cpp's own
/// native gemma template. LFM3's vocabulary does not add BOS and its template
/// renders `{{ bos_token }}` first, so there the token text is passed
/// through; leaving it out would start every LFM3 prompt without BOS.
///
/// EOS is passed through for templates that interpolate `{{ eos_token }}` to
/// terminate prior assistant turns; where it appears it is mid-prompt, so
/// `add_special` does not duplicate it. (gemma-4 itself uses the literal
/// `<turn|>` marker and never references `eos_token`, so this is a no-op for
/// the motivating model but keeps other templates correct.)
///
/// `enable_thinking` comes from [`template_thinking`] and is always passed
/// explicitly, never omitted (`None`): templates such as Qwen3's close the
/// think block only for an explicit `false`, and treat a missing flag as
/// thinking on. `reasoning_effort` comes from [`template_reasoning_effort`].
fn render_embedded(
    model: &xybrid_llama::LlamaModel,
    template: &str,
    messages: &[ChatMessage],
    tools: Option<serde_json::Value>,
    thinking: &Thinking,
) -> Result<String, JinjaTemplateError> {
    let bos_token = if model.adds_bos() {
        None
    } else {
        detokenize_special(model, model.token_bos())
    };
    let eos_token = detokenize_special(model, model.token_eos());
    render_embedded_template(
        template,
        bos_token,
        eos_token,
        messages,
        tools,
        template_thinking(template, thinking.enabled),
        template_reasoning_effort(template, thinking),
    )
}

/// The thinking flag a template render requests for a model whose metadata
/// `reasoning` flag is `reasoning`.
///
/// Templates whose reasoning channel is the `<think>` block that
/// `streaming_postprocess` captures follow the flag: a reasoning model's
/// template opens the channel itself, and a non-reasoning one pre-fills it
/// closed (LFM3 needs one or the other at the start of every turn). Gemma
/// templates always get `false`: xybrid's llama.cpp backend is a raw
/// tokenize → generate → detokenize loop with no parser for gemma-4's
/// `<|channel>thought … <channel|>` reasoning blocks (unlike llama.cpp's own
/// chat server). Requesting a reasoning channel would leak its markers and
/// reasoning text into the user-facing output, which the post-processing
/// stop/strip patterns don't yet understand. Asking for a direct answer makes
/// gemma-4's template pre-fill an empty thought and emit the response
/// straight away.
fn template_thinking(template: &str, reasoning: bool) -> bool {
    reasoning
        && !matches!(
            ToolCallProtocol::detect_from_template(template),
            ToolCallProtocol::Gemma | ToolCallProtocol::FunctionGemma
        )
}

/// The `reasoning_effort` a template render passes for a model with these
/// thinking settings.
///
/// Inkling's template has no `enable_thinking`: its effort level is the
/// switch, so a model that does not reason gets `"none"` (effort zero). A
/// reasoning model passes its configured effort, or nothing so the template
/// applies its default (Inkling's is `"high"`). Other templates get an effort
/// only when one is configured and the model reasons. Qwen4's reads both:
/// thinking off with no effort is its `off`, and thinking on takes the
/// configured level or its default, `high`.
fn template_reasoning_effort(template: &str, thinking: &Thinking) -> Option<ReasoningEffort> {
    if thinking.enabled {
        thinking.effort.clone()
    } else if is_inkling_template(template) {
        Some(ReasoningEffort::Level("none".to_string()))
    } else {
        None
    }
}

/// The model-free half of [`render_embedded`]: renders with its BOS, EOS and
/// thinking choices already made. Kept separate so tests can pin the exact
/// output without loading a GGUF.
fn render_embedded_template(
    template: &str,
    bos_token: Option<String>,
    eos_token: Option<String>,
    messages: &[ChatMessage],
    tools: Option<serde_json::Value>,
    enable_thinking: bool,
    reasoning_effort: Option<ReasoningEffort>,
) -> Result<String, JinjaTemplateError> {
    let tpl = JinjaChatTemplate::new(template, bos_token, eos_token);
    let options = RenderOptions {
        add_generation_prompt: true,
        enable_thinking: Some(enable_thinking),
        tools,
        reasoning_effort,
    };
    tpl.render(messages, &options)
}

/// Render `messages` into the prompt a label scorer reads the next token
/// after: the model's embedded chat template with its generation prompt,
/// and nothing appended.
///
/// Only the embedded template is used. A scorer's labels are checked against
/// prompts rendered from that template, so a model without one is refused
/// rather than given a guessed prompt family, and llama.cpp's native
/// template matcher is never tried. Special tokens come from the template
/// alone, as with Hugging Face's `apply_chat_template`, which reference
/// scores are made with: the template gets the model's BOS and EOS text, and
/// the caller tokenizes the prompt without adding any. (The chat path
/// instead renders `bos_token` empty for a model whose tokenizer adds BOS,
/// and lets tokenization add it.) `enable_thinking` reaches the template as
/// given, and `None` omits it, as `apply_chat_template` does when the caller
/// passes no such keyword. No `reasoning_effort` is passed, so a template
/// that reads one applies its own default. The reasoning channel is never
/// primed: the scorer reads the very next token, and a `<think>` opener
/// would change which distribution that is.
///
/// A template that fails to render returns a fixed error: the engine's
/// message could quote a value from the context, which holds the caller's
/// messages.
pub(super) fn render_scoring_prompt(
    model: &xybrid_llama::LlamaModel,
    messages: &[ChatMessage],
    enable_thinking: Option<bool>,
) -> LlmResult<String> {
    let template = model.chat_template();
    let special = |token| {
        template
            .as_ref()
            .and_then(|_| detokenize_special(model, token))
    };
    render_scoring_template(
        template.as_deref(),
        special(model.token_bos()),
        special(model.token_eos()),
        messages,
        enable_thinking,
    )
}

/// The model-free half of [`render_scoring_prompt`], with the template and
/// the BOS and EOS text already read off the model, so tests can pin its
/// output and its refusals without loading a GGUF.
fn render_scoring_template(
    template: Option<&str>,
    bos_token: Option<String>,
    eos_token: Option<String>,
    messages: &[ChatMessage],
    enable_thinking: Option<bool>,
) -> LlmResult<String> {
    let Some(template) = template else {
        return Err(AdapterError::InvalidInput(
            "the model has no embedded chat template, so no scoring prompt can be rendered"
                .to_string(),
        ));
    };
    let options = RenderOptions {
        add_generation_prompt: true,
        enable_thinking,
        tools: None,
        reasoning_effort: None,
    };
    JinjaChatTemplate::new(template, bos_token, eos_token)
        .render(messages, &options)
        .map_err(|_| {
            AdapterError::RuntimeError(
                "embedded chat template failed to render the scoring prompt \
                 (template message withheld)"
                    .to_string(),
            )
        })
}

/// Detokenize a single special token (the EOS token) to its text form for the
/// Jinja context. Never panics: a negative/invalid token id or a detokenize
/// error yields `None`, so the template sees an empty `eos_token`.
fn detokenize_special(model: &xybrid_llama::LlamaModel, token: i32) -> Option<String> {
    if token < 0 {
        return None;
    }
    match model.detokenize(&[token]) {
        Ok(s) if !s.is_empty() => Some(s),
        _ => None,
    }
}

fn format_chat_chatml(messages: &[ChatMessage]) -> String {
    let mut prompt = String::new();
    for msg in messages {
        match msg.role.as_str() {
            "system" => {
                prompt.push_str(&format!("<|im_start|>system\n{}<|im_end|>\n", msg.content))
            }
            "user" => prompt.push_str(&format!("<|im_start|>user\n{}<|im_end|>\n", msg.content)),
            "assistant" => prompt.push_str(&format!(
                "<|im_start|>assistant\n{}<|im_end|>\n",
                msg.content
            )),
            _ => prompt.push_str(&format!("<|im_start|>user\n{}<|im_end|>\n", msg.content)),
        }
    }
    prompt.push_str("<|im_start|>assistant\n");
    prompt
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::Deserialize;
    use std::path::PathBuf;

    /// Byte fixtures for [`render_embedded_template`], captured before the
    /// thinking flag became an `Option`.
    const RENDER_FIXTURES: &str = "integration-tests/fixtures/chat_render/render_embedded.json";

    fn read_workspace_file(relative: &str) -> String {
        // The runtime CARGO_MANIFEST_DIR, not `env!`: under Bazel the test
        // runs in a sandbox where the compile-time path points nowhere.
        let manifest_dir =
            std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR is set for tests");
        let path = PathBuf::from(manifest_dir).join("../..").join(relative);
        std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
    }

    #[derive(Deserialize)]
    struct RenderFixtures {
        cases: Vec<RenderFixture>,
    }

    #[derive(Deserialize)]
    struct RenderFixture {
        id: String,
        template: FixtureTemplate,
        /// BOS text passed to the template; absent (suppressed) unless the
        /// case models a vocabulary that does not add BOS itself.
        #[serde(default)]
        bos_token: Option<String>,
        eos_token: Option<String>,
        messages: Vec<ChatMessage>,
        tools: Option<serde_json::Value>,
        /// The thinking flag the render requests; off unless set.
        #[serde(default)]
        enable_thinking: bool,
        /// The `reasoning_effort` the render passes; omitted unless set.
        #[serde(default)]
        reasoning_effort: Option<ReasoningEffort>,
        rendered: String,
    }

    /// A fixture's template: inline text, or a file relative to the
    /// workspace root.
    #[derive(Deserialize)]
    #[serde(rename_all = "snake_case")]
    enum FixtureTemplate {
        Inline(String),
        File(String),
    }

    impl FixtureTemplate {
        fn text(&self) -> String {
            match self {
                Self::Inline(text) => text.clone(),
                Self::File(relative) => read_workspace_file(relative),
            }
        }
    }

    /// The embedded-template render is pinned byte for byte on both paths
    /// that use it: the fallback (no tools) and the tools render. The
    /// templates include ones that tell an explicit thinking-off flag apart
    /// from an omitted one and from thinking-on, so a change in how the
    /// thinking policy reaches the template fails here.
    #[test]
    fn render_embedded_template_matches_byte_fixtures() {
        let RenderFixtures { cases } = serde_json::from_str(&read_workspace_file(RENDER_FIXTURES))
            .unwrap_or_else(|e| panic!("parse {RENDER_FIXTURES}: {e}"));
        assert!(
            cases.iter().any(|case| case.tools.is_none()),
            "the fixtures must cover the fallback path"
        );
        assert!(
            cases.iter().any(|case| case.tools.is_some()),
            "the fixtures must cover the tools path"
        );

        for case in &cases {
            let rendered = render_embedded_template(
                &case.template.text(),
                case.bos_token.clone(),
                case.eos_token.clone(),
                &case.messages,
                case.tools.clone(),
                case.enable_thinking,
                case.reasoning_effort.clone(),
            )
            .unwrap_or_else(|e| panic!("{}: {e}", case.id));
            assert_eq!(rendered, case.rendered, "{}: render changed", case.id);
        }
    }

    #[derive(Deserialize)]
    struct LabelGoldens {
        cases: Vec<LabelGolden>,
    }

    #[derive(Deserialize)]
    struct LabelGolden {
        id: String,
        messages: Vec<ChatMessage>,
        rendered: String,
    }

    /// The scoring render is the template's own output with its generation
    /// prompt: each label case byte for byte as the goldens pin it, with the
    /// thinking flag omitted as they were made and nothing primed after.
    #[test]
    fn scoring_template_renders_the_label_goldens() {
        let template = read_workspace_file(QWEN3_5_TEMPLATE);
        let LabelGoldens { cases } = serde_json::from_str(&read_workspace_file(
            "integration-tests/fixtures/choice/goldens/labels.json",
        ))
        .expect("parse goldens/labels.json");
        assert!(!cases.is_empty(), "goldens/labels.json has no cases");

        for case in &cases {
            let rendered =
                render_scoring_template(Some(&template), None, None, &case.messages, None)
                    .unwrap_or_else(|e| panic!("{}: {e}", case.id));
            assert_eq!(
                rendered, case.rendered,
                "{}: scoring render changed",
                case.id
            );
        }
    }

    /// The flag reaches the template as given, `None` leaving it undefined;
    /// the generation prompt is on and the reasoning channel never primed.
    #[test]
    fn scoring_template_passes_the_thinking_flag_through() {
        let template = "{{ enable_thinking if enable_thinking is defined else 'unset' }}\
                        {% if add_generation_prompt %}|gen{% endif %}";
        let render = |flag| {
            render_scoring_template(Some(template), None, None, &[ChatMessage::user("x")], flag)
                .expect("render")
        };

        assert_eq!(render(Some(true)), "True|gen");
        assert_eq!(render(Some(false)), "False|gen");
        assert_eq!(render(None), "unset|gen");
    }

    /// No embedded template, no scoring prompt: a guessed prompt family
    /// would put the labels after a prompt they were never checked against.
    #[test]
    fn scoring_template_refuses_a_model_without_one() {
        let refused = render_scoring_template(None, None, None, &[ChatMessage::user("x")], None)
            .expect_err("no template, no prompt");

        assert!(
            matches!(&refused, AdapterError::InvalidInput(message) if message.contains("no embedded chat template")),
            "{refused:?}"
        );
    }

    /// Special tokens come from the template: it gets the model's BOS and EOS
    /// text, and renders them where it puts them.
    #[test]
    fn scoring_template_renders_the_models_special_tokens() {
        let template = "{{ bos_token }}{{ messages[0].content }}{{ eos_token }}";
        let render = |bos: Option<&str>, eos: Option<&str>| {
            render_scoring_template(
                Some(template),
                bos.map(str::to_string),
                eos.map(str::to_string),
                &[ChatMessage::user("x")],
                None,
            )
            .expect("render")
        };

        assert_eq!(render(Some("<s>"), Some("</s>")), "<s>x</s>");
        assert_eq!(render(None, None), "x");
    }

    /// A failing template's engine message is withheld: it could quote a
    /// value from the context, which holds the caller's messages.
    #[test]
    fn scoring_template_errors_withhold_the_engine_message() {
        const CANARY: &str = "canary-3f9a1c";
        let template = "{{ ['x'] | map(messages[0].content) | list }}";

        let refused = render_scoring_template(
            Some(template),
            None,
            None,
            &[ChatMessage::user(CANARY)],
            None,
        )
        .expect_err("the template fails");

        let printed = format!("{refused} {refused:?}");
        assert!(printed.contains("template message withheld"), "{printed}");
        assert!(!printed.contains("unknown filter"), "{printed}");
        assert!(!printed.contains(CANARY), "{printed}");
    }

    const LFM3_TEMPLATE: &str = "integration-tests/fixtures/chat_render/templates/lfm3.jinja";
    const QWEN3_5_TEMPLATE: &str = "integration-tests/fixtures/choice/templates/qwen3.5.jinja";
    const INKLING2_TEMPLATE: &str =
        "integration-tests/fixtures/chat_render/templates/inkling2.jinja";
    const QWEN4_TEMPLATE: &str = "integration-tests/fixtures/chat_render/templates/qwen4.jinja";

    /// LFM3 renders through its template because the native matcher would
    /// drop its thinking state. Qwen3.5 shares LFM3's call notation but keeps
    /// the native path, so the fingerprint must tell the two apart.
    #[test]
    fn lfm3_fingerprint_matches_lfm3_and_not_qwen3_5() {
        assert!(is_lfm3_template(&read_workspace_file(LFM3_TEMPLATE)));
        assert!(!is_lfm3_template(&read_workspace_file(QWEN3_5_TEMPLATE)));
    }

    /// LFM3 needs a thinking state on every turn: `<think>` primed when the
    /// model reasons, an empty block pre-filled when it doesn't.
    #[test]
    fn lfm3_generation_prompt_carries_the_thinking_state() {
        let template = read_workspace_file(LFM3_TEMPLATE);
        let messages = [ChatMessage::user("Hi")];
        let render = |reasoning| {
            render_embedded_template(
                &template,
                Some("<|startoftext|>".to_string()),
                Some("<|im_end|>".to_string()),
                &messages,
                None,
                template_thinking(&template, reasoning),
                None,
            )
            .expect("LFM3 template renders")
        };

        assert_eq!(
            render(false),
            "<|startoftext|><|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>"
        );
        assert_eq!(
            render(true),
            "<|startoftext|><|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>"
        );
    }

    /// A reasoning model's `<think>` template gets thinking on, so it opens
    /// the channel itself instead of pre-filling it closed (which priming
    /// would then reopen). Gemma's channel stays off: nothing parses it.
    #[test]
    fn template_thinking_follows_reasoning_except_for_gemma_channels() {
        let qwen3_5 = read_workspace_file(QWEN3_5_TEMPLATE);
        let gemma4 = "{%- for tool in tools -%}<|tool>{{ tool['function']['name'] }}{%- endfor -%}";

        assert!(template_thinking(&qwen3_5, true));
        assert!(!template_thinking(&qwen3_5, false));
        assert!(!template_thinking(gemma4, true));
        assert!(!template_thinking(gemma4, false));
    }

    fn thinking(enabled: bool, effort: Option<&str>) -> Thinking {
        Thinking {
            enabled,
            effort: effort.map(|level| ReasoningEffort::Level(level.to_string())),
        }
    }

    /// Inkling renders through its template (its thinking switch is a
    /// template variable), and no other fixture template reads as Inkling's.
    #[test]
    fn inkling_fingerprint_matches_inkling_only() {
        let inkling = read_workspace_file(INKLING2_TEMPLATE);

        assert!(is_inkling_template(&inkling));
        assert_eq!(
            ToolCallProtocol::detect_from_template(&inkling),
            ToolCallProtocol::Inkling
        );
        for other in [LFM3_TEMPLATE, QWEN3_5_TEMPLATE] {
            assert!(!is_inkling_template(&read_workspace_file(other)), "{other}");
        }
    }

    /// Inkling's effort level is its thinking switch: off is `"none"`, on is
    /// the configured level or the template's default. Other templates get
    /// an effort only when the model reasons and one is configured.
    #[test]
    fn reasoning_effort_follows_the_thinking_settings() {
        let inkling = read_workspace_file(INKLING2_TEMPLATE);
        let qwen3_5 = read_workspace_file(QWEN3_5_TEMPLATE);
        let level = |effort: Option<ReasoningEffort>| match effort {
            Some(ReasoningEffort::Level(level)) => Some(level),
            Some(ReasoningEffort::Value(value)) => Some(value.to_string()),
            None => None,
        };

        assert_eq!(
            level(template_reasoning_effort(
                &inkling,
                &thinking(false, Some("high"))
            )),
            Some("none".to_string())
        );
        assert_eq!(
            level(template_reasoning_effort(&inkling, &thinking(true, None))),
            None
        );
        assert_eq!(
            level(template_reasoning_effort(
                &inkling,
                &thinking(true, Some("low"))
            )),
            Some("low".to_string())
        );
        assert_eq!(
            level(template_reasoning_effort(
                &qwen3_5,
                &thinking(false, Some("low"))
            )),
            None
        );
        assert_eq!(
            level(template_reasoning_effort(
                &qwen3_5,
                &thinking(true, Some("low"))
            )),
            Some("low".to_string())
        );
    }

    /// Inkling's thinking-off render says effort 0, and its rendered prompt
    /// is never primed with `<think>`: the model opens its own block.
    #[test]
    fn inkling_prompts_are_never_primed() {
        let template = read_workspace_file(INKLING2_TEMPLATE);
        let messages = [ChatMessage::user("Hi")];
        let render = |settings: &Thinking| {
            render_embedded_template(
                &template,
                None,
                Some("<|content_model_end_sampling|>".to_string()),
                &messages,
                None,
                template_thinking(&template, settings.enabled),
                template_reasoning_effort(&template, settings),
            )
            .expect("Inkling template renders")
        };

        let off = render(&thinking(false, None));
        assert_eq!(
            off,
            "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>Hi<|end_message|>"
        );
        assert!(!primes_think_channel(&off, &thinking(false, None)));

        let on = render(&thinking(true, Some("low")));
        assert_eq!(
            on,
            "<|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|><|message_user|><|content_text|>Hi<|end_message|>"
        );
        assert!(!primes_think_channel(&on, &thinking(true, Some("low"))));

        // A ChatML prompt for a reasoning model still is.
        let chatml = "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n";
        assert!(primes_think_channel(chatml, &thinking(true, None)));
        assert!(!primes_think_channel(chatml, &thinking(false, None)));
    }

    /// An effort the template does not accept fails with the template's own
    /// message, which `raise_exception` now surfaces.
    #[test]
    fn inkling_rejects_an_unknown_effort_with_its_own_message() {
        let template = read_workspace_file(INKLING2_TEMPLATE);

        let err = render_embedded_template(
            &template,
            None,
            None,
            &[ChatMessage::user("Hi")],
            None,
            true,
            Some(ReasoningEffort::Level("extreme".to_string())),
        )
        .expect_err("an unknown level must fail the render");

        assert!(
            err.to_string()
                .contains("Unknown reasoning_effort: extreme"),
            "{err}"
        );
    }

    /// Qwen4 renders through its template (the native matcher would drop its
    /// effort turn and thinking state). No other fixture template reads as
    /// Qwen4's, and Qwen4's reads as no other family's.
    #[test]
    fn qwen4_fingerprint_matches_qwen4_only() {
        let qwen4 = read_workspace_file(QWEN4_TEMPLATE);

        assert!(is_qwen4_template(&qwen4));
        assert_eq!(
            ToolCallProtocol::detect_from_template(&qwen4),
            ToolCallProtocol::Qwen4
        );
        assert!(!is_lfm3_template(&qwen4));
        assert!(!is_inkling_template(&qwen4));
        for other in [LFM3_TEMPLATE, QWEN3_5_TEMPLATE, INKLING2_TEMPLATE] {
            let other_template = read_workspace_file(other);
            assert!(!is_qwen4_template(&other_template), "{other}");
            assert_ne!(
                ToolCallProtocol::detect_from_template(&other_template),
                ToolCallProtocol::Qwen4,
                "{other}"
            );
        }
    }

    /// Renders one user turn through Qwen4's template the way
    /// [`render_embedded`] does for a model with these settings.
    fn render_qwen4(settings: &Thinking) -> Result<String, JinjaTemplateError> {
        let template = read_workspace_file(QWEN4_TEMPLATE);
        render_embedded_template(
            &template,
            None,
            Some("<|im_end|>".to_string()),
            &[ChatMessage::user("Hi")],
            None,
            template_thinking(&template, settings.enabled),
            template_reasoning_effort(&template, settings),
        )
    }

    /// Qwen4's settings reach the model twice: the effort in the opening
    /// system turn, and the thinking state at the start of its turn. A model
    /// that does not reason gets `off` and a closed channel whatever effort
    /// its metadata names; one that does gets its level, `high` by default.
    #[test]
    fn qwen4_prompt_states_the_effort_and_the_thinking_state() {
        let render = |settings: &Thinking| render_qwen4(settings).expect("Qwen4 template renders");
        let prompt = |effort: &str, state: &str| {
            format!(
                "<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n\
                 <|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n{state}"
            )
        };

        assert_eq!(
            render(&thinking(false, None)),
            prompt("off", "<think></think>")
        );
        assert_eq!(
            render(&thinking(false, Some("low"))),
            prompt("off", "<think></think>")
        );
        assert_eq!(render(&thinking(true, None)), prompt("high", "<think>"));
        for effort in ["low", "high", "xhigh"] {
            assert_eq!(
                render(&thinking(true, Some(effort))),
                prompt(effort, "<think>")
            );
        }
    }

    /// The template opens or closes the channel itself, so a rendered Qwen4
    /// prompt is never primed a second time.
    #[test]
    fn qwen4_prompts_are_never_primed() {
        for settings in [
            thinking(false, None),
            thinking(true, None),
            thinking(true, Some("low")),
        ] {
            let prompt = render_qwen4(&settings).expect("Qwen4 template renders");

            assert!(!primes_think_channel(&prompt, &settings), "{prompt:?}");
        }
    }

    /// An effort Qwen4's template does not have, or one that contradicts the
    /// thinking switch, fails the render with the template's own message.
    #[test]
    fn qwen4_rejects_efforts_its_template_does_not_accept() {
        let unknown =
            render_qwen4(&thinking(true, Some("medium"))).expect_err("Qwen4 has no medium effort");
        assert!(
            unknown.to_string().contains(
                "Unexpected reasoning effort medium. Supported efforts are xhigh, high, low and off."
            ),
            "{unknown}"
        );

        let conflicting =
            render_qwen4(&thinking(true, Some("off"))).expect_err("thinking on contradicts off");
        assert!(
            conflicting.to_string().contains(
                "Conflicting thinking settings: enable_thinking=true with reasoning_effort=off."
            ),
            "{conflicting}"
        );
    }

    /// Qwen4's template lists a tool the same whether it gets the OpenAI
    /// wrapper (what [`render_with_tools`] passes) or the bare function
    /// object, and the line it writes is the wrapper.
    #[test]
    fn qwen4_lists_a_tool_as_its_wrapper_in_either_shape() {
        let template = read_workspace_file(QWEN4_TEMPLATE);
        let tool = tool("get_weather");
        let render = |entry: serde_json::Value| {
            render_embedded_template(
                &template,
                None,
                Some("<|im_end|>".to_string()),
                &[ChatMessage::user("Hi")],
                Some(serde_json::Value::Array(vec![entry])),
                false,
                None,
            )
            .expect("Qwen4 template renders tools")
        };

        let wrapper = render(serde_json::to_value(&tool).expect("tool serializes"));
        let bare = render(serde_json::to_value(&tool.function).expect("function serializes"));

        assert_eq!(wrapper, bare);
        let listed = wrapper
            .split_once("<tools>\n")
            .and_then(|(_, rest)| rest.split_once("\n</tools>"))
            .map(|(line, _)| line)
            .expect("the prompt lists its tools between <tools> tags");
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(listed).expect("the tool line is JSON"),
            serde_json::json!({
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "test tool",
                    "parameters": {"type": "object", "properties": {}}
                }
            })
        );
        assert!(wrapper
            .starts_with("<|im_start|>system\nReasoning effort is set to off.\n\n# Tools\n\n"));
        assert!(wrapper.ends_with("<|im_start|>assistant\n<think></think>"));
    }

    fn tool(name: &str) -> Tool {
        Tool::function(
            name,
            "test tool",
            serde_json::json!({
                "type": "object",
                "properties": {}
            }),
        )
    }

    #[test]
    fn ensure_tool_names_rendered_returns_invalid_input_when_template_ignores_tools() {
        let tools = vec![tool("get_weather")];

        let err = ensure_tool_names_rendered("<|im_start|>user\nhello<|im_end|>", &tools)
            .expect_err("missing tool name should fail closed");

        match err {
            AdapterError::InvalidInput(message) => {
                assert!(message.contains("does not render tool definitions"));
                assert!(message.contains("drop `tools`"));
            }
            other => panic!("expected invalid input, got {other:?}"),
        }
    }

    #[test]
    fn ensure_tool_names_rendered_succeeds_when_template_echoes_tool_name() {
        let tools = vec![tool("get_weather")];

        ensure_tool_names_rendered("available tools: get_weather", &tools)
            .expect("rendered tool name should be accepted");
    }

    #[test]
    fn ensure_tool_names_rendered_skips_empty_tool_names() {
        let tools = vec![tool(""), tool("get_weather")];

        let err = ensure_tool_names_rendered("available tools:", &tools)
            .expect_err("missing non-empty tool name should fail closed");

        assert!(matches!(err, AdapterError::InvalidInput(_)));
    }

    #[test]
    fn ensure_tool_names_rendered_rejects_only_empty_tool_names() {
        let tools = vec![tool("")];

        let err = ensure_tool_names_rendered("available tools:", &tools)
            .expect_err("empty tool name should not prove tools rendered");

        assert!(matches!(err, AdapterError::InvalidInput(_)));
    }
}
