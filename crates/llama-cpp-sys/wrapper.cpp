/**
 * llama_wrapper.cpp - Minimal C++ wrapper for llama.cpp FFI
 *
 * This provides the `_c` suffixed functions that our Rust FFI bindings expect.
 * Uses the modern llama.cpp API (llama_model_* functions).
 *
 * Vision FFI symbol set (INF-234):
 * - mtmd_init_from_file_c
 * - mtmd_free_c
 * - mtmd_bitmap_init_from_buf_c
 * - mtmd_bitmap_init_rgb_c
 * - mtmd_bitmap_free_c
 * - mtmd_bitmap_get_nx_c
 * - mtmd_bitmap_get_ny_c
 * - mtmd_bitmap_get_n_bytes_c
 * - mtmd_bitmap_get_id_c
 * - mtmd_bitmap_set_id_c
 * - mtmd_input_chunks_init_c
 * - mtmd_input_chunks_size_c
 * - mtmd_input_chunks_get_c
 * - mtmd_input_chunks_free_c
 * - mtmd_input_chunk_get_type_c
 * - mtmd_input_chunk_get_tokens_text_c
 * - mtmd_input_chunk_get_tokens_image_c
 * - mtmd_input_chunk_get_n_tokens_c
 * - mtmd_input_chunk_get_n_pos_c
 * - mtmd_image_tokens_get_n_tokens_c
 * - mtmd_image_tokens_get_n_pos_c
 * - mtmd_image_tokens_get_decoder_pos_c
 * - mtmd_helper_get_n_tokens_c
 * - mtmd_helper_get_n_pos_c
 * - mtmd_tokenize_c
 * - mtmd_helper_eval_chunks_c
 * - llama_generate_from_current_logits_c
 */

#include "wrapper.h"
#include "ggml.h"
#ifdef XYBRID_LLAMA_VISION
#include "mtmd.h"
#include "mtmd-helper.h"
#endif
#include <stdlib.h>
#include <string.h>
#include <limits>
#include <thread>
#include <vector>
#include <atomic>

// =============================================================================
// Log Verbosity Control
// =============================================================================

// Log levels matching Rust's Severity enum
// 0 = Silent (no logs), 1 = Error, 2 = Warn, 3 = Info, 4 = Debug
// Mutes llama.cpp's logs on a thread while it runs a native call whose
// diagnostics may quote caller text (tokenization, decision load and passes).
//
// Only the calling thread is muted: llama.cpp writes those diagnostics on the
// thread that made the call, and a model loading or generating on another
// thread keeps its logs. The threads inside such a call sit in a small table
// rather than in a thread_local flag, because this file must not add
// thread-local storage: the Android gate (tools/scripts/verify_zzz_android.py)
// requires a library built without the speech engine to carry no PT_TLS
// segment.
//
// A call that finds the table full mutes every thread until it returns, as
// one counter did for all calls before: a log is dropped rather than shown.
static const int k_private_thread_slots = 32;
static std::atomic<std::thread::id> g_private_threads[k_private_thread_slots];
static std::atomic<unsigned> g_private_calls_without_slot{0};
struct private_native_scope {
    private_native_scope() {
        const std::thread::id self = std::this_thread::get_id();
        for (int i = 0; i < k_private_thread_slots; ++i) {
            std::thread::id unused;
            if (g_private_threads[i].compare_exchange_strong(unused, self, std::memory_order_acq_rel)) {
                slot = i;
                return;
            }
        }
        g_private_calls_without_slot.fetch_add(1, std::memory_order_acq_rel);
    }
    ~private_native_scope() {
        if (slot >= 0) {
            g_private_threads[slot].store(std::thread::id(), std::memory_order_release);
        } else {
            g_private_calls_without_slot.fetch_sub(1, std::memory_order_acq_rel);
        }
    }
    private_native_scope(const private_native_scope&) = delete;
    private_native_scope& operator=(const private_native_scope&) = delete;

private:
    int slot = -1;
};
static bool in_private_native_call() {
    if (g_private_calls_without_slot.load(std::memory_order_acquire) != 0) return true;
    const std::thread::id self = std::this_thread::get_id();
    for (const auto& thread : g_private_threads) {
        if (thread.load(std::memory_order_acquire) == self) return true;
    }
    return false;
}
static std::atomic<int> g_log_verbosity{0};  // Default: silent (suppress all library logs)

// Custom log callback that filters based on verbosity level
static void xybrid_log_callback(enum ggml_log_level level, const char* text, void* user_data) {
    (void)user_data;  // unused

    int verbosity = g_log_verbosity.load(std::memory_order_relaxed);

    // Map ggml log levels to our verbosity levels
    // GGML_LOG_LEVEL_NONE = 0, DEBUG = 1, INFO = 2, WARN = 3, ERROR = 4
    int required_verbosity;
    switch (level) {
        case GGML_LOG_LEVEL_ERROR:
            required_verbosity = 1;  // Errors need verbosity >= 1
            break;
        case GGML_LOG_LEVEL_WARN:
            required_verbosity = 2;  // Warnings need verbosity >= 2
            break;
        case GGML_LOG_LEVEL_INFO:
            required_verbosity = 3;  // Info needs verbosity >= 3
            break;
        case GGML_LOG_LEVEL_DEBUG:
        default:
            required_verbosity = 4;  // Debug needs verbosity >= 4
            break;
    }

    // Only print if verbosity is high enough, and never from inside a call
    // whose diagnostics may quote caller text.
    if (verbosity >= required_verbosity && !in_private_native_call()) {
        fputs(text, stderr);
    }
}

extern "C" {

// =============================================================================
// Log Control
// =============================================================================

/**
 * Set the verbosity level for llama.cpp/ggml logging.
 *
 * @param level 0 = silent, 1 = errors only, 2 = +warnings, 3 = +info, 4 = +debug
 */
void llama_log_set_verbosity_c(int level) {
    g_log_verbosity.store(level, std::memory_order_relaxed);
}

/**
 * Get the current verbosity level.
 */
int llama_log_get_verbosity_c(void) {
    return g_log_verbosity.load(std::memory_order_relaxed);
}

// =============================================================================
// Backend Management
// =============================================================================

void llama_backend_init_c(void) {
    // Install our custom log callback BEFORE backend init
    // This suppresses the verbose Metal/tensor loading logs
    // Use llama_log_set which internally sets ggml_log_set as well
    llama_log_set(xybrid_log_callback, nullptr);

    llama_backend_init();
}

void llama_backend_free_c(void) {
    llama_backend_free();
}

// =============================================================================
// Model Loading (using new API)
// =============================================================================

llama_model* llama_load_model_from_file_c(
    const char* path_model,
    int n_gpu_layers
) {
    llama_model_params params = llama_model_default_params();
    params.n_gpu_layers = n_gpu_layers;
#ifdef __EMSCRIPTEN__
    // llama.cpp trims mapped files with partial munmap calls. Emscripten's
    // emulated mmap only supports unmapping the original complete allocation,
    // so trimmed mappings otherwise survive model destruction. Read tensors
    // into owned backend buffers that llama_model_free can release instead.
    params.load_mode = LLAMA_LOAD_MODE_NONE;
#endif

    return llama_model_load_from_file(path_model, params);
}

void llama_free_model_c(llama_model* model) {
    if (model) {
        llama_model_free(model);
    }
}

#ifdef XYBRID_LLAMA_VISION
/**
 * @param image_max_tokens  Most tokens one image may become; larger images are
 *                          scaled down to fit. <= 0 keeps the projector's own
 *                          limit (LFM3-VL's is 4096, enough for one image to
 *                          fill a small context).
 */
mtmd_context* mtmd_init_from_file_c(
    const char* mmproj_fname,
    const llama_model* text_model,
    bool use_gpu,
    bool warmup,
    int n_threads,
    bool flash_attn,
    int image_max_tokens
) {
    mtmd_context_params params = mtmd_context_params_default();
    params.use_gpu = use_gpu;
    params.warmup = warmup;
    params.n_threads = n_threads;
    params.flash_attn_type = flash_attn
        ? LLAMA_FLASH_ATTN_TYPE_ENABLED
        : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    if (image_max_tokens > 0) {
        params.image_max_tokens = image_max_tokens;
    }

    return mtmd_init_from_file(mmproj_fname, text_model, params);
}

void mtmd_free_c(mtmd_context* ctx) {
    if (ctx) {
        mtmd_free(ctx);
    }
}

mtmd_bitmap* mtmd_bitmap_init_from_buf_c(
    mtmd_context* ctx,
    const unsigned char* buf,
    size_t len
) {
    return mtmd_helper_bitmap_init_from_buf(
        ctx, buf, len, false, mtmd_helper_init_opt_default()
    ).bitmap;
}

mtmd_bitmap* mtmd_bitmap_init_rgb_c(
    uint32_t nx,
    uint32_t ny,
    const unsigned char* data
) {
    // Upstream requires `data` to be exactly nx * ny * 3 packed RGB bytes;
    // the safe wrapper guarantees that before crossing the FFI boundary.
    return mtmd_bitmap_init(nx, ny, data);
}

void mtmd_bitmap_free_c(mtmd_bitmap* bitmap) {
    if (bitmap) {
        mtmd_bitmap_free(bitmap);
    }
}

uint32_t mtmd_bitmap_get_nx_c(const mtmd_bitmap* bitmap) {
    return mtmd_bitmap_get_nx(bitmap);
}

uint32_t mtmd_bitmap_get_ny_c(const mtmd_bitmap* bitmap) {
    return mtmd_bitmap_get_ny(bitmap);
}

size_t mtmd_bitmap_get_n_bytes_c(const mtmd_bitmap* bitmap) {
    return mtmd_bitmap_get_n_bytes(bitmap);
}

const char* mtmd_bitmap_get_id_c(const mtmd_bitmap* bitmap) {
    if (!bitmap) {
        return nullptr;
    }
    return mtmd_bitmap_get_id(bitmap);
}

void mtmd_bitmap_set_id_c(mtmd_bitmap* bitmap, const char* id) {
    if (bitmap) {
        mtmd_bitmap_set_id(bitmap, id ? id : "");
    }
}

mtmd_input_chunks* mtmd_input_chunks_init_c(void) {
    return mtmd_input_chunks_init();
}

size_t mtmd_input_chunks_size_c(const mtmd_input_chunks* chunks) {
    return chunks ? mtmd_input_chunks_size(chunks) : 0;
}

const mtmd_input_chunk* mtmd_input_chunks_get_c(
    const mtmd_input_chunks* chunks,
    size_t idx
) {
    return chunks ? mtmd_input_chunks_get(chunks, idx) : nullptr;
}

void mtmd_input_chunks_free_c(mtmd_input_chunks* chunks) {
    if (chunks) {
        mtmd_input_chunks_free(chunks);
    }
}

int mtmd_input_chunk_get_type_c(const mtmd_input_chunk* chunk) {
    return chunk ? static_cast<int>(mtmd_input_chunk_get_type(chunk)) : -1;
}

const int32_t* mtmd_input_chunk_get_tokens_text_c(
    const mtmd_input_chunk* chunk,
    size_t* n_tokens_output
) {
    if (n_tokens_output) {
        *n_tokens_output = 0;
    }
    return chunk ? mtmd_input_chunk_get_tokens_text(chunk, n_tokens_output) : nullptr;
}

const mtmd_image_tokens* mtmd_input_chunk_get_tokens_image_c(
    const mtmd_input_chunk* chunk
) {
    return chunk ? mtmd_input_chunk_get_tokens_image(chunk) : nullptr;
}

size_t mtmd_input_chunk_get_n_tokens_c(const mtmd_input_chunk* chunk) {
    return chunk ? mtmd_input_chunk_get_n_tokens(chunk) : 0;
}

int32_t mtmd_input_chunk_get_n_pos_c(const mtmd_input_chunk* chunk) {
    return chunk ? mtmd_input_chunk_get_n_pos(chunk) : 0;
}

size_t mtmd_image_tokens_get_n_tokens_c(const mtmd_image_tokens* image_tokens) {
    return image_tokens ? mtmd_image_tokens_get_n_tokens(image_tokens) : 0;
}

int32_t mtmd_image_tokens_get_n_pos_c(const mtmd_image_tokens* image_tokens) {
    return image_tokens ? mtmd_image_tokens_get_n_pos(image_tokens) : 0;
}

mtmd_decoder_pos mtmd_image_tokens_get_decoder_pos_c(
    const mtmd_image_tokens* image_tokens,
    int32_t pos_0,
    size_t i
) {
    mtmd_decoder_pos empty{};
    return image_tokens ? mtmd_image_tokens_get_decoder_pos(image_tokens, pos_0, i) : empty;
}

size_t mtmd_helper_get_n_tokens_c(const mtmd_input_chunks* chunks) {
    return chunks ? mtmd_helper_get_n_tokens(chunks) : 0;
}

int32_t mtmd_helper_get_n_pos_c(const mtmd_input_chunks* chunks) {
    return chunks ? mtmd_helper_get_n_pos(chunks) : 0;
}

int32_t mtmd_tokenize_c(
    mtmd_context* ctx,
    mtmd_input_chunks* output,
    const char* text,
    bool add_special,
    bool parse_special,
    const mtmd_bitmap** bitmaps,
    size_t n_bitmaps
) {
    if (!ctx || !output || !text) {
        return -1;
    }

    mtmd_input_text input = {};
    input.text = text;
    input.text_len = strlen(text);
    input.add_special = add_special;
    input.parse_special = parse_special;

    return mtmd_tokenize(ctx, output, &input, bitmaps, n_bitmaps);
}

int32_t mtmd_helper_eval_chunks_c(
    mtmd_context* ctx,
    llama_context* lctx,
    const mtmd_input_chunks* chunks,
    int32_t n_past,
    int32_t seq_id,
    int32_t n_batch,
    bool logits_last,
    int32_t* new_n_past
) {
    if (!ctx || !lctx || !chunks || !new_n_past) {
        return -1;
    }
    return mtmd_helper_eval_chunks(
        ctx,
        lctx,
        chunks,
        n_past,
        seq_id,
        n_batch,
        logits_last,
        new_n_past
    );
}
#endif

// =============================================================================
// Context Management (using new API)
// =============================================================================

llama_context* llama_new_context_with_model_c(
    llama_model* model,
    int n_ctx,
    int n_threads,
    int n_batch,
    bool flash_attn
) {
    llama_context_params params = llama_context_default_params();
    params.n_ctx = static_cast<uint32_t>(n_ctx);
    params.n_batch = static_cast<uint32_t>(n_batch > 0 ? n_batch : 512);
    params.flash_attn_type = flash_attn ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    // Use provided thread count, or fall back to hardware concurrency
    int actual_threads = n_threads > 0 ? n_threads : std::thread::hardware_concurrency();
    if (actual_threads == 0) actual_threads = 4;  // Fallback if detection fails
    params.n_threads = static_cast<uint32_t>(actual_threads);
    params.n_threads_batch = static_cast<uint32_t>(actual_threads);

    return llama_init_from_model(model, params);
}

void llama_free_c(llama_context* ctx) {
    if (ctx) {
        llama_free(ctx);
    }
}

void llama_kv_cache_clear_c(llama_context* ctx) {
    if (ctx) {
        // Use the new memory API: get memory and clear it
        llama_memory_t mem = llama_get_memory(ctx);
        if (mem) {
            llama_memory_clear(mem, true);  // Clear data buffers too
        }
    }
}

// Truncate the KV cache for a single sequence to a prefix length, keeping
// positions [0, p_keep) and dropping [p_keep, ∞). Used by the multi-turn
// prefix-reuse path: caller computes the longest common prefix between the
// new prompt and the previously-tokenized prompt, then calls this to drop
// the diverged tail from the cache before re-prefilling only the new tail
// at position p_keep. Pairs with the n_past_in parameter on
// llama_generate_streaming_c.
//
// Returns 0 on success, -1 on null context / no memory available.
int llama_kv_cache_seq_rm_c(llama_context* ctx, int seq_id, int p_keep) {
    if (!ctx) {
        return -1;
    }
    llama_memory_t mem = llama_get_memory(ctx);
    if (!mem) {
        return -1;
    }
    // llama.cpp's seq_rm semantics: remove tokens in the half-open range
    // [p0, p1). p1 = -1 means "to the end". We keep [0, p_keep) and drop
    // everything from p_keep onward.
    llama_memory_seq_rm(mem, (llama_seq_id) seq_id, (llama_pos) p_keep, -1);
    return 0;
}

// Per-sequence state snapshots: the sequence's KV cache cells plus, on
// recurrent / hybrid models, its recurrent state. That makes them the
// prefix-reuse primitive for models where llama_kv_cache_seq_rm_c cannot
// truncate (the recurrent state stays keyed to the full sequence): prefill a
// shared prefix once, save it, then restore it before each request and
// prefill only the new tail with n_past_in = the prefix length.
//
// seq_id must be one of the context's sequences, [0, n_seq_max). llama.cpp
// reads -1 as "every sequence" (the whole cache), and restoring into an id
// outside [-1, LLAMA_MAX_SEQ) hits a GGML_ASSERT (abort) on KV caches, so
// both are rejected here. Failures
// llama.cpp raises as C++ exceptions (truncated buffer, layer or type
// mismatch, no free cells) are caught inside it and reported as 0, which
// these return too. It does not validate the bytes themselves, though: a
// damaged snapshot, or one from another model, can still hit an assert and
// abort, so only pass bytes from llama_state_seq_get_data_c on the same model.
static bool state_seq_args_ok(const llama_context* ctx, int seq_id) {
    return ctx && seq_id >= 0 && (uint32_t) seq_id < llama_n_seq_max(ctx);
}

size_t llama_state_seq_get_size_c(llama_context* ctx, int seq_id) {
    if (!state_seq_args_ok(ctx, seq_id)) {
        return 0;
    }
    return llama_state_seq_get_size(ctx, (llama_seq_id) seq_id);
}

size_t llama_state_seq_get_data_c(llama_context* ctx, uint8_t* dst, size_t size, int seq_id) {
    if (!state_seq_args_ok(ctx, seq_id) || !dst) {
        return 0;
    }
    return llama_state_seq_get_data(ctx, dst, size, (llama_seq_id) seq_id);
}

size_t llama_state_seq_set_data_c(llama_context* ctx, const uint8_t* src, size_t size, int seq_id) {
    if (!state_seq_args_ok(ctx, seq_id) || !src || size == 0) {
        return 0;
    }
    // Clear the sequence first: llama.cpp only does so for a non-empty
    // snapshot, so restoring an empty one would otherwise keep the old KV
    // cells (and, on hybrid models, drop only the recurrent half).
    llama_memory_t mem = llama_get_memory(ctx);
    llama_memory_seq_rm(mem, (llama_seq_id) seq_id, -1, -1);
    const size_t n_read = llama_state_seq_set_data(ctx, src, size, (llama_seq_id) seq_id);
    if (n_read == 0) {
        // llama.cpp only clears the sequence when a read returns false. A
        // thrown read can leave cells half restored, and on hybrid models a
        // rejected attention part leaves the recurrent state. Clear both
        // again, so a failed restore always leaves the sequence empty.
        llama_memory_seq_rm(mem, (llama_seq_id) seq_id, -1, -1);
    }
    return n_read;
}

// =============================================================================
// Tokenization (using new vocab API)
// =============================================================================

int llama_tokenize_c(
    const llama_model* model,
    const char* text,
    int text_len,
    int32_t* tokens,
    int n_tokens_max,
    bool add_special,
    bool parse_special
) {
    if (!model || !text || text_len < 0 || n_tokens_max < 0 || (!tokens && n_tokens_max != 0)) {
        return (-2147483647 - 1);
    }
    // Tokenizer diagnostics in upstream can contain prompt substrings. Suppress
    // them even when the application enabled native debug logging.
    private_native_scope silence;
    try {
        const llama_vocab* vocab = llama_model_get_vocab(model);
        return llama_tokenize(vocab, text, text_len, tokens, n_tokens_max, add_special, parse_special);
    } catch (...) { return (-2147483647 - 1); }
}

int llama_token_to_piece_c(
    const llama_model* model,
    int32_t token,
    char* buf,
    int length,
    int lstrip,
    bool special
) {
    const llama_vocab* vocab = llama_model_get_vocab(model);
    return llama_token_to_piece(vocab, token, buf, length, lstrip, special);
}

// =============================================================================
// Special Tokens (using new vocab API)
// =============================================================================

int32_t llama_token_bos_c(const llama_model* model) {
    const llama_vocab* vocab = llama_model_get_vocab(model);
    return llama_vocab_bos(vocab);
}

int32_t llama_token_eos_c(const llama_model* model) {
    const llama_vocab* vocab = llama_model_get_vocab(model);
    return llama_vocab_eos(vocab);
}

int32_t llama_token_nl_c(const llama_model* model) {
    const llama_vocab* vocab = llama_model_get_vocab(model);
    return llama_vocab_nl(vocab);
}

/**
 * Check if a token is an end-of-generation token.
 *
 * Unlike llama_token_eos_c() which returns the primary EOS token,
 * this checks ALL end-of-generation tokens registered in the model vocabulary.
 * Modern models have multiple EOG tokens:
 *   - Llama 3: <|eot_id|> (128009) + <|end_of_text|> (128001)
 *   - Gemma: <end_of_turn> (107)
 *   - Qwen: <|im_end|> + <|endoftext|>
 *
 * @return true if the token is any end-of-generation token
 */
bool llama_vocab_is_eog_c(const llama_model* model, int32_t token) {
    const llama_vocab* vocab = llama_model_get_vocab(model);
    return llama_vocab_is_eog(vocab, token);
}

/**
 * Whether tokenizing with add_special prepends the BOS token.
 *
 * Reads the GGUF `tokenizer.ggml.add_bos_token` flag. Most vocabularies set
 * it, but some (LFM3) leave BOS to the chat template's `bos_token`; a prompt
 * rendered without it then starts without BOS.
 */
bool llama_vocab_get_add_bos_c(const llama_model* model) {
    const llama_vocab* vocab = llama_model_get_vocab(model);
    return llama_vocab_get_add_bos(vocab);
}

int llama_n_vocab_c(const llama_model* model) {
    const llama_vocab* vocab = llama_model_get_vocab(model);
    return llama_vocab_n_tokens(vocab);
}

int llama_n_ctx_c(const llama_context* ctx) {
    return static_cast<int>(llama_n_ctx(ctx));
}

// Returns true if the model uses a fully recurrent architecture
// (Mamba, RWKV, etc.). See `llama_model_has_recurrent_state_c` for
// the predicate the KV-cache prefix-reuse path should actually gate
// on — that one also covers hybrid architectures (LFM, Qwen35,
// Granite-hybrid) which mix attention + recurrent layers and have the
// same cache-truncation hazard.
bool llama_model_is_recurrent_c(const llama_model* model) {
    if (!model) {
        return false;
    }
    return llama_model_is_recurrent(model);
}

// Returns true if the model has any recurrent state — either fully
// recurrent (Mamba, RWKV) or hybrid (LFM2, LFM2MOE, Qwen35,
// Qwen35MOE, Granite-hybrid, etc.). Hybrid models interleave
// attention and recurrent layers; the recurrent layers accumulate
// state across positions, so truncating the cache by position via
// `llama_kv_cache_seq_rm` leaves the residual state inconsistent
// with the new prefix length and `llama_decode` fails on the
// diverging tail.
//
// The Rust adapter's `prepare_kv_cache_and_get_tail` must skip
// prefix-reuse and full-clear the cache between turns when this
// returns true. Wraps the two upstream predicates in one call so
// callers don't need to know the recurrent / hybrid distinction.
bool llama_model_has_recurrent_state_c(const llama_model* model) {
    if (!model) {
        return false;
    }
    return llama_model_is_recurrent(model) || llama_model_is_hybrid(model);
}

// =============================================================================
// Generation (low-level)
// =============================================================================

int llama_decode_c(llama_context* ctx, const llama_batch* batch) {
    return llama_decode(ctx, *batch);
}

float* llama_get_logits_c(llama_context* ctx) {
    return llama_get_logits(ctx);
}

// =============================================================================
// Chat Template
// =============================================================================

int llama_chat_apply_template_c(
    const char* tmpl,
    const llama_chat_message* chat,
    size_t n_msg,
    bool add_ass,
    char* buf,
    int length
) {
    return llama_chat_apply_template(
        tmpl,
        chat,
        n_msg,
        add_ass,
        buf,
        length
    );
}

/**
 * Get the model's chat template string from GGUF metadata.
 *
 * @param model  The llama model
 * @return       The chat template string, or nullptr if not available
 */
const char* llama_model_chat_template_c(const llama_model* model) {
    if (!model) return nullptr;
    return llama_model_chat_template(model, nullptr);
}

/**
 * Format chat messages using the model's built-in chat template.
 *
 * @param model     The llama model (for extracting chat template metadata)
 * @param roles     Array of role strings ("user", "assistant", "system")
 * @param contents  Array of content strings
 * @param n_msg     Number of messages
 * @param buf       Output buffer for formatted prompt
 * @param buf_size  Size of output buffer
 * @return          Length of formatted prompt, or negative on error
 */
int llama_format_chat_with_model_c(
    const llama_model* model,
    const char** roles,
    const char** contents,
    size_t n_msg,
    char* buf,
    int buf_size
) {
    if (!model || !roles || !contents || n_msg == 0) {
        return -1;
    }

    // Build llama_chat_message array
    std::vector<llama_chat_message> messages(n_msg);
    for (size_t i = 0; i < n_msg; i++) {
        messages[i].role = roles[i];
        messages[i].content = contents[i];
    }

    // Extract the model's chat template from GGUF metadata.
    // This returns the template embedded by the model author (e.g., Gemma uses
    // <start_of_turn>/<end_of_turn>, Qwen uses ChatML <|im_start|>/<|im_end|>).
    // Do not pass nullptr through to llama_chat_apply_template: llama.cpp treats
    // that as "use its built-in ChatML fallback", but xybrid-core owns fallback
    // prompt policy.
    const char* tmpl = llama_model_chat_template(model, nullptr);
    if (tmpl == nullptr || tmpl[0] == '\0') {
        return -1;
    }

    int result = llama_chat_apply_template(
        tmpl,
        messages.data(),
        n_msg,
        true,     // add_ass: add assistant start tag
        buf,
        buf_size
    );

    return result;
}

// =============================================================================
// Batch Management
// =============================================================================

llama_batch llama_batch_init_c(int n_tokens, int embd, int n_seq_max) {
    return llama_batch_init(n_tokens, embd, n_seq_max);
}

void llama_batch_free_c(llama_batch batch) {
    llama_batch_free(batch);
}

// =============================================================================
// Sampler Management
// =============================================================================

llama_sampler* llama_sampler_chain_create_c(
    const llama_model* model,
    float temperature,
    float top_p,
    float min_p,
    int top_k,
    float repeat_penalty,
    int penalty_last_n,
    uint32_t seed,
    const char* grammar,
    const char* grammar_root,
    const int32_t* banned_tokens,
    int n_banned_tokens
) {
    // Create sampler chain with default params
    llama_sampler_chain_params chain_params = llama_sampler_chain_default_params();
    llama_sampler* chain = llama_sampler_chain_init(chain_params);
    if (!chain) {
        return nullptr;
    }

    // Banned tokens come before everything else: each gets logit = -inf, so
    // no sampler after it (grammar, penalties, top_k/top_p/min_p, temp,
    // dist/greedy) can pick one. llama_sampler_init_logit_bias copies the
    // array. Ids outside the vocabulary are skipped, and a NULL/empty list
    // (or missing model) bans nothing.
    if (banned_tokens && n_banned_tokens > 0 && model) {
        const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
        std::vector<llama_logit_bias> bans;
        bans.reserve(n_banned_tokens);
        for (int i = 0; i < n_banned_tokens; ++i) {
            if (banned_tokens[i] >= 0 && banned_tokens[i] < n_vocab) {
                bans.push_back({banned_tokens[i], -std::numeric_limits<float>::infinity()});
            }
        }
        if (!bans.empty()) {
            llama_sampler* ban_smpl = llama_sampler_init_logit_bias(
                n_vocab, static_cast<int32_t>(bans.size()), bans.data());
            if (ban_smpl) {
                llama_sampler_chain_add(chain, ban_smpl);
            }
        }
    }

    // Grammar constraint goes next: it masks (sets logit = -inf) every token
    // the GBNF grammar would reject, so all downstream samplers (penalties,
    // top_k/top_p/min_p, temp, dist/greedy) only ever see grammar-valid
    // candidates. The chain's per-token llama_sampler_accept (below, in the
    // generation loops) advances this sub-sampler's parse state. A NULL/empty
    // grammar (or missing model) leaves generation unconstrained.
    if (grammar && grammar[0] && model) {
        const llama_vocab* vocab = llama_model_get_vocab(model);
        const char* root = (grammar_root && grammar_root[0]) ? grammar_root : "root";
        llama_sampler* grammar_smpl = llama_sampler_init_grammar(vocab, grammar, root);
        if (grammar_smpl) {
            llama_sampler_chain_add(chain, grammar_smpl);
        } else {
            fprintf(stderr,
                    "llama_sampler_chain_create_c: failed to compile GBNF grammar "
                    "(root rule '%s'); continuing unconstrained.\n", root);
        }
    }

    // Add samplers in order: penalties -> top_k -> top_p -> min_p -> temp -> dist
    // Repetition penalty must come first to modify logits before sampling
    if (repeat_penalty != 1.0f && penalty_last_n > 0) {
        if (!model) {
            llama_sampler_free(chain);
            return nullptr;
        }
        llama_sampler_chain_add(chain, llama_sampler_init_penalties(
            llama_vocab_n_tokens(llama_model_get_vocab(model)),
            penalty_last_n,    // penalty_last_n: how many tokens to consider
            repeat_penalty,    // penalty_repeat: > 1.0 penalizes repetition
            0.0f,              // penalty_freq: frequency penalty (disabled)
            0.0f               // penalty_present: presence penalty (disabled)
        ));
    }

    if (top_k > 0) {
        llama_sampler_chain_add(chain, llama_sampler_init_top_k(top_k));
    }
    if (top_p > 0.0f && top_p < 1.0f) {
        llama_sampler_chain_add(chain, llama_sampler_init_top_p(top_p, 1));
    }
    // min_p: prune tokens with probability < min_p * max_probability.
    // More adaptive than top_p — aggressive when confident, permissive when uncertain.
    if (min_p > 0.0f && min_p < 1.0f) {
        llama_sampler_chain_add(chain, llama_sampler_init_min_p(min_p, 1));
    }
    if (temperature > 0.0f) {
        llama_sampler_chain_add(chain, llama_sampler_init_temp(temperature));
        llama_sampler_chain_add(chain, llama_sampler_init_dist(seed));
    } else {
        // Greedy decoding when temperature is 0
        llama_sampler_chain_add(chain, llama_sampler_init_greedy());
    }

    return chain;
}

void llama_sampler_free_c(llama_sampler* smpl) {
    if (smpl) {
        llama_sampler_free(smpl);
    }
}

// =============================================================================
// Stop Sequence Checking
// =============================================================================

/**
 * Check if the generated tokens end with any of the stop sequences.
 *
 * @param output_tokens Generated tokens so far
 * @param n_generated   Number of generated tokens
 * @param stop_seqs     Array of stop sequences (flattened token IDs)
 * @param stop_lens     Length of each stop sequence
 * @param n_stop_seqs   Number of stop sequences
 * @return true if a stop sequence was matched
 */
static bool check_stop_sequences(
    const int32_t* output_tokens,
    int n_generated,
    const int32_t* stop_seqs,
    const int* stop_lens,
    int n_stop_seqs
) {
    if (!stop_seqs || !stop_lens || n_stop_seqs <= 0 || n_generated <= 0) {
        return false;
    }

    int seq_offset = 0;
    for (int s = 0; s < n_stop_seqs; s++) {
        int seq_len = stop_lens[s];

        // Check if we have enough tokens to match this stop sequence
        if (seq_len > 0 && n_generated >= seq_len) {
            bool match = true;
            for (int i = 0; i < seq_len; i++) {
                if (output_tokens[n_generated - seq_len + i] != stop_seqs[seq_offset + i]) {
                    match = false;
                    break;
                }
            }
            if (match) {
                return true;
            }
        }
        seq_offset += seq_len;
    }
    return false;
}

// =============================================================================
// Generation Loop
// =============================================================================

/**
 * Generate tokens from input tokens using autoregressive decoding.
 *
 * @param ctx         The llama context
 * @param model       The llama model (for EOS token)
 * @param input_tokens Input token array
 * @param n_input     Number of input tokens
 * @param output_tokens Output buffer for generated tokens
 * @param max_tokens  Maximum tokens to generate
 * @param temperature Sampling temperature (0 = greedy)
 * @param top_p       Top-p (nucleus) sampling threshold
 * @param min_p       Min-p sampling threshold (0.0 = disabled, 0.05 = default)
 * @param top_k       Top-k sampling (0 = disabled)
 * @param repeat_penalty Repetition penalty (1.0 = disabled, > 1.0 = penalize)
 * @param seed        Random seed for sampling
 * @param banned_tokens   Token IDs the sampler never picks (can be NULL)
 * @param n_banned_tokens Number of banned tokens (0 if none)
 * @param stop_seqs   Flattened array of stop sequence token IDs (can be NULL)
 * @param stop_lens   Length of each stop sequence (can be NULL)
 * @param n_stop_seqs Number of stop sequences (0 if none)
 * @return Number of tokens generated, or negative on error
 */
int llama_generate_c(
    llama_context* ctx,
    const llama_model* model,
    const int32_t* input_tokens,
    int n_input,
    int32_t* output_tokens,
    int max_tokens,
    float temperature,
    float top_p,
    float min_p,
    int top_k,
    float repeat_penalty,
    uint32_t seed,
    const char* grammar,
    const char* grammar_root,
    const int32_t* banned_tokens,
    int n_banned_tokens,
    const int32_t* stop_seqs,
    const int* stop_lens,
    int n_stop_seqs
) {
    if (!ctx || !model || !input_tokens || !output_tokens || n_input <= 0 || max_tokens <= 0) {
        return -1;
    }

    // Validate input tokens fit within context window.
    // n_input must be strictly less than n_ctx to leave room for at least 1 generated token.
    const int n_ctx = llama_n_ctx(ctx);
    if (n_input >= n_ctx) {
        fprintf(stderr, "llama_generate_c: input tokens (%d) >= context window (%d)\n", n_input, n_ctx);
        return -4;  // Input too long for context window
    }

    const llama_vocab* vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    // Create sampler chain with repetition penalty
    // penalty_last_n = 64 is a reasonable default (consider last 64 tokens for penalty)
    llama_sampler* sampler = llama_sampler_chain_create_c(
        model, temperature, top_p, min_p, top_k, repeat_penalty, 64, seed,
        grammar, grammar_root, banned_tokens, n_banned_tokens
    );
    if (!sampler) {
        return -2;
    }

    // Use a batch sized to n_batch (the decode limit per call, default 512).
    // Input tokens are processed in chunks of n_batch to avoid exceeding
    // llama_decode's per-call limit.
    const int n_batch = llama_n_batch(ctx);
    llama_batch batch = llama_batch_init(n_batch > 0 ? n_batch : 512, 0, 1);

    int n_generated = 0;
    int n_cur = 0;  // Current position in context

    // Pre-allocate candidates buffer once — reused every token.
    // Avoids ~128KB alloc/free per token (n_vocab * sizeof(llama_token_data)).
    llama_token_data* candidates_data = new llama_token_data[n_vocab];

    // Process input tokens in chunks of n_batch.
    // Previously tried to decode all tokens in one call, which failed when
    // n_input > n_batch (default 512).
    for (int chunk_start = 0; chunk_start < n_input; chunk_start += n_batch) {
        int chunk_end = chunk_start + n_batch;
        if (chunk_end > n_input) chunk_end = n_input;

        batch.n_tokens = 0;
        for (int i = chunk_start; i < chunk_end; i++) {
            batch.token[batch.n_tokens] = input_tokens[i];
            batch.pos[batch.n_tokens] = n_cur;
            batch.n_seq_id[batch.n_tokens] = 1;
            batch.seq_id[batch.n_tokens][0] = 0;
            // Only request logits for the very last input token
            batch.logits[batch.n_tokens] = (i == n_input - 1) ? 1 : 0;
            batch.n_tokens++;
            n_cur++;
        }

        int decode_result = llama_decode(ctx, batch);
        if (decode_result != 0) {
            // Mirror the streaming wrapper's diagnostic so the -3 Rust
            // error message can point at a real stderr line. Always-on
            // (not gated on llama.cpp verbosity) — this path has no
            // n_past_in / prefix-reuse, so a decode failure here points
            // at the input chunk itself, not a KV-cache state mismatch.
            fprintf(stderr,
                    "llama_generate_c: llama_decode returned %d on prefill "
                    "chunk [%d, %d), n_input=%d, n_ctx=%d.\n",
                    decode_result, chunk_start, chunk_end, n_input, n_ctx);
            delete[] candidates_data;
            llama_batch_free(batch);
            llama_sampler_free(sampler);
            return -3;
        }
    }

    // Generation loop
    while (n_generated < max_tokens) {
        // Get logits for the last token
        float* logits = llama_get_logits_ith(ctx, batch.n_tokens - 1);
        if (!logits) {
            break;
        }

        // Fill candidates from logits (reuses pre-allocated buffer)
        llama_token_data_array candidates;
        for (int i = 0; i < n_vocab; i++) {
            candidates_data[i].id = i;
            candidates_data[i].logit = logits[i];
            candidates_data[i].p = 0.0f;
        }

        candidates.data = candidates_data;
        candidates.size = n_vocab;
        candidates.selected = -1;
        candidates.sorted = false;

        // Apply sampler chain to get next token
        llama_sampler_apply(sampler, &candidates);

        llama_token new_token = candidates.data[candidates.selected].id;

        // Accept token in sampler (for repetition penalty etc)
        llama_sampler_accept(sampler, new_token);

        // Store generated token
        output_tokens[n_generated] = new_token;
        n_generated++;

        // Check for end-of-generation (covers ALL EOG tokens, not just primary EOS).
        // Llama 3: <|eot_id|> + <|end_of_text|>, Gemma: <end_of_turn>, Qwen: <|im_end|>, etc.
        if (llama_vocab_is_eog(vocab, new_token)) {
            break;
        }

        // Check for stop sequences
        if (check_stop_sequences(output_tokens, n_generated, stop_seqs, stop_lens, n_stop_seqs)) {
            break;
        }

        // Prepare batch for next token
        batch.n_tokens = 0;
        batch.token[0] = new_token;
        batch.pos[0] = n_cur;
        batch.n_seq_id[0] = 1;
        batch.seq_id[0][0] = 0;
        batch.logits[0] = 1;  // Request logits for this token
        batch.n_tokens = 1;
        n_cur++;

        // Decode the new token
        if (llama_decode(ctx, batch) != 0) {
            break;
        }
    }

    delete[] candidates_data;
    llama_batch_free(batch);
    llama_sampler_free(sampler);

    return n_generated;
}

// =============================================================================
// Streaming Generation
// =============================================================================

/**
 * Callback type for streaming token generation.
 *
 * @param token_id   The raw token ID
 * @param token_text The decoded token text (null-terminated)
 * @param user_data  User-provided context pointer
 * @return 0 to continue, non-zero to stop generation
 */
/**
 * Generate tokens from logits already present in the llama context.
 *
 * This is the post-prefill half of llama_generate_streaming_c. Multimodal
 * llama.cpp uses mtmd_helper_eval_chunks() to prefill text/image chunks and
 * leave logits for the final prompt position, then this function samples from
 * those logits and continues autoregressive decoding.
 *
 * @param n_past Number of positions already prefilled in the KV cache.
 */
int llama_generate_from_current_logits_c(
    llama_context* ctx,
    const llama_model* model,
    int32_t* output_tokens,
    int max_tokens,
    float temperature,
    float top_p,
    float min_p,
    int top_k,
    float repeat_penalty,
    uint32_t seed,
    const char* grammar,
    const char* grammar_root,
    const int32_t* banned_tokens,
    int n_banned_tokens,
    const int32_t* stop_seqs,
    const int* stop_lens,
    int n_stop_seqs,
    llama_token_callback_c callback,
    void* user_data,
    int n_past
) {
    if (!ctx || !model || !output_tokens || max_tokens <= 0 || n_past < 0) {
        return -1;
    }

    const int n_ctx = llama_n_ctx(ctx);
    if (n_past >= n_ctx) {
        fprintf(stderr, "llama_generate_from_current_logits_c: prefix (%d) >= context window (%d)\n",
                n_past, n_ctx);
        return -4;
    }

    const llama_vocab* vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    llama_sampler* sampler = llama_sampler_chain_create_c(
        model, temperature, top_p, min_p, top_k, repeat_penalty, 64, seed,
        grammar, grammar_root, banned_tokens, n_banned_tokens
    );
    if (!sampler) {
        return -2;
    }

    const int n_batch = llama_n_batch(ctx);
    llama_batch batch = llama_batch_init(n_batch > 0 ? n_batch : 512, 0, 1);

    int n_generated = 0;
    int n_cur = n_past;
    bool stopped_by_callback = false;
    bool use_current_context_logits = true;
    char token_buf[1024];

    llama_token_data* candidates_data = new llama_token_data[n_vocab];

    while (n_generated < max_tokens) {
        float* logits = use_current_context_logits
            ? llama_get_logits(ctx)
            : llama_get_logits_ith(ctx, 0);
        if (!logits) {
            delete[] candidates_data;
            llama_batch_free(batch);
            llama_sampler_free(sampler);
            return -5;
        }

        llama_token_data_array candidates;
        for (int i = 0; i < n_vocab; i++) {
            candidates_data[i].id = i;
            candidates_data[i].logit = logits[i];
            candidates_data[i].p = 0.0f;
        }

        candidates.data = candidates_data;
        candidates.size = n_vocab;
        candidates.selected = -1;
        candidates.sorted = false;

        llama_sampler_apply(sampler, &candidates);
        llama_token new_token = candidates.data[candidates.selected].id;
        llama_sampler_accept(sampler, new_token);

        output_tokens[n_generated] = new_token;
        n_generated++;

        if (llama_vocab_is_eog(vocab, new_token)) {
            break;
        }

        if (callback) {
            int len = llama_token_to_piece_c(model, new_token, token_buf, sizeof(token_buf) - 1, 0, true);
            if (len > 0) {
                token_buf[len] = '\0';
            } else {
                token_buf[0] = '\0';
            }

            int cb_result = callback(new_token, token_buf, user_data);
            if (cb_result != 0) {
                stopped_by_callback = true;
                break;
            }
        }

        if (check_stop_sequences(output_tokens, n_generated, stop_seqs, stop_lens, n_stop_seqs)) {
            break;
        }

        if (n_cur >= n_ctx) {
            delete[] candidates_data;
            llama_batch_free(batch);
            llama_sampler_free(sampler);
            return -4;
        }

        batch.n_tokens = 0;
        batch.token[0] = new_token;
        batch.pos[0] = n_cur;
        batch.n_seq_id[0] = 1;
        batch.seq_id[0][0] = 0;
        batch.logits[0] = 1;
        batch.n_tokens = 1;
        n_cur++;
        use_current_context_logits = false;

        int decode_result = llama_decode(ctx, batch);
        if (decode_result != 0) {
            fprintf(stderr,
                    "llama_generate_from_current_logits_c: llama_decode returned %d "
                    "for generated token at position %d, n_ctx=%d.\n",
                    decode_result, n_cur - 1, n_ctx);
            delete[] candidates_data;
            llama_batch_free(batch);
            llama_sampler_free(sampler);
            return -3;
        }
    }

    delete[] candidates_data;
    llama_batch_free(batch);
    llama_sampler_free(sampler);

    return stopped_by_callback ? -n_generated : n_generated;
}

/**
 * Generate tokens with streaming callback.
 *
 * Same as llama_generate_c but calls the callback for each generated token.
 * If the callback returns non-zero, generation stops early.
 *
 * @param ctx         The llama context
 * @param model       The llama model
 * @param input_tokens Input token array
 * @param n_input     Number of input tokens
 * @param output_tokens Output buffer for generated tokens
 * @param max_tokens  Maximum tokens to generate
 * @param temperature Sampling temperature (0 = greedy)
 * @param top_p       Top-p (nucleus) sampling threshold
 * @param min_p       Min-p sampling threshold (0.0 = disabled, 0.05 = default)
 * @param top_k       Top-k sampling (0 = disabled)
 * @param repeat_penalty Repetition penalty (1.0 = disabled)
 * @param seed        Random seed for sampling
 * @param banned_tokens   Token IDs the sampler never picks (can be NULL)
 * @param n_banned_tokens Number of banned tokens (0 if none)
 * @param stop_seqs   Flattened array of stop sequence token IDs (can be NULL)
 * @param stop_lens   Length of each stop sequence (can be NULL)
 * @param n_stop_seqs Number of stop sequences (0 if none)
 * @param callback    Callback function called for each token (can be NULL)
 * @param user_data   User data passed to callback
 * @return Number of tokens generated, or negative on error
 */
int llama_generate_streaming_c(
    llama_context* ctx,
    const llama_model* model,
    const int32_t* input_tokens,
    int n_input,
    int32_t* output_tokens,
    int max_tokens,
    float temperature,
    float top_p,
    float min_p,
    int top_k,
    float repeat_penalty,
    uint32_t seed,
    const char* grammar,
    const char* grammar_root,
    const int32_t* banned_tokens,
    int n_banned_tokens,
    const int32_t* stop_seqs,
    const int* stop_lens,
    int n_stop_seqs,
    llama_token_callback_c callback,
    void* user_data,
    // Position in the KV cache where input_tokens should be prefilled.
    // Pass 0 for the legacy "fresh prefill from scratch" behaviour. Positive
    // values let the caller skip prefill for a shared prefix that's already
    // in the cache: truncate the cache to length n_past_in (via
    // llama_kv_cache_seq_rm_c above), then call this with input_tokens =
    // the diverged tail and n_past_in = the prefix length. The wrapper
    // prefills the tail at positions [n_past_in, n_past_in + n_input).
    int n_past_in
) {
    if (!ctx || !model || !input_tokens || !output_tokens || n_input <= 0 || max_tokens <= 0) {
        return -1;
    }
    if (n_past_in < 0) {
        return -1;
    }

    // Validate the prefilled prefix + new tail fits within the context window.
    // Without n_past_in this collapses to the original n_input >= n_ctx check.
    const int n_ctx = llama_n_ctx(ctx);
    if (n_past_in + n_input >= n_ctx) {
        fprintf(stderr, "llama_generate_streaming_c: prefix (%d) + input (%d) >= context window (%d)\n",
                n_past_in, n_input, n_ctx);
        return -4;  // Input too long for context window
    }

    const llama_vocab* vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    // Create sampler chain with repetition penalty
    llama_sampler* sampler = llama_sampler_chain_create_c(
        model, temperature, top_p, min_p, top_k, repeat_penalty, 64, seed,
        grammar, grammar_root, banned_tokens, n_banned_tokens
    );
    if (!sampler) {
        return -2;
    }

    // Use a batch sized to n_batch (the decode limit per call, default 512).
    const int n_batch = llama_n_batch(ctx);
    llama_batch batch = llama_batch_init(n_batch > 0 ? n_batch : 512, 0, 1);

    int n_generated = 0;
    // Start prefill at the caller-supplied position so we slot the new
    // tail in right after whatever shared prefix is already in the cache.
    // Generation loop continues from the same counter post-prefill.
    int n_cur = n_past_in;
    bool stopped_by_callback = false;

    // Pre-allocate candidates buffer once — reused every token.
    llama_token_data* candidates_data = new llama_token_data[n_vocab];

    // Process input tokens in chunks of n_batch.
    for (int chunk_start = 0; chunk_start < n_input; chunk_start += n_batch) {
        int chunk_end = chunk_start + n_batch;
        if (chunk_end > n_input) chunk_end = n_input;

        batch.n_tokens = 0;
        for (int i = chunk_start; i < chunk_end; i++) {
            batch.token[batch.n_tokens] = input_tokens[i];
            batch.pos[batch.n_tokens] = n_cur;
            batch.n_seq_id[batch.n_tokens] = 1;
            batch.seq_id[batch.n_tokens][0] = 0;
            batch.logits[batch.n_tokens] = (i == n_input - 1) ? 1 : 0;
            batch.n_tokens++;
            n_cur++;
        }

        int decode_result = llama_decode(ctx, batch);
        if (decode_result != 0) {
            // Surface the actual llama_decode return code via stderr so
            // operators running with XYBRID_LLAMACPP_VERBOSITY>=2 can
            // distinguish KV-cache state mismatch (common on recurrent /
            // hybrid arch models when prefix-reuse is misapplied) from
            // hard runtime failures. The wrapper still returns -3 to
            // preserve the Rust-side error-code contract.
            fprintf(stderr,
                    "llama_generate_streaming_c: llama_decode returned %d on "
                    "prefill chunk [%d, %d) at n_past_in=%d, n_input=%d, n_ctx=%d. "
                    "On recurrent/hybrid models this usually indicates "
                    "prefix-reuse left the cache in an inconsistent state.\n",
                    decode_result, chunk_start, chunk_end, n_past_in, n_input, n_ctx);
            delete[] candidates_data;
            llama_batch_free(batch);
            llama_sampler_free(sampler);
            return -3;
        }
    }

    // Buffer for token text conversion (1024 to handle merged/multi-byte tokens)
    char token_buf[1024];

    // Generation loop
    while (n_generated < max_tokens) {
        // Get logits for the last token
        float* logits = llama_get_logits_ith(ctx, batch.n_tokens - 1);
        if (!logits) {
            break;
        }

        // Fill candidates from logits (reuses pre-allocated buffer)
        llama_token_data_array candidates;
        for (int i = 0; i < n_vocab; i++) {
            candidates_data[i].id = i;
            candidates_data[i].logit = logits[i];
            candidates_data[i].p = 0.0f;
        }

        candidates.data = candidates_data;
        candidates.size = n_vocab;
        candidates.selected = -1;
        candidates.sorted = false;

        // Apply sampler chain to get next token
        llama_sampler_apply(sampler, &candidates);

        llama_token new_token = candidates.data[candidates.selected].id;

        // Accept token in sampler (for repetition penalty etc)
        llama_sampler_accept(sampler, new_token);

        // Store generated token
        output_tokens[n_generated] = new_token;
        n_generated++;

        // Check for end-of-generation BEFORE emitting to callback.
        // This prevents EOG tokens (e.g. <|im_end|>, <end_of_turn>, <|eot_id|>)
        // from leaking into the output as literal text.
        if (llama_vocab_is_eog(vocab, new_token)) {
            break;
        }

        // Call streaming callback if provided
        if (callback) {
            // Convert token to text
            int len = llama_token_to_piece_c(model, new_token, token_buf, sizeof(token_buf) - 1, 0, true);
            if (len > 0) {
                token_buf[len] = '\0';
            } else {
                token_buf[0] = '\0';
            }

            // Call callback - if it returns non-zero, stop generation
            int cb_result = callback(new_token, token_buf, user_data);
            if (cb_result != 0) {
                stopped_by_callback = true;
                break;
            }
        }

        // Check for stop sequences
        if (check_stop_sequences(output_tokens, n_generated, stop_seqs, stop_lens, n_stop_seqs)) {
            break;
        }

        // Prepare batch for next token
        batch.n_tokens = 0;
        batch.token[0] = new_token;
        batch.pos[0] = n_cur;
        batch.n_seq_id[0] = 1;
        batch.seq_id[0][0] = 0;
        batch.logits[0] = 1;
        batch.n_tokens = 1;
        n_cur++;

        // Decode the new token
        if (llama_decode(ctx, batch) != 0) {
            break;
        }
    }

    delete[] candidates_data;
    llama_batch_free(batch);
    llama_sampler_free(sampler);

    // Return negative if stopped by callback (to distinguish from normal completion)
    // The absolute value is still the number of tokens generated
    return stopped_by_callback ? -n_generated : n_generated;
}

} // extern "C"

// The only common sources linked by this bridge are the pinned Jinja parser,
// runtime, value/string helpers, JSON and Unicode. No server/chat application.
#include "jinja/parser.h"
#include "json.h"
#include <cstring>
#include <limits>
#include <memory>
#include <string>

// llama.cpp exports these only from its internal staging header
// (src/llama-ext.h), with no public equivalent. Including that header would
// put llama.cpp's source tree, and a second ggml.h, on every dependent's
// include path. Declared here with the header's C++ linkage instead; a
// parameter change upstream fails the link.
LLAMA_API int32_t llama_model_n_devices(const struct llama_model * model);
LLAMA_API ggml_backend_dev_t llama_model_get_device(const struct llama_model * model, int i);
LLAMA_API bool llama_batch_ext_set_attn_scope(struct llama_batch_ext * batch, int32_t idx, int32_t scope);

namespace {
constexpr uint32_t decision_context_size = 4096;
// common_init_result gives an lfm3-d1 context this many outputs
// (COMMON_DECISION_LFM3_D1_SET_SIZE): one per question of a packed prompt.
constexpr uint32_t decision_max_outputs = 16;
constexpr size_t decision_byte_limit = 8 * 1024 * 1024;

int copy_decision_text(const char* text, char* out, size_t capacity) {
    if (!text) return -1;
    const size_t size = std::strlen(text);
    if (size > static_cast<size_t>(std::numeric_limits<int>::max())) return -2;
    if (out && capacity > size) std::memcpy(out, text, size + 1);
    return static_cast<int>(size);
}

struct decision_renderer {
    std::string source;
    jinja::program program;
    explicit decision_renderer(const std::string& text) {
        jinja::lexer lexer;
        auto lexed = lexer.tokenize(text);
        source = lexed.source;
        program = jinja::parse_from_tokens(lexed);
    }
};

struct decision_abort_scope {
    llama_context* ctx;
    ~decision_abort_scope() noexcept {
        // Never retain a Rust callback even when native synchronization throws.
        try { llama_synchronize(ctx); } catch (...) {}
        llama_set_abort_callback(ctx, nullptr, nullptr);
    }
};

// The Metal backend registers as "MTL". Null where the build has no Metal
// backend or the machine has no Metal device.
ggml_backend_dev_t decision_metal_device() {
    auto reg = ggml_backend_reg_by_name("MTL");
    return reg && ggml_backend_reg_dev_count(reg) ? ggml_backend_reg_dev_get(reg, 0) : nullptr;
}

// Decision models run on no offload device, or on the Metal device alone.
bool decision_model_devices_valid(const llama_model* model) {
    const int32_t n_devices = llama_model_n_devices(model);
    if (n_devices == 0) return true;
    return n_devices == 1 && llama_model_get_device(model, 0) == decision_metal_device();
}
}

extern "C" {
llama_model* llama_load_decision_model_c(const char* path_model, bool vocab_only, bool metal) {
    if (!path_model || (metal && vocab_only)) return nullptr;
    private_native_scope silence;
    try {
        // The device list is always explicit. Empty matches the oracle's
        // --device none (n_gpu_layers=0 by itself still permits offload
        // devices); the Metal profile names its one device, so no other
        // accelerator joins it.
        ggml_backend_dev_t devices[] = {metal ? decision_metal_device() : nullptr, nullptr};
        if (metal && !devices[0]) return nullptr;
        llama_model_params params = llama_model_default_params();
        params.devices = devices;
        params.n_gpu_layers = metal ? -1 : 0;
        params.vocab_only = vocab_only;
        llama_model* model = llama_model_load_from_file(path_model, params);
        if (model && llama_model_n_devices(model) != (metal ? 1 : 0)) {
            llama_model_free(model);
            return nullptr;
        }
        return model;
    } catch (...) { return nullptr; }
}

int llama_model_metadata_c(const llama_model* model, const char* key, char* out, size_t capacity) {
    if (!model || !key) return -2;
    try { return llama_model_meta_val_str(model, key, out, capacity); }
    catch (...) { return -2; }
}
int llama_model_metadata_count_c(const llama_model* model) {
    if (!model) return -1;
    try { return llama_model_meta_count(model); }
    catch (...) { return -1; }
}
int llama_model_metadata_key_c(const llama_model* model, int index, char* out, size_t capacity) {
    if (!model || index < 0) return -2;
    try { return llama_model_meta_key_by_index(model, index, out, capacity); }
    catch (...) { return -2; }
}
int llama_model_named_template_c(const llama_model* model, const char* name, char* out, size_t capacity) {
    if (!model || !name) return -2;
    try { return copy_decision_text(llama_model_chat_template(model, name), out, capacity); }
    catch (...) { return -2; }
}
int llama_vocab_text_c(const llama_model* model, int token, char* out, size_t capacity) {
    if (!model) return -2;
    try {
        const auto* vocab = llama_model_get_vocab(model);
        if (token < 0 || token >= llama_vocab_n_tokens(vocab)) return -2;
        return copy_decision_text(llama_vocab_get_text(vocab, token), out, capacity);
    } catch (...) { return -2; }
}
bool llama_vocab_is_control_c(const llama_model* model, int token) {
    if (!model) return false;
    try {
        const auto* vocab = llama_model_get_vocab(model);
        return token >= 0 && token < llama_vocab_n_tokens(vocab) &&
            (llama_vocab_get_attr(vocab, token) & LLAMA_TOKEN_ATTR_CONTROL) != 0;
    } catch (...) { return false; }
}

bool llama_decision_context_settings_c(const llama_context* ctx, llama_decision_settings_c* settings) {
    if (!ctx || !settings) return false;
    try {
        *settings = {
            llama_n_ctx(ctx), llama_n_ctx_seq(ctx), llama_n_batch(ctx), llama_n_ubatch(ctx),
            llama_n_seq_max(ctx), llama_n_threads(const_cast<llama_context*>(ctx)),
            llama_n_threads_batch(const_cast<llama_context*>(ctx)),
            llama_model_n_devices(llama_get_model(ctx)), llama_get_causal_attn(ctx),
            llama_get_memory(ctx) != nullptr
        };
        return true;
    } catch (...) { return false; }
}
bool llama_decision_context_valid_c(const llama_context* ctx) {
    if (!ctx) return false;
    try {
        return llama_n_ctx(ctx) == decision_context_size &&
            llama_n_ctx_seq(ctx) == decision_context_size &&
            llama_n_batch(ctx) == decision_context_size &&
            llama_n_ubatch(ctx) == decision_context_size &&
            llama_n_seq_max(ctx) == 1 && !llama_get_causal_attn(ctx) &&
            llama_get_memory(ctx) == nullptr &&
            decision_model_devices_valid(llama_get_model(ctx)) &&
            llama_n_threads(const_cast<llama_context*>(ctx)) == 4 &&
            llama_n_threads_batch(const_cast<llama_context*>(ctx)) == 4;
    } catch (...) { return false; }
}
llama_context* llama_decision_context_new_c(llama_model* model) {
    private_native_scope silence;
    if (!model) return nullptr;
    try {
        if (!decision_model_devices_valid(model)) return nullptr;
        // Graph operations follow the weights: all on the CPU, or all offloaded.
        const bool offload = llama_model_n_devices(model) != 0;
        auto params = llama_context_default_params();
        params.n_ctx = decision_context_size;
        params.n_batch = decision_context_size;
        params.n_ubatch = decision_context_size;
        params.n_seq_max = 1;
        params.n_outputs_max = decision_max_outputs;
        params.n_outputs_max_per_seq = 1;
        params.n_threads = 4;
        params.n_threads_batch = 4;
        params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
        params.offload_kqv = offload;
        params.op_offload = offload;
        auto* ctx = llama_init_from_model(model, params);
        if (!llama_decision_context_valid_c(ctx)) {
            llama_free(ctx);
            return nullptr;
        }
        return ctx;
    } catch (...) { return nullptr; }
}
int llama_decision_evaluate_c(llama_context* ctx, const int32_t* tokens, const int32_t* groups,
    int n_tokens, const int32_t* labels, const int32_t* positions, int n_labels, float* selected,
    llama_decision_abort_c abort_callback, void* abort_data) {
    private_native_scope silence;
    if (!llama_decision_context_valid_c(ctx) || !tokens || !labels || !positions || !selected ||
        n_tokens <= 0 || n_tokens > static_cast<int>(decision_context_size) || n_labels <= 0) return -1;
    try {
        const auto* vocab = llama_model_get_vocab(llama_get_model(ctx));
        const int n_vocab = llama_vocab_n_tokens(vocab);
        for (int i = 0; i < n_tokens; ++i) {
            if (tokens[i] < 0 || tokens[i] >= n_vocab || (groups && groups[i] < 0)) return -1;
        }
        // As llama-server runs a decision prompt: output on the last token and
        // at each question's last token, where its labels are read.
        std::vector<char> output(static_cast<size_t>(n_tokens), 0);
        output.back() = 1;
        uint32_t n_outputs = 1;
        for (int i = 0; i < n_labels; ++i) {
            if (labels[i] < 0 || labels[i] >= n_vocab || positions[i] < 0 || positions[i] >= n_tokens) return -1;
            char& marked = output[static_cast<size_t>(positions[i])];
            if (!marked) {
                marked = 1;
                ++n_outputs;
            }
        }
        // llama.cpp aborts the process (GGML_ASSERT in output_reserve) when a
        // batch asks for more outputs than the context holds: refuse instead.
        if (n_outputs > decision_max_outputs) return -1;
        if (abort_callback && abort_callback(abort_data)) return -3;
        std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(
            llama_batch_ext_init(ctx), llama_batch_ext_free);
        if (!batch) return -2;
        for (int i = 0; i < n_tokens; ++i) {
            const int32_t idx = llama_batch_ext_add_token(batch.get(), 0, tokens[i]);
            const llama_pos pos = i;
            if (idx != i || !llama_batch_ext_set_pos(batch.get(), idx, &pos) ||
                !llama_batch_ext_set_output_logits(batch.get(), idx, output[static_cast<size_t>(i)] != 0)) return -1;
            // Questions packed after a shared state: full attention hides
            // each question from the others. A group is llama.cpp's attention
            // scope (scope 0, the state, is the default and is seen by all).
            if (groups && groups[i] != 0 && !llama_batch_ext_set_attn_scope(batch.get(), idx, groups[i])) return -1;
        }
        // llama.cpp gives the callback to the CPU backend only: a pass on an
        // offload device is not interrupted, and its abort is seen below.
        llama_set_abort_callback(ctx, abort_callback, abort_data);
        decision_abort_scope clear_callback{ctx};
        // One process call, no chunks and no reserved next-token slot.
        const int status = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        llama_synchronize(ctx);
        if (abort_callback && abort_callback(abort_data)) return -3;
        if (status != 0) return -2;
        // The whole prompt is the batch, so a prompt position is a batch index.
        for (int i = 0; i < n_labels; ++i) {
            const float* logits = llama_get_logits_ith(ctx, positions[i]);
            if (!logits) return -2;
            selected[i] = logits[labels[i]];
        }
        return 0;
    } catch (...) { return -2; }
}

void* llama_decision_renderer_new_c(const char* source, size_t source_len) {
    if (!source || source_len > 65536) return nullptr;
    try { return new decision_renderer(std::string(source, source_len)); }
    catch (...) { return nullptr; }
}
void llama_decision_renderer_free_c(void* renderer) {
    delete static_cast<decision_renderer*>(renderer);
}
int llama_decision_renderer_render_c(void* renderer, const char* json, size_t json_len,
    size_t max_output_bytes, char** output, size_t* output_len) {
    if (!renderer || !json || !output || !output_len || json_len > decision_byte_limit ||
        max_output_bytes > decision_byte_limit) return -1;
    *output = nullptr;
    *output_len = 0;
    try {
        auto* compiled = static_cast<decision_renderer*>(renderer);
        // Each invocation owns its interpreter/environment; only the immutable
        // AST survives. Parse uses upstream ordered_json and explicit lengths.
        const common_json input = common_json::parse(std::string(json, json_len));
        jinja::context ctx(compiled->source);
        jinja::global_from_json(ctx, input, false);
        jinja::runtime runtime(ctx);
        const auto result = runtime.execute(compiled->program);
        const std::string rendered = jinja::runtime::gather_string_parts(result)->as_string().str();
        if (rendered.size() > max_output_bytes) return -3;
        auto bytes = std::make_unique<char[]>(rendered.size() + 1);
        std::memcpy(bytes.get(), rendered.data(), rendered.size());
        bytes[rendered.size()] = '\0';
        *output_len = rendered.size();
        *output = bytes.release();
        return 0;
    } catch (...) { return -2; }
}
void llama_decision_rendered_free_c(char* output) { delete[] output; }
}
