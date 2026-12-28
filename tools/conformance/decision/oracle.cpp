// decision-oracle: llama.cpp's own SystemOne decision code, run outside llama-server and observed.
//
// It links tools/server/server-decision.cpp of the pinned llama.cpp, unmodified, from upstream's
// server-context library (see CMakeLists.txt), and runs each request the way llama-server's
// POST /v1/systemone handler does (post_systemone in tools/server/server-context.cpp):
//
//   parse     common_json::parse, parse_questions, parse_state, prepare_state, the media check
//   prepare   fill_task_set for every set of up to set_size questions, in request order; or, when
//             the model packs no questions, fill_task for every question and variant
//   evaluate  one decode per task, as a server slot runs a decision prompt: the whole prompt in one
//             batch of sequence 0 at positions 0..n-1, each token in its question group, output on
//             the last token and at each packed question's last token, then the logits of each
//             question's labels at its position and the max of each label group (send_decision);
//             or synthetic logits given with the request
//   finalize  format_answer for every question, then the usage
//
// It writes every intermediate value as JSON: the texts the routines tokenized, their tokens and
// question groups, each question's output index, label codes and token groups and temperature,
// the logits and the answers. An exception stops the request at its stage, with the status
// llama-server would answer. test_access.h lists the private members it reads.
//
// It runs on the ggml CPU backend only: it refuses to start if any other device is registered,
// and to run if the model was given an offload device. Every output carries the identity stamped
// into this executable at build time (identity.cmake).
//
// Usage:
//   decision-oracle run --input IN.json --output OUT.json -- <llama-server arguments>
//   decision-oracle run --input IN.json --output OUT.json --vocab-only MODEL.gguf
//   decision-oracle variant --base IN.gguf --output OUT.gguf [--set KEY=f32:VALUE|KEY=str:TEXT]...
//                           [--remove KEY]... [--token-type ID=TYPE]...
//   decision-oracle --identity
//
// README.md documents the input and output formats.

#include "test_access.h"

#include "server-common.h"
#include "server-decision.h"
#include "server-task.h"

#include "arg.h"
#include "common.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "llama.h"
#include "log.h"
#include "speculative.h"
#include "src/llama-ext.h" // staging API: llama_model_n_devices, llama_n_spans_max

// written by identity.cmake: "XYBRID_ORACLE_IDENTITY " followed by the identity JSON
extern "C" const char xybrid_oracle_identity[];

#include <clocale>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

//
// JSON output: compact, f32 as bit patterns, f64 with 17 significant digits
//

std::string quote(const std::string & s) {
    return json::make(s).dump();
}

std::string f32_bits(float v) {
    uint32_t bits;
    std::memcpy(&bits, &v, sizeof(bits));
    char buf[16];
    snprintf(buf, sizeof(buf), "0x%08x", bits);
    return buf;
}

float f32_from_bits(const std::string & text) {
    if (text.size() != 10 || text.compare(0, 2, "0x") != 0) {
        throw std::runtime_error("an f32 must be written as its bit pattern, 0x%08x: " + text);
    }
    const uint32_t bits = (uint32_t) std::stoul(text.substr(2), nullptr, 16);
    float v;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
}

// a JSON number, or a string for a value JSON cannot hold; an integral value keeps a ".0",
// so that it reads back as a float
std::string f64_json(double v) {
    if (std::isnan(v)) {
        return "\"NaN\"";
    }
    if (std::isinf(v)) {
        return v > 0 ? "\"Infinity\"" : "\"-Infinity\"";
    }
    char buf[40];
    snprintf(buf, sizeof(buf), "%.17g", v);
    std::string out = buf;
    if (out.find_first_of(".e") == std::string::npos) {
        out += ".0";
    }
    return out;
}

struct json_writer {
    std::string out;
    std::vector<bool> has_items;
    bool after_key = false;

    void item() {
        if (after_key) {
            after_key = false;
            return;
        }
        if (!has_items.empty()) {
            if (has_items.back()) {
                out += ',';
            }
            has_items.back() = true;
        }
    }
    void raw(const std::string & text) { item(); out += text; }
    void str(const std::string & s) { raw(quote(s)); }
    void num(int64_t v) { raw(std::to_string(v)); }
    void boolean(bool v) { raw(v ? "true" : "false"); }
    void key(const std::string & k) { item(); out += quote(k); out += ':'; after_key = true; }
    void begin_object() { item(); out += '{'; has_items.push_back(false); }
    void end_object() { out += '}'; has_items.pop_back(); }
    void begin_array() { item(); out += '['; has_items.push_back(false); }
    void end_array() { out += ']'; has_items.pop_back(); }

    void f32_array(const std::vector<float> & vals) {
        begin_array();
        for (const float v : vals) {
            str(f32_bits(v));
        }
        end_array();
    }
    template <typename T>
    void int_array(const std::vector<T> & vals) {
        begin_array();
        for (const T v : vals) {
            num((int64_t) v);
        }
        end_array();
    }
    void str_array(const std::vector<std::string> & vals) {
        begin_array();
        for (const auto & v : vals) {
            str(v);
        }
        end_array();
    }

    // a value from upstream: floats get 17 significant digits, everything else upstream's own dump
    void value(const json & j) {
        if (j.is_object()) {
            begin_object();
            for (const auto & [k, v] : j.items()) {
                key(k);
                value(v);
            }
            end_object();
        } else if (j.is_array()) {
            begin_array();
            for (const auto & v : j) {
                value(v);
            }
            end_array();
        } else if (j.is_number_float()) {
            raw(f64_json(j.get<double>()));
        } else {
            raw(j.dump());
        }
    }
};

//
// refusals
//

struct refusal {
    std::string question; // the question being processed, empty for the request as a whole
    std::string exception;
    int         status = 500;
    std::string type;
    std::string message;
};

// the status ex_wrapper (tools/server/server.cpp) gives each exception, through format_error_response
refusal classify(const std::exception_ptr & ep, const std::string & question) {
    try {
        std::rethrow_exception(ep);
    } catch (const std::invalid_argument & e) {
        return {question, "invalid_argument", 400, "invalid_request_error", e.what()};
    } catch (const common_json_error & e) {
        return {question, "common_json_error", 400, "invalid_request_error", e.what()};
    } catch (const std::runtime_error & e) {
        return {question, "runtime_error", 500, "server_error", e.what()};
    } catch (const std::logic_error & e) {
        return {question, "logic_error", 500, "server_error", e.what()};
    } catch (const std::exception & e) {
        return {question, "exception", 500, "server_error", e.what()};
    } catch (...) {
        return {question, "unknown", 500, "server_error", "unknown error"};
    }
}

void write_refusal(json_writer & w, const refusal & r) {
    w.key("refusal");
    w.begin_object();
    if (!r.question.empty()) {
        w.key("question");
        w.str(r.question);
    }
    w.key("exception");
    w.str(r.exception);
    w.key("status");
    w.num(r.status);
    w.key("type");
    w.str(r.type);
    w.key("message");
    w.str(r.message);
    w.end_object();
}

const char * question_type_name(server_decision_question_type type) {
    switch (type) {
        case SERVER_DECISION_QUESTION_CHOICE: return "choice";
        case SERVER_DECISION_QUESTION_SCORE:  return "score";
        case SERVER_DECISION_QUESTION_NOUL:   return "noul";
    }
    return "";
}

std::string meta_str(const llama_model * model, const std::string & key) {
    std::vector<char> buf(1 << 16);
    const int32_t n = llama_model_meta_val_str(model, key.c_str(), buf.data(), buf.size());
    return n < 0 ? std::string() : std::string(buf.data());
}

// the identity JSON identity.cmake stamped into this executable, empty in a build that has none
std::string identity_json() {
    const char * brace = std::strchr(xybrid_oracle_identity, '{');
    return brace == nullptr ? std::string() : std::string(brace);
}

const char * device_type_name(enum ggml_backend_dev_type type) {
    switch (type) {
        case GGML_BACKEND_DEVICE_TYPE_CPU:   return "cpu";
        case GGML_BACKEND_DEVICE_TYPE_GPU:   return "gpu";
        case GGML_BACKEND_DEVICE_TYPE_IGPU:  return "igpu";
        case GGML_BACKEND_DEVICE_TYPE_ACCEL: return "accel";
        case GGML_BACKEND_DEVICE_TYPE_META:  return "meta";
    }
    return "unknown";
}

// every device ggml can reach in this process, a dynamically loadable backend included, must be a
// CPU device: the cpu-* settings mean the ggml CPU backend
bool cpu_only(std::string & err) {
    ggml_backend_load_all();
    if (ggml_backend_dev_count() == 0) {
        err = "no ggml device is registered";
        return false;
    }
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) {
            err = string_format("device %s (%s) is not a CPU device", ggml_backend_dev_name(dev), device_type_name(ggml_backend_dev_type(dev)));
            return false;
        }
    }
    return true;
}

//
// the model, as llama-server loads it
//

struct oracle_model {
    common_params          params;
    common_init_result_ptr init;              // the server's path: model and context
    llama_model *          vocab_model = nullptr; // --vocab-only: metadata and vocabulary, no context
    llama_model *          model = nullptr;
    llama_context *        ctx   = nullptr;
    const llama_vocab *    vocab = nullptr;
    server_decision_context decision;

    ~oracle_model() {
        if (vocab_model != nullptr) {
            llama_model_free(vocab_model);
        }
    }
};

void write_facts(json_writer & w, const oracle_model & m) {
    w.key("facts");
    w.begin_object();

    const std::string arch = meta_str(m.model, "general.architecture");
    w.key("architecture");
    w.str(arch);
    w.key("decision_type");
    w.str(meta_str(m.model, arch + ".decision.type"));

    // every "<arch>.decision.*" key, as the string accessor gives it
    const std::string prefix = arch + ".decision.";
    w.key("decision_metadata");
    w.begin_object();
    for (int32_t i = 0; i < llama_model_meta_count(m.model); i++) {
        char key[256];
        if (llama_model_meta_key_by_index(m.model, i, key, sizeof(key)) < 0 || !string_starts_with(key, prefix)) {
            continue;
        }
        std::vector<char> val(1 << 16);
        if (llama_model_meta_val_str_by_index(m.model, i, val.data(), val.size()) < 0) {
            continue;
        }
        w.key(key);
        w.str(val.data());
    }
    w.end_object();

    // the tables init() built from them
    w.key("temperatures");
    w.begin_object();
    for (const auto & [name, temp] : decision_oracle::temperatures(m.decision)) {
        w.key(name);
        w.str(f32_bits(temp));
    }
    w.end_object();
    w.key("score_bias");
    w.begin_object();
    for (const auto & [n, bias] : decision_oracle::score_bias(m.decision)) {
        w.key(std::to_string(n));
        w.f32_array(bias);
    }
    w.end_object();

    const char * tmpl = llama_model_chat_template(m.model, "systemone");
    w.key("template");
    if (tmpl == nullptr) {
        w.raw("null");
    } else {
        w.str(tmpl);
    }
    w.key("quoted_spellings");
    w.str_array(decision_oracle::quoted_spellings(m.decision));
    w.key("n_vocab");
    w.num(llama_vocab_n_tokens(m.vocab));
    w.key("add_bos");
    w.boolean(llama_vocab_get_add_bos(m.vocab));

    // where the model runs: the registered devices, and the devices the model was given for offload
    w.key("devices");
    w.begin_array();
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        w.begin_object();
        w.key("name");
        w.str(ggml_backend_dev_name(dev));
        w.key("type");
        w.str(device_type_name(ggml_backend_dev_type(dev)));
        w.key("description");
        w.str(ggml_backend_dev_description(dev));
        w.end_object();
    }
    w.end_array();
    w.key("model_devices");
    w.begin_array();
    for (int32_t i = 0; i < llama_model_n_devices(m.model); i++) {
        w.str(ggml_backend_dev_name(llama_model_get_device(m.model, i)));
    }
    w.end_array();

    if (m.ctx != nullptr) {
        w.key("context");
        w.begin_object();
        w.key("n_ctx");
        w.num(llama_n_ctx(m.ctx));
        w.key("n_batch");
        w.num(llama_n_batch(m.ctx));
        w.key("n_ubatch");
        w.num(llama_n_ubatch(m.ctx));
        w.key("n_seq_max");
        w.num(llama_n_seq_max(m.ctx));
        w.key("n_outputs_max");
        w.num(m.params.n_outputs_max);
        w.key("n_outputs_max_per_seq");
        w.num(m.params.n_outputs_max_per_seq);
        w.key("n_gpu_layers");
        w.num(m.params.n_gpu_layers);
        // --device none leaves one null entry: no offload device at all
        w.key("offload_devices");
        w.str(m.params.devices.empty() ? "default" : m.params.devices.size() == 1 && m.params.devices[0] == nullptr ? "none" : "listed");
        w.key("n_threads");
        w.num(llama_n_threads(m.ctx));
        w.key("n_threads_batch");
        w.num(llama_n_threads_batch(m.ctx));
        w.key("flash_attn");
        w.str(m.params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_ENABLED ? "on" : m.params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_DISABLED ? "off" : "auto");
        w.key("causal_attn");
        w.boolean(llama_get_causal_attn(m.ctx));
        w.key("memory");
        w.boolean(llama_get_memory(m.ctx) != nullptr);
        w.end_object();
    }
    w.end_object();
}

//
// one request
//

struct oracle_case {
    std::string id;
    std::string request_text;
    bool has_synthetic = false;
    std::vector<std::vector<float>> synthetic; // per task, the logits of its labels
    bool has_media = false;                    // passed to format_answer, as if files were sent
};

// the checks a slot makes before it reads a prompt it cannot split (update_slots, server-context.cpp),
// then the decode and the readout of send_decision
bool evaluate_task(const oracle_model & m, const server_task & task, std::vector<float> & select, refusal & err) {
    const llama_tokens & tokens = task.tokens.get_tokens();
    const int32_t n_tokens = (int32_t) tokens.size();
    const int32_t n_ubatch = (int32_t) llama_n_ubatch(m.ctx);
    const int32_t n_ctx    = (int32_t) llama_n_ctx(m.ctx) / std::max(1, m.params.n_parallel);

    err.exception = "slot";
    if (n_tokens > n_ubatch) {
        err.status  = 500;
        err.type    = "server_error";
        err.message = string_format("input (%d tokens) is too large to process. increase the physical batch size (current batch size: %d)", n_tokens, n_ubatch);
        return false;
    }
    if (n_tokens > n_ctx) {
        err.status  = 400;
        err.type    = "exceed_context_size_error";
        err.message = string_format("input (%d tokens) is larger than the max context size (%d tokens). skipping", n_tokens, n_ctx);
        return false;
    }

    // update_slots: each prompt token in its question group (set_batch_decision: the token's
    // attention scope), output on the last token and at the answer of each packed question
    const auto & decision = task.decision;
    common_batch batch(m.ctx);
    for (int32_t i = 0; i < n_tokens; i++) {
        batch.add(tokens[i], i, 0, false);
        if (!decision.attn_scope.empty()) {
            batch.tokens.back().attn_scope = decision.attn_scope[i];
        }
    }
    batch.set_output(n_tokens - 1, true);
    for (const int32_t pos : decision.label_pos) {
        batch.set_output(pos, true);
    }

    const int32_t ret = llama_process(m.ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
    if (ret != 0) {
        err.status  = 500;
        err.type    = "server_error";
        err.message = ret == -1 ? "Invalid input batch." : ret < -1 ? "Compute error." : string_format("decode returned %d", ret);
        return false;
    }
    llama_synchronize(m.ctx);

    // send_decision: the logits of each output's labels, at its prompt position (the last token if
    // none is set; the whole prompt is the batch, so a prompt position is a batch index)
    const int32_t n_vocab = llama_vocab_n_tokens(m.vocab);
    const size_t  n_out   = decision.label_groups.empty() ? decision.labels.size() : decision.label_groups.size();
    GGML_ASSERT(decision.label_pos.empty() || decision.label_pos.size() == n_out);
    select.clear();
    size_t i = 0;
    for (size_t o = 0; o < n_out; o++) {
        const int32_t i_out  = decision.label_pos.empty() ? n_tokens - 1 : decision.label_pos[o];
        const float * logits = llama_get_logits_ith(m.ctx, i_out);
        if (logits == nullptr) {
            err.status  = 500;
            err.type    = "server_error";
            err.message = "failed to get logits";
            return false;
        }
        const size_t n = decision.label_groups.empty() ? 1 : decision.label_groups[o];
        GGML_ASSERT(n > 0 && i + n <= decision.labels.size());
        for (size_t j = i; j < i + n; j++) {
            GGML_ASSERT(decision.labels[j] >= 0 && decision.labels[j] < n_vocab);
            select.push_back(logits[decision.labels[j]]);
        }
        i += n;
    }
    return true;
}

// send_decision: each output is the max of its label group
std::vector<float> group_scores(const server_task & task, const std::vector<float> & select) {
    if (task.decision.label_groups.empty()) {
        return select;
    }
    std::vector<float> out;
    size_t i = 0;
    for (const int32_t n : task.decision.label_groups) {
        GGML_ASSERT(n > 0 && i + n <= select.size());
        out.push_back(*std::max_element(select.begin() + i, select.begin() + i + n));
        i += n;
    }
    return out;
}

// the two prompt pieces of fill_task_set (D1_HEAD and D1_HEADER, server-decision.cpp): the oracle
// rebuilds the texts the routine tokenized, and checks them against the task's tokens
const std::string D1_HEAD   = "<|startoftext|><|im_start|>user\n";
const std::string D1_HEADER = "QUESTION:\n";

// one task: the questions [first, first + count) of the request, packed, or one variant of one
struct prepared_task {
    size_t first   = 0;
    size_t count   = 1;
    size_t variant = 0;
    server_task task = server_task(SERVER_TASK_TYPE_DECISION);
    std::vector<std::string> texts;                // what was tokenized, in order
    std::vector<std::vector<std::string>> codes;   // per question
    std::vector<std::vector<llama_tokens>> groups; // per question
    std::vector<float> temperatures;               // per question
};

// the texts the routines tokenized: the first question's whole prompt (fill_task), then for a packed
// set each later question's text (fill_task_set: its prompt with no state, minus the head, after the
// header when there is a state); and each question's labels and temperature. `listed` is the list
// the routine renders with: the packed set, or every question of the request for fill_task
void observe(const oracle_model & m, const json & state, const std::vector<server_decision_question> & listed,
             const std::vector<server_decision_question> & set, size_t n_files, prepared_task & pt) {
    pt.texts.push_back(decision_oracle::render(m.decision, state, listed, set[0], pt.variant, n_files));
    for (size_t k = 1; k < set.size(); k++) {
        const std::string lone = decision_oracle::render(m.decision, json(), listed, set[k], 0, n_files);
        if (n_files != 0 || !string_starts_with(lone, D1_HEAD)) {
            throw std::runtime_error("a packed question's prompt does not start with the head the oracle knows");
        }
        pt.texts.push_back((state.is_null() ? "" : D1_HEADER) + lone.substr(D1_HEAD.size()));
    }
    for (const auto & question : set) {
        pt.codes.emplace_back();
        pt.groups.emplace_back();
        decision_oracle::d1_labels(m.decision, question, pt.codes.back(), pt.groups.back());
        pt.temperatures.push_back(decision_oracle::get_temperature(m.decision, question));
    }
}

// the question a refusal names: the task's only question; a packed set of several names none
std::string task_question(const std::vector<server_decision_question> & questions, const prepared_task & pt) {
    return pt.count == 1 ? questions[pt.first].id : std::string();
}

void run_case(json_writer & w, oracle_model & m, const oracle_case & c) {
    w.begin_object();
    w.key("id");
    w.str(c.id);

    // parse
    json body;
    std::vector<server_decision_question> questions;
    std::vector<raw_buffer> files;
    json state;
    {
        w.key("parse");
        w.begin_object();
        try {
            body      = json::parse(c.request_text);
            // no --mmproj: the server has no audio input (meta->has_inp_audio)
            questions = m.decision.parse_questions(body, false);
            state     = m.decision.prepare_state(m.decision.parse_state(body, files));
        } catch (...) {
            write_refusal(w, classify(std::current_exception(), ""));
            w.end_object();
            w.end_object();
            return;
        }
        // no --mmproj: the server answers 501
        if (!files.empty()) {
            write_refusal(w, refusal{"", "not_supported", 501, "not_supported_error",
                "This server does not support image input for decisions. For a model that supports it, start it with `--mmproj`"});
            w.end_object();
            w.end_object();
            return;
        }
        w.key("questions");
        w.begin_array();
        for (const auto & q : questions) {
            w.begin_object();
            w.key("id");
            w.str(q.id);
            w.key("type");
            w.str(question_type_name(q.type));
            w.key("keys");
            w.begin_array();
            for (const auto & opt : q.options) {
                w.str(opt.key);
            }
            w.end_array();
            w.end_object();
        }
        w.end_array();
        w.end_object();
    }

    // prepare: the tasks of post_systemone, one per packed set of questions, else one per variant of
    // each question
    std::vector<prepared_task> tasks;
    bool is_packed = false;
    {
        w.key("prepare");
        w.begin_object();
        const mtmd_helper_init_opt init_opt = mtmd_helper_init_opt_default();
        if (m.decision.is_joint()) {
            throw std::runtime_error("case " + c.id + ": decision-oracle observes packed and per-question tasks, not a joint head");
        }
        const size_t set_size = m.decision.set_size(questions);
        is_packed = set_size > 0;
        if (is_packed) {
            for (size_t first = 0; first < questions.size(); first += set_size) {
                const std::vector<server_decision_question> set(questions.begin() + first,
                        questions.begin() + std::min(questions.size(), first + set_size));
                prepared_task pt;
                pt.first = first;
                pt.count = set.size();
                try {
                    m.decision.fill_task_set(state, set, files, nullptr, init_opt, pt.task);
                } catch (...) {
                    write_refusal(w, classify(std::current_exception(), task_question(questions, pt)));
                    w.end_object();
                    w.end_object();
                    return;
                }
                observe(m, state, set, set, files.size(), pt);
                tasks.push_back(std::move(pt));
            }
        } else {
            for (size_t iq = 0; iq < questions.size(); iq++) {
                const auto & question = questions[iq];
                for (size_t variant = 0; variant < m.decision.n_variants(question); variant++) {
                    prepared_task pt;
                    pt.first   = iq;
                    pt.variant = variant;
                    try {
                        m.decision.fill_task(state, questions, question, variant, files, nullptr, init_opt, pt.task);
                    } catch (...) {
                        write_refusal(w, classify(std::current_exception(), question.id));
                        w.end_object();
                        w.end_object();
                        return;
                    }
                    observe(m, state, questions, {question}, files.size(), pt);
                    tasks.push_back(std::move(pt));
                }
            }
        }

        w.key("tasks");
        w.begin_array();
        for (const auto & pt : tasks) {
            const llama_tokens & tokens = pt.task.tokens.get_tokens();
            const auto & decision = pt.task.decision;

            // the texts written here are the ones the routines tokenized, each on its own
            llama_tokens joined;
            for (const auto & text : pt.texts) {
                const llama_tokens part = common_tokenize(m.vocab, text, false, true);
                joined.insert(joined.end(), part.begin(), part.end());
            }
            if (joined != tokens) {
                throw std::runtime_error("case " + c.id + ": the texts do not give the tokens of the task");
            }
            // the labels are each question's d1_labels, in order
            llama_tokens flat;
            std::vector<int32_t> sizes;
            for (size_t k = 0; k < pt.count; k++) {
                if (pt.codes[k].size() != questions[pt.first + k].options.size()) {
                    throw std::runtime_error("case " + c.id + ": d1_labels does not give one code per option");
                }
                for (const auto & g : pt.groups[k]) {
                    flat.insert(flat.end(), g.begin(), g.end());
                    sizes.push_back((int32_t) g.size());
                }
            }
            if (flat != decision.labels || sizes != decision.label_groups) {
                throw std::runtime_error("case " + c.id + ": d1_labels does not give the labels of the task");
            }
            if (!decision.label_pos.empty() && decision.label_pos.size() != sizes.size()) {
                throw std::runtime_error("case " + c.id + ": the task reads its labels at an unexpected number of positions");
            }
            if (!decision.attn_scope.empty() && decision.attn_scope.size() != tokens.size()) {
                throw std::runtime_error("case " + c.id + ": the task's question groups do not cover its tokens");
            }

            w.begin_object();
            w.key("variant");
            w.num((int64_t) pt.variant);
            w.key("questions");
            w.begin_array();
            size_t i_group = 0;
            for (size_t k = 0; k < pt.count; k++) {
                const auto & question = questions[pt.first + k];
                // the prompt position all of this question's labels are read at
                const size_t  n_groups = pt.groups[k].size();
                const int32_t pos = decision.label_pos.empty() ? (int32_t) tokens.size() - 1 : decision.label_pos[i_group];
                for (size_t j = 0; j < n_groups && !decision.label_pos.empty(); j++) {
                    if (decision.label_pos[i_group + j] != pos) {
                        throw std::runtime_error("case " + c.id + ": a question's labels are read at two positions");
                    }
                }
                w.begin_object();
                w.key("id");
                w.str(question.id);
                w.key("type");
                w.str(question_type_name(question.type));
                w.key("keys");
                w.begin_array();
                for (const auto & opt : question.options) {
                    w.str(opt.key);
                }
                w.end_array();
                w.key("codes");
                w.str_array(pt.codes[k]);
                w.key("label_groups");
                w.int_array(std::vector<int32_t>(sizes.begin() + i_group, sizes.begin() + i_group + n_groups));
                w.key("output_index");
                w.num(pos);
                w.key("temperature");
                w.str(f32_bits(pt.temperatures[k]));
                w.end_object();
                i_group += n_groups;
            }
            w.end_array();
            w.key("texts");
            w.str_array(pt.texts);
            w.key("token_ids");
            w.int_array(tokens);
            w.key("token_groups");
            w.int_array(decision.attn_scope);
            w.key("select");
            w.int_array(decision.labels);
            w.key("label_groups");
            w.int_array(decision.label_groups);
            w.key("no_batching");
            w.boolean(decision.no_batching);
            w.end_object();
        }
        w.end_array();
        w.end_object();
    }

    // evaluate: the logits of the labels of every task, from the model or given with the case
    std::vector<std::vector<float>> selects;
    std::vector<std::vector<float>> scores;
    if (!c.has_synthetic && m.ctx == nullptr) {
        // --vocab-only and no logits: prepare only
        w.end_object();
        return;
    }
    {
        w.key("evaluate");
        w.begin_object();
        if (c.has_synthetic && c.synthetic.size() != tasks.size()) {
            throw std::runtime_error("case " + c.id + ": synthetic logits for " + std::to_string(c.synthetic.size()) + " tasks, the request has " + std::to_string(tasks.size()));
        }
        for (size_t i = 0; i < tasks.size(); i++) {
            std::vector<float> select;
            if (c.has_synthetic) {
                select = c.synthetic[i];
                if (select.size() != tasks[i].task.decision.labels.size()) {
                    throw std::runtime_error("case " + c.id + ": task " + std::to_string(i) + " has " + std::to_string(tasks[i].task.decision.labels.size()) + " labels");
                }
            } else {
                refusal err;
                err.question = task_question(questions, tasks[i]);
                if (!evaluate_task(m, tasks[i].task, select, err)) {
                    write_refusal(w, err);
                    w.end_object();
                    w.end_object();
                    return;
                }
            }
            scores.push_back(group_scores(tasks[i].task, select));
            selects.push_back(std::move(select));
        }
        w.key("source");
        w.str(c.has_synthetic ? "synthetic" : "model");
        w.key("tasks");
        w.begin_array();
        for (size_t i = 0; i < tasks.size(); i++) {
            w.begin_object();
            w.key("select_logits");
            w.f32_array(selects[i]);
            w.key("scores");
            w.f32_array(scores[i]);
            w.end_object();
        }
        w.end_array();
        w.end_object();
    }

    // finalize: each question's scores, from its variants' tasks or its slice of a packed task; the
    // usage counts every task once (post_systemone)
    {
        w.key("finalize");
        w.begin_object();
        std::vector<json> answers;
        size_t i_task  = 0;
        size_t i_score = 0;
        int64_t n_tokens = 0;
        for (const auto & question : questions) {
            std::vector<std::vector<float>> q_scores;
            if (is_packed) {
                const std::vector<float> & task_scores = scores[i_task];
                GGML_ASSERT(i_score + question.options.size() <= task_scores.size());
                q_scores.emplace_back(task_scores.begin() + i_score, task_scores.begin() + i_score + question.options.size());
                if (i_score == 0) {
                    n_tokens += tasks[i_task].task.n_tokens();
                }
                i_score += question.options.size();
                if (i_score == task_scores.size()) {
                    i_task++;
                    i_score = 0;
                }
            }
            for (size_t variant = 0; !is_packed && variant < m.decision.n_variants(question); variant++) {
                q_scores.push_back(scores[i_task]);
                n_tokens += tasks[i_task].task.n_tokens();
                i_task++;
            }
            try {
                answers.push_back(m.decision.format_answer(question, q_scores, c.has_media));
            } catch (...) {
                write_refusal(w, classify(std::current_exception(), question.id));
                w.end_object();
                w.end_object();
                return;
            }
        }
        w.key("answers");
        w.begin_object();
        for (size_t iq = 0; iq < questions.size(); iq++) {
            w.key(questions[iq].id);
            w.value(answers[iq]);
        }
        w.end_object();
        w.key("usage");
        w.begin_object();
        w.key("input_tokens");
        w.num(n_tokens);
        w.key("output_tokens");
        w.num(0);
        w.end_object();
        w.end_object();
    }

    w.end_object();
}

std::string read_file(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        throw std::runtime_error("cannot read " + path);
    }
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

void write_file(const std::string & path, const std::string & text) {
    std::ofstream f(path, std::ios::binary);
    if (!f || !(f << text)) {
        throw std::runtime_error("cannot write " + path);
    }
}

std::vector<oracle_case> read_cases(const std::string & path) {
    const json input = json::parse(read_file(path));
    std::vector<oracle_case> cases;
    for (const auto & item : input.at("cases")) {
        oracle_case c;
        c.id           = item.at("id").get<std::string>();
        c.request_text = item.at("request_text").get<std::string>();
        c.has_media    = item.contains("has_media") && item.at("has_media").get<bool>();
        if (item.contains("select_logits") && !item.at("select_logits").is_null()) {
            c.has_synthetic = true;
            for (const auto & task : item.at("select_logits")) {
                std::vector<float> vals;
                for (const auto & v : task) {
                    vals.push_back(f32_from_bits(v.get<std::string>()));
                }
                c.synthetic.push_back(vals);
            }
        }
        cases.push_back(std::move(c));
    }
    return cases;
}

int usage() {
    fprintf(stderr,
        "usage:\n"
        "  decision-oracle run --input IN.json --output OUT.json -- <llama-server arguments>\n"
        "  decision-oracle run --input IN.json --output OUT.json --vocab-only MODEL.gguf\n"
        "  decision-oracle variant --base IN.gguf --output OUT.gguf [--set KEY=f32:VALUE|KEY=str:TEXT]... [--remove KEY]...\n"
        "                          [--token-type ID=TYPE]...\n"
        "  decision-oracle --identity\n");
    return 2;
}

int cmd_run(int argc, char ** argv) {
    std::string input;
    std::string output;
    std::string vocab_only;
    int i_server = argc;
    for (int i = 0; i < argc; i++) {
        const std::string arg = argv[i];
        if (arg == "--") {
            i_server = i + 1;
            break;
        }
        if (i + 1 >= argc) {
            return usage();
        }
        if (arg == "--input") {
            input = argv[++i];
        } else if (arg == "--output") {
            output = argv[++i];
        } else if (arg == "--vocab-only") {
            vocab_only = argv[++i];
        } else {
            return usage();
        }
    }
    if (input.empty() || output.empty() || (vocab_only.empty() == (i_server >= argc))) {
        return usage();
    }
    const auto cases = read_cases(input);

    std::string err;
    if (!cpu_only(err)) {
        fprintf(stderr, "decision-oracle: %s; the oracle runs on the ggml CPU backend only\n", err.c_str());
        return 1;
    }

    oracle_model m;
    if (!vocab_only.empty()) {
        llama_backend_init();
        // no layer and no offload device: the vocabulary and metadata only
        static ggml_backend_dev_t no_devices[] = {nullptr};
        llama_model_params mparams = llama_model_default_params();
        mparams.vocab_only   = true;
        mparams.n_gpu_layers = 0;
        mparams.devices      = no_devices;
        m.vocab_model = llama_model_load_from_file(vocab_only.c_str(), mparams);
        if (m.vocab_model == nullptr) {
            fprintf(stderr, "decision-oracle: cannot load %s\n", vocab_only.c_str());
            return 1;
        }
        m.model = m.vocab_model;
    } else {
        // llama-server's own argument parser and model setup (server.cpp, server_context_impl::load_model)
        std::vector<char *> server_argv = {argv[-1]};
        for (int i = i_server; i < argc; i++) {
            server_argv.push_back(argv[i]);
        }
        if (!common_params_parse((int) server_argv.size(), server_argv.data(), m.params, LLAMA_EXAMPLE_SERVER)) {
            return 1;
        }
        if (m.params.n_parallel != 1 || !m.params.mmproj.path.empty() || m.params.embedding) {
            fprintf(stderr, "decision-oracle: pass -np 1, and neither --mmproj nor --embedding\n");
            return 2;
        }
        llama_backend_init();
        llama_numa_init(m.params.numa);
        // server_output_limits: no mmproj, no embeddings
        const auto limits = common_speculative_get_output_limits(
                m.params.n_batch, m.params.n_parallel, common_speculative_n_max(&m.params.speculative));
        m.params.n_outputs_max         = std::max<int32_t>(1, limits.total);
        m.params.n_outputs_max_per_seq = std::max<int32_t>(1, limits.per_seq);

        m.init  = common_init_from_params(m.params);
        m.model = m.init->model();
        m.ctx   = m.init->context();
        if (m.model == nullptr || m.ctx == nullptr) {
            fprintf(stderr, "decision-oracle: cannot load the model\n");
            return 1;
        }
    }
    m.vocab = llama_model_get_vocab(m.model);

    // the registry again, now that the arguments and the model are loaded, and the model's own devices
    if (!cpu_only(err) || llama_model_n_devices(m.model) != 0) {
        fprintf(stderr, "decision-oracle: %s; the oracle runs on the ggml CPU backend only\n",
                err.empty() ? "the model was given an offload device" : err.c_str());
        return 1;
    }

    json_writer w;
    w.begin_object();
    const std::string identity = identity_json();
    w.key("identity");
    w.raw(identity.empty() ? "null" : identity);
    // llama-server fails to start when init() throws: no request is answered
    try {
        m.decision.init(m.model);
        // set by load_model right after init(); fill_task_joint() refuses a prompt with more spans
        if (m.ctx != nullptr) {
            m.decision.n_spans_max = llama_n_spans_max(m.ctx);
        }
    } catch (...) {
        w.key("load");
        w.begin_object();
        write_refusal(w, classify(std::current_exception(), ""));
        w.end_object();
        w.key("cases");
        w.begin_array();
        w.end_array();
        w.end_object();
        w.out += '\n';
        write_file(output, w.out);
        return 0;
    }
    if (m.decision.type == COMMON_DECISION_TYPE_NONE) {
        fprintf(stderr, "decision-oracle: not a decision model\n");
        return 1;
    }
    write_facts(w, m);
    w.key("cases");
    w.begin_array();
    for (const auto & c : cases) {
        run_case(w, m, c);
    }
    w.end_array();
    w.end_object();
    w.out += '\n';
    write_file(output, w.out);
    return 0;
}

// a GGUF with the metadata of another and none of its tensors, with keys set or removed and token
// types changed: enough for --vocab-only, which reads the vocabulary and the metadata only
int cmd_variant(int argc, char ** argv) {
    std::string base;
    std::string output;
    std::vector<std::pair<std::string, std::string>> sets;
    std::vector<std::string> removes;
    std::vector<std::pair<int64_t, int32_t>> token_types;
    for (int i = 0; i + 1 < argc; i += 2) {
        const std::string arg = argv[i];
        const std::string val = argv[i + 1];
        const size_t eq = val.find('=');
        if (arg == "--base") {
            base = val;
        } else if (arg == "--output") {
            output = val;
        } else if (arg == "--set" && eq != std::string::npos) {
            sets.emplace_back(val.substr(0, eq), val.substr(eq + 1));
        } else if (arg == "--remove") {
            removes.push_back(val);
        } else if (arg == "--token-type" && eq != std::string::npos) {
            token_types.emplace_back(std::stoll(val.substr(0, eq)), (int32_t) std::stol(val.substr(eq + 1)));
        } else {
            return usage();
        }
    }
    if (base.empty() || output.empty() || argc % 2 != 0) {
        return usage();
    }
    gguf_init_params params = {/* no_alloc = */ true, /* ctx = */ nullptr};
    gguf_context * src = gguf_init_from_file(base.c_str(), params);
    if (src == nullptr) {
        fprintf(stderr, "decision-oracle: cannot read %s\n", base.c_str());
        return 1;
    }
    gguf_context * dst = gguf_init_empty();
    gguf_set_kv(dst, src);
    for (const auto & key : removes) {
        if (gguf_remove_key(dst, key.c_str()) < 0) {
            fprintf(stderr, "decision-oracle: no key %s\n", key.c_str());
            return 1;
        }
    }
    for (const auto & [key, typed] : sets) {
        if (string_starts_with(typed, "f32:")) {
            gguf_set_val_f32(dst, key.c_str(), std::stof(typed.substr(4)));
        } else if (string_starts_with(typed, "str:")) {
            gguf_set_val_str(dst, key.c_str(), typed.substr(4).c_str());
        } else {
            fprintf(stderr, "decision-oracle: a value is f32:<number> or str:<text>: %s\n", typed.c_str());
            return 1;
        }
    }
    if (!token_types.empty()) {
        const char * key = "tokenizer.ggml.token_type";
        const int64_t id = gguf_find_key(dst, key);
        if (id < 0 || gguf_get_arr_type(dst, id) != GGUF_TYPE_INT32) {
            fprintf(stderr, "decision-oracle: no int32 array %s\n", key);
            return 1;
        }
        const size_t n = gguf_get_arr_n(dst, id);
        const int32_t * data = (const int32_t *) gguf_get_arr_data(dst, id);
        std::vector<int32_t> types(data, data + n);
        for (const auto & [token, type] : token_types) {
            if (token < 0 || (size_t) token >= n) {
                fprintf(stderr, "decision-oracle: no token %lld\n", (long long) token);
                return 1;
            }
            types[token] = type;
        }
        gguf_set_arr_data(dst, key, GGUF_TYPE_INT32, types.data(), types.size());
    }
    const bool ok = gguf_write_to_file(dst, output.c_str(), false);
    gguf_free(dst);
    gguf_free(src);
    return ok ? 0 : 1;
}

} // namespace

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    common_init();
    if (argc < 2) {
        return usage();
    }
    try {
        const std::string cmd = argv[1];
        if (cmd == "--identity") {
            const std::string identity = identity_json();
            printf("%s\n", identity.c_str());
            return identity.empty() ? 1 : 0;
        }
        if (cmd == "run") {
            return cmd_run(argc - 2, argv + 2);
        }
        if (cmd == "variant") {
            return cmd_variant(argc - 2, argv + 2);
        }
    } catch (const std::exception & e) {
        fprintf(stderr, "decision-oracle: %s\n", e.what());
        return 1;
    }
    return usage();
}
