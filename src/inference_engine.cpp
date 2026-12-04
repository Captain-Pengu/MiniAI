#include "miniai/inference_engine.hpp"

#include "llama.h"

#include <chrono>
#include <cstdio>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace miniai {

namespace {

void batch_set_tokens(llama_batch_ext * batch,
                      const llama_token * tokens,
                      int32_t n_tokens,
                      llama_pos pos_0,
                      bool need_last_logits) {
    llama_batch_ext_clear(batch);
    for (int32_t i = 0; i < n_tokens; ++i) {
        const int32_t idx = llama_batch_ext_add_token(batch, 0, tokens[i]);
        const llama_pos pos = pos_0 + i;
        llama_batch_ext_set_pos(batch, idx, &pos);
    }
    if (need_last_logits && n_tokens > 0) {
        llama_batch_ext_set_output_logits(batch, n_tokens - 1, true);
    }
}

void silent_log_callback(enum ggml_log_level level, const char * text, void * user_data) {
    const bool verbose = user_data != nullptr && *static_cast<bool *>(user_data);
    if (verbose || level >= GGML_LOG_LEVEL_ERROR) {
        std::fprintf(stderr, "%s", text);
    }
}

} // namespace

struct LlamaEngine::Impl {
    std::mutex           mtx;
    llama_model *        model             = nullptr;
    llama_context *      ctx               = nullptr;
    llama_batch_ext *    batch             = nullptr;
    const llama_vocab *  vocab             = nullptr;
    llama_adapter_lora * active_lora       = nullptr;
    float                active_lora_scale = 1.0f;
    int32_t              n_batch           = 512;
    bool                 verbose           = false;

    void release() {
        active_lora = nullptr;
        if (batch) {
            llama_batch_ext_free(batch);
            batch = nullptr;
        }
        if (ctx) {
            llama_free(ctx);
            ctx = nullptr;
        }
        if (model) {
            llama_model_free(model);
            model = nullptr;
        }
        vocab = nullptr;
    }

    ~Impl() {
        release();
    }
};

LlamaEngine::LlamaEngine() : impl_(std::make_unique<Impl>()) {}

LlamaEngine::~LlamaEngine() = default;

bool LlamaEngine::load(const EngineConfig & config) {
    std::lock_guard<std::mutex> lock(impl_->mtx);
    impl_->release();
    impl_->verbose = config.verbose;
    impl_->n_batch = config.n_batch;

    llama_log_set(silent_log_callback, &impl_->verbose);
    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = config.n_gpu_layers;

    impl_->model = llama_model_load_from_file(config.model_path.c_str(), mparams);
    if (!impl_->model) {
        std::fprintf(stderr, "[MiniAI] Hata: Model yuklenemedi: %s\n", config.model_path.c_str());
        return false;
    }

    impl_->vocab = llama_model_get_vocab(impl_->model);

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx   = static_cast<uint32_t>(config.n_ctx);
    cparams.n_batch = static_cast<uint32_t>(config.n_batch);
    cparams.no_perf = true;

    impl_->ctx = llama_init_from_model(impl_->model, cparams);
    if (!impl_->ctx) {
        std::fprintf(stderr, "[MiniAI] Hata: llama_context olusturulamadi.\n");
        impl_->release();
        return false;
    }

    impl_->batch = llama_batch_ext_init(impl_->ctx);
    if (!impl_->batch) {
        std::fprintf(stderr, "[MiniAI] Hata: llama_batch_ext olusturulamadi.\n");
        impl_->release();
        return false;
    }

    return true;
}

bool LlamaEngine::is_loaded() const {
    return impl_->model != nullptr && impl_->ctx != nullptr;
}

void LlamaEngine::clear_kv_cache() {
    std::lock_guard<std::mutex> lock(impl_->mtx);
    if (impl_->ctx) {
        llama_memory_clear(llama_get_memory(impl_->ctx), true);
    }
}

GenerateResult LlamaEngine::generate(const std::vector<ChatMessage> & messages,
                                     const GenerateOptions & opts) {
    std::lock_guard<std::mutex> lock(impl_->mtx);
    if (impl_->model == nullptr || impl_->ctx == nullptr) {
        throw std::runtime_error("MiniAI motoru henuz yuklenmedi.");
    }

    if (opts.clear_kv_before) {
        llama_memory_clear(llama_get_memory(impl_->ctx), true);
    }

    // Router / Bellek gibi sistem çağrıları uzman LoRA takılıyken bozulmasın diye saf Base Model'de çalışır
    struct LoraBypassGuard {
        llama_context *      ctx   = nullptr;
        llama_adapter_lora * saved = nullptr;
        float                scale = 1.0f;
        ~LoraBypassGuard() {
            if (ctx && saved) {
                float s = scale;
                llama_set_adapters_lora(ctx, &saved, 1, &s);
            }
        }
    } lora_guard;

    if (opts.bypass_active_lora && impl_->active_lora != nullptr) {
        lora_guard.ctx   = impl_->ctx;
        lora_guard.saved = impl_->active_lora;
        lora_guard.scale = impl_->active_lora_scale;
        llama_set_adapters_lora(impl_->ctx, nullptr, 0, nullptr);
        llama_memory_clear(llama_get_memory(impl_->ctx), true);
    }

    // 1. Modelin chat şablonunu uygula
    std::vector<llama_chat_message> c_msgs;
    c_msgs.reserve(messages.size());
    for (const auto & m : messages) {
        c_msgs.push_back({m.role.c_str(), m.content.c_str()});
    }

    const char * tmpl = llama_model_chat_template(impl_->model, nullptr);
    std::vector<char> formatted(4096);
    int32_t fmt_len = llama_chat_apply_template(
        tmpl, c_msgs.data(), c_msgs.size(), true, formatted.data(), static_cast<int32_t>(formatted.size()));
    if (fmt_len > static_cast<int32_t>(formatted.size())) {
        formatted.resize(static_cast<size_t>(fmt_len) + 1);
        fmt_len = llama_chat_apply_template(
            tmpl, c_msgs.data(), c_msgs.size(), true, formatted.data(), static_cast<int32_t>(formatted.size()));
    }
    if (fmt_len < 0) {
        throw std::runtime_error("Chat sablonu uygulanamadi.");
    }
    const std::string prompt(formatted.data(), static_cast<size_t>(fmt_len));

    // 2. Promptu tokenize et
    const int32_t n_prompt = -llama_tokenize(
        impl_->vocab, prompt.c_str(), static_cast<int32_t>(prompt.size()), nullptr, 0, true, true);
    if (n_prompt <= 0) {
        throw std::runtime_error("Prompt tokenize edilemedi.");
    }
    std::vector<llama_token> prompt_tokens(static_cast<size_t>(n_prompt));
    if (llama_tokenize(impl_->vocab,
                       prompt.c_str(),
                       static_cast<int32_t>(prompt.size()),
                       prompt_tokens.data(),
                       n_prompt,
                       true,
                       true) < 0) {
        throw std::runtime_error("Prompt token dizisi doldurulamadi.");
    }

    // 3. Sampler zincirini kur (GBNF grameri + deterministik veya sıcak örnekleme)
    llama_sampler * smpl = llama_sampler_chain_init(llama_sampler_chain_default_params());
    struct SamplerGuard {
        llama_sampler * s;
        ~SamplerGuard() {
            if (s) llama_sampler_free(s);
        }
    } sampler_guard{smpl};

    if (!opts.grammar_gbnf.empty()) {
        llama_sampler * g_smpl = llama_sampler_init_grammar(
            impl_->vocab, opts.grammar_gbnf.c_str(), opts.grammar_root.c_str());
        if (!g_smpl) {
            throw std::runtime_error("GBNF grameri gecersiz veya baslatilamadi.");
        }
        llama_sampler_chain_add(smpl, g_smpl);
    }

    if (opts.temperature <= 0.0f) {
        llama_sampler_chain_add(smpl, llama_sampler_init_greedy());
    } else {
        if (opts.repeat_penalty > 1.0f) {
            // 256 tokenlık pencere + hafif frekans/mevcudiyet cezası paragraf tekrar döngülerini engeller
            llama_sampler_chain_add(smpl, llama_sampler_init_penalties(
                llama_vocab_n_tokens(impl_->vocab), 256, opts.repeat_penalty, 0.05f, 0.20f));
        }
        llama_sampler_chain_add(smpl, llama_sampler_init_min_p(0.05f, 1));
        llama_sampler_chain_add(smpl, llama_sampler_init_temp(opts.temperature));
        llama_sampler_chain_add(smpl, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));
    }

    // 4. Prefill (Prompt okuma — n_batch parçaları halinde)
    GenerateResult result;
    result.prompt_tokens = n_prompt;

    const auto t_prefill_start = std::chrono::steady_clock::now();
    llama_pos cur_pos = llama_memory_seq_pos_max(llama_get_memory(impl_->ctx), 0) + 1;

    for (int32_t offset = 0; offset < n_prompt; offset += impl_->n_batch) {
        const int32_t chunk = (offset + impl_->n_batch < n_prompt) ? impl_->n_batch : (n_prompt - offset);
        const bool is_last_chunk = (offset + chunk >= n_prompt);

        batch_set_tokens(impl_->batch, prompt_tokens.data() + offset, chunk, cur_pos, is_last_chunk);
        if (llama_process(impl_->ctx, LLAMA_PROCESS_TYPE_DECODE, impl_->batch) != 0) {
            throw std::runtime_error("Prefill (prompt okuma) basarisiz.");
        }
        cur_pos += chunk;
    }
    const auto t_prefill_end = std::chrono::steady_clock::now();
    result.prompt_ms = std::chrono::duration<double, std::milli>(t_prefill_end - t_prefill_start).count();

    // 5. Token üretim döngüsü
    const auto t_gen_start = std::chrono::steady_clock::now();
    const int32_t n_ctx = static_cast<int32_t>(llama_n_ctx(impl_->ctx));

    for (int32_t i = 0; i < opts.max_tokens; ++i) {
        if (cur_pos >= n_ctx) {
            break;
        }

        const llama_token tok = llama_sampler_sample(smpl, impl_->ctx, -1);
        if (llama_vocab_is_eog(impl_->vocab, tok)) {
            break;
        }

        char buf[256];
        const int32_t n = llama_token_to_piece(impl_->vocab, tok, buf, sizeof(buf), 0, false);
        if (n > 0) {
            const std::string piece(buf, static_cast<size_t>(n));
            result.text += piece;
            if (opts.on_token) {
                opts.on_token(piece);
            }
        }

        result.generated_tokens += 1;

        batch_set_tokens(impl_->batch, &tok, 1, cur_pos, true);
        if (llama_process(impl_->ctx, LLAMA_PROCESS_TYPE_DECODE, impl_->batch) != 0) {
            throw std::runtime_error("Decode (token uretimi) basarisiz.");
        }
        cur_pos += 1;
    }

    const auto t_gen_end = std::chrono::steady_clock::now();
    result.gen_ms = std::chrono::duration<double, std::milli>(t_gen_end - t_gen_start).count();

    return result;
}

IInferenceEngine::LoraHandle LlamaEngine::load_lora(const std::string & adapter_path) {
    std::lock_guard<std::mutex> lock(impl_->mtx);
    if (!impl_->model) {
        return nullptr;
    }
    llama_adapter_lora * adapter = llama_adapter_lora_init(impl_->model, adapter_path.c_str());
    if (!adapter) {
        std::fprintf(stderr, "[MiniAI][LoRA] Adaptor yuklenemedi: %s\n", adapter_path.c_str());
        return nullptr;
    }
    return static_cast<LoraHandle>(adapter);
}

bool LlamaEngine::set_active_lora(LoraHandle handle, float scale) {
    std::lock_guard<std::mutex> lock(impl_->mtx);
    if (!impl_->ctx) {
        return false;
    }
    if (handle == nullptr) {
        impl_->active_lora = nullptr;
        return llama_set_adapters_lora(impl_->ctx, nullptr, 0, nullptr) == 0;
    }
    llama_adapter_lora * adapter = static_cast<llama_adapter_lora *>(handle);
    float s = scale;
    const bool ok = (llama_set_adapters_lora(impl_->ctx, &adapter, 1, &s) == 0);
    if (ok) {
        impl_->active_lora       = adapter;
        impl_->active_lora_scale = scale;
    }
    return ok;
}

void LlamaEngine::free_lora(LoraHandle handle) {
    std::lock_guard<std::mutex> lock(impl_->mtx);
    if (handle != nullptr) {
        auto * adapter = static_cast<llama_adapter_lora *>(handle);
        if (impl_->active_lora == adapter) {
            impl_->active_lora = nullptr;
            if (impl_->ctx) {
                llama_set_adapters_lora(impl_->ctx, nullptr, 0, nullptr);
            }
        }
        llama_adapter_lora_free(adapter);
    }
}

} // namespace miniai
