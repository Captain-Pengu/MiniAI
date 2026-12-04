#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace miniai {

struct ChatMessage {
    std::string role;    // "system", "user", "assistant"
    std::string content;
};

struct EngineConfig {
    std::string model_path;
    int32_t n_ctx        = 4096;
    int32_t n_batch      = 512;
    int32_t n_gpu_layers = 99;
    bool    verbose      = false;
};

struct GenerateOptions {
    int32_t     max_tokens         = 256;
    float       temperature        = 0.7f;  // <= 0.0f => deterministik (greedy)
    float       repeat_penalty     = 1.12f; // 1.0f => kapalı; tekrar döngüsünü önler
    std::string grammar_gbnf;               // boşsa gramer kısıtı yok
    std::string grammar_root       = "root";
    bool        clear_kv_before    = true;
    bool        bypass_active_lora = false; // true => Router / Bellek gibi sistem çağrılarını saf Base Model'de çalıştır
    std::function<void(const std::string &)> on_token; // opsiyonel streaming callback
};

struct GenerateResult {
    std::string text;
    int32_t     prompt_tokens    = 0;
    int32_t     generated_tokens = 0;
    double      prompt_ms        = 0.0;
    double      gen_ms           = 0.0;
};

// Karar 5: Arayüz tabanlı soyutlama — backend ileride değiştirilebilir
class IInferenceEngine {
public:
    using LoraHandle = void *;

    virtual ~IInferenceEngine() = default;

    virtual bool           load(const EngineConfig & config) = 0;
    virtual bool           is_loaded() const = 0;
    virtual void           clear_kv_cache() = 0;
    virtual GenerateResult generate(const std::vector<ChatMessage> & messages,
                                    const GenerateOptions & opts) = 0;

    // Mikro-LoRA yaşam döngüsü kancaları (Faz 3)
    virtual LoraHandle     load_lora(const std::string & adapter_path) = 0;
    virtual bool           set_active_lora(LoraHandle handle, float scale = 1.0f) = 0;
    virtual void           free_lora(LoraHandle handle) = 0;
};

// llama.cpp tabanlı RAII C++20 implementasyonu
class LlamaEngine final : public IInferenceEngine {
public:
    LlamaEngine();
    ~LlamaEngine() override;

    LlamaEngine(const LlamaEngine &) = delete;
    LlamaEngine & operator=(const LlamaEngine &) = delete;

    bool           load(const EngineConfig & config) override;
    bool           is_loaded() const override;
    void           clear_kv_cache() override;
    GenerateResult generate(const std::vector<ChatMessage> & messages,
                            const GenerateOptions & opts) override;

    LoraHandle     load_lora(const std::string & adapter_path) override;
    bool           set_active_lora(LoraHandle handle, float scale = 1.0f) override;
    void           free_lora(LoraHandle handle) override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace miniai
