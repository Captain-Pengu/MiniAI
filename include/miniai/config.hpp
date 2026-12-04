#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace miniai {

// Tüm motor, bellek, router ve arayüz ayarları config.json üzerinden dinamik yönetilir
struct AppConfig {
    std::string model_path            = "C:\\MiniAI\\models\\Qwen3-4B-Instruct-2507-Q4_K_M.gguf";
    std::string loras_dir             = "C:\\MiniAI\\loras";
    std::string db_dir                = "C:\\MiniAI\\data\\lmdb";
    std::string curriculum_path       = "C:\\MiniAI\\data\\curriculum\\tr_meb_2026.json";
    std::string telemetry_path        = "C:\\MiniAI\\data\\logs\\beta_metrics.jsonl";
    bool        telemetry_enabled     = true;
    std::string default_project_id    = "default";
    std::string system_prompt         = "Sen MiniAI'sin. Kisa, net, dogru ve yardimci yanit ver.";

    int32_t     n_ctx                 = 4096;
    int32_t     n_batch               = 512;
    int32_t     n_gpu_layers          = 99;
    int32_t     sleep_ttl_turns       = 3;
    size_t      router_max_candidates = 8;
    size_t      max_recent_turns      = 4;
    int32_t     max_tokens            = 384;
    float       temperature           = 0.35f;

    static AppConfig load_or_create(const std::string & config_path = "C:\\MiniAI\\config.json");
    bool             save(const std::string & config_path = "C:\\MiniAI\\config.json") const;
};

} // namespace miniai
