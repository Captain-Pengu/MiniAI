#include "miniai/config.hpp"

#include "nlohmann/json.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>

namespace miniai {

using json = nlohmann::json;

AppConfig AppConfig::load_or_create(const std::string & config_path) {
    AppConfig cfg;
    if (!std::filesystem::exists(config_path)) {
        cfg.save(config_path);
        return cfg;
    }

    try {
        std::ifstream ifs(config_path);
        const json j = json::parse(ifs);

        cfg.model_path            = j.value("model_path", cfg.model_path);
        cfg.loras_dir             = j.value("loras_dir", cfg.loras_dir);
        cfg.db_dir                = j.value("db_dir", cfg.db_dir);
        cfg.curriculum_path       = j.value("curriculum_path", cfg.curriculum_path);
        cfg.telemetry_path        = j.value("telemetry_path", cfg.telemetry_path);
        cfg.telemetry_enabled     = j.value("telemetry_enabled", cfg.telemetry_enabled);
        cfg.default_project_id    = j.value("default_project_id", cfg.default_project_id);
        cfg.system_prompt         = j.value("system_prompt", cfg.system_prompt);
        cfg.n_ctx                 = j.value("n_ctx", cfg.n_ctx);
        cfg.n_batch               = j.value("n_batch", cfg.n_batch);
        cfg.n_gpu_layers          = j.value("n_gpu_layers", cfg.n_gpu_layers);
        cfg.sleep_ttl_turns       = j.value("sleep_ttl_turns", cfg.sleep_ttl_turns);
        cfg.router_max_candidates = j.value("router_max_candidates", cfg.router_max_candidates);
        cfg.max_recent_turns      = j.value("max_recent_turns", cfg.max_recent_turns);
        cfg.max_tokens            = j.value("max_tokens", cfg.max_tokens);
        cfg.temperature           = j.value("temperature", cfg.temperature);
    } catch (const std::exception & e) {
        std::fprintf(stderr, "[MiniAI][Config] config.json okunamadi (%s), varsayilanlar kullaniliyor: %s\n",
                     config_path.c_str(), e.what());
    }
    return cfg;
}

bool AppConfig::save(const std::string & config_path) const {
    try {
        const auto parent = std::filesystem::path(config_path).parent_path();
        if (!parent.empty()) {
            std::filesystem::create_directories(parent);
        }

        const json j = {
            {"model_path", model_path},
            {"loras_dir", loras_dir},
            {"db_dir", db_dir},
            {"curriculum_path", curriculum_path},
            {"telemetry_path", telemetry_path},
            {"telemetry_enabled", telemetry_enabled},
            {"default_project_id", default_project_id},
            {"system_prompt", system_prompt},
            {"n_ctx", n_ctx},
            {"n_batch", n_batch},
            {"n_gpu_layers", n_gpu_layers},
            {"sleep_ttl_turns", sleep_ttl_turns},
            {"router_max_candidates", router_max_candidates},
            {"max_recent_turns", max_recent_turns},
            {"max_tokens", max_tokens},
            {"temperature", temperature}
        };

        std::ofstream ofs(config_path);
        ofs << j.dump(2) << "\n";
        return ofs.good();
    } catch (const std::exception & e) {
        std::fprintf(stderr, "[MiniAI][Config] config.json yazilamadi: %s\n", e.what());
        return false;
    }
}

} // namespace miniai
