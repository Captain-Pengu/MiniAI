#include "miniai/lora_manager.hpp"

#include "nlohmann/json.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>

namespace miniai {

using json = nlohmann::json;
namespace fs = std::filesystem;

LoraManager::LoraManager(IInferenceEngine & engine, int32_t sleep_ttl_turns)
    : engine_(engine), sleep_ttl_turns_(sleep_ttl_turns) {}

LoraManager::~LoraManager() {
    if (engine_.is_loaded()) {
        engine_.set_active_lora(nullptr, 0.0f);
    }
    for (auto & [path, entry] : entries_) {
        if (entry.handle != nullptr) {
            engine_.free_lora(entry.handle);
            entry.handle = nullptr;
        }
    }
}

size_t LoraManager::scan_directory(const std::string & loras_root) {
    if (!fs::exists(loras_root)) {
        return 0;
    }

    size_t discovered = 0;
    for (const auto & dir_entry : fs::recursive_directory_iterator(loras_root)) {
        if (!dir_entry.is_regular_file() || dir_entry.path().filename() != "manifest.json") {
            continue;
        }

        try {
            std::ifstream ifs(dir_entry.path());
            json j = json::parse(ifs);

            LoraManifest m;
            m.path          = j.value("path", "");
            m.base_model_id = j.value("base_model_id", "");
            m.description   = j.value("description", "");
            m.system_hint   = j.value("system_hint", "");
            m.version       = j.value("version", "0.1");

            if (j.contains("keywords") && j["keywords"].is_array()) {
                for (const auto & kw : j["keywords"]) {
                    if (kw.is_string()) {
                        m.keywords.push_back(kw.get<std::string>());
                    }
                }
            }

            if (m.path.empty()) {
                continue;
            }

            const fs::path adapter_p = dir_entry.path().parent_path() / "adapter.gguf";
            m.adapter_file           = adapter_p.string();
            m.has_weights            = fs::exists(adapter_p);

            auto & slot   = entries_[m.path];
            slot.manifest = std::move(m);
            if (slot.state.state.empty()) {
                slot.state.state      = "SLEEPING";
                slot.state.idle_turns = 0;
            }
            discovered += 1;
        } catch (const std::exception & e) {
            std::fprintf(stderr, "[MiniAI][LoRA] manifest.json okunamadi (%s): %s\n",
                         dir_entry.path().string().c_str(), e.what());
        }
    }
    return discovered;
}

std::vector<LoraManifest> LoraManager::catalog() const {
    std::vector<LoraManifest> list;
    list.reserve(entries_.size());
    for (const auto & [path, entry] : entries_) {
        list.push_back(entry.manifest);
    }
    return list;
}

LoraSwitchResult LoraManager::activate(const std::string & path) {
    LoraSwitchResult res;

    // "NONE" veya boş yol => sadece base model aktif (tekil LoRA çıkarılır)
    const std::string target = (path == "NONE") ? "" : path;

    // Sticky kontrolü: zaten aynı daldaysak KV-Cache korunur!
    if (target == active_path_) {
        res.switched    = false;
        res.active_path = active_path_;
        if (!active_path_.empty()) {
            auto it = entries_.find(active_path_);
            if (it != entries_.end()) {
                it->second.state.state      = "ACTIVE";
                it->second.state.idle_turns = 0;
                res.weights_attached        = (it->second.handle != nullptr);
            }
        }
        return res;
    }

    // Önceki aktif modülü RAM'de STANDBY (hazırda) durumuna al
    if (!active_path_.empty()) {
        auto prev_it = entries_.find(active_path_);
        if (prev_it != entries_.end()) {
            prev_it->second.state.state      = "STANDBY";
            prev_it->second.state.idle_turns = 0;
        }
    }

    // Hedef modüle geç
    if (target.empty()) {
        engine_.set_active_lora(nullptr, 0.0f);
        engine_.clear_kv_cache(); // Ağırlık uzayı değişti => KV-Cache temizle
        active_path_.clear();
        res.switched         = true;
        res.weights_attached = false;
        res.active_path      = "";
        return res;
    }

    auto it = entries_.find(target);
    if (it == entries_.end()) {
        // Bilinmeyen yol: mevcut durumu bozma
        res.switched    = false;
        res.active_path = active_path_;
        return res;
    }

    auto & entry = it->second;
    bool attached = false;

    if (entry.manifest.has_weights) {
        // Uykudaysa (handle == nullptr) diskten RAM'e yükle
        if (entry.handle == nullptr) {
            entry.handle = engine_.load_lora(entry.manifest.adapter_file);
        }
        if (entry.handle != nullptr) {
            // Büyük r=32 all-linear kartuşlarda (>80 MB) Base Model akıcılığını korumak için dengeli 0.72 ölçeği kullan
            float scale = 1.0f;
            std::error_code ec;
            const auto fsz = std::filesystem::file_size(entry.manifest.adapter_file, ec);
            if (!ec && fsz > 80ULL * 1024ULL * 1024ULL) {
                scale = 0.72f;
            }
            attached = engine_.set_active_lora(entry.handle, scale);
        }
    } else {
        // Henüz adapter.gguf eğitilmediyse (Faz 3 manifest-only doğrulama modu)
        engine_.set_active_lora(nullptr, 0.0f);
    }

    // Karar 4: LoRA değiştiğinde KV-Cache matematiksel olarak sıfırlanır
    engine_.clear_kv_cache();

    entry.state.state      = "ACTIVE";
    entry.state.idle_turns = 0;
    active_path_           = target;

    res.switched         = true;
    res.weights_attached = attached;
    res.active_path      = active_path_;
    return res;
}

void LoraManager::on_turn_completed() {
    for (auto & [path, entry] : entries_) {
        if (path == active_path_) {
            entry.state.state      = "ACTIVE";
            entry.state.idle_turns = 0;
            continue;
        }

        if (entry.state.state == "STANDBY" || entry.state.state == "ACTIVE") {
            entry.state.idle_turns += 1;
            if (entry.state.idle_turns >= sleep_ttl_turns_) {
                // 3 mesaj kullanılmadı => RAM'den düşür ve uykuya al!
                if (entry.handle != nullptr) {
                    engine_.free_lora(entry.handle);
                    entry.handle = nullptr;
                }
                entry.state.state = "SLEEPING";
            } else {
                entry.state.state = "STANDBY";
            }
        }
    }
}

std::string LoraManager::active_path() const {
    return active_path_;
}

std::string LoraManager::active_system_hint() const {
    if (active_path_.empty()) return "";
    auto it = entries_.find(active_path_);
    if (it == entries_.end()) return "";
    return it->second.manifest.system_hint;
}

std::map<std::string, ModuleState> LoraManager::module_states() const {
    std::map<std::string, ModuleState> out;
    for (const auto & [path, entry] : entries_) {
        out[path] = entry.state;
    }
    return out;
}

} // namespace miniai
