#pragma once

#include "miniai/inference_engine.hpp"
#include "miniai/memory_store.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace miniai {

struct LoraManifest {
    std::string              path;          // ör. "network/switch/cisco_ios"
    std::string              base_model_id; // ör. "Qwen3-4B-Instruct-2507"
    std::string              description;
    std::string              system_hint;   // opsiyonel: kartuş aktifken sıcak bağlama eklenen dinamik talimat
    std::vector<std::string> keywords;
    std::string              version;
    std::string              adapter_file;  // diskteki adapter.gguf tam yolu
    bool                     has_weights = false;
};

struct LoraSwitchResult {
    bool        switched         = false; // true => farklı LoRA'ya geçildi (KV-Cache sıfırlandı)
    bool        weights_attached = false; // true => gerçek .gguf ağırlıkları VRAM'e takıldı
    std::string active_path;              // boşsa yalnızca base model aktif
};

// Karar 5: Arayüz tabanlı soyutlama
class ILoraManager {
public:
    virtual ~ILoraManager() = default;

    virtual size_t                             scan_directory(const std::string & loras_root) = 0;
    virtual std::vector<LoraManifest>          catalog() const = 0;
    virtual LoraSwitchResult                   activate(const std::string & path) = 0;
    virtual void                               on_turn_completed() = 0;
    virtual std::string                        active_path() const = 0;
    virtual std::string                        active_system_hint() const = 0;
    virtual std::map<std::string, ModuleState> module_states() const = 0;
};

// Tekil yaprak LoRA yükleyici + 3-durumlu (ACTIVE/STANDBY/SLEEPING) yaşam döngüsü yöneticisi
class LoraManager final : public ILoraManager {
public:
    explicit LoraManager(IInferenceEngine & engine, int32_t sleep_ttl_turns = 3);
    ~LoraManager() override;

    LoraManager(const LoraManager &) = delete;
    LoraManager & operator=(const LoraManager &) = delete;

    size_t                             scan_directory(const std::string & loras_root) override;
    std::vector<LoraManifest>          catalog() const override;
    LoraSwitchResult                   activate(const std::string & path) override;
    void                               on_turn_completed() override;
    std::string                        active_path() const override;
    std::string                        active_system_hint() const override;
    std::map<std::string, ModuleState> module_states() const override;

private:
    struct Entry {
        LoraManifest                 manifest;
        ModuleState                  state;
        IInferenceEngine::LoraHandle handle = nullptr;
    };

    IInferenceEngine &           engine_;
    int32_t                      sleep_ttl_turns_;
    std::string                  active_path_;
    std::map<std::string, Entry> entries_;
};

} // namespace miniai
