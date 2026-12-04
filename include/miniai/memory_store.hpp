#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace miniai {

struct UserProfile {
    std::string              style;
    std::vector<std::string> preferences;
};

struct ModuleState {
    std::string state      = "SLEEPING"; // ACTIVE | STANDBY | SLEEPING
    int32_t     idle_turns = 0;
};

struct ArchivedDecision {
    std::string key;
    std::string old_value;
    std::string replaced_by;
};

struct ProjectMemory {
    std::string                         project_id;
    std::string                         root_context;
    UserProfile                         user_profile;
    std::map<std::string, std::string>  decisions;
    std::map<std::string, ModuleState>  module_states;
    std::vector<ArchivedDecision>       cold_archive; // Çakışıp güncellenen eski kararlar
};

// Karar 5: Arayüz tabanlı soyutlama — NoSQL motoru ileride değiştirilebilir
class IMemoryStore {
public:
    virtual ~IMemoryStore() = default;

    virtual bool                         open(const std::string & db_dir) = 0;
    virtual bool                         is_open() const = 0;
    virtual bool                         save_project(const ProjectMemory & mem) = 0;
    virtual std::optional<ProjectMemory> load_project(const std::string & project_id) = 0;
    virtual bool                         delete_project(const std::string & project_id) = 0;
    virtual std::vector<std::string>     list_projects() = 0;
};

// LMDB tabanlı gömülü, sunucusuz NoSQL implementasyonu (RAII + Thread-Safe)
class LmdbMemoryStore final : public IMemoryStore {
public:
    LmdbMemoryStore();
    ~LmdbMemoryStore() override;

    LmdbMemoryStore(const LmdbMemoryStore &) = delete;
    LmdbMemoryStore & operator=(const LmdbMemoryStore &) = delete;

    bool                         open(const std::string & db_dir) override;
    bool                         is_open() const override;
    bool                         save_project(const ProjectMemory & mem) override;
    std::optional<ProjectMemory> load_project(const std::string & project_id) override;
    bool                         delete_project(const std::string & project_id) override;
    std::vector<std::string>     list_projects() override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace miniai
