#include "miniai/memory_store.hpp"

#include "lmdb.h"
#include "nlohmann/json.hpp"

#include <cstdio>
#include <filesystem>
#include <mutex>

namespace miniai {

using json = nlohmann::json;

namespace {

json to_json(const ProjectMemory & mem) {
    json j;
    j["project_id"]   = mem.project_id;
    j["root_context"] = mem.root_context;
    j["user_profile"] = {
        {"style", mem.user_profile.style},
        {"preferences", mem.user_profile.preferences}
    };
    j["decisions"] = mem.decisions;

    json mods = json::object();
    for (const auto & [path, st] : mem.module_states) {
        mods[path] = {
            {"state", st.state},
            {"idle_turns", st.idle_turns}
        };
    }
    j["module_states"] = mods;

    json arch = json::array();
    for (const auto & item : mem.cold_archive) {
        arch.push_back({
            {"key", item.key},
            {"old_value", item.old_value},
            {"replaced_by", item.replaced_by}
        });
    }
    j["cold_archive"] = arch;
    return j;
}

ProjectMemory from_json(const json & j) {
    ProjectMemory mem;
    mem.project_id   = j.value("project_id", "");
    mem.root_context = j.value("root_context", "");

    if (j.contains("user_profile") && j["user_profile"].is_object()) {
        const auto & up = j["user_profile"];
        mem.user_profile.style = up.value("style", "");
        if (up.contains("preferences") && up["preferences"].is_array()) {
            for (const auto & p : up["preferences"]) {
                if (p.is_string()) {
                    mem.user_profile.preferences.push_back(p.get<std::string>());
                }
            }
        }
    }

    if (j.contains("decisions") && j["decisions"].is_object()) {
        for (const auto & [k, v] : j["decisions"].items()) {
            if (v.is_string()) {
                mem.decisions[k] = v.get<std::string>();
            } else {
                mem.decisions[k] = v.dump();
            }
        }
    }

    if (j.contains("module_states") && j["module_states"].is_object()) {
        for (const auto & [path, st] : j["module_states"].items()) {
            if (st.is_object()) {
                ModuleState ms;
                ms.state      = st.value("state", "SLEEPING");
                ms.idle_turns = st.value("idle_turns", 0);
                mem.module_states[path] = ms;
            }
        }
    }

    if (j.contains("cold_archive") && j["cold_archive"].is_array()) {
        for (const auto & item : j["cold_archive"]) {
            if (item.is_object()) {
                ArchivedDecision ad;
                ad.key         = item.value("key", "");
                ad.old_value   = item.value("old_value", "");
                ad.replaced_by = item.value("replaced_by", "");
                mem.cold_archive.push_back(std::move(ad));
            }
        }
    }

    return mem;
}

} // namespace

struct LmdbMemoryStore::Impl {
    MDB_env *  env = nullptr;
    MDB_dbi    dbi = 0;
    bool       opened = false;
    std::mutex mtx;

    void close() {
        if (env) {
            mdb_env_close(env);
            env = nullptr;
        }
        dbi    = 0;
        opened = false;
    }

    ~Impl() {
        close();
    }
};

LmdbMemoryStore::LmdbMemoryStore() : impl_(std::make_unique<Impl>()) {}

LmdbMemoryStore::~LmdbMemoryStore() = default;

bool LmdbMemoryStore::open(const std::string & db_dir) {
    std::lock_guard<std::mutex> lock(impl_->mtx);
    impl_->close();

    std::error_code ec;
    std::filesystem::create_directories(db_dir, ec);
    if (ec) {
        std::fprintf(stderr, "[MiniAI][LMDB] Klasor olusturulamadi (%s): %s\n",
                     db_dir.c_str(), ec.message().c_str());
        return false;
    }

    int rc = mdb_env_create(&impl_->env);
    if (rc != 0) {
        std::fprintf(stderr, "[MiniAI][LMDB] mdb_env_create hata: %s\n", mdb_strerror(rc));
        return false;
    }

    // 16 MB sanal harita: binlerce JSON proje/karar kaydi icin yeterli ve diskte sisme yapmaz
    rc = mdb_env_set_mapsize(impl_->env, 16ULL * 1024ULL * 1024ULL);
    if (rc != 0) {
        std::fprintf(stderr, "[MiniAI][LMDB] mapsize hata: %s\n", mdb_strerror(rc));
        impl_->close();
        return false;
    }

    rc = mdb_env_open(impl_->env, db_dir.c_str(), 0, 0664);
    if (rc != 0) {
        std::fprintf(stderr, "[MiniAI][LMDB] mdb_env_open hata: %s\n", mdb_strerror(rc));
        impl_->close();
        return false;
    }

    MDB_txn * txn = nullptr;
    rc = mdb_txn_begin(impl_->env, nullptr, 0, &txn);
    if (rc != 0) {
        std::fprintf(stderr, "[MiniAI][LMDB] txn_begin hata: %s\n", mdb_strerror(rc));
        impl_->close();
        return false;
    }

    rc = mdb_dbi_open(txn, nullptr, 0, &impl_->dbi);
    if (rc != 0) {
        mdb_txn_abort(txn);
        std::fprintf(stderr, "[MiniAI][LMDB] dbi_open hata: %s\n", mdb_strerror(rc));
        impl_->close();
        return false;
    }

    rc = mdb_txn_commit(txn);
    if (rc != 0) {
        std::fprintf(stderr, "[MiniAI][LMDB] txn_commit hata: %s\n", mdb_strerror(rc));
        impl_->close();
        return false;
    }

    impl_->opened = true;
    return true;
}

bool LmdbMemoryStore::is_open() const {
    return impl_->opened;
}

bool LmdbMemoryStore::save_project(const ProjectMemory & mem) {
    std::lock_guard<std::mutex> lock(impl_->mtx);
    if (!impl_->opened || mem.project_id.empty()) {
        return false;
    }

    const std::string payload = to_json(mem).dump();

    MDB_txn * txn = nullptr;
    int rc = mdb_txn_begin(impl_->env, nullptr, 0, &txn);
    if (rc != 0) {
        return false;
    }

    MDB_val key;
    key.mv_size = mem.project_id.size();
    key.mv_data = const_cast<char *>(mem.project_id.data());

    MDB_val val;
    val.mv_size = payload.size();
    val.mv_data = const_cast<char *>(payload.data());

    rc = mdb_put(txn, impl_->dbi, &key, &val, 0);
    if (rc != 0) {
        mdb_txn_abort(txn);
        std::fprintf(stderr, "[MiniAI][LMDB] mdb_put hata: %s\n", mdb_strerror(rc));
        return false;
    }

    rc = mdb_txn_commit(txn);
    if (rc != 0) {
        std::fprintf(stderr, "[MiniAI][LMDB] commit hata: %s\n", mdb_strerror(rc));
        return false;
    }
    return true;
}

std::optional<ProjectMemory> LmdbMemoryStore::load_project(const std::string & project_id) {
    std::lock_guard<std::mutex> lock(impl_->mtx);
    if (!impl_->opened || project_id.empty()) {
        return std::nullopt;
    }

    MDB_txn * txn = nullptr;
    int rc = mdb_txn_begin(impl_->env, nullptr, MDB_RDONLY, &txn);
    if (rc != 0) {
        return std::nullopt;
    }

    MDB_val key;
    key.mv_size = project_id.size();
    key.mv_data = const_cast<char *>(project_id.data());

    MDB_val val;
    rc = mdb_get(txn, impl_->dbi, &key, &val);
    if (rc != 0) {
        mdb_txn_abort(txn);
        return std::nullopt;
    }

    std::string raw(static_cast<const char *>(val.mv_data), val.mv_size);
    mdb_txn_abort(txn);

    try {
        return from_json(json::parse(raw));
    } catch (const std::exception & e) {
        std::fprintf(stderr, "[MiniAI][LMDB] JSON parse hata: %s\n", e.what());
        return std::nullopt;
    }
}

bool LmdbMemoryStore::delete_project(const std::string & project_id) {
    std::lock_guard<std::mutex> lock(impl_->mtx);
    if (!impl_->opened || project_id.empty()) {
        return false;
    }

    MDB_txn * txn = nullptr;
    int rc = mdb_txn_begin(impl_->env, nullptr, 0, &txn);
    if (rc != 0) {
        return false;
    }

    MDB_val key;
    key.mv_size = project_id.size();
    key.mv_data = const_cast<char *>(project_id.data());

    rc = mdb_del(txn, impl_->dbi, &key, nullptr);
    if (rc != 0 && rc != MDB_NOTFOUND) {
        mdb_txn_abort(txn);
        return false;
    }

    return mdb_txn_commit(txn) == 0;
}

std::vector<std::string> LmdbMemoryStore::list_projects() {
    std::lock_guard<std::mutex> lock(impl_->mtx);
    std::vector<std::string> ids;
    if (!impl_->opened) {
        return ids;
    }

    MDB_txn * txn = nullptr;
    if (mdb_txn_begin(impl_->env, nullptr, MDB_RDONLY, &txn) != 0) {
        return ids;
    }

    MDB_cursor * cursor = nullptr;
    if (mdb_cursor_open(txn, impl_->dbi, &cursor) != 0) {
        mdb_txn_abort(txn);
        return ids;
    }

    MDB_val key, val;
    while (mdb_cursor_get(cursor, &key, &val, MDB_NEXT) == 0) {
        ids.emplace_back(static_cast<const char *>(key.mv_data), key.mv_size);
    }

    mdb_cursor_close(cursor);
    mdb_txn_abort(txn);
    return ids;
}

} // namespace miniai
