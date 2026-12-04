#pragma once

#include "miniai/inference_engine.hpp"
#include "miniai/memory_store.hpp"

#include <cstddef>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace miniai {

// Sıcak (RAM) + Soğuk (LMDB) bağlam yöneticisi ve arka plan karar tazeleyici
class ContextManager {
public:
    ContextManager(IInferenceEngine & engine,
                   IMemoryStore & store,
                   std::string project_id,
                   size_t max_recent_turns = 4,
                   std::string base_system_prompt = "Sen MiniAI'sin. Kisa, net, dogru ve yardimci yanit ver.");
    ~ContextManager();

    ContextManager(const ContextManager &) = delete;
    ContextManager & operator=(const ContextManager &) = delete;

    // LMDB'den mevcut proje belleğini yükler (yoksa yeni boş proje başlatır)
    void load_or_init();

    // Hem LMDB proje kaydını hem RAM'deki kısa süreli geçmişi tamamen sıfırlar
    void reset();

    // Sıkıştırılmış Sıcak Bağlam + Opsiyonel Dinamik Bilgi Bloğu + Son N mesaj + yeni soru
    std::vector<ChatMessage> build_prompt_messages(const std::string & user_input,
                                                   const std::string & extra_context = "");

    // Yanıt sonrası son turu kısa süreli hafızaya ekler ve arka planda NoSQL karar tazelemeyi başlatır
    void record_turn_and_reconcile_async(const std::string & user_msg,
                                         const std::string & assistant_msg);

    // Arka plan tazeleme işinin bitmesini bekler (yeni turdan veya kapanıştan önce güvenli senkronizasyon)
    void wait_for_background();

    // LoRA uyku/uyanma durum tablosunu LMDB'ye senkronize eder (Faz 3)
    void sync_module_states(const std::map<std::string, ModuleState> & states);

    // Mevcut sıcak bellek durumunun kopyasını döndürür
    ProjectMemory snapshot();

private:
    void reconcile_worker(std::string user_msg, std::string assistant_msg);

    IInferenceEngine &       engine_;
    IMemoryStore &           store_;
    std::string              project_id_;
    size_t                   max_recent_turns_;
    std::string              base_system_prompt_;

    std::mutex               mem_mtx_;
    ProjectMemory            hot_memory_;
    std::vector<ChatMessage> recent_messages_; // Sadece son max_recent_turns*2 ham mesaj

    std::thread              bg_thread_;
};

} // namespace miniai
