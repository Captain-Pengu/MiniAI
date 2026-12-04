#include "miniai/context_manager.hpp"

#include "nlohmann/json.hpp"

#include <cstdio>
#include <sstream>

namespace miniai {

using json = nlohmann::json;

namespace {

// Karar ve profil tazeleme çıktısını katı JSON formatına kilitleyen GBNF grameri
constexpr const char * kReconcileGbnf = R"GBNF(
root   ::= "{" ws "\"root_context\"" ws ":" ws string "," ws "\"user_style\"" ws ":" ws string "," ws "\"decisions\"" ws ":" ws obj "}" ws
obj    ::= "{" ws (pair ("," ws pair)*)? "}" ws
pair   ::= string ":" ws string
string ::= "\"" ([^"\\\x00-\x1F] | "\\" ["\\/bfnrt])* "\"" ws
ws     ::= [ \t\n\r]*
)GBNF";

} // namespace

ContextManager::ContextManager(IInferenceEngine & engine,
                               IMemoryStore & store,
                               std::string project_id,
                               size_t max_recent_turns,
                               std::string base_system_prompt)
    : engine_(engine),
      store_(store),
      project_id_(std::move(project_id)),
      max_recent_turns_(max_recent_turns),
      base_system_prompt_(std::move(base_system_prompt)) {}

ContextManager::~ContextManager() {
    wait_for_background();
}

void ContextManager::load_or_init() {
    std::lock_guard<std::mutex> lock(mem_mtx_);
    auto loaded = store_.load_project(project_id_);
    if (loaded.has_value()) {
        hot_memory_ = std::move(*loaded);
    } else {
        hot_memory_            = ProjectMemory{};
        hot_memory_.project_id = project_id_;
        store_.save_project(hot_memory_);
    }
}

void ContextManager::reset() {
    wait_for_background();
    std::lock_guard<std::mutex> lock(mem_mtx_);
    store_.delete_project(project_id_);
    recent_messages_.clear();
    hot_memory_            = ProjectMemory{};
    hot_memory_.project_id = project_id_;
    store_.save_project(hot_memory_);
}

namespace {

// Geçmiş asistan yanıtlarındaki ```diagram ve ```json bloklarını sonraki turların prompt'undan temizler
// (sözel sorulara JSON formatı bulaşmasını ve bağlam şişmesini önler)
std::string sanitize_past_assistant_turn(const std::string & text) {
    std::string out;
    out.reserve(text.size());
    size_t pos = 0;
    while (pos < text.size()) {
        const size_t fence = text.find("```", pos);
        if (fence == std::string::npos) {
            out.append(text, pos, std::string::npos);
            break;
        }
        out.append(text, pos, fence - pos);
        const size_t nl = text.find('\n', fence + 3);
        const std::string lang = (nl == std::string::npos) ? "" : text.substr(fence + 3, nl - (fence + 3));
        const size_t close = (nl == std::string::npos) ? std::string::npos : text.find("```", nl + 1);
        const bool is_json_or_diagram =
            (lang.rfind("diagram", 0) == 0) || (lang.rfind("json", 0) == 0) || (lang.rfind("JSON", 0) == 0);
        if (is_json_or_diagram) {
            out += "[Sekil/Veri gosterildi]";
            if (close == std::string::npos) break;
            pos = close + 3;
            if (pos < text.size() && text[pos] == '\r') ++pos;
            if (pos < text.size() && text[pos] == '\n') ++pos;
        } else {
            if (close == std::string::npos) {
                out.append(text, fence, std::string::npos);
                break;
            }
            out.append(text, fence, (close + 3) - fence);
            pos = close + 3;
        }
    }
    return out;
}

} // namespace

std::vector<ChatMessage> ContextManager::build_prompt_messages(const std::string & user_input,
                                                               const std::string & extra_context) {
    // Arka plan tazelemesi varsa bitmesini bekle ki en güncel karar defteri kullanılsın
    wait_for_background();

    std::lock_guard<std::mutex> lock(mem_mtx_);

    std::ostringstream sys;
    sys << base_system_prompt_ << "\n";
    sys << "Asagidaki aktif proje bellegine ve onaylanan kararlara sadik kal:\n";

    const bool allow_diagram = (extra_context.find("```diagram") != std::string::npos);
    if (!allow_diagram) {
        sys << "\n[CIKTI FORMATI KURALI]\n"
               "Yanitini YALNIZCA dogal, akici Turkce duzyazi ve okunakli Markdown ile ver. "
               "Kullanici acikca 'JSON' istemedikce ASLA JSON formati, suslu parantezli anahtar-deger blogu veya gereksiz kod blogu uretme.\n";
    }

    if (!extra_context.empty()) {
        sys << "\n" << extra_context << "\n";
    }

    if (!hot_memory_.root_context.empty()) {
        sys << "\n[ANA PROJE BAGLAMI]\n" << hot_memory_.root_context << "\n";
    }

    if (!hot_memory_.decisions.empty()) {
        sys << "\n[ONAYLANAN KARARLAR]\n";
        for (const auto & [k, v] : hot_memory_.decisions) {
            sys << "- " << k << ": " << v << "\n";
        }
    }

    if (!hot_memory_.user_profile.style.empty()) {
        sys << "\n[KULLANICI PROFILI]\n" << hot_memory_.user_profile.style << "\n";
    }

    std::vector<ChatMessage> msgs;
    msgs.push_back({"system", sys.str()});

    for (const auto & m : recent_messages_) {
        if (m.role == "assistant") {
            msgs.push_back({"assistant", sanitize_past_assistant_turn(m.content)});
        } else {
            msgs.push_back(m);
        }
    }
    msgs.push_back({"user", user_input});
    return msgs;
}

void ContextManager::record_turn_and_reconcile_async(const std::string & user_msg,
                                                     const std::string & assistant_msg) {
    // Önceki arka plan işi bitmediyse temizce birleştir (thread birikmesini önler)
    wait_for_background();

    {
        std::lock_guard<std::mutex> lock(mem_mtx_);
        recent_messages_.push_back({"user", user_msg});
        recent_messages_.push_back({"assistant", assistant_msg});

        const size_t max_msgs = max_recent_turns_ * 2;
        if (recent_messages_.size() > max_msgs) {
            recent_messages_.erase(
                recent_messages_.begin(),
                recent_messages_.begin() + static_cast<std::ptrdiff_t>(recent_messages_.size() - max_msgs));
        }
    }

    bg_thread_ = std::thread(&ContextManager::reconcile_worker, this, user_msg, assistant_msg);
}

void ContextManager::wait_for_background() {
    if (bg_thread_.joinable()) {
        bg_thread_.join();
    }
}

void ContextManager::sync_module_states(const std::map<std::string, ModuleState> & states) {
    wait_for_background();
    std::lock_guard<std::mutex> lock(mem_mtx_);
    hot_memory_.module_states = states;
    store_.save_project(hot_memory_);
}

ProjectMemory ContextManager::snapshot() {
    std::lock_guard<std::mutex> lock(mem_mtx_);
    return hot_memory_;
}

void ContextManager::reconcile_worker(std::string user_msg, std::string /*assistant_msg*/) {
    ProjectMemory current;
    {
        std::lock_guard<std::mutex> lock(mem_mtx_);
        current = hot_memory_;
    }

    json cur_state = {
        {"root_context", current.root_context},
        {"user_style", current.user_profile.style},
        {"decisions", current.decisions}
    };

    std::ostringstream prompt;
    prompt << "Mevcut proje bellegi (JSON):\n" << cur_state.dump() << "\n\n";
    prompt << "Son kullanici mesaji:\n" << user_msg << "\n\n";
    prompt << "Kurallar:\n"
              "1. root_context: Eger bossa ve kullanici bir ana amac/proje tanimladiysa kisa ozet yaz. "
              "Eger zaten doluysa, kullanici ana hedefi acikca degistirmedikce AYNEN KORU.\n"
              "2. user_style: Kullanicinin calisma tarzi veya iletisim tercihi belirtildiyse kisa yaz, degismediyse aynen koru.\n"
              "3. decisions: YALNIZCA kullanicinin uzun vadeli kalici tercih ve kararlarini (secilen araclar, kisitlar, hedefler, kurallar) anahtar-deger olarak kaydet. "
              "Tek seferlik anlik soru parametrelerini veya gecici detaylari kalici karar olarak EKLEME.\n"
              "4. Kullanici onceki bir kararini acikca degistirir veya iptal ederse yalnizca celisen karari guncelle, ilgisiz diger kararlari SILME.\n"
              "5. Yeni bir kalici karar yoksa mevcut JSON'u degistirmeden aynen dondur.\n"
              "Sadece gecerli JSON dondur.";

    std::vector<ChatMessage> msgs = {
        {"system", "Sen tutarli bir proje bellegi yoneticisisin. Sadece gecerli JSON cikti uret."},
        {"user", prompt.str()}
    };

    GenerateOptions opts;
    opts.max_tokens         = 256;
    opts.temperature        = 0.0f; // Deterministik bellek tazeleme
    opts.grammar_gbnf       = kReconcileGbnf;
    opts.clear_kv_before    = true;
    opts.bypass_active_lora = true; // Bellek tazeleme her zaman saf Base Model uzerinde calisir

    try {
        const auto res = engine_.generate(msgs, opts);
        const json updated = json::parse(res.text);

        std::lock_guard<std::mutex> lock(mem_mtx_);

        const std::string new_root = updated.value("root_context", "");
        if (!new_root.empty()) {
            hot_memory_.root_context = new_root;
        }

        const std::string new_style = updated.value("user_style", "");
        if (!new_style.empty()) {
            hot_memory_.user_profile.style = new_style;
        }

        if (updated.contains("decisions") && updated["decisions"].is_object()) {
            std::map<std::string, std::string> next_decisions;
            for (const auto & [k, v] : updated["decisions"].items()) {
                if (v.is_string()) {
                    next_decisions[k] = v.get<std::string>();
                }
            }

            // Değişen veya çakışıp kaldırılan eski kararları soğuk arşive kaydet
            for (const auto & [old_k, old_v] : hot_memory_.decisions) {
                auto it = next_decisions.find(old_k);
                if (it == next_decisions.end()) {
                    hot_memory_.cold_archive.push_back({old_k, old_v, "<removed>"});
                } else if (it->second != old_v) {
                    hot_memory_.cold_archive.push_back({old_k, old_v, it->second});
                }
            }

            hot_memory_.decisions = std::move(next_decisions);
        }

        store_.save_project(hot_memory_);
    } catch (const std::exception & e) {
        std::fprintf(stderr, "[MiniAI][Memory] Arka plan tazeleme hatasi: %s\n", e.what());
    }
}

} // namespace miniai
