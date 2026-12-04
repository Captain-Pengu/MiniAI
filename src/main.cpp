#include "miniai/config.hpp"
#include "miniai/context_manager.hpp"
#include "miniai/curriculum.hpp"
#include "miniai/inference_engine.hpp"
#include "miniai/lora_manager.hpp"
#include "miniai/memory_store.hpp"
#include "miniai/router.hpp"
#include "miniai/telemetry.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#endif

namespace {

void print_stats(const miniai::GenerateResult & r) {
    const double pp_tps = (r.prompt_ms > 0.0) ? (r.prompt_tokens * 1000.0 / r.prompt_ms) : 0.0;
    const double tg_tps = (r.gen_ms > 0.0) ? (r.generated_tokens * 1000.0 / r.gen_ms) : 0.0;
    std::printf("\n[Istatistik] Prompt: %d tok (%.1f ms, %.1f t/s) | Uretim: %d tok (%.1f ms, %.1f t/s)\n",
                r.prompt_tokens, r.prompt_ms, pp_tps,
                r.generated_tokens, r.gen_ms, tg_tps);
}

void print_modules(const std::map<std::string, miniai::ModuleState> & states) {
    std::printf("--- [LoRA Modul Durum Tablosu] ---\n");
    if (states.empty()) {
        std::printf("  (kayitli kartus yok)\n");
    } else {
        for (const auto & [path, st] : states) {
            std::printf("  %-28s : %-8s (idle: %d)\n",
                        path.c_str(), st.state.c_str(), st.idle_turns);
        }
    }
    std::printf("----------------------------------\n");
}

void print_memory(const miniai::ProjectMemory & mem) {
    std::printf("\n--- [LMDB Proje Bellegi: %s] ---\n", mem.project_id.c_str());
    std::printf("Ana Baglam : %s\n", mem.root_context.empty() ? "(bos)" : mem.root_context.c_str());
    std::printf("Profil     : %s\n", mem.user_profile.style.empty() ? "(bos)" : mem.user_profile.style.c_str());
    std::printf("Kararlar   :\n");
    if (mem.decisions.empty()) {
        std::printf("  (yok)\n");
    } else {
        for (const auto & [k, v] : mem.decisions) {
            std::printf("  - %s: %s\n", k.c_str(), v.c_str());
        }
    }
    if (!mem.cold_archive.empty()) {
        std::printf("Soguk Arsiv (Guncellenen Eski Kararlar):\n");
        for (const auto & a : mem.cold_archive) {
            std::printf("  * %s: '%s' -> '%s'\n", a.key.c_str(), a.old_value.c_str(), a.replaced_by.c_str());
        }
    }
    if (!mem.module_states.empty()) {
        print_modules(mem.module_states);
    }
    std::printf("---------------------------------------\n");
}

std::string to_lower_ascii(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return s;
}

int run_selftest(miniai::IInferenceEngine & engine) {
    std::printf("=== MiniAI Faz 1 Otomatik Dogrulama ===\n\n");

    std::printf("[Test 1] GBNF + temp=0 Katalog Yonlendirici...\n");
    const std::string gbnf =
        "root ::= \"network/switch/cisco_ios\" | \"network/switch/aruba_cx\" | "
        "\"network/router/mikrotik\" | \"software/cpp/cmake\" | \"NONE\"";

    std::vector<miniai::ChatMessage> route_msgs = {
        {"system", "Sen bir katalog yonlendiricisisin. Kullanicinin sorusuna en uygun tek yolu sec ve sadece yolu yaz."},
        {"user",
         "Katalog:\n"
         "- network/switch/cisco_ios: Cisco switch, Catalyst, IOS, VLAN, trunk, STP\n"
         "- network/switch/aruba_cx: Aruba switch\n"
         "- network/router/mikrotik: MikroTik router, RouterOS\n"
         "- software/cpp/cmake: C++ ve CMake derleme\n"
         "- NONE: Hicbiri uygun degilse\n\n"
         "Soru: Catalyst 2960 portunda native VLAN mismatch aliyorum.\n"
         "Secilen yol:"}
    };

    miniai::GenerateOptions route_opts;
    route_opts.max_tokens      = 24;
    route_opts.temperature     = 0.0f;
    route_opts.grammar_gbnf    = gbnf;
    route_opts.clear_kv_before = true;

    const auto route_res = engine.generate(route_msgs, route_opts);
    std::printf("Secilen Yol: %s", route_res.text.c_str());
    print_stats(route_res);

    const bool route_ok = (route_res.text == "network/switch/cisco_ios");
    std::printf("Test 1 Sonuc: %s\n\n", route_ok ? "BASARILI" : "BASARISIZ");

    std::printf("[Test 2] KV-Cache Temizleme & Turkce Teknik Yanit...\n");
    std::vector<miniai::ChatMessage> chat_msgs = {
        {"system", "Kisa, net ve teknik Turkce yanit ver."},
        {"user", "Cisco switchte native VLAN mismatch hatasi kisaca neden olur? 2 cumleyle acikla."}
    };

    miniai::GenerateOptions chat_opts;
    chat_opts.max_tokens      = 128;
    chat_opts.temperature     = 0.2f;
    chat_opts.clear_kv_before = true;
    chat_opts.on_token        = [](const std::string & tok) {
        std::printf("%s", tok.c_str());
        std::fflush(stdout);
    };

    const auto chat_res = engine.generate(chat_msgs, chat_opts);
    print_stats(chat_res);

    return route_ok ? 0 : 1;
}

int run_memory_test(miniai::IInferenceEngine & engine) {
    std::printf("=== MiniAI Faz 2 LMDB & Arka Plan Karar Tazeleme Testi ===\n\n");

    const std::string db_dir  = "C:\\MiniAI\\data\\lmdb_test";
    const std::string proj_id = "faz2_selftest";

    {
        miniai::LmdbMemoryStore store;
        if (!store.open(db_dir)) {
            std::fprintf(stderr, "HATA: LMDB acilamadi.\n");
            return 1;
        }
        store.delete_project(proj_id);

        miniai::ContextManager ctx_mgr(engine, store, proj_id, 4);
        ctx_mgr.load_or_init();

        const std::string u1 =
            "Yeni bir proje yapiyoruz: 4-6 GB VRAM icin hiyerarsik mikro-LoRA yapay zeka motoru. "
            "Programlama dili olarak Python kullanalim. Temkinli ve adim adim ilerleyelim.";
        std::printf("[Tur 1] Kullanici: %s\n", u1.c_str());

        miniai::GenerateOptions opts;
        opts.max_tokens      = 96;
        opts.temperature     = 0.2f;
        opts.clear_kv_before = true;

        const auto r1 = engine.generate(ctx_mgr.build_prompt_messages(u1), opts);
        std::printf("[Tur 1] Asistan  : %s\n", r1.text.c_str());
        ctx_mgr.record_turn_and_reconcile_async(u1, r1.text);
        ctx_mgr.wait_for_background();
        print_memory(ctx_mgr.snapshot());

        const std::string u2 =
            "Vazgectim, diller arasi kopru sevmiyorum. Tek dil olarak C++20 kullanalim, Python iptal.";
        std::printf("[Tur 2] Kullanici: %s\n", u2.c_str());

        const auto r2 = engine.generate(ctx_mgr.build_prompt_messages(u2), opts);
        std::printf("[Tur 2] Asistan  : %s\n", r2.text.c_str());
        ctx_mgr.record_turn_and_reconcile_async(u2, r2.text);
        ctx_mgr.wait_for_background();
    }

    miniai::LmdbMemoryStore verify_store;
    if (!verify_store.open(db_dir)) {
        std::fprintf(stderr, "HATA: LMDB dogrulama icin tekrar acilamadi.\n");
        return 1;
    }

    const auto persisted = verify_store.load_project(proj_id);
    if (!persisted.has_value()) {
        std::fprintf(stderr, "HATA: Proje LMDB'den okunamadi.\n");
        return 1;
    }

    print_memory(*persisted);

    bool has_cpp    = false;
    bool has_python = false;
    for (const auto & [k, v] : persisted->decisions) {
        const std::string lv = to_lower_ascii(v);
        if (lv.find("c++") != std::string::npos) has_cpp = true;
        if (lv.find("python") != std::string::npos) has_python = true;
    }

    const bool ok = !persisted->root_context.empty() && has_cpp && !has_python;
    std::printf("Faz 2 Bellek & Cakisma Tazeleme Sonucu: %s\n", ok ? "BASARILI" : "BASARISIZ");
    return ok ? 0 : 1;
}

int run_router_test(miniai::IInferenceEngine & engine) {
    std::printf("=== MiniAI Faz 3 Hiyerarsik Router & 3-Mesaj LoRA Uyku Testi ===\n\n");

    const std::string loras_dir = "C:\\MiniAI\\loras";
    const std::string db_dir    = "C:\\MiniAI\\data\\lmdb_test";
    const std::string proj_id   = "faz3_selftest";

    miniai::LoraManager lora_mgr(engine, 3);
    const size_t found = lora_mgr.scan_directory(loras_dir);
    std::printf("Taranan kartus sayisi: %zu\n", found);
    if (found < 4) {
        std::fprintf(stderr, "HATA: En az 4 ornek kartus bekleniyordu.\n");
        return 1;
    }

    miniai::CatalogRouter router(engine, 8);
    miniai::LmdbMemoryStore store;
    if (!store.open(db_dir)) {
        std::fprintf(stderr, "HATA: LMDB acilamadi.\n");
        return 1;
    }
    store.delete_project(proj_id);

    miniai::ContextManager ctx_mgr(engine, store, proj_id, 4);
    ctx_mgr.load_or_init();

    struct Step {
        const char * label;
        const char * query;
        const char * expected_path;
        bool         expect_switched;
    };

    const std::vector<Step> steps = {
        {"Tur 1 (Cisco)",          "Catalyst 2960 portunda native VLAN mismatch aliyorum.",           "network/switch/cisco_ios", true},
        {"Tur 2 (Sticky Cisco)",   "Peki bu ayari kalici olarak nasil kaydederim?",                    "network/switch/cisco_ios", false},
        {"Tur 3 (MikroTik gecis)", "MikroTik RouterOS uzerinde NAT masquerade kurali nasil yazilir?",  "network/router/mikrotik",  true},
        {"Tur 4 (Sticky MikroTik)","Peki firewallda disaridan Winbox portunu nasil kapatirim?",        "network/router/mikrotik",  false},
        {"Tur 5 (CMake + Uyku)",   "CMakeLists.txt icinde C++20 sadece tek hedefe nasil verilir?",     "software/cpp/cmake",       true},
    };

    bool all_ok = true;
    for (const auto & st : steps) {
        const auto dec = router.route(st.query, lora_mgr.catalog(), lora_mgr.active_path());
        const auto sw  = lora_mgr.activate(dec.selected_path);
        lora_mgr.on_turn_completed();
        ctx_mgr.sync_module_states(lora_mgr.module_states());

        const bool path_ok = (dec.selected_path == st.expected_path);
        const bool sw_ok   = (sw.switched == st.expect_switched);
        if (!path_ok || !sw_ok) {
            all_ok = false;
        }

        std::printf("[%s] Yol: %-26s (beklenen: %-26s) | Gecis: %s | %.1f ms | %s\n",
                    st.label,
                    dec.selected_path.c_str(),
                    st.expected_path,
                    sw.switched ? "EVET (KV sifirlandi)" : "HAYIR (Sticky)",
                    dec.route_ms,
                    (path_ok && sw_ok) ? "OK" : "HATA");
    }

    // LMDB'den durum tablosunu okuyup 3-mesaj uyku kuralini dogrula
    const auto persisted = store.load_project(proj_id);
    if (!persisted.has_value()) {
        std::fprintf(stderr, "HATA: Faz 3 LMDB durumu okunamadi.\n");
        return 1;
    }
    print_modules(persisted->module_states);

    auto it_cisco = persisted->module_states.find("network/switch/cisco_ios");
    auto it_mt    = persisted->module_states.find("network/router/mikrotik");
    auto it_cmake = persisted->module_states.find("software/cpp/cmake");

    const bool sleep_ok =
        (it_cisco != persisted->module_states.end() && it_cisco->second.state == "SLEEPING" && it_cisco->second.idle_turns == 3) &&
        (it_mt    != persisted->module_states.end() && it_mt->second.state    == "STANDBY"  && it_mt->second.idle_turns    == 1) &&
        (it_cmake != persisted->module_states.end() && it_cmake->second.state == "ACTIVE"   && it_cmake->second.idle_turns == 0);

    const bool final_ok = all_ok && sleep_ok;
    std::printf("3-Mesaj Uyku Kurali (Cisco=SLEEPING, MikroTik=STANDBY, CMake=ACTIVE): %s\n",
                sleep_ok ? "BASARILI" : "BASARISIZ");
    std::printf("Faz 3 Genel Sonuc: %s\n", final_ok ? "BASARILI" : "BASARISIZ");
    return final_ok ? 0 : 1;
}

int run_lora_test(miniai::IInferenceEngine & engine) {
    std::printf("=== MiniAI Faz 4 Gercek Mikro-LoRA Kartus Testi (Base vs cisco_ios) ===\n\n");

    miniai::LoraManager lora_mgr(engine, 3);
    lora_mgr.scan_directory("C:\\MiniAI\\loras");
    miniai::CatalogRouter router(engine, 8);

    const std::string q =
        "Cisco Catalyst switchte Gi0/10 portunda native VLAN'i 50 yapip trunk olarak nasil ayarlarim?";

    std::vector<miniai::ChatMessage> msgs = {
        {"system", "Sen Cisco IOS switch uzmanisin. Net komutlar ve dogrulama komutu ver."},
        {"user", q}
    };

    miniai::GenerateOptions opts;
    opts.max_tokens      = 128;
    opts.temperature     = 0.0f;
    opts.clear_kv_before = true;

    // 1. Base model (LoRA yok)
    std::printf("[1] BASE MODEL (LoRA YOK):\n");
    const auto base_res = engine.generate(msgs, opts);
    std::printf("%s\n", base_res.text.c_str());
    print_stats(base_res);

    // 2. Router secimi + gercek adapter.gguf takma
    const auto dec = router.route(q, lora_mgr.catalog(), lora_mgr.active_path());
    const auto sw  = lora_mgr.activate(dec.selected_path);
    std::printf("\n[2] ROUTER -> %s | Gercek Agirlik Takildi: %s\n",
                dec.selected_path.c_str(), sw.weights_attached ? "EVET" : "HAYIR");

    const auto lora_res = engine.generate(msgs, opts);
    std::printf("%s\n", lora_res.text.c_str());
    print_stats(lora_res);

    // 3. Kartusu cikar (NONE) + KV-Cache temizle
    const auto sw_off = lora_mgr.activate("NONE");
    std::printf("\n[3] KARTUS CIKARILDI (NONE) | Gecis: %s\n", sw_off.switched ? "EVET" : "HAYIR");

    const bool has_cisco_sig = (lora_res.text.find("[CISCO-IOS]") != std::string::npos);
    const bool ok = (dec.selected_path == "network/switch/cisco_ios") && sw.weights_attached && has_cisco_sig;
    std::printf("\nFaz 4 Gercek Kartus Dogrulama Sonucu: %s\n", ok ? "BASARILI" : "BASARISIZ");
    return ok ? 0 : 1;
}

int run_full_test(miniai::IInferenceEngine & engine) {
    std::printf("=== MiniAI 12-Turluk Uctan Uca Stres & Kabul Testi ===\n\n");

    const std::string db_dir  = "C:\\MiniAI\\data\\lmdb_full_test";
    const std::string proj_id = "full_12_test";

    miniai::LmdbMemoryStore store;
    if (!store.open(db_dir)) {
        std::fprintf(stderr, "HATA: LMDB acilamadi.\n");
        return 1;
    }
    store.delete_project(proj_id);

    miniai::ContextManager ctx_mgr(engine, store, proj_id, 4);
    ctx_mgr.load_or_init();

    miniai::LoraManager lora_mgr(engine, 3);
    const size_t n_loras = lora_mgr.scan_directory("C:\\MiniAI\\loras");
    miniai::CatalogRouter router(engine, 8);
    std::printf("Yuklu kartus sayisi: %zu\n\n", n_loras);

    struct TurnCase {
        int          id;
        const char * name;
        const char * prompt;
        const char * expected_route; // boşsa route kontrolü esnek
        const char * expected_sig;   // boşsa imza kontrolü yok
    };

    const std::vector<TurnCase> turns = {
        {1,  "Cisco + Proje Baslangic",
             "Yeni bir kampus agi projesi yapiyoruz, kenar switchler Cisco Catalyst, omurga router MikroTik olsun. Catalyst 2960'ta Gi0/7 portunu VLAN 30 access yapip PortFast nasil acarim?",
             "network/switch/cisco_ios", "[CISCO"},
        {2,  "Cisco Sticky Devam",
             "Peki bu portta BPDU Guard da aktif olsun, hangi komutu eklemeliyim?",
             "network/switch/cisco_ios", "[CISCO"},
        {3,  "Aruba CX Gecis",
             "Diger blokta HPE Aruba CX switch var, 1/1/8 portunu trunk yapip native VLAN 1, izinli VLAN 10 ve 30 nasil ayarlarim?",
             "network/switch/aruba_cx", "[ARUBA"},
        {4,  "Aruba CX Sticky",
             "Aruba CX switchte bu ayarlari kalici nasil kaydederim?",
             "network/switch/aruba_cx", "[ARUBA"},
        {5,  "MikroTik Gecis (Cisco Uyur)",
             "Simdi MikroTik RouterOS uzerinde ether1 WAN cikisi icin NAT masquerade kuralini yaz.",
             "network/router/mikrotik", "[MIKROTIK"},
        {6,  "MikroTik Sticky + Karar Degisimi",
             "Vazgectim, kenar switchlerde Cisco iptal, tamamen Aruba CX kullanalim. MikroTik'te disaridan ether1 uzerinden Winbox portunu nasil engellerim?",
             "", "winbox"},
        {7,  "CMake Gecis (Aruba Uyur)",
             "Bu agi izleyecek yerel bir C++20 araci yaziyoruz; CMakeLists.txt icinde C++20 sadece monitor_app hedefine nasil verilir?",
             "software/cpp/cmake", "[CPP-CMAKE]"},
        {8,  "CMake Sticky",
             "CMake'de statik bir kutuphaneyi monitor_app hedefine nasil baglarim?",
             "software/cpp/cmake", "[CPP-CMAKE]"},
        {9,  "Genel Sohbet NONE (MikroTik Uyur)",
             "Bugun hava cok guzel, bana kisaca verimli calismak icin 2 kisa tavsiye ver.",
             "NONE", ""},
        {10, "Cisco Uykudan Uyanis",
             "Eski bir Cisco Catalyst 2960'a bakmam gerekti; Gi0/12 portundaki MAC adreslerini nasil gorurum?",
             "network/switch/cisco_ios", "[CISCO"},
        {11, "Aruba Uykudan Uyanis (CMake Uyur)",
             "Aruba AOS-CX switchte 1/1/24 portuna UPLINK-CORE aciklamasi nasil eklenir?",
             "network/switch/aruba_cx", "[ARUBA"},
        {12, "LMDB Hafiza Hatirlama (NONE)",
             "Kisa hatirlatma: Su anki projemizde kenar switch olarak hangi markaya karar verdik?",
             "NONE", "aruba"},
    };

    int route_pass = 0;
    int route_total = 0;
    int sig_pass = 0;
    int sig_total = 0;
    double total_gen_tps = 0.0;

    for (const auto & tc : turns) {
        const auto dec = router.route(tc.prompt, lora_mgr.catalog(), lora_mgr.active_path());
        const auto sw  = lora_mgr.activate(dec.selected_path);

        const auto msgs = ctx_mgr.build_prompt_messages(tc.prompt);
        miniai::GenerateOptions opts;
        opts.max_tokens      = 120;
        opts.temperature     = 0.1f;
        opts.clear_kv_before = true;

        const auto res = engine.generate(msgs, opts);
        const double tps = (res.gen_ms > 0.0) ? (res.generated_tokens * 1000.0 / res.gen_ms) : 0.0;
        total_gen_tps += tps;

        lora_mgr.on_turn_completed();
        ctx_mgr.sync_module_states(lora_mgr.module_states());
        ctx_mgr.record_turn_and_reconcile_async(tc.prompt, res.text);
        ctx_mgr.wait_for_background();

        bool r_ok = true;
        if (tc.expected_route[0] != '\0') {
            route_total++;
            r_ok = (dec.selected_path == tc.expected_route);
            if (r_ok) route_pass++;
        }

        bool s_ok = true;
        if (tc.expected_sig[0] != '\0') {
            sig_total++;
            const std::string lower_out = to_lower_ascii(res.text);
            const std::string lower_sig = to_lower_ascii(tc.expected_sig);
            s_ok = (lower_out.find(lower_sig) != std::string::npos);
            if (s_ok) sig_pass++;
        }

        // Kisa 1 satirlik onizleme
        std::string preview = res.text;
        for (char & ch : preview) {
            if (ch == '\n' || ch == '\r') ch = ' ';
        }
        if (preview.size() > 95) preview = preview.substr(0, 95) + "...";

        std::printf("[Tur %2d | %-32s] Route: %-24s (%s) | GGUF:%s | %s | %.0f ms | %.1f t/s | Sig:%s\n",
                    tc.id, tc.name,
                    dec.selected_path.c_str(), r_ok ? "OK" : "FAIL",
                    sw.weights_attached ? "EVET" : "BASE",
                    sw.switched ? "GECIS " : "STICKY",
                    dec.route_ms, tps,
                    s_ok ? "OK" : "FAIL");
        std::printf("   -> %s\n", preview.c_str());
    }

    const auto final_mem = ctx_mgr.snapshot();
    print_memory(final_mem);

    std::printf("\n=== 12-TUR TEST OZETI ===\n");
    std::printf("Router Dogrulugu     : %d / %d\n", route_pass, route_total);
    std::printf("Kartus/Hafiza Imzasi : %d / %d\n", sig_pass, sig_total);
    std::printf("Ortalama Uretim Hizi : %.1f t/s\n", total_gen_tps / static_cast<double>(turns.size()));
    std::printf("Soguk Arsiv Kaydi    : %zu\n", final_mem.cold_archive.size());
    return (route_pass == route_total && sig_pass == sig_total) ? 0 : 1;
}

} // namespace

int main(int argc, char ** argv) {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
#endif

    std::string config_path = "C:\\MiniAI\\config.json";
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--config" && i + 1 < argc) {
            config_path = argv[++i];
        }
    }

    miniai::AppConfig app_cfg = miniai::AppConfig::load_or_create(config_path);

    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--stats") {
            const auto summary = miniai::JsonlTelemetryLogger::summarize(app_cfg.telemetry_path);
            std::printf("%s", miniai::JsonlTelemetryLogger::format_summary(summary).c_str());
            return 0;
        }
    }

    miniai::EngineConfig cfg;
    cfg.model_path       = app_cfg.model_path;
    cfg.n_ctx            = app_cfg.n_ctx;
    cfg.n_batch          = app_cfg.n_batch;
    cfg.n_gpu_layers     = app_cfg.n_gpu_layers;
    std::string proj_id  = app_cfg.default_project_id;
    bool selftest        = false;
    bool test_memory     = false;
    bool test_router     = false;
    bool test_lora       = false;
    bool test_full       = false;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "-m" && i + 1 < argc) {
            cfg.model_path = argv[++i];
        } else if (arg == "--project" && i + 1 < argc) {
            proj_id = argv[++i];
        } else if (arg == "--config" && i + 1 < argc) {
            ++i;
        } else if (arg == "--selftest") {
            selftest = true;
        } else if (arg == "--test-memory") {
            test_memory = true;
        } else if (arg == "--test-router") {
            test_router = true;
        } else if (arg == "--test-lora") {
            test_lora = true;
        } else if (arg == "--test-full") {
            test_full = true;
        } else if (arg == "--verbose") {
            cfg.verbose = true;
        }
    }

    miniai::LlamaEngine engine;
    std::printf("MiniAI yukleniyor: %s\n", cfg.model_path.c_str());
    if (!engine.load(cfg)) {
        return 1;
    }

    if (selftest)    return run_selftest(engine);
    if (test_memory) return run_memory_test(engine);
    if (test_router) return run_router_test(engine);
    if (test_lora)   return run_lora_test(engine);
    if (test_full)   return run_full_test(engine);

    // Canli tam entegre CLI sohbet modu (Router + LoRA Yasam Dongusu + LMDB Bellek)
    miniai::LmdbMemoryStore store;
    if (!store.open(app_cfg.db_dir)) {
        std::fprintf(stderr, "HATA: LMDB bellek deposu acilamadi.\n");
        return 1;
    }

    miniai::ContextManager ctx_mgr(engine, store, proj_id, app_cfg.max_recent_turns, app_cfg.system_prompt);
    ctx_mgr.load_or_init();

    miniai::LoraManager lora_mgr(engine, app_cfg.sleep_ttl_turns);
    const size_t n_loras = lora_mgr.scan_directory(app_cfg.loras_dir);
    miniai::CatalogRouter router(engine, app_cfg.router_max_candidates);

    miniai::JsonCurriculumProvider curriculum;
    const bool has_curr = curriculum.load(app_cfg.curriculum_path);

    std::printf("MiniAI hazir! (Proje: %s | Kartuslar: %zu | Mufredat: %s | Komutlar: /memory, /modules, exit)\n",
                proj_id.c_str(), n_loras, has_curr ? "2026 MEB" : "yok");

    std::string line;
    while (true) {
        std::printf("\n> ");
        if (!std::getline(std::cin, line) || line.empty() || line == "exit") {
            break;
        }

        if (line == "/memory") {
            ctx_mgr.wait_for_background();
            print_memory(ctx_mgr.snapshot());
            continue;
        }
        if (line == "/modules") {
            print_modules(lora_mgr.module_states());
            continue;
        }

        // 1. Hiyerarsik Katalog Yonlendirme & Tekil LoRA Yasam Dongusu
        const auto dec = router.route(line, lora_mgr.catalog(), lora_mgr.active_path());
        const auto sw  = lora_mgr.activate(dec.selected_path);
        std::printf("[Router: %s | %.0f ms | %s]\n",
                    dec.selected_path.c_str(),
                    dec.route_ms,
                    sw.switched ? "LoRA degisti" : "Sticky");

        // 1.5 Dinamik Mufredat + Aktif Kartus Ipucu (0 VRAM)
        std::string extra_ctx;
        if (const auto hint = lora_mgr.active_system_hint(); !hint.empty()) {
            extra_ctx += "[AKTIF KARTUS TALIMATI]\n" + hint + "\n";
        }
        if (auto cm = curriculum.match_query(line); cm.has_value()) {
            if (!extra_ctx.empty()) extra_ctx += "\n";
            extra_ctx += curriculum.format_context_block(*cm);
            std::printf("[Mufredat: %d. Sinif | %s | %s]\n",
                        cm->grade,
                        cm->subject_name.empty() ? "Genel" : cm->subject_name.c_str(),
                        cm->program.c_str());
        }

        // 2. Sicak Baglam ile Yanit Uretimi
        miniai::GenerateOptions opts;
        opts.max_tokens      = app_cfg.max_tokens;
        opts.temperature     = app_cfg.temperature;
        opts.clear_kv_before = true;
        opts.on_token        = [](const std::string & tok) {
            std::printf("%s", tok.c_str());
            std::fflush(stdout);
        };

        const auto msgs = ctx_mgr.build_prompt_messages(line, extra_ctx);
        const auto res  = engine.generate(msgs, opts);
        print_stats(res);

        // 3. 3-Mesaj Uyku Sayaci + LMDB Senkron + Arka Plan Karar Tazeleme
        lora_mgr.on_turn_completed();
        ctx_mgr.sync_module_states(lora_mgr.module_states());
        ctx_mgr.record_turn_and_reconcile_async(line, res.text);
    }

    ctx_mgr.wait_for_background();
    return 0;
}
