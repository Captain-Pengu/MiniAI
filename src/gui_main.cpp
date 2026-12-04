#include "miniai/config.hpp"
#include "miniai/context_manager.hpp"
#include "miniai/curriculum.hpp"
#include "miniai/inference_engine.hpp"
#include "miniai/lora_manager.hpp"
#include "miniai/memory_store.hpp"
#include "miniai/router.hpp"
#include "miniai/telemetry.hpp"

#include "imgui.h"
#include "imgui_impl_dx11.h"
#include "imgui_impl_win32.h"
#include "nlohmann/json.hpp"

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <d3d11.h>
#include <tchar.h>
#include <windows.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

extern IMGUI_IMPL_API LRESULT ImGui_ImplWin32_WndProcHandler(HWND hWnd, UINT msg, WPARAM wParam, LPARAM lParam);

namespace {

// DirectX 11 global kaynakları
ID3D11Device *           g_pd3dDevice           = nullptr;
ID3D11DeviceContext *    g_pd3dDeviceContext    = nullptr;
IDXGISwapChain *         g_pSwapChain           = nullptr;
ID3D11RenderTargetView * g_mainRenderTargetView = nullptr;
UINT                     g_ResizeWidth          = 0;
UINT                     g_ResizeHeight         = 0;

ImFont *                 g_font_regular         = nullptr;
ImFont *                 g_font_bold            = nullptr;
ImFont *                 g_font_mono            = nullptr;
float                    g_dpi_scale            = 1.0f;

void CreateRenderTarget() {
    ID3D11Texture2D * pBackBuffer = nullptr;
    g_pSwapChain->GetBuffer(0, IID_PPV_ARGS(&pBackBuffer));
    if (pBackBuffer) {
        g_pd3dDevice->CreateRenderTargetView(pBackBuffer, nullptr, &g_mainRenderTargetView);
        pBackBuffer->Release();
    }
}

void CleanupRenderTarget() {
    if (g_mainRenderTargetView) {
        g_mainRenderTargetView->Release();
        g_mainRenderTargetView = nullptr;
    }
}

bool CreateDeviceD3D(HWND hWnd) {
    DXGI_SWAP_CHAIN_DESC sd{};
    sd.BufferCount                        = 2;
    sd.BufferDesc.Width                   = 0;
    sd.BufferDesc.Height                  = 0;
    sd.BufferDesc.Format                  = DXGI_FORMAT_R8G8B8A8_UNORM;
    sd.BufferDesc.RefreshRate.Numerator   = 60;
    sd.BufferDesc.RefreshRate.Denominator = 1;
    sd.Flags                              = DXGI_SWAP_CHAIN_FLAG_ALLOW_MODE_SWITCH;
    sd.BufferUsage                        = DXGI_USAGE_RENDER_TARGET_OUTPUT;
    sd.OutputWindow                       = hWnd;
    sd.SampleDesc.Count                   = 1;
    sd.SampleDesc.Quality                 = 0;
    sd.Windowed                           = TRUE;
    sd.SwapEffect                         = DXGI_SWAP_EFFECT_DISCARD;

    D3D_FEATURE_LEVEL featureLevel;
    const D3D_FEATURE_LEVEL featureLevelArray[2] = {D3D_FEATURE_LEVEL_11_0, D3D_FEATURE_LEVEL_10_0};
    HRESULT res = D3D11CreateDeviceAndSwapChain(
        nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr, 0,
        featureLevelArray, 2, D3D11_SDK_VERSION,
        &sd, &g_pSwapChain, &g_pd3dDevice, &featureLevel, &g_pd3dDeviceContext);
    if (res == DXGI_ERROR_UNSUPPORTED) {
        res = D3D11CreateDeviceAndSwapChain(
            nullptr, D3D_DRIVER_TYPE_WARP, nullptr, 0,
            featureLevelArray, 2, D3D11_SDK_VERSION,
            &sd, &g_pSwapChain, &g_pd3dDevice, &featureLevel, &g_pd3dDeviceContext);
    }
    if (res != S_OK) {
        return false;
    }
    CreateRenderTarget();
    return true;
}

void CleanupDeviceD3D() {
    CleanupRenderTarget();
    if (g_pSwapChain)        { g_pSwapChain->Release();        g_pSwapChain = nullptr; }
    if (g_pd3dDeviceContext) { g_pd3dDeviceContext->Release(); g_pd3dDeviceContext = nullptr; }
    if (g_pd3dDevice)        { g_pd3dDevice->Release();        g_pd3dDevice = nullptr; }
}

LRESULT WINAPI WndProc(HWND hWnd, UINT msg, WPARAM wParam, LPARAM lParam) {
    if (ImGui_ImplWin32_WndProcHandler(hWnd, msg, wParam, lParam)) {
        return true;
    }
    switch (msg) {
        case WM_SIZE:
            if (wParam == SIZE_MINIMIZED) return 0;
            g_ResizeWidth  = static_cast<UINT>(LOWORD(lParam));
            g_ResizeHeight = static_cast<UINT>(HIWORD(lParam));
            return 0;
        case WM_SYSCOMMAND:
            if ((wParam & 0xfff0) == SC_KEYMENU) return 0;
            break;
        case WM_DESTROY:
            PostQuitMessage(0);
            return 0;
    }
    return DefWindowProcW(hWnd, msg, wParam, lParam);
}

struct UiMessage {
    bool        is_user = false;
    std::string text;
    std::string meta; // ör. "network/switch/cisco_ios | GGUF | 86.5 t/s"
};

bool TryParseDiagramJson(const std::string & raw, bool allow_repair, nlohmann::json & out);

struct AppState {
    miniai::AppConfig                        config;
    miniai::LlamaEngine                      engine;
    miniai::LmdbMemoryStore                  store;
    std::unique_ptr<miniai::ContextManager>  ctx_mgr;
    std::unique_ptr<miniai::LoraManager>     lora_mgr;
    std::unique_ptr<miniai::CatalogRouter>   router;
    miniai::JsonCurriculumProvider           curriculum;
    miniai::JsonlTelemetryLogger             telemetry;

    std::atomic<bool> ready{false};
    std::atomic<bool> busy{false};
    std::atomic<bool> scroll_to_bottom{false};

    std::mutex                             ui_mtx;
    std::string                            status_text = "Model yukleniyor...";
    std::vector<UiMessage>                 chat_log;
    std::vector<miniai::LoraManifest>      catalog_cache;
    std::map<std::string, miniai::ModuleState> states_cache;
    miniai::ProjectMemory                  memory_cache;

    std::thread worker;

    void join_worker() {
        if (worker.joinable()) {
            worker.join();
        }
    }

    ~AppState() {
        join_worker();
        if (ctx_mgr) {
            ctx_mgr->wait_for_background();
        }
    }

    void refresh_caches_locked() {
        if (lora_mgr) {
            catalog_cache = lora_mgr->catalog();
            states_cache  = lora_mgr->module_states();
        }
        if (ctx_mgr) {
            memory_cache = ctx_mgr->snapshot();
        }
    }

    void start_init_async() {
        busy = true;
        worker = std::thread([this]() {
            config = miniai::AppConfig::load_or_create();
            telemetry.configure(config.telemetry_path, config.telemetry_enabled);

            miniai::EngineConfig cfg;
            cfg.model_path   = config.model_path;
            cfg.n_ctx        = config.n_ctx;
            cfg.n_batch      = config.n_batch;
            cfg.n_gpu_layers = config.n_gpu_layers;

            if (!engine.load(cfg)) {
                telemetry.log_error("gui", "init_model", "Model yuklenemedi: " + config.model_path);
                std::lock_guard<std::mutex> lk(ui_mtx);
                status_text = "HATA: Model yuklenemedi (" + config.model_path + ")";
                busy = false;
                return;
            }

            if (!store.open(config.db_dir)) {
                telemetry.log_error("gui", "init_lmdb", "LMDB acilamadi: " + config.db_dir);
                std::lock_guard<std::mutex> lk(ui_mtx);
                status_text = "HATA: LMDB acilamadi (" + config.db_dir + ")";
                busy = false;
                return;
            }

            ctx_mgr  = std::make_unique<miniai::ContextManager>(
                engine, store, config.default_project_id, config.max_recent_turns, config.system_prompt);
            // Program her acildiginda temiz oturumla basla
            ctx_mgr->reset();
            lora_mgr = std::make_unique<miniai::LoraManager>(engine, config.sleep_ttl_turns);
            lora_mgr->scan_directory(config.loras_dir);
            router   = std::make_unique<miniai::CatalogRouter>(engine, config.router_max_candidates);
            curriculum.load(config.curriculum_path);

            {
                std::lock_guard<std::mutex> lk(ui_mtx);
                refresh_caches_locked();
                status_text = "Hazir (CUDA • Dinamik Katalog)";
            }
            ready = true;
            busy  = false;
        });
    }

    void send_message_async(std::string user_text) {
        if (!ready || busy || user_text.empty()) {
            return;
        }
        join_worker();
        busy = true;

        size_t assistant_idx = 0;
        {
            std::lock_guard<std::mutex> lk(ui_mtx);
            chat_log.push_back({true, user_text, ""});
            chat_log.push_back({false, "", "Yonlendiriliyor..."});
            assistant_idx    = chat_log.size() - 1;
            status_text      = "Router karar veriyor...";
            scroll_to_bottom = true;
        }

        worker = std::thread([this, user_text = std::move(user_text), assistant_idx]() {
            using Clock = std::chrono::steady_clock;
            auto ms_since = [](Clock::time_point t0) {
                return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            };
            const auto t_turn_start = Clock::now();
            miniai::TurnMetric tm;
            tm.app = "gui";

            try {
                // 1. Hiyerarsik Katalog Router + Tekil LoRA aktivasyonu
                const auto t_r0 = Clock::now();
                const auto dec  = router->route(user_text, lora_mgr->catalog(), lora_mgr->active_path());
                tm.router_ms    = ms_since(t_r0);

                const auto t_l0 = Clock::now();
                const auto sw   = lora_mgr->activate(dec.selected_path);
                tm.lora_switch_ms   = ms_since(t_l0);
                tm.route_path       = dec.selected_path;
                tm.switched         = sw.switched;
                tm.weights_attached = sw.weights_attached;

                std::string route_badge = dec.selected_path;
                route_badge += sw.weights_attached ? " [GGUF]" : " [Base]";
                route_badge += sw.switched ? " • Gecis" : " • Sticky";

                {
                    std::lock_guard<std::mutex> lk(ui_mtx);
                    chat_log[assistant_idx].meta = route_badge;
                    status_text = "Yanit uretiliyor (" + dec.selected_path + ")...";
                    refresh_caches_locked();
                }

                // 1.5 Dinamik Mufredat + Aktif Kartus Ipucu (0 VRAM)
                std::string extra_ctx;
                if (const auto hint = lora_mgr->active_system_hint(); !hint.empty()) {
                    extra_ctx += "[AKTIF KARTUS TALIMATI]\n" + hint + "\n";
                }
                if (auto cm = curriculum.match_query(user_text); cm.has_value()) {
                    if (!extra_ctx.empty()) extra_ctx += "\n";
                    extra_ctx += curriculum.format_context_block(*cm);
                    std::string ctag = std::to_string(cm->grade) + ".Sinif";
                    if (!cm->subject_name.empty()) {
                        ctag += " " + cm->subject_name;
                    }
                    tm.curriculum = ctag;
                    route_badge += " • " + ctag;
                }

                // 2. Sicak Baglam ile Canli Streaming Yanit
                const auto msgs = ctx_mgr->build_prompt_messages(user_text, extra_ctx);

                miniai::GenerateOptions opts;
                opts.max_tokens      = config.max_tokens;
                opts.temperature     = config.temperature;
                opts.clear_kv_before = true;
                opts.on_token        = [this, assistant_idx](const std::string & tok) {
                    std::lock_guard<std::mutex> lk(ui_mtx);
                    chat_log[assistant_idx].text += tok;
                    scroll_to_bottom = true;
                };

                const auto res = engine.generate(msgs, opts);
                const double tps = (res.gen_ms > 0.0) ? (res.generated_tokens * 1000.0 / res.gen_ms) : 0.0;

                tm.prefill_ms       = res.prompt_ms;
                tm.gen_ms           = res.gen_ms;
                tm.prompt_tokens    = res.prompt_tokens;
                tm.generated_tokens = res.generated_tokens;
                tm.gen_tps          = tps;

                // Diyagram blogu varsa JSON gecerliligini telemetriye isle
                const size_t diag_pos = res.text.find("```diagram");
                if (diag_pos != std::string::npos) {
                    tm.has_diagram = true;
                    const size_t nl    = res.text.find('\n', diag_pos);
                    const size_t close = (nl == std::string::npos) ? std::string::npos : res.text.find("```", nl + 1);
                    if (nl != std::string::npos) {
                        const std::string body = (close == std::string::npos)
                            ? res.text.substr(nl + 1)
                            : res.text.substr(nl + 1, close - (nl + 1));
                        nlohmann::json parsed;
                        tm.diagram_ok = TryParseDiagramJson(body, true, parsed);
                    }
                }

                char speed_buf[64];
                std::snprintf(speed_buf, sizeof(speed_buf), " • %.1f t/s", tps);

                {
                    std::lock_guard<std::mutex> lk(ui_mtx);
                    chat_log[assistant_idx].meta = route_badge + speed_buf;
                    status_text = "Bellek tazeleniyor (LMDB)...";
                }

                // 3. 3-Mesaj Uyku Sayaci + LMDB Durum + Gercek Asenkron Arka Plan Karar Tazeleme (UI beklemez!)
                const auto t_rec0 = Clock::now();
                lora_mgr->on_turn_completed();
                ctx_mgr->sync_module_states(lora_mgr->module_states());
                ctx_mgr->record_turn_and_reconcile_async(user_text, res.text);
                tm.reconcile_ms = ms_since(t_rec0);
                tm.total_ms     = ms_since(t_turn_start);
                telemetry.log_turn(tm);

                {
                    std::lock_guard<std::mutex> lk(ui_mtx);
                    refresh_caches_locked();
                    status_text = "Hazir (CUDA • Dinamik Katalog)";
                }
            } catch (const std::exception & e) {
                tm.error    = e.what();
                tm.total_ms = ms_since(t_turn_start);
                telemetry.log_turn(tm);
                std::lock_guard<std::mutex> lk(ui_mtx);
                chat_log[assistant_idx].text = std::string("[Hata] ") + e.what();
                status_text = "Hata olustu";
            }
            busy = false;
        });
    }
};

void ApplyModernDarkStyle() {
    ImGui::StyleColorsDark();
    ImGuiStyle & style = ImGui::GetStyle();
    style.WindowRounding    = 6.0f;
    style.ChildRounding     = 8.0f;
    style.FrameRounding     = 6.0f;
    style.GrabRounding      = 6.0f;
    style.ScrollbarRounding = 6.0f;
    style.WindowPadding     = ImVec2(12.0f, 12.0f);
    style.ItemSpacing       = ImVec2(8.0f, 8.0f);

    auto & c = style.Colors;
    c[ImGuiCol_WindowBg]        = ImVec4(0.08f, 0.09f, 0.11f, 1.00f);
    c[ImGuiCol_ChildBg]         = ImVec4(0.11f, 0.12f, 0.15f, 1.00f);
    c[ImGuiCol_FrameBg]         = ImVec4(0.15f, 0.17f, 0.21f, 1.00f);
    c[ImGuiCol_FrameBgHovered]  = ImVec4(0.20f, 0.23f, 0.28f, 1.00f);
    c[ImGuiCol_Button]          = ImVec4(0.20f, 0.45f, 0.85f, 1.00f);
    c[ImGuiCol_ButtonHovered]   = ImVec4(0.26f, 0.53f, 0.95f, 1.00f);
    c[ImGuiCol_ButtonActive]    = ImVec4(0.16f, 0.38f, 0.75f, 1.00f);
    c[ImGuiCol_Border]          = ImVec4(0.20f, 0.22f, 0.27f, 1.00f);
    c[ImGuiCol_Separator]       = ImVec4(0.20f, 0.22f, 0.27f, 1.00f);
}

// İç içe süslü parantezleri ({...}) dengeli olarak çıkarır
bool ExtractBalancedBraces(const std::string & s, size_t open_pos, std::string & inner, size_t & next_pos) {
    if (open_pos >= s.size() || s[open_pos] != '{') return false;
    int depth = 0;
    for (size_t i = open_pos; i < s.size(); ++i) {
        if (s[i] == '{') {
            ++depth;
        } else if (s[i] == '}') {
            --depth;
            if (depth == 0) {
                inner    = s.substr(open_pos + 1, i - (open_pos + 1));
                next_pos = i + 1;
                return true;
            }
        }
    }
    return false;
}

bool TryToUnicodeSuperscript(const std::string & in, std::string & out) {
    if (in.empty()) return false;
    out.clear();
    for (char c : in) {
        switch (c) {
            case '0': out += "⁰"; break;
            case '1': out += "¹"; break;
            case '2': out += "²"; break;
            case '3': out += "³"; break;
            case '4': out += "⁴"; break;
            case '5': out += "⁵"; break;
            case '6': out += "⁶"; break;
            case '7': out += "⁷"; break;
            case '8': out += "⁸"; break;
            case '9': out += "⁹"; break;
            case '+': out += "⁺"; break;
            case '-': out += "⁻"; break;
            case 'n': out += "ⁿ"; break;
            case 'i': out += "ⁱ"; break;
            case '(': out += "⁽"; break;
            case ')': out += "⁾"; break;
            default: return false;
        }
    }
    return true;
}

bool TryToUnicodeSubscript(const std::string & in, std::string & out) {
    if (in.empty()) return false;
    out.clear();
    for (char c : in) {
        switch (c) {
            case '0': out += "₀"; break;
            case '1': out += "₁"; break;
            case '2': out += "₂"; break;
            case '3': out += "₃"; break;
            case '4': out += "₄"; break;
            case '5': out += "₅"; break;
            case '6': out += "₆"; break;
            case '7': out += "₇"; break;
            case '8': out += "₈"; break;
            case '9': out += "₉"; break;
            case '+': out += "₊"; break;
            case '-': out += "₋"; break;
            default: return false;
        }
    }
    return true;
}

// MEB Ders Kitabı Matematik & Fizik Unicode Dönüştürücü (0 VRAM)
// flatten_fracs = true -> panoya kopyalama için (a)/(b); false -> DX11 dikey kesir çizimi için \frac{...}{...} korunur
std::string PrettifyMathText(std::string s, bool flatten_fracs = true) {
    auto replace_all = [&](const std::string & from, const std::string & to) {
        size_t p = 0;
        while ((p = s.find(from, p)) != std::string::npos) {
            s.replace(p, from.size(), to);
            p += to.size();
        }
    };

    // \dfrac ve \tfrac -> \frac olarak birleştir
    replace_all("\\dfrac", "\\frac");
    replace_all("\\tfrac", "\\frac");

    // Uzun LaTeX komutlarını KISA öneklerden ÖNCE gerçek Unicode sembollerine çevir
    replace_all("\\Leftrightarrow", " ⇔ ");
    replace_all("\\Rightarrow", " ⇒ ");
    replace_all("\\rightarrow", " → ");
    replace_all("\\implies", " ⇒ ");
    replace_all("\\parallel", " ∥ ");
    replace_all("\\emptyset", "∅");
    replace_all("^{\\circ}", "°");
    replace_all("^\\circ", "°");
    replace_all("\\arctan", "arctan");
    replace_all("\\arcsin", "arcsin");
    replace_all("\\arccos", "arccos");
    replace_all("\\approx", "≈");
    replace_all("\\lambda", "λ");
    replace_all("\\subset", "⊂");
    replace_all("\\times", " × ");
    replace_all("\\right", "");
    replace_all("\\theta", "θ");
    replace_all("\\alpha", "α");
    replace_all("\\gamma", "γ");
    replace_all("\\Delta", "Δ");
    replace_all("\\Omega", "Ω");
    replace_all("\\omega", "ω");
    replace_all("\\sigma", "σ");
    replace_all("\\infty", "∞");
    replace_all("\\angle", "∠");
    replace_all("\\notin", "∉");
    replace_all("\\cdot", " · ");
    replace_all("\\circ", "°");
    replace_all("\\left", "");
    replace_all("\\beta", "β");
    replace_all("\\perp", "⊥");
    replace_all("\\sin", "sin");
    replace_all("\\cos", "cos");
    replace_all("\\tan", "tan");
    replace_all("\\cot", "cot");
    replace_all("\\neq", "≠");
    replace_all("\\leq", "≤");
    replace_all("\\geq", "≥");
    replace_all("\\int", "∫");
    replace_all("\\sum", "∑");
    replace_all("\\cup", "∪");
    replace_all("\\cap", "∩");
    replace_all("\\phi", "φ");
    replace_all("\\pm", "±");
    replace_all("\\le", "≤");
    replace_all("\\ge", "≥");
    replace_all("\\pi", "π");
    replace_all("\\mu", "μ");
    replace_all("\\in", "∈");
    replace_all("\\to", " → ");
    replace_all("\\qquad", "    ");
    replace_all("\\quad", "   ");
    replace_all("\\,", " ");
    replace_all("\\;", " ");
    replace_all("\\!", "");
    replace_all("=>", "⇒");
    replace_all("->", "→");
    replace_all("^°", "°");
    replace_all("^ derece", "°");
    replace_all("\\[", "");
    replace_all("\\]", "");
    replace_all("\\(", "");
    replace_all("\\)", "");

    // \text{...} / \mathrm{...} -> içeriği koru (dengeli parantezle)
    for (const char * cmd : {"\\text{", "\\mathrm{", "\\mathbf{"}) {
        const std::string tag(cmd);
        size_t p = 0;
        while ((p = s.find(tag, p)) != std::string::npos) {
            std::string inner;
            size_t next_p = 0;
            if (!ExtractBalancedBraces(s, p + tag.size() - 1, inner, next_p)) break;
            s.replace(p, next_p - p, inner);
            p += inner.size();
        }
    }

    // \sqrt[n]{...} ve \sqrt{...} -> ⁿ√(...) / √(...)
    {
        size_t p = 0;
        while ((p = s.find("\\sqrt", p)) != std::string::npos) {
            size_t cur = p + 5;
            std::string root_sup;
            if (cur < s.size() && s[cur] == '[') {
                const size_t rb = s.find(']', cur + 1);
                if (rb != std::string::npos) {
                    const std::string deg = s.substr(cur + 1, rb - (cur + 1));
                    if (!TryToUnicodeSuperscript(deg, root_sup)) root_sup = deg;
                    cur = rb + 1;
                }
            }
            if (cur < s.size() && s[cur] == '{') {
                std::string inner;
                size_t next_p = 0;
                if (ExtractBalancedBraces(s, cur, inner, next_p)) {
                    const std::string rep = (inner.size() <= 2) ? (root_sup + "√" + inner) : (root_sup + "√(" + inner + ")");
                    s.replace(p, next_p - p, rep);
                    p += rep.size();
                    continue;
                }
            }
            s.replace(p, 5, "√");
            p += 3;
        }
    }
    // Düz "sqrt(" -> "√("
    replace_all("sqrt(", "√(");
    replace_all("sqrt{", "√(");

    // \frac{pay}{payda} -> flatten_fracs true ise (pay)/(payda)
    if (flatten_fracs) {
        size_t fp = 0;
        while ((fp = s.find("\\frac{", fp)) != std::string::npos) {
            std::string num, den;
            size_t after_num = 0, after_den = 0;
            if (!ExtractBalancedBraces(s, fp + 5, num, after_num)) break;
            if (!ExtractBalancedBraces(s, after_num, den, after_den)) break;
            const std::string rep = (num.size() <= 2 && den.size() <= 2)
                ? (num + "/" + den)
                : ("(" + num + ")/(" + den + ")");
            s.replace(fp, after_den - fp, rep);
            fp += rep.size();
        }
    }

    // Alt indis: _{...} ve _0.._9 -> gerçek Unicode alt indis (x₁, x₂) veya temiz _net
    {
        size_t sp = 0;
        while ((sp = s.find("_{", sp)) != std::string::npos) {
            std::string inner;
            size_t next_p = 0;
            if (!ExtractBalancedBraces(s, sp + 1, inner, next_p)) break;
            std::string uni;
            const std::string rep = TryToUnicodeSubscript(inner, uni) ? uni : ("_" + inner);
            s.replace(sp, next_p - sp, rep);
            sp += rep.size();
        }
        for (size_t i = 0; i + 1 < s.size(); ++i) {
            if (s[i] == '_' && s[i + 1] >= '0' && s[i + 1] <= '9') {
                std::string uni;
                if (TryToUnicodeSubscript(std::string(1, s[i + 1]), uni)) {
                    s.replace(i, 2, uni);
                    i += uni.size() - 1;
                }
            }
        }
    }

    // Üs: ^{...} ve tek karakter ^2, ^3, ^n -> gerçek Unicode üs (x², 10⁻³, cm²)
    {
        size_t ep = 0;
        while ((ep = s.find("^{", ep)) != std::string::npos) {
            std::string inner;
            size_t next_p = 0;
            if (!ExtractBalancedBraces(s, ep + 1, inner, next_p)) break;
            std::string uni;
            const std::string rep = TryToUnicodeSuperscript(inner, uni)
                ? uni
                : ((inner.size() == 1) ? ("^" + inner) : ("^(" + inner + ")"));
            s.replace(ep, next_p - ep, rep);
            ep += rep.size();
        }
        for (size_t i = 0; i + 1 < s.size(); ++i) {
            if (s[i] == '^') {
                const char c = s[i + 1];
                std::string uni;
                if ((c >= '0' && c <= '9') && TryToUnicodeSuperscript(std::string(1, c), uni)) {
                    s.replace(i, 2, uni);
                    i += uni.size() - 1;
                }
            }
        }
    }

    // $ işaretlerini kaldır
    s.erase(std::remove(s.begin(), s.end(), '$'), s.end());
    return s;
}

// Satır içi Markdown (**kalın**, `kod`) ve DX11 Dikey Kesir (\frac{pay}{payda}) render yardımcısı
void RenderInlineMarkdown(const std::string & raw_line, ImVec4 default_color = ImVec4(0.92f, 0.94f, 0.97f, 1.0f)) {
    const std::string line = PrettifyMathText(raw_line, false);

    // Satırda gerçek dikey kesir (\frac{pay}{payda}) varsa DX11 ImDrawList ile ders kitabı görünümünde çiz
    if (line.find("\\frac{") != std::string::npos) {
        const float line_h = ImGui::GetTextLineHeight();
        const float row_h  = line_h * 2.15f;
        const float text_y_off = (row_h - line_h) * 0.5f;
        const float base_y = ImGui::GetCursorPosY();
        bool first_part = true;

        auto emit_plain_centered = [&](std::string seg) {
            if (seg.empty()) return;
            // Kalın ** işaretlerini temizleyip sade bas
            size_t bp = 0;
            bool bold = false;
            while ((bp = seg.find("**", bp)) != std::string::npos) {
                seg.erase(bp, 2);
                bold = true;
            }
            if (!first_part) ImGui::SameLine(0.0f, 2.0f);
            ImGui::SetCursorPosY(base_y + text_y_off);
            if (bold && g_font_bold) ImGui::PushFont(g_font_bold);
            ImGui::PushStyleColor(ImGuiCol_Text, bold ? ImVec4(1.0f, 1.0f, 1.0f, 1.0f) : default_color);
            ImGui::TextUnformatted(seg.c_str(), seg.c_str() + seg.size());
            ImGui::PopStyleColor();
            if (bold && g_font_bold) ImGui::PopFont();
            first_part = false;
        };

        size_t pos = 0;
        while (pos < line.size()) {
            const size_t fp = line.find("\\frac{", pos);
            if (fp == std::string::npos) {
                emit_plain_centered(line.substr(pos));
                break;
            }
            if (fp > pos) {
                emit_plain_centered(line.substr(pos, fp - pos));
            }
            std::string num, den;
            size_t after_num = 0, after_den = 0;
            if (!ExtractBalancedBraces(line, fp + 5, num, after_num) ||
                !ExtractBalancedBraces(line, after_num, den, after_den)) {
                emit_plain_centered(line.substr(fp));
                break;
            }
            num = PrettifyMathText(num, true);
            den = PrettifyMathText(den, true);

            if (!first_part) ImGui::SameLine(0.0f, 4.0f * g_dpi_scale);
            ImGui::SetCursorPosY(base_y);

            const ImVec2 nsz = ImGui::CalcTextSize(num.c_str());
            const ImVec2 dsz = ImGui::CalcTextSize(den.c_str());
            const float pad_x = 6.0f * g_dpi_scale;
            const float fw    = std::max(nsz.x, dsz.x) + 2.0f * pad_x;

            const ImVec2 p0 = ImGui::GetCursorScreenPos();
            ImGui::Dummy(ImVec2(fw, row_h));
            ImDrawList * dl = ImGui::GetWindowDrawList();
            const ImU32 txt_col = ImGui::ColorConvertFloat4ToU32(default_color);
            const ImU32 bar_col = IM_COL32(175, 205, 240, 235);

            const float mid_y = p0.y + row_h * 0.5f;
            dl->AddText(ImVec2(p0.x + (fw - nsz.x) * 0.5f, mid_y - line_h - 1.5f * g_dpi_scale), txt_col, num.c_str());
            dl->AddLine(ImVec2(p0.x + 2.0f, mid_y), ImVec2(p0.x + fw - 2.0f, mid_y), bar_col, 1.4f * g_dpi_scale);
            dl->AddText(ImVec2(p0.x + (fw - dsz.x) * 0.5f, mid_y + 2.0f * g_dpi_scale), txt_col, den.c_str());

            first_part = false;
            pos = after_den;
        }
        ImGui::SetCursorPosY(base_y + row_h + 2.0f * g_dpi_scale);
        return;
    }

    // Normal satır içi Markdown (**kalın** ve `kod`)
    size_t pos = 0;
    bool first_seg = true;
    const float wrap_x = ImGui::GetCursorPosX() + ImGui::GetContentRegionAvail().x;

    auto emit_segment = [&](const std::string & seg, ImFont * font, ImVec4 col) {
        if (seg.empty()) return;
        if (!first_seg) {
            ImGui::SameLine(0.0f, 0.0f);
        }
        if (font) ImGui::PushFont(font);
        ImGui::PushStyleColor(ImGuiCol_Text, col);
        ImGui::PushTextWrapPos(wrap_x);
        ImGui::TextUnformatted(seg.c_str(), seg.c_str() + seg.size());
        ImGui::PopTextWrapPos();
        ImGui::PopStyleColor();
        if (font) ImGui::PopFont();
        first_seg = false;
    };

    while (pos < line.size()) {
        const size_t next_bold = line.find("**", pos);
        const size_t next_code = line.find('`', pos);
        const size_t next_tok  = (next_bold < next_code) ? next_bold : next_code;

        if (next_tok == std::string::npos) {
            emit_segment(line.substr(pos), g_font_regular, default_color);
            break;
        }

        if (next_tok > pos) {
            emit_segment(line.substr(pos, next_tok - pos), g_font_regular, default_color);
        }

        if (next_tok == next_bold) {
            const size_t close = line.find("**", next_bold + 2);
            if (close != std::string::npos) {
                emit_segment(line.substr(next_bold + 2, close - (next_bold + 2)),
                             g_font_bold ? g_font_bold : g_font_regular,
                             ImVec4(1.0f, 1.0f, 1.0f, 1.0f));
                pos = close + 2;
                continue;
            }
            emit_segment("**", g_font_regular, default_color);
            pos = next_bold + 2;
        } else {
            const size_t close = line.find('`', next_code + 1);
            if (close != std::string::npos) {
                emit_segment(line.substr(next_code + 1, close - (next_code + 1)),
                             g_font_mono ? g_font_mono : g_font_regular,
                             ImVec4(0.50f, 0.88f, 1.0f, 1.0f));
                pos = close + 1;
                continue;
            }
            emit_segment("`", g_font_regular, default_color);
            pos = next_code + 1;
        }
    }
}

// Sayı, metin sayı ("-2.5") veya kesir ("-8/3") değerlerini güvenle float'a çevirir
bool ParseFlexNumber(const nlohmann::json & val, float & out) {
    if (val.is_number()) {
        out = val.get<float>();
        return true;
    }
    if (val.is_string()) {
        std::string s = val.get<std::string>();
        const size_t slash = s.find('/');
        try {
            if (slash != std::string::npos) {
                const float num = std::stof(s.substr(0, slash));
                const float den = std::stof(s.substr(slash + 1));
                if (std::abs(den) > 1e-6f) {
                    out = num / den;
                    return true;
                }
                return false;
            }
            out = std::stof(s);
            return true;
        } catch (...) {
            return false;
        }
    }
    return false;
}

// [x, y], ["x","y"], ["x,y"] veya [x, y, "etiket"] formatlarının tamamını okur
bool ParseFlexPoint(const nlohmann::json & pt, float & x, float & y, std::string & label) {
    if (!pt.is_array() || pt.empty()) return false;
    if (pt.size() == 1 && pt[0].is_string()) {
        const std::string s = pt[0].get<std::string>();
        const size_t comma = s.find(',');
        if (comma == std::string::npos) return false;
        if (!ParseFlexNumber(nlohmann::json(s.substr(0, comma)), x)) return false;
        if (!ParseFlexNumber(nlohmann::json(s.substr(comma + 1)), y)) return false;
        return true;
    }
    if (pt.size() >= 2) {
        if (!ParseFlexNumber(pt[0], x)) return false;
        if (!ParseFlexNumber(pt[1], y)) return false;
        if (pt.size() >= 3 && pt[2].is_string()) {
            label = pt[2].get<std::string>();
        }
        return true;
    }
    return false;
}

// Türkçe/İngilizce yön adlarını dereceye çevirir (0 = Doğu/+x, 90 = Kuzey/+y)
bool ParseDirectionDegrees(const std::string & raw, float & out_deg) {
    std::string s;
    s.reserve(raw.size());
    for (size_t i = 0; i < raw.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(raw[i]);
        if (c == 0xC4 && i + 1 < raw.size()) {
            const unsigned char c2 = static_cast<unsigned char>(raw[i + 1]);
            if (c2 == 0x9E || c2 == 0x9F) { s.push_back('g'); ++i; continue; } // Ğ/ğ
            if (c2 == 0xB0 || c2 == 0xB1) { s.push_back('i'); ++i; continue; } // İ/ı
        } else if (c == 0xC5 && i + 1 < raw.size()) {
            const unsigned char c2 = static_cast<unsigned char>(raw[i + 1]);
            if (c2 == 0x9E || c2 == 0x9F) { s.push_back('s'); ++i; continue; } // Ş/ş
        } else if (c == 0xC3 && i + 1 < raw.size()) {
            const unsigned char c2 = static_cast<unsigned char>(raw[i + 1]);
            if (c2 == 0x87 || c2 == 0xA7) { s.push_back('c'); ++i; continue; } // Ç/ç
            if (c2 == 0x96 || c2 == 0xB6) { s.push_back('o'); ++i; continue; } // Ö/ö
            if (c2 == 0x9C || c2 == 0xBC) { s.push_back('u'); ++i; continue; } // Ü/ü
        }
        s.push_back(static_cast<char>(std::tolower(c)));
    }
    auto has = [&](const char * k) { return s.find(k) != std::string::npos; };
    if (has("kuzeydogu") || has("northeast")) { out_deg = 45.0f;  return true; }
    if (has("kuzeybati") || has("northwest")) { out_deg = 135.0f; return true; }
    if (has("guneybati") || has("southwest")) { out_deg = 225.0f; return true; }
    if (has("guneydogu") || has("southeast")) { out_deg = 315.0f; return true; }
    if (has("dogu") || has("east") || has("sag") || has("right") || has("+x")) { out_deg = 0.0f;   return true; }
    if (has("kuzey") || has("north") || has("yukari") || has("up") || has("+y")) { out_deg = 90.0f;  return true; }
    if (has("bati") || has("west") || has("sol") || has("left") || has("-x")) { out_deg = 180.0f; return true; }
    if (has("guney") || has("south") || has("asagi") || has("down") || has("-y")) { out_deg = 270.0f; return true; }
    return false;
}

// LLM'in ürettiği JSON bloğunu güvenle ayrıştırır; kapalı blokta eksik ]/} veya sonda virgül varsa onarır
bool TryParseDiagramJson(const std::string & raw, bool allow_repair, nlohmann::json & out) {
    const size_t first = raw.find('{');
    if (first == std::string::npos) return false;
    std::string s = raw.substr(first);
    try {
        out = nlohmann::json::parse(s);
        return out.is_object();
    } catch (...) {
        if (!allow_repair) return false;
    }

    // Hafif onarım: sonda kalan boşluk/virgülleri sil ve açık kalan { / [ parantezlerini LIFO sırayla kapat
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n')) {
        s.pop_back();
    }
    std::string fixed;
    fixed.reserve(s.size() + 16);
    std::vector<char> stack;
    bool in_str = false;
    bool esc    = false;
    for (size_t i = 0; i < s.size(); ++i) {
        const char c = s[i];
        fixed.push_back(c);
        if (in_str) {
            if (esc) { esc = false; }
            else if (c == '\\') { esc = true; }
            else if (c == '"') { in_str = false; }
            continue;
        }
        if (c == '"') { in_str = true; }
        else if (c == '{') { stack.push_back('}'); }
        else if (c == '[') { stack.push_back(']'); }
        else if (c == '}' || c == ']') {
            if (!stack.empty() && stack.back() == c) {
                stack.pop_back();
            }
        }
    }
    if (in_str) fixed.push_back('"');
    while (!fixed.empty() && (fixed.back() == ',' || fixed.back() == ' ' || fixed.back() == '\n' || fixed.back() == '\r')) {
        fixed.pop_back();
    }
    for (auto it = stack.rbegin(); it != stack.rend(); ++it) {
        fixed.push_back(*it);
    }

    // ",}" veya ",]" şeklindeki fazla virgülleri temizle
    std::string clean;
    clean.reserve(fixed.size());
    in_str = false; esc = false;
    for (size_t i = 0; i < fixed.size(); ++i) {
        const char c = fixed[i];
        if (!in_str && c == ',') {
            size_t j = i + 1;
            while (j < fixed.size() && (fixed[j] == ' ' || fixed[j] == '\t' || fixed[j] == '\r' || fixed[j] == '\n')) ++j;
            if (j < fixed.size() && (fixed[j] == '}' || fixed[j] == ']')) {
                continue;
            }
        }
        clean.push_back(c);
        if (in_str) {
            if (esc) esc = false;
            else if (c == '\\') esc = true;
            else if (c == '"') in_str = false;
        } else if (c == '"') {
            in_str = true;
        }
    }

    try {
        out = nlohmann::json::parse(clean);
        return out.is_object();
    } catch (...) {
        return false;
    }
}

// 0 VRAM, Saf C++20 DirectX 11 Vektör Geometri & Grafik Çizim Motoru (```diagram JSON)
bool RenderDiagram(const std::string & json_str, int block_id, bool is_closed = true) {
    nlohmann::json j;
    if (!TryParseDiagramJson(json_str, is_closed, j)) {
        return false; // Streaming sırasında JSON henüz tamamlanmadıysa düz kod bloğuna düş
    }

    const std::string raw_type = j.value("type", "geometry");

    // --- 1. ON-DOGRULAMA VE VERI AYRISTIRMA (Kutu acmadan once!) ---
    struct PlotPt { float x, y; std::string label; };
    struct PlotCurve { std::string label; std::vector<ImVec2> pts; };
    struct VecItem { std::string name; float dx, dy; float mag; bool is_resultant = false; };

    std::vector<PlotPt>           plot_pts;
    std::vector<PlotCurve>        plot_curves;
    std::vector<VecItem>          vec_items;
    std::map<std::string, ImVec2> wpts;

    float auto_minx = 1e9f, auto_maxx = -1e9f, auto_miny = 1e9f, auto_maxy = -1e9f;
    auto track_bounds = [&](float px, float py) {
        auto_minx = std::min(auto_minx, px); auto_maxx = std::max(auto_maxx, px);
        auto_miny = std::min(auto_miny, py); auto_maxy = std::max(auto_maxy, py);
    };

    enum class Mode { Plot, Vector, Geometry };
    Mode mode = Mode::Geometry;
    if (raw_type == "plot" || raw_type == "parabola" || raw_type == "function" || raw_type == "graph" || raw_type == "line") {
        mode = Mode::Plot;
    } else if (raw_type == "vector" || raw_type == "vectors" || raw_type == "force") {
        mode = Mode::Vector;
    } else if ((!j.contains("points") || !j["points"].is_object() || j["points"].empty()) &&
               j.contains("vectors") && j["vectors"].is_array() && !j["vectors"].empty() &&
               j["vectors"][0].is_object()) {
        mode = Mode::Vector;
    } else if (j.contains("roots") || j.contains("vertex") || j.contains("curves")) {
        mode = Mode::Plot;
    }

    if (mode == Mode::Plot) {
        if (j.contains("curves") && j["curves"].is_array()) {
            for (const auto & cv : j["curves"]) {
                const nlohmann::json * arr_ptr = nullptr;
                if (cv.contains("samples") && cv["samples"].is_array()) arr_ptr = &cv["samples"];
                else if (cv.contains("points") && cv["points"].is_array()) arr_ptr = &cv["points"];
                else if (cv.contains("data") && cv["data"].is_array()) arr_ptr = &cv["data"];
                if (!arr_ptr) continue;
                PlotCurve pc;
                pc.label = cv.value("label", "");
                for (const auto & pt : *arr_ptr) {
                    float px = 0.0f, py = 0.0f;
                    std::string dummy;
                    if (ParseFlexPoint(pt, px, py, dummy)) {
                        pc.pts.emplace_back(px, py);
                        track_bounds(px, py);
                    }
                }
                if (!pc.pts.empty()) plot_curves.push_back(std::move(pc));
            }
        }
        if (j.contains("points")) {
            if (j["points"].is_array()) {
                for (const auto & pt : j["points"]) {
                    PlotPt pp{};
                    bool ok = ParseFlexPoint(pt, pp.x, pp.y, pp.label);
                    if (!ok && pt.is_object() && pt.contains("x") && pt.contains("y") &&
                        ParseFlexNumber(pt["x"], pp.x) && ParseFlexNumber(pt["y"], pp.y)) {
                        pp.label = pt.value("label", pt.value("name", ""));
                        ok = true;
                    }
                    if (ok) {
                        if (pp.label.empty()) {
                            char lb[32];
                            std::snprintf(lb, sizeof(lb), "(%.1f, %.1f)", pp.x, pp.y);
                            pp.label = lb;
                        }
                        track_bounds(pp.x, pp.y);
                        plot_pts.push_back(std::move(pp));
                    }
                }
            } else if (j["points"].is_object()) {
                for (const auto & [name, arr] : j["points"].items()) {
                    float px = 0.0f, py = 0.0f;
                    if (arr.is_array() && arr.size() >= 2 &&
                        ParseFlexNumber(arr[0], px) && ParseFlexNumber(arr[1], py)) {
                        track_bounds(px, py);
                        plot_pts.push_back({px, py, name});
                    }
                }
            }
        }

        // Parabol kestirmesi: {"type":"parabola","roots":[1,5],"vertex":{"x":3,"y":-4}} -> tam 60-noktali puruzsuz egri!
        std::vector<float> roots;
        if (j.contains("roots") && j["roots"].is_array()) {
            for (const auto & rv : j["roots"]) {
                float rx = 0.0f;
                if (ParseFlexNumber(rv, rx)) {
                    roots.push_back(rx);
                    char lb[32];
                    std::snprintf(lb, sizeof(lb), "K(%.1f, 0)", rx);
                    plot_pts.push_back({rx, 0.0f, lb});
                    track_bounds(rx, 0.0f);
                }
            }
        }
        bool has_vertex = false;
        float vx = 0.0f, vy = 0.0f;
        if (j.contains("vertex")) {
            if (j["vertex"].is_object() && j["vertex"].contains("x") && j["vertex"].contains("y") &&
                ParseFlexNumber(j["vertex"]["x"], vx) && ParseFlexNumber(j["vertex"]["y"], vy)) {
                has_vertex = true;
            } else if (j["vertex"].is_array() && j["vertex"].size() >= 2 &&
                       ParseFlexNumber(j["vertex"][0], vx) && ParseFlexNumber(j["vertex"][1], vy)) {
                has_vertex = true;
            }
            if (has_vertex) {
                char lb[32];
                std::snprintf(lb, sizeof(lb), "T(%.1f, %.1f)", vx, vy);
                plot_pts.push_back({vx, vy, lb});
                track_bounds(vx, vy);
            }
        }

        if (plot_curves.empty() && (has_vertex || (j.contains("a") && j.contains("b") && j.contains("c")))) {
            float a = 1.0f, b = 0.0f, c = 0.0f;
            bool eq_ok = false;
            if (j.contains("a") && j.contains("b") && j.contains("c") &&
                ParseFlexNumber(j["a"], a) && ParseFlexNumber(j["b"], b) && ParseFlexNumber(j["c"], c)) {
                eq_ok = (std::abs(a) > 1e-6f);
                if (eq_ok && !has_vertex) {
                    vx = -b / (2.0f * a);
                    vy = a * vx * vx + b * vx + c;
                }
            } else if (has_vertex) {
                a = 1.0f;
                if (j.contains("a")) {
                    ParseFlexNumber(j["a"], a);
                } else {
                    for (float r : roots) {
                        const float d = r - vx;
                        if (std::abs(d) > 1e-4f) {
                            a = -vy / (d * d);
                            break;
                        }
                    }
                }
                b = -2.0f * a * vx;
                c = a * vx * vx + vy;
                eq_ok = true;
            }

            if (eq_ok) {
                float half_span = 3.5f;
                for (float r : roots) {
                    half_span = std::max(half_span, std::abs(r - vx) + 1.5f);
                }
                PlotCurve pc;
                pc.label = j.value("title", "f(x)");
                constexpr int N = 60;
                for (int i = 0; i <= N; ++i) {
                    const float x = (vx - half_span) + (2.0f * half_span) * (static_cast<float>(i) / N);
                    const float y = a * x * x + b * x + c;
                    pc.pts.emplace_back(x, y);
                    track_bounds(x, y);
                }
                plot_curves.push_back(std::move(pc));
            }
        }

        if (plot_curves.empty() && plot_pts.empty()) {
            return false;
        }
    } else if (mode == Mode::Vector) {
        if (j.contains("vectors") && j["vectors"].is_array()) {
            bool has_explicit_res = false;
            for (const auto & v : j["vectors"]) {
                if (!v.is_object()) continue;
                VecItem item{};
                item.name = v.value("name", v.value("label", "F"));
                float dx = 0.0f, dy = 0.0f;
                bool ok = false;

                if (v.contains("dx") && v.contains("dy") &&
                    ParseFlexNumber(v["dx"], dx) && ParseFlexNumber(v["dy"], dy)) {
                    ok = true;
                } else if (v.contains("to") && v["to"].is_array() && v["to"].size() >= 2 &&
                           ParseFlexNumber(v["to"][0], dx) && ParseFlexNumber(v["to"][1], dy)) {
                    ok = true;
                } else if (v.contains("magnitude")) {
                    float mag = 0.0f;
                    if (ParseFlexNumber(v["magnitude"], mag) && mag > 0.0f) {
                        float deg = 0.0f;
                        bool dir_ok = false;
                        if (v.contains("angle") && ParseFlexNumber(v["angle"], deg)) {
                            dir_ok = true;
                        } else if (v.contains("angle_deg") && ParseFlexNumber(v["angle_deg"], deg)) {
                            dir_ok = true;
                        } else if (v.contains("direction") && v["direction"].is_string()) {
                            dir_ok = ParseDirectionDegrees(v["direction"].get<std::string>(), deg);
                        } else if (v.contains("dir") && v["dir"].is_string()) {
                            dir_ok = ParseDirectionDegrees(v["dir"].get<std::string>(), deg);
                        }
                        if (!dir_ok) {
                            dir_ok = ParseDirectionDegrees(item.name, deg);
                        }
                        if (dir_ok) {
                            const float rad = deg * 3.14159265f / 180.0f;
                            dx = mag * std::cos(rad);
                            dy = mag * std::sin(rad);
                            ok = true;
                        }
                    }
                }
                if (ok) {
                    item.dx  = dx;
                    item.dy  = dy;
                    item.mag = std::hypot(dx, dy);
                    std::string low = item.name;
                    std::transform(low.begin(), low.end(), low.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
                    if (low.find("bileske") != std::string::npos || low.find("net") != std::string::npos ||
                        low.find("resultant") != std::string::npos || low == "r") {
                        item.is_resultant = true;
                        has_explicit_res  = true;
                    }
                    vec_items.push_back(std::move(item));
                }
            }
            // Birden fazla kuvvet varsa ve bileske ayri verilmediyse otomatik hesapla
            if (vec_items.size() >= 2 && !has_explicit_res) {
                float rx = 0.0f, ry = 0.0f;
                for (const auto & it : vec_items) { rx += it.dx; ry += it.dy; }
                const float rmag = std::hypot(rx, ry);
                if (rmag > 1e-3f) {
                    float rang = std::atan2(ry, rx) * 180.0f / 3.14159265f;
                    if (rang < 0.0f) rang += 360.0f;
                    char rbuf[64];
                    std::snprintf(rbuf, sizeof(rbuf), "Bileske R = %.1f (%.1f deg)", rmag, rang);
                    vec_items.push_back({rbuf, rx, ry, rmag, true});
                }
            }
        }
        if (vec_items.empty()) {
            return false;
        }
    } else {
        if (j.contains("points")) {
            if (j["points"].is_object()) {
                for (const auto & [name, arr] : j["points"].items()) {
                    float x = 0.0f, y = 0.0f;
                    if (arr.is_array() && arr.size() >= 2 &&
                        ParseFlexNumber(arr[0], x) && ParseFlexNumber(arr[1], y)) {
                        wpts[name] = ImVec2(x, y);
                        track_bounds(x, y);
                    } else if (arr.is_object() && arr.contains("x") && arr.contains("y") &&
                               ParseFlexNumber(arr["x"], x) && ParseFlexNumber(arr["y"], y)) {
                        wpts[name] = ImVec2(x, y);
                        track_bounds(x, y);
                    }
                }
            } else if (j["points"].is_array()) {
                for (const auto & item : j["points"]) {
                    float x = 0.0f, y = 0.0f;
                    if (item.is_object() && item.contains("name") && item["name"].is_string() &&
                        item.contains("x") && item.contains("y") &&
                        ParseFlexNumber(item["x"], x) && ParseFlexNumber(item["y"], y)) {
                        wpts[item["name"].get<std::string>()] = ImVec2(x, y);
                        track_bounds(x, y);
                    } else if (item.is_array() && item.size() >= 3 && item[0].is_string() &&
                               ParseFlexNumber(item[1], x) && ParseFlexNumber(item[2], y)) {
                        wpts[item[0].get<std::string>()] = ImVec2(x, y);
                        track_bounds(x, y);
                    }
                }
            }
        }
        if (j.contains("circles") && j["circles"].is_array()) {
            for (const auto & c : j["circles"]) {
                if (!c.is_object()) continue;
                float r = 0.0f;
                if (c.contains("radius")) ParseFlexNumber(c["radius"], r);
                if (r <= 0.0f) continue;
                if (c.contains("center") && c["center"].is_string()) {
                    const std::string cname = c["center"].get<std::string>();
                    if (wpts.count(cname)) {
                        track_bounds(wpts[cname].x - r, wpts[cname].y - r);
                        track_bounds(wpts[cname].x + r, wpts[cname].y + r);
                    }
                } else if (c.contains("center") && c["center"].is_array() && c["center"].size() >= 2) {
                    float cx = 0.0f, cy = 0.0f;
                    if (ParseFlexNumber(c["center"][0], cx) && ParseFlexNumber(c["center"][1], cy)) {
                        track_bounds(cx - r, cy - r);
                        track_bounds(cx + r, cy + r);
                    }
                }
            }
        }
        if (wpts.empty()) {
            return false;
        }
    }

    // --- 2. VERI GECERLI: SIMDI KUTUYU AC VE DX11 ILE CIZ ---
    const std::string default_title =
        (mode == Mode::Plot)   ? "Fonksiyon / Koordinat Grafigi" :
        (mode == Mode::Vector) ? "Fizik Vektor Diyagrami" :
                                 "Geometri Diyagrami";
    const std::string title = j.value("title", default_title);

    ImGui::PushID(block_id);
    ImGui::PushStyleColor(ImGuiCol_ChildBg, ImVec4(0.055f, 0.070f, 0.095f, 1.0f));
    ImGui::PushStyleColor(ImGuiCol_Border,  ImVec4(0.24f, 0.42f, 0.65f, 1.0f));

    const float canvas_h = 260.0f * g_dpi_scale;
    ImGui::BeginChild("DiagramBox", ImVec2(0.0f, canvas_h + 42.0f * g_dpi_scale), ImGuiChildFlags_Borders);
    ImGui::TextColored(ImVec4(0.48f, 0.84f, 1.0f, 1.0f), "[SEKIL] %s", title.c_str());
    ImGui::SameLine(ImGui::GetContentRegionAvail().x - 105.0f * g_dpi_scale);
    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.18f, 0.24f, 0.34f, 1.0f));
    if (ImGui::SmallButton("JSON Kopyala")) {
        ImGui::SetClipboardText(json_str.c_str());
    }
    ImGui::PopStyleColor();
    ImGui::Separator();

    const ImVec2 canvas_p0   = ImGui::GetCursorScreenPos();
    const ImVec2 canvas_size = ImVec2(std::max(260.0f * g_dpi_scale, ImGui::GetContentRegionAvail().x), canvas_h - 8.0f);
    const ImVec2 canvas_p1   = ImVec2(canvas_p0.x + canvas_size.x, canvas_p0.y + canvas_size.y);
    ImGui::InvisibleButton("diagram_canvas", canvas_size);

    ImDrawList * dl = ImGui::GetWindowDrawList();
    dl->PushClipRect(canvas_p0, canvas_p1, true);
    dl->AddRectFilled(canvas_p0, canvas_p1, IM_COL32(14, 18, 26, 255), 6.0f);

    const float pad = 38.0f * g_dpi_scale;

    if (mode == Mode::Plot) {
        // --- KOORDINAT SISTEMI & FONKSIYON GRAFIGI ---
        float xmin = -5.0f, xmax = 5.0f, ymin = -5.0f, ymax = 5.0f;
        if (auto_minx < auto_maxx) {
            xmin = std::min(0.0f, std::floor(auto_minx) - 1.0f);
            xmax = std::max(0.0f, std::ceil(auto_maxx) + 1.0f);
            ymin = std::min(0.0f, std::floor(auto_miny) - 1.0f);
            ymax = std::max(0.0f, std::ceil(auto_maxy) + 1.0f);
        }
        if (j.contains("x_range") && j["x_range"].is_array() && j["x_range"].size() == 2) {
            ParseFlexNumber(j["x_range"][0], xmin);
            ParseFlexNumber(j["x_range"][1], xmax);
        }
        if (j.contains("y_range") && j["y_range"].is_array() && j["y_range"].size() == 2) {
            ParseFlexNumber(j["y_range"][0], ymin);
            ParseFlexNumber(j["y_range"][1], ymax);
        }
        if (xmax <= xmin) xmax = xmin + 1.0f;
        if (ymax <= ymin) ymax = ymin + 1.0f;

        auto to_screen = [&](float wx, float wy) -> ImVec2 {
            const float u = (wx - xmin) / (xmax - xmin);
            const float v = (wy - ymin) / (ymax - ymin);
            return ImVec2(canvas_p0.x + pad + u * (canvas_size.x - 2.0f * pad),
                          canvas_p1.y - pad - v * (canvas_size.y - 2.0f * pad));
        };

        // Izgara, eksenler ve sayi etiketleri
        const ImVec2 origin = to_screen(std::clamp(0.0f, xmin, xmax), std::clamp(0.0f, ymin, ymax));
        const int x_step = std::max(1, static_cast<int>(std::ceil((xmax - xmin) / 10.0f)));
        const int y_step = std::max(1, static_cast<int>(std::ceil((ymax - ymin) / 8.0f)));

        for (int gx = static_cast<int>(std::ceil(xmin)); gx <= static_cast<int>(std::floor(xmax)); ++gx) {
            const ImVec2 a = to_screen(static_cast<float>(gx), ymin);
            const ImVec2 b = to_screen(static_cast<float>(gx), ymax);
            dl->AddLine(a, b, (gx == 0) ? IM_COL32(150, 175, 210, 230) : IM_COL32(40, 50, 68, 120),
                        (gx == 0) ? 1.8f : 1.0f);
            if (gx != 0 && (gx % x_step == 0)) {
                char num_buf[16];
                std::snprintf(num_buf, sizeof(num_buf), "%d", gx);
                dl->AddText(ImVec2(a.x - 5.0f, origin.y + 4.0f), IM_COL32(150, 165, 190, 210), num_buf);
            }
        }
        for (int gy = static_cast<int>(std::ceil(ymin)); gy <= static_cast<int>(std::floor(ymax)); ++gy) {
            const ImVec2 a = to_screen(xmin, static_cast<float>(gy));
            const ImVec2 b = to_screen(xmax, static_cast<float>(gy));
            dl->AddLine(a, b, (gy == 0) ? IM_COL32(150, 175, 210, 230) : IM_COL32(40, 50, 68, 120),
                        (gy == 0) ? 1.8f : 1.0f);
            if (gy != 0 && (gy % y_step == 0)) {
                char num_buf[16];
                std::snprintf(num_buf, sizeof(num_buf), "%d", gy);
                dl->AddText(ImVec2(origin.x + 5.0f, a.y - 7.0f), IM_COL32(150, 165, 190, 210), num_buf);
            }
        }
        dl->AddText(ImVec2(origin.x + 4.0f, origin.y + 3.0f), IM_COL32(165, 180, 205, 220), "0");
        dl->AddText(ImVec2(canvas_p1.x - pad + 6.0f, origin.y - 8.0f), IM_COL32(175, 200, 235, 240), "x");
        dl->AddText(ImVec2(origin.x - 6.0f, canvas_p0.y + 6.0f), IM_COL32(175, 200, 235, 240), "y");

        // Egriler
        bool drew_curve = false;
        for (const auto & pc : plot_curves) {
            for (size_t i = 1; i < pc.pts.size(); ++i) {
                dl->AddLine(to_screen(pc.pts[i - 1].x, pc.pts[i - 1].y),
                            to_screen(pc.pts[i].x, pc.pts[i].y),
                            IM_COL32(80, 210, 255, 255), 2.4f);
                drew_curve = true;
            }
            if (!pc.label.empty() && !pc.pts.empty()) {
                const ImVec2 last = to_screen(pc.pts.back().x, pc.pts.back().y);
                dl->AddText(ImVec2(last.x + 6.0f, last.y - 10.0f), IM_COL32(120, 225, 255, 255), pc.label.c_str());
            }
        }

        // Egri bossa noktalari otomatik mavi egriyle birlestir
        if (!drew_curve && plot_pts.size() >= 2) {
            std::sort(plot_pts.begin(), plot_pts.end(), [](const PlotPt & a, const PlotPt & b) {
                return a.x < b.x;
            });
            for (size_t i = 1; i < plot_pts.size(); ++i) {
                dl->AddLine(to_screen(plot_pts[i - 1].x, plot_pts[i - 1].y),
                            to_screen(plot_pts[i].x, plot_pts[i].y),
                            IM_COL32(80, 210, 255, 255), 2.4f);
            }
        }
        for (const auto & pp : plot_pts) {
            const ImVec2 sp = to_screen(pp.x, pp.y);
            dl->AddCircleFilled(sp, 4.5f * g_dpi_scale, IM_COL32(255, 195, 70, 255));
            dl->AddText(ImVec2(sp.x + 7.0f, sp.y - 16.0f), IM_COL32(255, 225, 130, 255), pp.label.c_str());
        }
    } else if (mode == Mode::Vector) {
        // --- FIZIK VEKTOR & BILESKE KUVVET DIYAGRAMI ---
        float minx = 0.0f, maxx = 0.0f, miny = 0.0f, maxy = 0.0f;
        for (const auto & it : vec_items) {
            minx = std::min(minx, it.dx); maxx = std::max(maxx, it.dx);
            miny = std::min(miny, it.dy); maxy = std::max(maxy, it.dy);
        }
        const float span_x = std::max(2.0f, maxx - minx);
        const float span_y = std::max(2.0f, maxy - miny);
        const float scale  = std::min((canvas_size.x - 2.4f * pad) / span_x,
                                      (canvas_size.y - 2.4f * pad) / span_y);
        const float cx_world = 0.5f * (minx + maxx);
        const float cy_world = 0.5f * (miny + maxy);
        const float cx_scr   = 0.5f * (canvas_p0.x + canvas_p1.x);
        const float cy_scr   = 0.5f * (canvas_p0.y + canvas_p1.y);

        auto to_screen = [&](float wx, float wy) -> ImVec2 {
            return ImVec2(cx_scr + (wx - cx_world) * scale,
                          cy_scr - (wy - cy_world) * scale);
        };

        const ImVec2 orig = to_screen(0.0f, 0.0f);
        // Hafif pusula / eksen cizgileri
        dl->AddLine(ImVec2(canvas_p0.x + pad * 0.5f, orig.y), ImVec2(canvas_p1.x - pad * 0.5f, orig.y),
                    IM_COL32(65, 80, 105, 180), 1.2f);
        dl->AddLine(ImVec2(orig.x, canvas_p0.y + pad * 0.5f), ImVec2(orig.x, canvas_p1.y - pad * 0.5f),
                    IM_COL32(65, 80, 105, 180), 1.2f);
        dl->AddText(ImVec2(canvas_p1.x - pad * 0.5f - 28.0f, orig.y + 4.0f), IM_COL32(130, 150, 180, 200), "Dogu");
        dl->AddText(ImVec2(canvas_p0.x + pad * 0.5f + 4.0f,  orig.y + 4.0f), IM_COL32(130, 150, 180, 200), "Bati");
        dl->AddText(ImVec2(orig.x + 6.0f, canvas_p0.y + pad * 0.4f),         IM_COL32(130, 150, 180, 200), "Kuzey");

        for (const auto & it : vec_items) {
            const ImVec2 tip = to_screen(it.dx, it.dy);
            const ImU32 col = it.is_resultant ? IM_COL32(95, 240, 155, 255) : IM_COL32(255, 115, 115, 255);
            const ImU32 tcol = it.is_resultant ? IM_COL32(140, 255, 185, 255) : IM_COL32(255, 185, 165, 255);
            dl->AddLine(orig, tip, col, it.is_resultant ? 3.0f : 2.4f);

            const float ang = std::atan2(tip.y - orig.y, tip.x - orig.x);
            const float ah  = 11.0f * g_dpi_scale;
            const ImVec2 p1(tip.x - ah * std::cos(ang - 0.42f), tip.y - ah * std::sin(ang - 0.42f));
            const ImVec2 p2(tip.x - ah * std::cos(ang + 0.42f), tip.y - ah * std::sin(ang + 0.42f));
            dl->AddTriangleFilled(tip, p1, p2, col);

            std::string lbl = it.name;
            if (!it.is_resultant) {
                char mb[32];
                std::snprintf(mb, sizeof(mb), " (%.1f)", it.mag);
                lbl += mb;
            }
            const float raw_lx = tip.x + ((it.dx >= 0.0f) ? 8.0f : -75.0f * g_dpi_scale);
            const float raw_ly = tip.y + ((it.dy >= 0.0f) ? -18.0f : 8.0f);
            const float lx = std::clamp(raw_lx, canvas_p0.x + 6.0f, canvas_p1.x - 130.0f * g_dpi_scale);
            const float ly = std::clamp(raw_ly, canvas_p0.y + 6.0f, canvas_p1.y - 20.0f * g_dpi_scale);
            dl->AddText(ImVec2(lx, ly), tcol, lbl.c_str());
        }
        dl->AddCircleFilled(orig, 4.5f * g_dpi_scale, IM_COL32(235, 245, 255, 255));
    } else {
        // --- GEOMETRI DIYAGRAMI ---
        const float minx = auto_minx, maxx = auto_maxx, miny = auto_miny, maxy = auto_maxy;
        const float span_x = std::max(0.5f, maxx - minx);
        const float span_y = std::max(0.5f, maxy - miny);
        const float scale  = std::min((canvas_size.x - 2.0f * pad) / span_x,
                                      (canvas_size.y - 2.0f * pad) / span_y);
        const float cx_world = 0.5f * (minx + maxx);
        const float cy_world = 0.5f * (miny + maxy);
        const float cx_scr   = 0.5f * (canvas_p0.x + canvas_p1.x);
        const float cy_scr   = 0.5f * (canvas_p0.y + canvas_p1.y);

        auto to_screen = [&](const ImVec2 & w) -> ImVec2 {
            return ImVec2(cx_scr + (w.x - cx_world) * scale,
                          cy_scr - (w.y - cy_world) * scale);
        };

        // Dizi (["A","B","6 cm"]) veya nesne ({"from":"A","to":"B","label":"6 cm"}) okuyan yardimci
        auto parse_edge = [](const nlohmann::json & e, std::string & a, std::string & b, std::string & lbl) -> bool {
            lbl.clear();
            if (e.is_array() && e.size() >= 2 && e[0].is_string() && e[1].is_string()) {
                a = e[0].get<std::string>();
                b = e[1].get<std::string>();
                if (e.size() >= 3 && e[2].is_string()) lbl = e[2].get<std::string>();
                return true;
            }
            if (e.is_object()) {
                auto get_str = [&](const char * k1, const char * k2, const char * k3) -> std::string {
                    if (e.contains(k1) && e[k1].is_string()) return e[k1].get<std::string>();
                    if (k2 && e.contains(k2) && e[k2].is_string()) return e[k2].get<std::string>();
                    if (k3 && e.contains(k3) && e[k3].is_string()) return e[k3].get<std::string>();
                    return "";
                };
                a   = get_str("from", "a", "start");
                b   = get_str("to", "b", "end");
                lbl = get_str("label", "length", "name");
                return !a.empty() && !b.empty();
            }
            return false;
        };

        // 1. Cemberler
        if (j.contains("circles") && j["circles"].is_array()) {
            for (const auto & c : j["circles"]) {
                if (!c.is_object()) continue;
                float r = 0.0f;
                if (c.contains("radius")) ParseFlexNumber(c["radius"], r);
                if (r <= 0.0f) continue;
                if (c.contains("center") && c["center"].is_string()) {
                    const std::string cname = c["center"].get<std::string>();
                    if (wpts.count(cname)) {
                        dl->AddCircle(to_screen(wpts[cname]), r * scale, IM_COL32(90, 200, 255, 230), 64, 2.2f);
                    }
                } else if (c.contains("center") && c["center"].is_array() && c["center"].size() >= 2) {
                    float cx = 0.0f, cy = 0.0f;
                    if (ParseFlexNumber(c["center"][0], cx) && ParseFlexNumber(c["center"][1], cy)) {
                        dl->AddCircle(to_screen(ImVec2(cx, cy)), r * scale, IM_COL32(90, 200, 255, 230), 64, 2.2f);
                    }
                }
            }
        }

        // 2. Kenarlar / Dogru Parcalari (dizi + nesne destekli, cakisan etiket ofsetli)
        std::map<std::pair<std::string, std::string>, int> seg_label_count;
        if (j.contains("segments") && j["segments"].is_array()) {
            for (const auto & seg : j["segments"]) {
                std::string a, b, lbl;
                if (!parse_edge(seg, a, b, lbl)) continue;
                if (!wpts.count(a) || !wpts.count(b)) continue;
                const ImVec2 sa = to_screen(wpts[a]);
                const ImVec2 sb = to_screen(wpts[b]);
                dl->AddLine(sa, sb, IM_COL32(105, 220, 255, 255), 2.3f);
                if (!lbl.empty()) {
                    const auto key = (a < b) ? std::make_pair(a, b) : std::make_pair(b, a);
                    const int dup_idx = seg_label_count[key]++;
                    const float mx = 0.5f * (sa.x + sb.x);
                    const float my = 0.5f * (sa.y + sb.y);
                    float dx = sb.x - sa.x, dy = sb.y - sa.y;
                    const float len = std::max(1.0f, std::hypot(dx, dy));
                    const float nx = -dy / len, ny = dx / len;
                    const float side = (dup_idx % 2 == 0) ? 1.0f : -1.0f;
                    const float extra_y = (dup_idx / 2) * 16.0f * g_dpi_scale;
                    dl->AddText(ImVec2(mx + nx * 14.0f * side - 10.0f, my + ny * 14.0f * side - 8.0f + extra_y),
                                IM_COL32(255, 228, 130, 255), lbl.c_str());
                }
            }
        }

        // 3. Vektorler (Ok uclu — geometri icindeki kuvvetler icin, dizi + nesne destekli)
        if (j.contains("vectors") && j["vectors"].is_array()) {
            for (const auto & vec : j["vectors"]) {
                std::string a, b, lbl;
                if (!parse_edge(vec, a, b, lbl)) continue;
                if (!wpts.count(a) || !wpts.count(b)) continue;
                const ImVec2 sa = to_screen(wpts[a]);
                const ImVec2 sb = to_screen(wpts[b]);
                dl->AddLine(sa, sb, IM_COL32(255, 115, 115, 255), 2.6f);
                const float ang = std::atan2(sb.y - sa.y, sb.x - sa.x);
                const float ah = 10.0f;
                const ImVec2 p1(sb.x - ah * std::cos(ang - 0.45f), sb.y - ah * std::sin(ang - 0.45f));
                const ImVec2 p2(sb.x - ah * std::cos(ang + 0.45f), sb.y - ah * std::sin(ang + 0.45f));
                dl->AddTriangleFilled(sb, p1, p2, IM_COL32(255, 115, 115, 255));
                if (!lbl.empty()) {
                    dl->AddText(ImVec2(0.5f * (sa.x + sb.x) + 6.0f, 0.5f * (sa.y + sb.y) - 16.0f),
                                IM_COL32(255, 160, 160, 255), lbl.c_str());
                }
            }
        }

        // 4. Dik Aci Isaretleri (90 derece kare + nokta, dizi + nesne destekli)
        if (j.contains("right_angles") && j["right_angles"].is_array()) {
            for (const auto & ra : j["right_angles"]) {
                std::string p1, v, p2;
                if (ra.is_array() && ra.size() == 3 && ra[0].is_string() && ra[1].is_string() && ra[2].is_string()) {
                    p1 = ra[0].get<std::string>();
                    v  = ra[1].get<std::string>();
                    p2 = ra[2].get<std::string>();
                } else if (ra.is_object()) {
                    p1 = ra.value("from", ra.value("p1", ""));
                    v  = ra.value("at", ra.value("vertex", ""));
                    p2 = ra.value("to", ra.value("p2", ""));
                } else {
                    continue;
                }
                if (!wpts.count(p1) || !wpts.count(v) || !wpts.count(p2)) continue;
                const ImVec2 sv = to_screen(wpts[v]);
                const ImVec2 s1 = to_screen(wpts[p1]);
                const ImVec2 s2 = to_screen(wpts[p2]);
                const float l1 = std::max(1.0f, std::hypot(s1.x - sv.x, s1.y - sv.y));
                const float l2 = std::max(1.0f, std::hypot(s2.x - sv.x, s2.y - sv.y));
                const float sz = 14.0f;
                const ImVec2 u1((s1.x - sv.x) / l1 * sz, (s1.y - sv.y) / l1 * sz);
                const ImVec2 u2((s2.x - sv.x) / l2 * sz, (s2.y - sv.y) / l2 * sz);
                const ImVec2 c1(sv.x + u1.x, sv.y + u1.y);
                const ImVec2 c2(sv.x + u1.x + u2.x, sv.y + u1.y + u2.y);
                const ImVec2 c3(sv.x + u2.x, sv.y + u2.y);
                dl->AddLine(c1, c2, IM_COL32(110, 240, 150, 255), 1.8f);
                dl->AddLine(c2, c3, IM_COL32(110, 240, 150, 255), 1.8f);
                dl->AddCircleFilled(ImVec2(sv.x + 0.5f * (u1.x + u2.x), sv.y + 0.5f * (u1.y + u2.y)),
                                    2.0f, IM_COL32(110, 240, 150, 255));
            }
        }

        // 5. Aci Etiketleri
        if (j.contains("angles") && j["angles"].is_array()) {
            for (const auto & ag : j["angles"]) {
                const std::string at   = ag.value("at", "");
                const std::string from = ag.value("from", "");
                const std::string to   = ag.value("to", "");
                const std::string lbl  = ag.value("label", "");
                if (!wpts.count(at) || !wpts.count(from) || !wpts.count(to) || lbl.empty()) continue;
                const ImVec2 sv = to_screen(wpts[at]);
                const ImVec2 s1 = to_screen(wpts[from]);
                const ImVec2 s2 = to_screen(wpts[to]);
                const float l1 = std::max(1.0f, std::hypot(s1.x - sv.x, s1.y - sv.y));
                const float l2 = std::max(1.0f, std::hypot(s2.x - sv.x, s2.y - sv.y));
                const float bx = (s1.x - sv.x) / l1 + (s2.x - sv.x) / l2;
                const float by = (s1.y - sv.y) / l1 + (s2.y - sv.y) / l2;
                const float bl = std::max(0.01f, std::hypot(bx, by));
                dl->AddText(ImVec2(sv.x + (bx / bl) * 26.0f - 10.0f, sv.y + (by / bl) * 26.0f - 8.0f),
                            IM_COL32(140, 245, 175, 255), lbl.c_str());
            }
        }

        // 6. Kose Noktalari ve Harf Etiketleri
        for (const auto & [name, wp] : wpts) {
            const ImVec2 sp = to_screen(wp);
            dl->AddCircleFilled(sp, 4.0f, IM_COL32(255, 255, 255, 255));
            const float dx = sp.x - cx_scr;
            const float dy = sp.y - cy_scr;
            const float d  = std::max(1.0f, std::hypot(dx, dy));
            dl->AddText(ImVec2(sp.x + (dx / d) * 14.0f - 4.0f, sp.y + (dy / d) * 14.0f - 8.0f),
                        IM_COL32(235, 245, 255, 255), name.c_str());
        }
    }

    dl->PopClipRect();
    ImGui::EndChild();
    ImGui::PopStyleColor(2);
    ImGui::PopID();
    return true;
}

// Blok seviyesi Markdown (```diagram```, ```kod```, # başlık, - madde, --- ayraç, **kalın**, `kod`)
void RenderMarkdown(const std::string & text, int msg_id) {
    ImGui::PushID(msg_id);

    size_t start     = 0;
    bool   in_code   = false;
    int    block_idx = 0;
    std::string code_lang;
    std::string code_buf;

    auto flush_code_block = [&](bool is_closed) {
        std::string norm_lang = code_lang;
        while (!norm_lang.empty() && (norm_lang.front() == ' ' || norm_lang.front() == '\t')) norm_lang.erase(norm_lang.begin());
        while (!norm_lang.empty() && (norm_lang.back() == ' ' || norm_lang.back() == '\t' || norm_lang.back() == '\r')) norm_lang.pop_back();
        std::transform(norm_lang.begin(), norm_lang.end(), norm_lang.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });

        if (norm_lang.rfind("diagram", 0) == 0 && RenderDiagram(code_buf, block_idx, is_closed)) {
            block_idx++;
            code_buf.clear();
            code_lang.clear();
            return;
        }
        // ```markdown / ```md / ```text / ```txt bloklarını kod kutusu yerine normal akıcı metin olarak bas
        if (norm_lang == "markdown" || norm_lang == "md" || norm_lang == "text" || norm_lang == "txt") {
            size_t p = 0;
            while (p <= code_buf.size()) {
                const size_t eol = code_buf.find('\n', p);
                std::string ln = (eol == std::string::npos) ? code_buf.substr(p) : code_buf.substr(p, eol - p);
                if (!ln.empty() && ln.back() == '\r') ln.pop_back();
                if (!ln.empty()) {
                    RenderInlineMarkdown(ln);
                } else {
                    ImGui::Spacing();
                }
                if (eol == std::string::npos) break;
                p = eol + 1;
            }
            block_idx++;
            code_buf.clear();
            code_lang.clear();
            return;
        }
        ImGui::PushID(block_idx++);
        ImGui::PushStyleColor(ImGuiCol_ChildBg, ImVec4(0.055f, 0.065f, 0.085f, 1.0f));
        ImGui::PushStyleColor(ImGuiCol_Border,  ImVec4(0.22f, 0.28f, 0.38f, 1.0f));

        // Kod bloğunun yüksekliğini satır sayısına göre hesapla
        int lines = 1;
        for (char c : code_buf) {
            if (c == '\n') ++lines;
        }
        const float line_h = ImGui::GetTextLineHeight() + 3.0f;
        const float inner_h = std::max(line_h * 1.6f, static_cast<float>(lines) * line_h + 10.0f);
        const float box_h   = 40.0f * g_dpi_scale + inner_h;

        ImGui::BeginChild("CodeBlock", ImVec2(0.0f, box_h), ImGuiChildFlags_Borders);
        ImGui::TextColored(ImVec4(0.55f, 0.72f, 0.95f, 1.0f), "%s",
                           norm_lang.empty() ? "code" : norm_lang.c_str());
        ImGui::SameLine(ImGui::GetContentRegionAvail().x - 75.0f * g_dpi_scale);
        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.18f, 0.24f, 0.34f, 1.0f));
        if (ImGui::SmallButton("Kopyala")) {
            ImGui::SetClipboardText(code_buf.c_str());
        }
        ImGui::PopStyleColor();
        ImGui::Separator();

        if (g_font_mono) ImGui::PushFont(g_font_mono);
        ImGui::PushStyleColor(ImGuiCol_FrameBg, ImVec4(0.0f, 0.0f, 0.0f, 0.0f));
        ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.84f, 0.95f, 0.86f, 1.0f));
        ImGui::InputTextMultiline("##code_sel", code_buf.data(), code_buf.size() + 1,
                                  ImVec2(-FLT_MIN, inner_h),
                                  ImGuiInputTextFlags_ReadOnly);
        ImGui::PopStyleColor(2);
        if (g_font_mono) ImGui::PopFont();

        ImGui::EndChild();
        ImGui::PopStyleColor(2);
        ImGui::PopID();
        code_buf.clear();
        code_lang.clear();
    };

    while (start <= text.size()) {
        size_t nl = text.find('\n', start);
        std::string line = (nl == std::string::npos) ? text.substr(start) : text.substr(start, nl - start);
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }

        if (line.rfind("```", 0) == 0) {
            if (!in_code) {
                in_code   = true;
                code_lang = line.substr(3);
                code_buf.clear();
            } else {
                in_code = false;
                flush_code_block(true);
            }
        } else if (in_code) {
            if (!code_buf.empty()) code_buf += '\n';
            code_buf += line;
        } else if (line == "---" || line == "***") {
            ImGui::Separator();
        } else if (line.rfind("#### ", 0) == 0 || line.rfind("### ", 0) == 0 || line.rfind("## ", 0) == 0 || line.rfind("# ", 0) == 0) {
            const size_t sp = line.find(' ');
            const std::string heading = (sp != std::string::npos) ? line.substr(sp + 1) : line;
            if (g_font_bold) ImGui::PushFont(g_font_bold);
            ImGui::TextColored(ImVec4(0.55f, 0.82f, 1.0f, 1.0f), "%s", heading.c_str());
            if (g_font_bold) ImGui::PopFont();
        } else if (line.rfind("- ", 0) == 0 || line.rfind("* ", 0) == 0) {
            ImGui::Bullet();
            ImGui::SameLine();
            RenderInlineMarkdown(line.substr(2));
        } else if (!line.empty()) {
            RenderInlineMarkdown(line);
        } else {
            ImGui::Spacing();
        }

        if (nl == std::string::npos) break;
        start = nl + 1;
    }

    // Streaming sırasında kapanmamış kod bloğu varsa canlı göster
    if (in_code && !code_buf.empty()) {
        flush_code_block(false);
    }

    ImGui::PopID();
}

} // namespace

int WINAPI WinMain(HINSTANCE hInstance, HINSTANCE, LPSTR, int) {
    // 2K / 4K High-DPI monitörlerde keskin ölçekleme
    ImGui_ImplWin32_EnableDpiAwareness();

    WNDCLASSEXW wc = {
        sizeof(wc), CS_CLASSDC, WndProc, 0L, 0L,
        hInstance, nullptr, nullptr, nullptr, nullptr,
        L"MiniAIWindowClass", nullptr
    };
    RegisterClassExW(&wc);

    HWND hwnd = CreateWindowW(
        wc.lpszClassName, L"MiniAI — Hiyerarsik Mikro-LoRA & Katmanli Bellek",
        WS_OVERLAPPEDWINDOW, 100, 80, 1440, 880,
        nullptr, nullptr, wc.hInstance, nullptr);

    if (!CreateDeviceD3D(hwnd)) {
        CleanupDeviceD3D();
        UnregisterClassW(wc.lpszClassName, wc.hInstance);
        return 1;
    }

    g_dpi_scale = ImGui_ImplWin32_GetDpiScaleForHwnd(hwnd);
    if (g_dpi_scale < 1.0f) g_dpi_scale = 1.0f;

    ShowWindow(hwnd, SW_SHOWDEFAULT);
    UpdateWindow(hwnd);

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO & io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    io.IniFilename = nullptr; // Temiz calisma, diskte imgui.ini biriktirme

    // Turkce + Ders Kitabi Matematik/Fizik (Yunan, Us/Alt Indis, Ok, Kok, Integral) Unicode araliklari
    static const ImWchar kTurkishRanges[] = {
        0x0020, 0x00FF,
        0x0100, 0x017F,
        0x0370, 0x03FF,
        0x2010, 0x2027,
        0x2070, 0x209F,
        0x2190, 0x22FF,
        0,
    };
    if (GetFileAttributesA("C:\\Windows\\Fonts\\segoeui.ttf") != INVALID_FILE_ATTRIBUTES) {
        g_font_regular = io.Fonts->AddFontFromFileTTF("C:\\Windows\\Fonts\\segoeui.ttf", 17.5f * g_dpi_scale, nullptr, kTurkishRanges);
    }
    if (GetFileAttributesA("C:\\Windows\\Fonts\\segoeuib.ttf") != INVALID_FILE_ATTRIBUTES) {
        g_font_bold = io.Fonts->AddFontFromFileTTF("C:\\Windows\\Fonts\\segoeuib.ttf", 17.5f * g_dpi_scale, nullptr, kTurkishRanges);
    }
    if (GetFileAttributesA("C:\\Windows\\Fonts\\consola.ttf") != INVALID_FILE_ATTRIBUTES) {
        g_font_mono = io.Fonts->AddFontFromFileTTF("C:\\Windows\\Fonts\\consola.ttf", 15.5f * g_dpi_scale, nullptr, kTurkishRanges);
    }

    ApplyModernDarkStyle();
    ImGui::GetStyle().ScaleAllSizes(g_dpi_scale);

    ImGui_ImplWin32_Init(hwnd);
    ImGui_ImplDX11_Init(g_pd3dDevice, g_pd3dDeviceContext);

    AppState app;
    app.start_init_async();

    char input_buf[2048] = {};
    bool done            = false;

    while (!done) {
        MSG msg;
        while (PeekMessageW(&msg, nullptr, 0U, 0U, PM_REMOVE)) {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
            if (msg.message == WM_QUIT) {
                done = true;
            }
        }
        if (done) break;

        if (g_ResizeWidth != 0 && g_ResizeHeight != 0) {
            CleanupRenderTarget();
            g_pSwapChain->ResizeBuffers(0, g_ResizeWidth, g_ResizeHeight, DXGI_FORMAT_UNKNOWN, 0);
            g_ResizeWidth = g_ResizeHeight = 0;
            CreateRenderTarget();
        }

        ImGui_ImplDX11_NewFrame();
        ImGui_ImplWin32_NewFrame();
        ImGui::NewFrame();

        // Tam pencere ana kapsayici
        ImGui::SetNextWindowPos(ImVec2(0, 0));
        ImGui::SetNextWindowSize(io.DisplaySize);
        ImGui::Begin("MiniAI_Root", nullptr,
                     ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize |
                     ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoCollapse |
                     ImGuiWindowFlags_NoBringToFrontOnFocus);

        std::string status_copy;
        std::vector<UiMessage> log_copy;
        std::vector<miniai::LoraManifest> cat_copy;
        std::map<std::string, miniai::ModuleState> states_copy;
        miniai::ProjectMemory mem_copy;
        {
            std::lock_guard<std::mutex> lk(app.ui_mtx);
            status_copy = app.status_text;
            log_copy    = app.chat_log;
            cat_copy    = app.catalog_cache;
            states_copy = app.states_cache;
            mem_copy    = app.memory_cache;
        }

        // --- UST DURUM CUBUGU ---
        ImGui::TextColored(ImVec4(0.42f, 0.72f, 1.00f, 1.0f), "MiniAI");
        ImGui::SameLine();
        ImGui::TextDisabled("|");
        ImGui::SameLine();
        const ImVec4 status_col = app.ready
            ? (app.busy ? ImVec4(1.0f, 0.78f, 0.28f, 1.0f) : ImVec4(0.35f, 0.88f, 0.50f, 1.0f))
            : ImVec4(1.0f, 0.75f, 0.30f, 1.0f);
        ImGui::TextColored(status_col, "%s", status_copy.c_str());

        ImGui::SameLine(ImGui::GetContentRegionAvail().x - 245.0f * g_dpi_scale);
        ImGui::BeginDisabled(!app.ready || app.busy);
        if (ImGui::Button("Kartus Tara", ImVec2(115.0f * g_dpi_scale, 0))) {
            app.lora_mgr->scan_directory(app.config.loras_dir);
            std::lock_guard<std::mutex> lk(app.ui_mtx);
            app.refresh_caches_locked();
        }
        ImGui::SameLine();
        if (ImGui::Button("Bellegi Sil", ImVec2(115.0f * g_dpi_scale, 0))) {
            app.ctx_mgr->reset();
            std::lock_guard<std::mutex> lk(app.ui_mtx);
            app.chat_log.clear();
            app.refresh_caches_locked();
        }
        ImGui::EndDisabled();

        ImGui::Separator();

        // --- 3 PANELLI ANA DUZEN (2K/4K DPI uyumlu) ---
        const float total_w = ImGui::GetContentRegionAvail().x;
        const float total_h = ImGui::GetContentRegionAvail().y;
        const float left_w  = std::clamp(total_w * 0.21f, 250.0f * g_dpi_scale, 340.0f * g_dpi_scale);
        const float right_w = std::clamp(total_w * 0.23f, 270.0f * g_dpi_scale, 380.0f * g_dpi_scale);
        const float mid_w   = std::max(320.0f * g_dpi_scale, total_w - left_w - right_w - 16.0f * g_dpi_scale);

        // 1. SOL PANEL: LoRA Kartus Durum Tablosu
        ImGui::BeginChild("LeftPanel", ImVec2(left_w, total_h), ImGuiChildFlags_Borders);
        ImGui::TextColored(ImVec4(0.65f, 0.80f, 1.0f, 1.0f), "Mikro-LoRA Kartuslari (%zu)", cat_copy.size());
        ImGui::Separator();
        for (const auto & m : cat_copy) {
            std::string st_name = "SLEEPING";
            int idle_t = 0;
            auto it = states_copy.find(m.path);
            if (it != states_copy.end()) {
                st_name = it->second.state;
                idle_t  = it->second.idle_turns;
            }

            ImVec4 col = ImVec4(0.55f, 0.58f, 0.65f, 1.0f); // SLEEPING
            if (st_name == "ACTIVE")       col = ImVec4(0.30f, 0.90f, 0.48f, 1.0f);
            else if (st_name == "STANDBY") col = ImVec4(1.00f, 0.78f, 0.28f, 1.0f);

            ImGui::PushID(m.path.c_str());
            ImGui::TextColored(col, "[%s]", st_name.c_str());
            ImGui::SameLine();
            if (m.has_weights) {
                ImGui::TextColored(ImVec4(0.45f, 0.82f, 1.0f, 1.0f), "GGUF");
            } else {
                ImGui::TextDisabled("Manifest");
            }
            ImGui::TextWrapped("%s", m.path.c_str());
            ImGui::TextDisabled("Bos tur: %d / %d", idle_t, app.config.sleep_ttl_turns);
            ImGui::Separator();
            ImGui::PopID();
        }
        ImGui::EndChild();

        ImGui::SameLine();

        // 2. ORTA PANEL: Canli Sohbet + Mesaj Girisi
        static bool show_math_bar = true;
        static bool refocus_input = false;
        ImGui::BeginChild("CenterPanel", ImVec2(mid_w, total_h), ImGuiChildFlags_Borders);
        const float input_area_h = (show_math_bar ? 82.0f : 46.0f) * g_dpi_scale;
        ImGui::BeginChild("ChatScroll", ImVec2(0, ImGui::GetContentRegionAvail().y - input_area_h), false);

        static std::map<size_t, bool> select_mode;
        if (log_copy.empty()) {
            select_mode.clear();
            ImGui::TextDisabled("Bir soru veya gorev yazin; MiniAI uygun uzman kartusunu otomatik sececektir...");
        }

        auto render_selectable_box = [](const char * id, const std::string & raw_txt) {
            std::string clean = PrettifyMathText(raw_txt);
            int lines = 1;
            const float avail_w = std::max(200.0f, ImGui::GetContentRegionAvail().x);
            const float avg_char_w = std::max(6.0f, ImGui::GetTextLineHeight() * 0.48f);
            const int chars_per_line = std::max(24, static_cast<int>(avail_w / avg_char_w));
            int cur_len = 0;
            for (char c : clean) {
                if (c == '\n') {
                    ++lines;
                    cur_len = 0;
                } else if (++cur_len >= chars_per_line) {
                    ++lines;
                    cur_len = 0;
                }
            }
            const float box_h = std::min(460.0f * g_dpi_scale,
                                         std::max(ImGui::GetTextLineHeight() * 2.2f,
                                                  static_cast<float>(lines + 1) * (ImGui::GetTextLineHeight() + 3.0f)));
            ImGui::PushStyleColor(ImGuiCol_FrameBg, ImVec4(0.08f, 0.10f, 0.14f, 1.0f));
            ImGui::InputTextMultiline(id, clean.data(), clean.size() + 1,
                                      ImVec2(-FLT_MIN, box_h),
                                      ImGuiInputTextFlags_ReadOnly);
            ImGui::PopStyleColor();
        };

        for (size_t i = 0; i < log_copy.size(); ++i) {
            const auto & item = log_copy[i];
            ImGui::PushID(static_cast<int>(i));
            bool & is_sel = select_mode[i];
            if (item.is_user) {
                if (g_font_bold) ImGui::PushFont(g_font_bold);
                ImGui::TextColored(ImVec4(0.45f, 0.78f, 1.0f, 1.0f), "Sen:");
                if (g_font_bold) ImGui::PopFont();
                if (!item.text.empty()) {
                    ImGui::SameLine(ImGui::GetContentRegionAvail().x - 124.0f * g_dpi_scale);
                    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.16f, 0.20f, 0.27f, 1.0f));
                    if (ImGui::SmallButton(is_sel ? "Tamam" : "Sec")) {
                        is_sel = !is_sel;
                    }
                    ImGui::SameLine();
                    if (ImGui::SmallButton("Kopyala")) {
                        ImGui::SetClipboardText(item.text.c_str());
                    }
                    ImGui::PopStyleColor();
                }
                if (is_sel) {
                    render_selectable_box("##user_sel", item.text);
                } else {
                    ImGui::TextWrapped("%s", item.text.c_str());
                }
            } else {
                if (g_font_bold) ImGui::PushFont(g_font_bold);
                ImGui::TextColored(ImVec4(0.40f, 0.92f, 0.58f, 1.0f), "MiniAI:");
                if (g_font_bold) ImGui::PopFont();
                if (!item.meta.empty()) {
                    ImGui::SameLine();
                    ImGui::TextDisabled("[%s]", item.meta.c_str());
                }
                if (!item.text.empty()) {
                    ImGui::SameLine(ImGui::GetContentRegionAvail().x - 124.0f * g_dpi_scale);
                    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.16f, 0.20f, 0.27f, 1.0f));
                    if (ImGui::SmallButton(is_sel ? "Tamam" : "Sec")) {
                        is_sel = !is_sel;
                    }
                    ImGui::SameLine();
                    if (ImGui::SmallButton("Kopyala")) {
                        ImGui::SetClipboardText(PrettifyMathText(item.text).c_str());
                    }
                    ImGui::PopStyleColor();
                }
                if (is_sel) {
                    render_selectable_box("##ai_sel", item.text);
                } else {
                    RenderMarkdown(item.text, static_cast<int>(i));
                }
            }
            ImGui::Spacing();
            ImGui::Separator();
            ImGui::Spacing();
            ImGui::PopID();
        }

        if (app.scroll_to_bottom.exchange(false)) {
            ImGui::SetScrollHereY(1.0f);
        }
        ImGui::EndChild();

        ImGui::Separator();

        // Hazir Matematik & Fizik Sembol Cubugu (fx ile acilip kapanir)
        ImGui::BeginDisabled(!app.ready || app.busy);
        if (show_math_bar) {
            struct MathSym { const char * label; const char * insert; };
            static const MathSym kSyms[] = {
                {"x²", "^2"}, {"x³", "^3"}, {"√()", "√()"}, {"a/b", "/"},
                {"π", "π"}, {"°", "°"}, {"Δ", "Δ"}, {"θ", "θ"},
                {"±", "±"}, {"≤", "≤"}, {"≥", "≥"}, {"≠", "≠"},
                {"×", "×"}, {"∞", "∞"}, {"∫", "∫"}, {"∑", "∑"}
            };
            ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.15f, 0.19f, 0.27f, 1.0f));
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.24f, 0.34f, 0.50f, 1.0f));
            for (size_t si = 0; si < sizeof(kSyms) / sizeof(kSyms[0]); ++si) {
                if (si > 0) ImGui::SameLine(0.0f, 4.0f * g_dpi_scale);
                if (ImGui::SmallButton(kSyms[si].label)) {
                    const size_t cur_len = std::strlen(input_buf);
                    const size_t ins_len = std::strlen(kSyms[si].insert);
                    if (cur_len + ins_len + 1 < sizeof(input_buf)) {
                        std::memcpy(input_buf + cur_len, kSyms[si].insert, ins_len + 1);
                    }
                    refocus_input = true;
                }
            }
            ImGui::PopStyleColor(2);
        }

        // Mesaj Giris Kutusu + fx Toggle + Gonder
        const float fx_btn_w   = 38.0f * g_dpi_scale;
        const float send_btn_w = 92.0f * g_dpi_scale;
        ImGui::PushStyleColor(ImGuiCol_Button, show_math_bar ? ImVec4(0.22f, 0.42f, 0.72f, 1.0f) : ImVec4(0.16f, 0.20f, 0.27f, 1.0f));
        if (ImGui::Button("fx", ImVec2(fx_btn_w, 0))) {
            show_math_bar = !show_math_bar;
        }
        ImGui::PopStyleColor();
        ImGui::SameLine();
        ImGui::SetNextItemWidth(ImGui::GetContentRegionAvail().x - send_btn_w - 8.0f);
        if (refocus_input) {
            ImGui::SetKeyboardFocusHere();
            refocus_input = false;
        }
        bool submit = ImGui::InputTextWithHint(
            "##chat_input", "Mesajinizi yazin ve Enter'a basin...",
            input_buf, sizeof(input_buf), ImGuiInputTextFlags_EnterReturnsTrue);
        ImGui::SameLine();
        if (ImGui::Button(app.busy ? "..." : "Gonder", ImVec2(send_btn_w, 0))) {
            submit = true;
        }
        if (submit && input_buf[0] != '\0') {
            std::string msg_text(input_buf);
            input_buf[0] = '\0';
            app.send_message_async(std::move(msg_text));
            refocus_input = true;
        }
        ImGui::EndDisabled();
        ImGui::EndChild();

        ImGui::SameLine();

        // 3. SAG PANEL: Canli LMDB Proje Bellegi
        ImGui::BeginChild("RightPanel", ImVec2(right_w, total_h), ImGuiChildFlags_Borders);
        ImGui::TextColored(ImVec4(0.65f, 0.80f, 1.0f, 1.0f), "LMDB Proje Bellegi");
        ImGui::Separator();

        ImGui::TextColored(ImVec4(0.95f, 0.80f, 0.40f, 1.0f), "Ana Baglam");
        ImGui::TextWrapped("%s", mem_copy.root_context.empty() ? "(henuz tanimlanmadi)" : mem_copy.root_context.c_str());
        ImGui::Spacing();

        ImGui::TextColored(ImVec4(0.95f, 0.80f, 0.40f, 1.0f), "Kullanici Profili");
        ImGui::TextWrapped("%s", mem_copy.user_profile.style.empty() ? "(henuz olusmadi)" : mem_copy.user_profile.style.c_str());
        ImGui::Spacing();
        ImGui::Separator();

        ImGui::TextColored(ImVec4(0.40f, 0.92f, 0.58f, 1.0f), "Onaylanan Kararlar (%zu)", mem_copy.decisions.size());
        if (mem_copy.decisions.empty()) {
            ImGui::TextDisabled("(yok)");
        } else {
            for (const auto & [k, v] : mem_copy.decisions) {
                ImGui::BulletText("%s: %s", k.c_str(), v.c_str());
            }
        }

        if (!mem_copy.cold_archive.empty()) {
            ImGui::Spacing();
            ImGui::Separator();
            ImGui::TextColored(ImVec4(0.85f, 0.55f, 0.55f, 1.0f), "Soguk Arsiv (%zu)", mem_copy.cold_archive.size());
            for (const auto & a : mem_copy.cold_archive) {
                ImGui::TextWrapped("* %s: '%s' -> '%s'", a.key.c_str(), a.old_value.c_str(), a.replaced_by.c_str());
            }
        }
        ImGui::EndChild();

        ImGui::End();

        // Render
        ImGui::Render();
        const float clear_color[4] = {0.08f, 0.09f, 0.11f, 1.0f};
        g_pd3dDeviceContext->OMSetRenderTargets(1, &g_mainRenderTargetView, nullptr);
        g_pd3dDeviceContext->ClearRenderTargetView(g_mainRenderTargetView, clear_color);
        ImGui_ImplDX11_RenderDrawData(ImGui::GetDrawData());
        g_pSwapChain->Present(1, 0); // VSync acik (dusuk GPU kullanimi)
    }

    ImGui_ImplDX11_Shutdown();
    ImGui_ImplWin32_Shutdown();
    ImGui::DestroyContext();
    CleanupDeviceD3D();
    DestroyWindow(hwnd);
    UnregisterClassW(wc.lpszClassName, wc.hInstance);
    return 0;
}
