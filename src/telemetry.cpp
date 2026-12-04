#include "miniai/telemetry.hpp"

#include "nlohmann/json.hpp"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#endif

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>

namespace miniai {

using json = nlohmann::json;

void JsonlTelemetryLogger::configure(const std::string & file_path, bool enabled) {
    std::lock_guard<std::mutex> lk(mtx_);
    file_path_ = file_path;
    enabled_   = enabled;
}

std::string JsonlTelemetryLogger::now_iso8601() {
    const auto now = std::chrono::system_clock::now();
    const std::time_t tt = std::chrono::system_clock::to_time_t(now);
    std::tm tm_local{};
#ifdef _WIN32
    localtime_s(&tm_local, &tt);
#else
    localtime_r(&tt, &tm_local);
#endif
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%04d-%02d-%02dT%02d:%02d:%02d",
                  tm_local.tm_year + 1900, tm_local.tm_mon + 1, tm_local.tm_mday,
                  tm_local.tm_hour, tm_local.tm_min, tm_local.tm_sec);
    return buf;
}

double JsonlTelemetryLogger::current_process_ram_mb() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS pmc{};
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
        return static_cast<double>(pmc.WorkingSetSize) / (1024.0 * 1024.0);
    }
#endif
    return 0.0;
}

void JsonlTelemetryLogger::append_json_line(const std::string & line) {
    std::lock_guard<std::mutex> lk(mtx_);
    if (!enabled_ || file_path_.empty()) {
        return;
    }
    try {
        const auto parent = std::filesystem::path(file_path_).parent_path();
        if (!parent.empty()) {
            std::filesystem::create_directories(parent);
        }
        std::ofstream ofs(file_path_, std::ios::app);
        if (ofs.good()) {
            ofs << line << "\n";
        }
    } catch (...) {
        // Telemetri hatası asla ana uygulamayı kesmemeli
    }
}

void JsonlTelemetryLogger::log_turn(TurnMetric m) {
    if (!enabled_) return;
    if (m.timestamp.empty()) m.timestamp = now_iso8601();
    if (m.ram_mb <= 0.0)     m.ram_mb    = current_process_ram_mb();

    auto r2 = [](double v) { return std::round(v * 100.0) / 100.0; };

    const json j = {
        {"event", "turn"},
        {"timestamp", m.timestamp},
        {"app", m.app},
        {"route_path", m.route_path},
        {"switched", m.switched},
        {"weights_attached", m.weights_attached},
        {"curriculum", m.curriculum},
        {"router_ms", r2(m.router_ms)},
        {"lora_switch_ms", r2(m.lora_switch_ms)},
        {"prefill_ms", r2(m.prefill_ms)},
        {"gen_ms", r2(m.gen_ms)},
        {"reconcile_ms", r2(m.reconcile_ms)},
        {"total_ms", r2(m.total_ms)},
        {"prompt_tokens", m.prompt_tokens},
        {"generated_tokens", m.generated_tokens},
        {"gen_tps", r2(m.gen_tps)},
        {"has_diagram", m.has_diagram},
        {"diagram_ok", m.diagram_ok},
        {"ram_mb", r2(m.ram_mb)},
        {"error", m.error}
    };
    append_json_line(j.dump());
}

void JsonlTelemetryLogger::log_error(const std::string & app,
                                     const std::string & stage,
                                     const std::string & message) {
    if (!enabled_) return;
    const json j = {
        {"event", "error"},
        {"timestamp", now_iso8601()},
        {"app", app},
        {"stage", stage},
        {"ram_mb", std::round(current_process_ram_mb() * 100.0) / 100.0},
        {"error", message}
    };
    append_json_line(j.dump());
}

TelemetrySummary JsonlTelemetryLogger::summarize(const std::string & file_path) {
    TelemetrySummary s;
    std::ifstream ifs(file_path);
    if (!ifs.is_open()) {
        return s;
    }

    double sum_tps       = 0.0;
    size_t tps_count     = 0;
    double sum_router_ms = 0.0;
    double sum_total_ms  = 0.0;

    std::string line;
    while (std::getline(ifs, line)) {
        if (line.empty()) continue;
        try {
            const json j = json::parse(line);
            const std::string ev  = j.value("event", "turn");
            const std::string err = j.value("error", "");
            const double ram      = j.value("ram_mb", 0.0);
            s.peak_ram_mb = std::max(s.peak_ram_mb, ram);

            if (!err.empty()) {
                s.error_count++;
                const std::string ts = j.value("timestamp", "");
                const std::string st = j.value("stage", j.value("route_path", ""));
                s.recent_errors.push_back("[" + ts + "] (" + st + ") " + err);
                if (s.recent_errors.size() > 10) {
                    s.recent_errors.erase(s.recent_errors.begin());
                }
            }

            if (ev == "turn") {
                s.total_turns++;
                const double tps = j.value("gen_tps", 0.0);
                if (tps > 0.0) {
                    sum_tps += tps;
                    tps_count++;
                }
                sum_router_ms += j.value("router_ms", 0.0);
                sum_total_ms  += j.value("total_ms", 0.0);

                const std::string rp = j.value("route_path", "NONE");
                s.route_counts[rp]++;

                if (j.value("has_diagram", false)) {
                    s.diagram_turns++;
                    if (j.value("diagram_ok", false)) {
                        s.diagram_ok_turns++;
                    }
                }
            }
        } catch (...) {
            // Bozuk satırı atla
        }
    }

    if (tps_count > 0)     s.avg_gen_tps   = sum_tps / static_cast<double>(tps_count);
    if (s.total_turns > 0) {
        s.avg_router_ms = sum_router_ms / static_cast<double>(s.total_turns);
        s.avg_total_ms  = sum_total_ms / static_cast<double>(s.total_turns);
    }
    return s;
}

std::string JsonlTelemetryLogger::format_summary(const TelemetrySummary & s) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(1);
    oss << "=== MiniAI Beta Benchmark & Performans Ozeti ===\n";
    oss << "Toplam Tur       : " << s.total_turns << "\n";
    oss << "Toplam Hata      : " << s.error_count << "\n";
    oss << "Ortalama Hiz     : " << s.avg_gen_tps << " t/s\n";
    oss << "Ort. Router Sure : " << s.avg_router_ms << " ms\n";
    oss << "Ort. Toplam Sure : " << s.avg_total_ms << " ms\n";
    oss << "Tepe RAM (Surec) : " << s.peak_ram_mb << " MB\n";
    if (s.diagram_turns > 0) {
        const double pct = 100.0 * static_cast<double>(s.diagram_ok_turns) / static_cast<double>(s.diagram_turns);
        oss << "Diyagram Basari  : " << s.diagram_ok_turns << "/" << s.diagram_turns << " (%" << pct << ")\n";
    } else {
        oss << "Diyagram Basari  : (henuz diyagram turu yok)\n";
    }
    if (!s.route_counts.empty()) {
        oss << "\nKartus Kullanim Dagilimi:\n";
        for (const auto & [k, v] : s.route_counts) {
            oss << "  - " << k << ": " << v << " tur\n";
        }
    }
    if (!s.recent_errors.empty()) {
        oss << "\nSon Hatalar:\n";
        for (const auto & e : s.recent_errors) {
            oss << "  ! " << e << "\n";
        }
    }
    return oss.str();
}

} // namespace miniai
