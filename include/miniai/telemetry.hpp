#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace miniai {

struct TurnMetric {
    std::string timestamp;
    std::string app = "gui";
    std::string route_path;
    bool        switched         = false;
    bool        weights_attached = false;
    std::string curriculum;

    double      router_ms        = 0.0;
    double      lora_switch_ms   = 0.0;
    double      prefill_ms       = 0.0;
    double      gen_ms           = 0.0;
    double      reconcile_ms     = 0.0;
    double      total_ms         = 0.0;

    int32_t     prompt_tokens    = 0;
    int32_t     generated_tokens = 0;
    double      gen_tps          = 0.0;

    bool        has_diagram      = false;
    bool        diagram_ok       = false;
    double      ram_mb           = 0.0;
    std::string error;
};

struct TelemetrySummary {
    size_t                         total_turns      = 0;
    size_t                         error_count      = 0;
    size_t                         diagram_turns    = 0;
    size_t                         diagram_ok_turns = 0;
    double                         avg_gen_tps      = 0.0;
    double                         avg_router_ms    = 0.0;
    double                         avg_total_ms     = 0.0;
    double                         peak_ram_mb      = 0.0;
    std::map<std::string, size_t>  route_counts;
    std::vector<std::string>       recent_errors;
};

// Soyut Beta Benchmark / Telemetri arayüzü (0 VRAM)
class ITelemetryLogger {
public:
    virtual ~ITelemetryLogger() = default;
    virtual void log_turn(TurnMetric metric) = 0;
    virtual void log_error(const std::string & app,
                           const std::string & stage,
                           const std::string & message) = 0;
};

class JsonlTelemetryLogger final : public ITelemetryLogger {
public:
    void configure(const std::string & file_path, bool enabled);
    bool is_enabled() const { return enabled_; }

    void log_turn(TurnMetric metric) override;
    void log_error(const std::string & app,
                   const std::string & stage,
                   const std::string & message) override;

    static double           current_process_ram_mb();
    static TelemetrySummary summarize(const std::string & file_path);
    static std::string      format_summary(const TelemetrySummary & s);

private:
    static std::string now_iso8601();
    void append_json_line(const std::string & line);

    mutable std::mutex mtx_;
    std::string        file_path_ = "C:\\MiniAI\\data\\logs\\beta_metrics.jsonl";
    bool               enabled_   = true;
};

} // namespace miniai
