#pragma once

#include "miniai/inference_engine.hpp"
#include "miniai/lora_manager.hpp"

#include <cstddef>
#include <string>
#include <vector>

namespace miniai {

struct RouteDecision {
    std::string              selected_path; // ör. "network/switch/cisco_ios" veya "NONE"
    std::vector<std::string> candidates;    // BM25 ön-filtreden geçen adaylar
    double                   route_ms = 0.0;
};

// Karar 2 & 5: Soyut Router arayüzü (ileride ön-filtreye CPU embedding takılabilir)
class IRouter {
public:
    virtual ~IRouter() = default;

    virtual RouteDecision route(const std::string & user_query,
                                const std::vector<LoraManifest> & catalog,
                                const std::string & current_active_path) = 0;
};

// BM25/Etiket Ön-Filtre + Base Model Dinamik GBNF (temp=0) Yönlendirici
class CatalogRouter final : public IRouter {
public:
    explicit CatalogRouter(IInferenceEngine & engine, size_t max_candidates = 8);

    RouteDecision route(const std::string & user_query,
                        const std::vector<LoraManifest> & catalog,
                        const std::string & current_active_path) override;

private:
    std::vector<LoraManifest> prefilter_bm25(const std::string & query,
                                             const std::vector<LoraManifest> & catalog,
                                             const std::string & current_active_path) const;

    IInferenceEngine & engine_;
    size_t             max_candidates_;
};

} // namespace miniai
