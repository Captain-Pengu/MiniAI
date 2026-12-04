#include "miniai/router.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace miniai {

namespace {

std::string normalize_tr_ascii(const std::string & text) {
    std::string out;
    out.reserve(text.size());
    for (size_t i = 0; i < text.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(text[i]);
        if (c == 0xC4 && i + 1 < text.size()) {
            const unsigned char c2 = static_cast<unsigned char>(text[i + 1]);
            if (c2 == 0x9E || c2 == 0x9F) { out.push_back('g'); ++i; continue; } // Ğ/ğ
            if (c2 == 0xB0 || c2 == 0xB1) { out.push_back('i'); ++i; continue; } // İ/ı
        } else if (c == 0xC5 && i + 1 < text.size()) {
            const unsigned char c2 = static_cast<unsigned char>(text[i + 1]);
            if (c2 == 0x9E || c2 == 0x9F) { out.push_back('s'); ++i; continue; } // Ş/ş
        } else if (c == 0xC3 && i + 1 < text.size()) {
            const unsigned char c2 = static_cast<unsigned char>(text[i + 1]);
            if (c2 == 0x87 || c2 == 0xA7) { out.push_back('c'); ++i; continue; } // Ç/ç
            if (c2 == 0x96 || c2 == 0xB6) { out.push_back('o'); ++i; continue; } // Ö/ö
            if (c2 == 0x9C || c2 == 0xBC) { out.push_back('u'); ++i; continue; } // Ü/ü
        }
        out.push_back(static_cast<char>(std::tolower(c)));
    }
    return out;
}

std::vector<std::string> tokenize_words(const std::string & text) {
    const std::string norm = normalize_tr_ascii(text);
    std::vector<std::string> out;
    std::string cur;
    for (unsigned char ch : norm) {
        if (std::isalnum(ch)) {
            cur.push_back(static_cast<char>(ch));
        } else if (!cur.empty()) {
            if (cur.size() >= 2) {
                out.push_back(cur);
            }
            cur.clear();
        }
    }
    if (cur.size() >= 2) {
        out.push_back(cur);
    }
    return out;
}

bool has_math_formula_syntax(const std::string & text) {
    return text.find('^') != std::string::npos ||
           text.find('=') != std::string::npos ||
           text.find("f(") != std::string::npos ||
           text.find("sqrt") != std::string::npos;
}

std::string build_dynamic_gbnf(const std::vector<LoraManifest> & candidates) {
    std::ostringstream g;
    g << "root ::= ";
    for (const auto & c : candidates) {
        g << "\"" << c.path << "\" | ";
    }
    g << "\"NONE\"";
    return g.str();
}

} // namespace

CatalogRouter::CatalogRouter(IInferenceEngine & engine, size_t max_candidates)
    : engine_(engine), max_candidates_(max_candidates) {}

std::vector<LoraManifest> CatalogRouter::prefilter_bm25(
    const std::string & query,
    const std::vector<LoraManifest> & catalog,
    const std::string & current_active_path) const {

    if (catalog.empty()) {
        return {};
    }

    const auto q_tokens = tokenize_words(query);
    if (q_tokens.empty()) {
        return {};
    }

    // Basit ve hızlı C++ içi BM25 + anahtar kelime puanlama (0 VRAM)
    const size_t N = catalog.size();
    std::vector<std::unordered_map<std::string, int>> doc_tf(N);
    std::unordered_map<std::string, int> df;
    double avg_len = 0.0;

    for (size_t i = 0; i < N; ++i) {
        std::string blob = catalog[i].path + " " + catalog[i].description + " ";
        for (const auto & kw : catalog[i].keywords) {
            // Anahtar kelimelere ekstra ağırlık (2x)
            blob += kw + " " + kw + " ";
        }
        const auto words = tokenize_words(blob);
        avg_len += static_cast<double>(words.size());

        std::unordered_set<std::string> seen;
        for (const auto & w : words) {
            doc_tf[i][w] += 1;
            if (seen.insert(w).second) {
                df[w] += 1;
            }
        }
    }
    avg_len = (N > 0) ? (avg_len / static_cast<double>(N)) : 1.0;

    constexpr double k1 = 1.5;
    constexpr double b  = 0.75;

    std::vector<std::pair<double, size_t>> scored;
    scored.reserve(N);
    double max_raw_score = 0.0;

    for (size_t i = 0; i < N; ++i) {
        double score = 0.0;
        double dl    = 0.0;
        for (const auto & [w, cnt] : doc_tf[i]) {
            dl += static_cast<double>(cnt);
        }

        for (const auto & qt : q_tokens) {
            auto tf_it = doc_tf[i].find(qt);
            if (tf_it != doc_tf[i].end()) {
                const double tf  = static_cast<double>(tf_it->second);
                const double dfv = static_cast<double>(df[qt]);
                const double idf = std::log((static_cast<double>(N) - dfv + 0.5) / (dfv + 0.5) + 1.0);
                score += idf * ((tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * (dl / avg_len))));
                continue;
            }
            // Türkçe sondan eklemeli kök/önek eşleşmesi (ör. "denklemini" -> "denklem", "turevini" -> "turev")
            if (qt.size() >= 4) {
                double best_stem = 0.0;
                for (const auto & [dw, cnt] : doc_tf[i]) {
                    if (dw.size() < 4) continue;
                    const bool prefix_match = (qt.rfind(dw, 0) == 0) || (dw.rfind(qt, 0) == 0);
                    if (!prefix_match) continue;
                    const double tf  = static_cast<double>(cnt);
                    const double dfv = static_cast<double>(df[dw]);
                    const double idf = std::log((static_cast<double>(N) - dfv + 0.5) / (dfv + 0.5) + 1.0);
                    const double s   = 0.85 * idf * ((tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * (dl / avg_len))));
                    if (s > best_stem) best_stem = s;
                }
                score += best_stem;
            }
        }

        if (score > max_raw_score) {
            max_raw_score = score;
        }

        // Aktif dal (Sticky) aday listesinde mutlaka korunsun
        if (!current_active_path.empty() && catalog[i].path == current_active_path) {
            score += 0.5;
        }
        scored.emplace_back(score, i);
    }

    // Sembolik denklem/formül içeren (ör. "x^2 - 5x + 6 = 0") ama anahtar kelimesi olmayan sorularda
    // katalog küçükse tüm adayları Base Model Router'a sun (GBNF yine gerekirse NONE seçebilir)
    const bool symbolic_fallback = (max_raw_score <= 0.0) && has_math_formula_syntax(query);
    if (max_raw_score <= 0.0 && current_active_path.empty() && !symbolic_fallback) {
        return {};
    }

    std::sort(scored.begin(), scored.end(), [](const auto & a, const auto & b) {
        return a.first > b.first;
    });

    std::vector<LoraManifest> top;
    const size_t limit = std::min(max_candidates_, scored.size());
    top.reserve(limit);
    for (size_t i = 0; i < limit; ++i) {
        if (scored[i].first > 0.0 || symbolic_fallback) {
            top.push_back(catalog[scored[i].second]);
        }
    }
    return top;
}

RouteDecision CatalogRouter::route(const std::string & user_query,
                                   const std::vector<LoraManifest> & catalog,
                                   const std::string & current_active_path) {
    const auto t0 = std::chrono::steady_clock::now();
    RouteDecision decision;

    if (catalog.empty()) {
        decision.selected_path = "NONE";
        return decision;
    }

    const auto candidates = prefilter_bm25(user_query, catalog, current_active_path);
    if (candidates.empty()) {
        decision.selected_path = "NONE";
        const auto t1 = std::chrono::steady_clock::now();
        decision.route_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return decision;
    }
    for (const auto & c : candidates) {
        decision.candidates.push_back(c.path);
    }

    std::ostringstream prompt;
    prompt << "Katalog:\n";
    for (const auto & c : candidates) {
        prompt << "- " << c.path << ": " << c.description;
        if (!c.keywords.empty()) {
            prompt << " [";
            for (size_t i = 0; i < c.keywords.size(); ++i) {
                if (i > 0) prompt << ", ";
                prompt << c.keywords[i];
            }
            prompt << "]";
        }
        prompt << "\n";
    }
    prompt << "- NONE: Genel sohbet, ozet/hatirlatma veya katalogdaki hicbir uzmanlik dalini gerektirmeyen sorular\n\n";

    if (!current_active_path.empty()) {
        prompt << "Su an aktif olan uzmanlik dali: " << current_active_path << "\n";
        prompt << "(Not: Kullanici mevcut uzmanlik konusunda devam ediyorsa aktif dali koru; konu degistiyse veya genel sohbet/hatirlatma sorusuysa uygun dali veya NONE sec.)\n\n";
    }

    prompt << "Kullanici sorusu: " << user_query << "\nSecilen yol:";

    std::vector<ChatMessage> msgs = {
        {"system", "Sen bir hiyerarsik katalog yonlendiricisisin. Kullanicinin sorusuna en uygun tek yolu sec ve sadece yolu yaz."},
        {"user", prompt.str()}
    };

    GenerateOptions opts;
    opts.max_tokens         = 32;
    opts.temperature        = 0.0f; // Router her zaman deterministik!
    opts.grammar_gbnf       = build_dynamic_gbnf(candidates);
    opts.clear_kv_before    = true;
    opts.bypass_active_lora = true; // Router her zaman saf Base Model uzerinde calisir

    const auto res = engine_.generate(msgs, opts);
    decision.selected_path = res.text;

    const auto t1 = std::chrono::steady_clock::now();
    decision.route_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return decision;
}

} // namespace miniai
