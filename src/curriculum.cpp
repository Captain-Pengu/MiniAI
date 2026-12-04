#include "miniai/curriculum.hpp"

#include "nlohmann/json.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <regex>
#include <sstream>

namespace miniai {

using json = nlohmann::json;

namespace {

// Türkçe harfleri küçük harfe normalize eder (eşleştirme için hızlı UTF-8 katlama)
std::string fold_turkish_lower(const std::string & s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        // UTF-8 Türkçe büyük harfler: Ç(C3 87), Ğ(C4 9E), İ(C4 B0), Ö(C3 96), Ş(C5 9E), Ü(C3 9C)
        if (i + 1 < s.size()) {
            const unsigned char c2 = static_cast<unsigned char>(s[i + 1]);
            if (c == 0xC3 && c2 == 0x87) { out += "\xC3\xA7"; ++i; continue; } // Ç -> ç
            if (c == 0xC4 && c2 == 0x9E) { out += "\xC4\x9F"; ++i; continue; } // Ğ -> ğ
            if (c == 0xC4 && c2 == 0xB0) { out += "i";        ++i; continue; } // İ -> i
            if (c == 0xC3 && c2 == 0x96) { out += "\xC3\xB6"; ++i; continue; } // Ö -> ö
            if (c == 0xC5 && c2 == 0x9E) { out += "\xC5\x9F"; ++i; continue; } // Ş -> ş
            if (c == 0xC3 && c2 == 0x9C) { out += "\xC3\xBC"; ++i; continue; } // Ü -> ü
        }
        if (c == 'I') {
            out += "\xC4\xB1"; // I -> ı
        } else if (c >= 'A' && c <= 'Z') {
            out.push_back(static_cast<char>(c - 'A' + 'a'));
        } else {
            out.push_back(static_cast<char>(c));
        }
    }
    return out;
}

int detect_grade(const std::string & lower_q) {
    // 1) Açık sınıf numarası: "1. sınıf", "12.sinif", "6 sınıf", "9.sınıf"
    static const std::regex re_grade(R"((?:^|[^0-9])(1[0-2]|[1-9])\s*\.?\s*(?:s[ıi]n[ıi]f|snf))");
    std::smatch m;
    if (std::regex_search(lower_q, m, re_grade)) {
        try {
            const int g = std::stoi(m[1].str());
            if (g >= 1 && g <= 12) return g;
        } catch (...) {}
    }

    // 2) Sınav kısaltmaları (LGS -> 8, YKS/AYT/TYT -> 12)
    if (lower_q.find("lgs") != std::string::npos) return 8;
    if (lower_q.find("ayt") != std::string::npos ||
        lower_q.find("tyt") != std::string::npos ||
        lower_q.find("yks") != std::string::npos) {
        return 12;
    }

    return 0;
}

} // namespace

struct SubjectData {
    std::string              key;
    std::string              name;
    std::vector<std::string> keywords;
    std::vector<std::string> themes;
    std::vector<std::string> outcomes;
};

struct GradeData {
    int                              grade = 0;
    std::string                      level;
    std::string                      program;
    std::string                      pedagogy;
    std::map<std::string, SubjectData> subjects;
};

struct JsonCurriculumProvider::Impl {
    bool                      loaded = false;
    std::string               title;
    std::map<int, GradeData>  grades;
};

JsonCurriculumProvider::JsonCurriculumProvider() : impl_(std::make_unique<Impl>()) {}

JsonCurriculumProvider::~JsonCurriculumProvider() = default;

bool JsonCurriculumProvider::load(const std::string & json_path) {
    impl_->loaded = false;
    impl_->grades.clear();

    if (!std::filesystem::exists(json_path)) {
        std::fprintf(stderr, "[MiniAI][Curriculum] Dosya bulunamadi: %s\n", json_path.c_str());
        return false;
    }

    try {
        std::ifstream ifs(json_path);
        const json j = json::parse(ifs);
        impl_->title = j.value("title", "MEB Mufredati");

        if (!j.contains("grades") || !j["grades"].is_object()) {
            return false;
        }

        for (const auto & [g_str, g_obj] : j["grades"].items()) {
            const int g_num = std::stoi(g_str);
            GradeData gd;
            gd.grade    = g_num;
            gd.level    = g_obj.value("level", "");
            gd.program  = g_obj.value("program", "");
            gd.pedagogy = g_obj.value("pedagogy", "");

            if (g_obj.contains("subjects") && g_obj["subjects"].is_object()) {
                for (const auto & [s_key, s_obj] : g_obj["subjects"].items()) {
                    SubjectData sd;
                    sd.key  = s_key;
                    sd.name = s_obj.value("name", s_key);
                    if (s_obj.contains("keywords") && s_obj["keywords"].is_array()) {
                        for (const auto & kw : s_obj["keywords"]) {
                            if (kw.is_string()) {
                                sd.keywords.push_back(fold_turkish_lower(kw.get<std::string>()));
                            }
                        }
                    }
                    if (s_obj.contains("themes") && s_obj["themes"].is_array()) {
                        for (const auto & th : s_obj["themes"]) {
                            if (th.is_string()) {
                                sd.themes.push_back(th.get<std::string>());
                            }
                        }
                    }
                    if (s_obj.contains("outcomes") && s_obj["outcomes"].is_array()) {
                        for (const auto & oc : s_obj["outcomes"]) {
                            if (oc.is_string()) {
                                sd.outcomes.push_back(oc.get<std::string>());
                            }
                        }
                    }
                    gd.subjects[s_key] = std::move(sd);
                }
            }
            impl_->grades[g_num] = std::move(gd);
        }

        impl_->loaded = !impl_->grades.empty();
        return impl_->loaded;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "[MiniAI][Curriculum] JSON parse hatasi: %s\n", e.what());
        return false;
    }
}

bool JsonCurriculumProvider::is_loaded() const {
    return impl_->loaded;
}

std::optional<CurriculumMatch> JsonCurriculumProvider::match_query(const std::string & user_query) const {
    if (!impl_->loaded || user_query.empty()) {
        return std::nullopt;
    }

    const std::string lower_q = fold_turkish_lower(user_query);
    const int grade = detect_grade(lower_q);
    if (grade <= 0) {
        return std::nullopt;
    }

    auto g_it = impl_->grades.find(grade);
    if (g_it == impl_->grades.end()) {
        return std::nullopt;
    }

    const auto & gd = g_it->second;
    CurriculumMatch match;
    match.grade    = gd.grade;
    match.level    = gd.level;
    match.program  = gd.program;
    match.pedagogy = gd.pedagogy;

    // En çok anahtar kelime eşleşen dersi seç
    int best_score = 0;
    const SubjectData * best_sub = nullptr;
    for (const auto & [s_key, sd] : gd.subjects) {
        int score = 0;
        for (const auto & kw : sd.keywords) {
            if (!kw.empty() && lower_q.find(kw) != std::string::npos) {
                score += (kw.size() >= 6) ? 2 : 1;
            }
        }
        if (score > best_score) {
            best_score = score;
            best_sub   = &sd;
        }
    }

    if (best_sub != nullptr) {
        match.subject_key  = best_sub->key;
        match.subject_name = best_sub->name;
        match.themes       = best_sub->themes;
        match.outcomes     = best_sub->outcomes;
    }

    return match;
}

std::string JsonCurriculumProvider::format_context_block(const CurriculumMatch & match) const {
    std::ostringstream out;
    out << "[AKTIF MUFREDAT BAGLAMI — " << match.grade << ". Sinif (" << match.level << ")]\n";
    out << "Program: " << match.program << "\n";
    out << "Pedagojik Kural: " << match.pedagogy << "\n";
    if (!match.subject_name.empty()) {
        out << "Ders: " << match.subject_name << "\n";
        if (!match.themes.empty()) {
            out << "Resmi 2026 Temalar/Uniteler:\n";
            for (const auto & th : match.themes) {
                out << "- " << th << "\n";
            }
        }
        if (!match.outcomes.empty()) {
            out << "Resmi 2026 Ogrenme Ciktilari (Kazanima uygun soru/cozum uret):\n";
            const size_t lim = std::min<size_t>(6, match.outcomes.size());
            for (size_t i = 0; i < lim; ++i) {
                out << "- " << match.outcomes[i] << "\n";
            }
        }
    }
    return out.str();
}

} // namespace miniai
