#pragma once

#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace miniai {

struct CurriculumMatch {
    int                      grade = 0;       // 1..12
    std::string              level;           // İlkokul | Ortaokul | Lise
    std::string              program;         // Türkiye Yüzyılı Maarif Modeli (2026-2027) vb.
    std::string              pedagogy;        // Yaş/sınıf pedagojik kısıtı
    std::string              subject_key;     // ör. "matematik", "tarih" (boşsa sınıf geneli)
    std::string              subject_name;    // ör. "Matematik"
    std::vector<std::string> themes;          // Resmi 2026 ünite/tema listesi
    std::vector<std::string> outcomes;        // Resmi 2026 MEB öğrenme çıktıları (kod + özet)
};

// Karar 5: Soyut müfredat sağlayıcı arayüzü (ileride başka ülke/yıl müfredatları eklenebilir)
class ICurriculumProvider {
public:
    virtual ~ICurriculumProvider() = default;

    virtual bool                           load(const std::string & json_path) = 0;
    virtual bool                           is_loaded() const = 0;
    virtual std::optional<CurriculumMatch> match_query(const std::string & user_query) const = 0;
    virtual std::string                    format_context_block(const CurriculumMatch & match) const = 0;
};

// 0 VRAM, milisaniye altı JSON tabanlı dinamik MEB müfredat motoru
class JsonCurriculumProvider final : public ICurriculumProvider {
public:
    JsonCurriculumProvider();
    ~JsonCurriculumProvider() override;

    JsonCurriculumProvider(const JsonCurriculumProvider &) = delete;
    JsonCurriculumProvider & operator=(const JsonCurriculumProvider &) = delete;

    bool                           load(const std::string & json_path) override;
    bool                           is_loaded() const override;
    std::optional<CurriculumMatch> match_query(const std::string & user_query) const override;
    std::string                    format_context_block(const CurriculumMatch & match) const override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace miniai
