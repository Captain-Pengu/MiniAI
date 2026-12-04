# MiniAI — Düşük VRAM, Hiyerarşik Mikro-LoRA ve Katmanlı Bellek Motoru

> **Durum:** Mimari Tasarım (Blueprint) — Kodlamaya geçmeden önce temel kararları ve sınırları sabitleyen ana doküman.

---

## 1. Vizyon ve Problem Tanımı

Günümüzdeki büyük yapay zekâ modelleri yüksek VRAM tüketimi nedeniyle bulut şirketlerine bağımlıdır. **MiniAI**, dev monolitik bir model çalıştırmak yerine üç prensibi birleştirerek **4–6 GB VRAM** seviyesindeki standart tüketici donanımlarında yüksek uzmanlık ve tutarlı uzun dönemli hafıza sunmayı hedefler:

1. **Küçük ve Sabit Base Model:** 3B–4B parametreli (`Q4_K_M` quantized) hafif bir çekirdek model VRAM'de sabit kalır.
2. **Hiyerarşik Mikro-LoRA Kartuşları:** Geniş alanlar yerine yalnızca hedef uzmanlığı içeren tekil mikro-LoRA'lar (ör. `network/switch/cisco_ios`) ihtiyaç anında takılıp çıkarılır.
3. **İnsan Hafızası Mantığında Sıcak/Soğuk Bellek:** Ham sohbet yığını yerine **Ana Proje + Karar Defteri + Kullanıcı Profili** dinamik NoSQL (LMDB) üzerinde tutulur; aktif bağlam RAM'de sıkıştırılmış olarak yaşar.

---

## 2. Hedef Donanım ve VRAM Bütçesi

Ürün **4–6 GB VRAM** hedefiyle tasarlanır (geliştirme ve yerel LoRA eğitimi 12 GB RTX 5070 Ti üzerinde yapılacaktır).

| Bileşen | Konum | Hedef Bellek | Not |
| :--- | :--- | :---: | :--- |
| Base Model (3B–4B, `Q4_K_M`) | VRAM | ~2.5 GB | Sabit kalır (`Qwen3-4B-Instruct-2507`) |
| KV-Cache (4K–8K bağlam) | VRAM | ~0.5 – 1.0 GB | Sıcak bağlam (~500–800 token) + üretim |
| Aktif Tekil Mikro-LoRA (`r=8`/`r=16`) | VRAM | ~15 – 40 MB | Katman birleştirme yok; yalnızca hedef yaprak |
| Hazırda Bekleyen (Standby) LoRA'lar | RAM | ~50 – 150 MB | Son 3 mesajda kullanılanlar |
| Katalog + BM25 + LMDB Bellek | RAM / Disk | ~50 – 100 MB | 0 VRAM tüketimi |
| **Toplam VRAM** | **GPU** | **~2.6 – 3.7 GB** | **4–6 GB sınırında güvenli marj** |

---

## 3. Sistem Mimarisi (Uçtan Uca Akış)

```mermaid
flowchart TD
    U["Kullanıcı Mesajı"] --> S["Durum Kontrolü (Sticky Route & LoRA Tablosu)"]
    S -->|Aynı Dal| KV_KEEP["KV-Cache Koru"]
    S -->|Yeni / Belirsiz Konu| BM25["BM25 Ön-Filtre (0 VRAM, RAM İçi)"]
    BM25 --> GBNF["Base Model + GBNF Grammar Router"]
    GBNF --> LORA_MGR["LoRA Yaşam Döngüsü (VRAM / RAM / Disk)"]
    LORA_MGR --> KV_RESET["KV-Cache Temizle & Sıcak Bağlamı Yeniden Isıt (~100 ms)"]
    KV_KEEP --> INF["Inference (Base Model + Aktif Tekil LoRA)"]
    KV_RESET --> INF
    INF --> OUT["Kullanıcıya Yanıt"]
    OUT -.->|Asenkron Arka Plan| BG["Karar & Profil Çıkarıcı + NoSQL Tazeleme (LMDB)"]
    BG -.-> TTL["3-Mesaj Kullanım Sayacı & LoRA Uyutma"]
```

---

## 4. Kilitlenen 5 Temel Mimari Karar

### Karar 1: Tek Dil ve Sıfır Köprü (C++20)
- **Runtime Dili:** Tamamen **C++20** (tek çalıştırılabilir binary, diller arası IPC/FFI/HTTP köprüsü yok).
- **Bağımlılıklar (Minimal):**
  - `llama.cpp` (`libllama`): Doğrudan in-process inference, LoRA tak-çıkar, KV-Cache yönetimi ve GBNF gramer kısıtı.
  - `LMDB`: Gömülü, sunucusuz, yüksek hızlı NoSQL/KV motoru.
  - `nlohmann/json`: Header-only JSON işleme.
- **Not:** LoRA kartuşlarının *eğitimi* (offline üretim hattı) runtime'ın dışındadır; motor yalnızca üretilmiş standart `.gguf` kartuşlarını tüketir.

---

### Karar 2: Hiyerarşik Katalog Router (Halüsinasyonsuz)
- **Ağaç Yapısı:** Uzmanlıklar hiyerarşik yollarla tanımlanır (`network/switch/cisco_ios`, `network/switch/aruba_cx`, `network/router/mikrotik`).
- **Üst Katman Birleştirme Yok:** Hız ve kaynak verimliliği için üst dallar (`network` + `switch`) üst üste bindirilmez; yalnızca hedef tekil LoRA (`cisco_ios`) yüklenir.
- **İki Aşamalı Yönlendirme:**
  1. **Ön-Filtre (RAM, <1 ms):** Katalog büyüdüğünde C++ içi BM25/etiket puanlaması en olası 5–8 adayı süzer.
  2. **Base Model + GBNF Grammar:** Base modele yalnızca aday yollar sunulur; `llama.cpp` GBNF grameri modeli sadece geçerli bir yol (veya `NONE`) döndürmeye zorlar. Katalog dışı yol uydurması matematiksel olarak engellenir.
- **Sticky Route:** Aktif sohbet aynı dalda devam ediyorsa her mesajda gereksiz yeniden yönlendirme yapılmaz.
- **Soyutlama:** Router `IRouter` arayüzü arkasında tutulur (ileride gerekirse ön-filtreye CPU embedding eklenebilir).

---

### Karar 3: Sıcak/Soğuk NoSQL Bellek ve LoRA Uyku Protokolü

#### A. Sıcak Bağlam Bloğu (~500–800 Token)
Modelin önüne ham 50 mesajlık geçmiş yerine sıkıştırılmış, yüksek sinyalli 4 parça gider:
1. **Ana Bağlam (Sabit Sıcak):** Projenin amacı ve temel hedefleri (hiç uyumaz).
2. **Karar Defteri (LMDB → RAM):** Onaylanmış teknik/tasarım kararları.
3. **Kullanıcı Profili (LMDB → RAM):** Sohbetteki üslup, tempo ve çalışma tercihleri.
4. **Kısa Süreli Hafıza (RAM):** Yalnızca son 3–5 ham mesaj.

#### B. Arka Plan Karar Tazeleme (Reconciliation)
- Model yanıtı kullanıcıya verildikten sonra, kullanıcı yeni mesajını yazarken **arka planda asenkron** bir geçiş çalışır.
- Yeni bir karar veya kullanıcı fikri tespit edildiğinde, mevcut NoSQL karar yapısı **yeniden gözden geçirilip tazelenir** (çelişen eski kararlar güncellenir veya soğuk arşive alınır).

#### C. 3-Durumlu LoRA Yaşam Döngüsü (3 Mesaj Kuralı)
Her sohbet turundan önce C++ tarafındaki hafif durum tablosu kontrol edilir:
- **`ACTIVE` (VRAM):** O an takılı tekil LoRA.
- **`STANDBY` (RAM):** Son 3 mesaj içinde kullanılmış ancak o an aktif olmayan LoRA (hızlı geri yükleme).
- **`SLEEPING` (Disk):** Arka arkaya **3 mesaj** boyunca kullanılmayan LoRA RAM'den de düşürülür; yalnızca LMDB/katalogda `sleeping` olarak görünür.

#### D. Örnek LMDB (NoSQL) Belge Şeması
```json
{
  "project_id": "proj_miniai_01",
  "root_context": "4-6 GB VRAM için tek dil C++20, hiyerarşik mikro-LoRA ve sıcak/soğuk bellekli YZ motoru.",
  "user_profile": {
    "style": "temkinli, mimari odaklı, doğrudan iletişim",
    "preferences": ["tek dil", "sıfır köprü", "gereksiz karmaşıklıktan kaçınma"]
  },
  "decisions": {
    "runtime_language": "C++20",
    "vram_target_gb": "4-6",
    "lora_loading": "leaf_only",
    "router": "catalog_bm25_gbnf",
    "memory_update": "async_background_reconcile",
    "lora_sleep_ttl_turns": 3
  },
  "module_states": {
    "network/switch/cisco_ios": { "state": "ACTIVE", "idle_turns": 0 },
    "network/router/mikrotik": { "state": "STANDBY", "idle_turns": 2 },
    "software/cpp/cmake": { "state": "SLEEPING", "idle_turns": 5 }
  }
}
```

---

### Karar 4: Base Model, Kartuş Formatı ve KV-Cache Kuralı

- **Seçilen Base Model (Faz 0 Adayı):** **`Qwen3-4B-Instruct-2507`** (`Q4_K_M`, ~2.5 GB VRAM) — saf Instruct (thinking kapalı), güçlü Türkçe & JSON/karar mantığı ve oturmuş `llama.cpp` LoRA desteği. Faz 0 gerçek donanım ölçümü sonrası kesinleştirilecektir.
- **Standart Kartuş Klasörü:**
  ```text
  loras/
  └── network/
      └── switch/
          └── cisco_ios/
              ├── adapter.gguf     # r=8 veya r=16 (~15–40 MB)
              └── manifest.json    # path, base_model_id, keywords, description, version
  ```
- **KV-Cache Kuralı:**
  - Aynı LoRA'da devam edilirken KV-Cache korunur.
  - Farklı bir LoRA'ya geçildiğinde, eski ağırlık uzayına ait KV-Cache **sıfırlanır** ve ~500–800 tokenlık sıkıştırılmış Sıcak Bağlam yeni LoRA ile tek seferde yeniden okutulur (GPU prefill ≈ 50–150 ms).

---

### Karar 5: Genişletilebilirlik (Modüler ve Tak-Çalıştır Mimari)
Proje ilk günden büyümeye ve yeni yetenekler eklenmeye açık tasarlanır:
- **Arayüz Tabanlı Soyutlama:** Çekirdekteki her ana bileşen kendi C++ arayüzü (`IInferenceEngine`, `IRouter`, `IMemoryStore`, `ILoraManager`) arkasında durur. İleride LMDB yerine başka bir NoSQL motoru, BM25 yerine embedding ön-filtre veya farklı bir inference backend'i takılmak istendiğinde geri kalan sistem değişmez.
- **UI'dan Bağımsız Çekirdek Kütüphane (`miniai_core`):** Motor, kullanıcı arayüzünden tamamen ayrık bir kütüphane olarak derlenir. İlk aşamada hafif bir CLI (terminal) ile çalışır; ileride masaüstü GUI, lokal HTTP/WebSocket servisi veya başka bir C++ uygulamasına gömülü SDK olarak sıfır mimari değişiklikle bağlanabilir.
- **Derleme Gerektirmeyen Genişleme:** Yeni mikro-LoRA kartuşları ve konu dalları yalnızca klasör/manifest eklenerek sisteme dahil edilir; ileride eklenebilecek dış araçlar/eklentiler (ör. gerçek ağ cihazından canlı çıktı alma gibi `ITool` uzantıları) için çekirdekte temiz kanca (hook) noktaları bırakılır.

---

## 5. Planlanan Proje Yapısı (Kodlama Aşaması İçin)

```text
MiniAI/
├── README.md                 # Bu mimari tasarım dokümanı
├── CMakeLists.txt            # C++20 + CUDA + llama.cpp + LMDB derleme tanımı
├── external/                 # llama.cpp, lmdb, nlohmann-json (alt modüller)
├── include/miniai/
│   ├── inference_engine.hpp  # llama.cpp RAII sarmalayıcı + KV-Cache kontrolü
│   ├── lora_manager.hpp      # Kartuş tarama + ACTIVE/STANDBY/SLEEPING (TTL=3)
│   ├── router.hpp            # IRouter + BM25 + GBNF katalog yönlendirici
│   └── memory_store.hpp      # LMDB sıcak/soğuk bellek + arka plan tazeleyici
├── src/                      # C++20 implementasyonları
├── loras/                    # Tak-çalıştır mikro-LoRA kartuşları
└── data/                     # LMDB veritabanı dosyaları
```

---

## 6. Aşamalı Geliştirme Yol Haritası

- **Faz 0 — Ortam ve Base Model Doğrulaması (Tamamlandı):** Git, VS Build Tools (C++), CMake, CUDA 13.5 kurulumu; `Qwen3-4B-Instruct-2507` (`Q4_K_M`, 2.32 GiB) üzerinde gerçek donanım hızı (`pp512: 6164 t/s`, `tg128: 113.9 t/s`) ve `temp=0` + GBNF yönlendirme doğrulandı.
- **Faz 1 — Çekirdek Motor (Tamamlandı):**
  - Proje tüm araçların kolay erişimi için `C:\MiniAI` kök dizinine taşındı (`models/`, `external/`, `include/miniai/`, `src/`, `loras/`, `data/`).
  - `llama.cpp` kaynak kodu `external/llama.cpp` altına eklendi ve `CMakeLists.txt` ile **CUDA 13.5 (`sm_120a`) + MSVC** üzerinden statik bağlandı.
  - UI'dan bağımsız `miniai_core` kütüphanesi (`IInferenceEngine` soyut arayüzü + `LlamaEngine` RAII C++20 sarmalayıcı) ve `miniai.exe` CLI test uygulaması yazıldı.
  - **Karşılaşılan ve çözülen 2 sorun:** (1) Yeni kurulan CUDA 13.5 için `CUDA_PATH`/`CUDA_PATH_V13_5` ortam değişkenleri yenilendi; (2) `CMAKE_CXX_STANDARD 20` global verildiğinde `llama.cpp` içindeki `u8"..."` (`char8_t`) derleme hatası verdi — C++20 yalnızca `miniai_core` ve `miniai` hedeflerine sınırlandırılarak çözüldü.
  - **Doğrulama (`miniai.exe --selftest`):** GBNF + `temp=0` katalog yönlendirici `network/switch/cisco_ios` sonucunu hatasız döndürdü; KV-Cache temizleme sonrası Türkçe teknik yanıt **2653.8 t/s prompt / 118.5 t/s üretim** hızıyla üretildi.
- **Faz 2 — Sıcak/Soğuk Bellek (Tamamlandı):**
  - `external/lmdb` (gömülü, sunucusuz NoSQL) ve `external/nlohmann/json.hpp` (tek header JSON) eklendi; `CMakeLists.txt` içinde statik `lmdb` hedefi oluşturuldu.
  - Soyut `IMemoryStore` arayüzü ve thread-safe RAII `LmdbMemoryStore` (`include/miniai/memory_store.hpp`, `src/memory_store.cpp`) yazıldı.
  - `ContextManager` (`include/miniai/context_manager.hpp`, `src/context_manager.cpp`) ile sıkıştırılmış sıcak bağlam bloğu (Ana Proje + Karar Defteri + Profil + Son 4 tur) ve yanıt sonrası arka planda asenkron çalışan **JSON GBNF + `temp=0` karar tazeleyici** eklendi.
  - `LlamaEngine` içine `std::mutex` eklenerek arka plan tazeleme iş parçacığı ile tam thread-safety sağlandı.
  - **Doğrulama (`miniai.exe --test-memory`):** Tur 1'de `dil: Python` ve `vram: 4-6 GB` kararları çıkarıldı; Tur 2'de `C++20` değişikliği yapıldığında arka plan tazeleyici `dil` kararını `C++20` olarak güncelledi, eski `Python` değerini `cold_archive` (`'Python' -> 'C++20'`) altına taşıdı ve LMDB sıfırdan tekrar açıldığında kalıcılık doğrulandı (**sıfır derleme/çalışma hatası**).
- **Faz 3 — Hiyerarşik Router ve LoRA Yöneticisi (Tamamlandı):**
  - `IInferenceEngine` / `LlamaEngine` içine `llama.cpp` LoRA C API kancaları (`llama_adapter_lora_init`, `llama_set_adapters_lora`, `llama_adapter_lora_free`) eklendi.
  - Soyut `ILoraManager` ve `LoraManager` (`include/miniai/lora_manager.hpp`, `src/lora_manager.cpp`) yazıldı: `C:\MiniAI\loras\` altındaki `manifest.json` kartuşlarını otomatik tarar, tekil yaprak LoRA yükler, değişimde KV-Cache sıfırlar, 3 mesaj kullanılmayan modülü RAM'den düşürüp `SLEEPING` yapar.
  - Soyut `IRouter` ve `CatalogRouter` (`include/miniai/router.hpp`, `src/router.cpp`) yazıldı: 0 VRAM C++ içi BM25/etiket ön-filtre + dinamik GBNF gramer üretimi + `temp=0` deterministik seçim + Sticky Route desteği.
  - `loras/` altına 4 örnek kartuş manifesti (`cisco_ios`, `aruba_cx`, `mikrotik`, `cmake`) eklendi ve LMDB `module_states` senkronizasyonu bağlandı.
  - **Doğrulama (`miniai.exe --test-router`):** 5 turlu Cisco → Sticky Cisco → MikroTik → Sticky MikroTik → CMake akışı 5/5 doğru yönlendirildi; Tur 5 sonunda LMDB'den `cisco_ios=SLEEPING (idle:3)`, `mikrotik=STANDBY (idle:1)`, `cmake=ACTIVE (idle:0)` okunarak 3-mesaj uyku kuralı doğrulandı (**sıfır derleme/çalışma hatası**).
- **Faz 4 — İlk Gerçek Mikro-LoRA Kartuşu (Tamamlandı):**
  - C++ projesini kirletmeden ayrı `C:\MiniAI_Trainer\` ortamı kuruldu (`Python 3.12.10` + izole `.venv` + `PyTorch 2.11.0+cu128` + `peft`, `transformers`, `bitsandbytes`, `gguf`).
  - 30 örneklik Cisco Catalyst/IOS veri seti (`cisco_ios_train.jsonl`) ve 4-bit NF4 QLoRA (`r=8`, `q/k/v/o_proj`) eğitim scripti (`train_cisco_lora.py`) yazıldı.
  - RTX 5070 Ti üzerinde 8 epoch eğitim **82.2 saniyede** ve sadece **5.61 GB Peak VRAM** ile tamamlandı (`Loss: 0.7028 → 0.0164`).
  - `convert_lora_to_gguf.py` ile **11.8 MB** (288 tensör, F16) boyutundaki `C:\MiniAI\loras\network\switch\cisco_ios\adapter.gguf` kartuşu üretildi.
  - **Karşılaşılan ve çözülen 2 küçük sorun:** (1) `winget` Python kurulumunda `InstallAllUsers=1` UAC yetkisi istediği için `exit code 50` verdi → `InstallAllUsers=0 PrependPath=1` ile çözüldü; (2) HF indirmesi sırasında `generation_config.json` için anlık DNS kesintisi yaşandı ancak otomatik retry sonrası eğitim sorunsuz tamamlandı.
  - **Doğrulama (`miniai.exe --test-lora`):** Eğitimde hiç görmediği *"Gi0/10 portunda native VLAN 50 trunk"* sorusunda Base Model uzun genel anlatım yaparken, Router `network/switch/cisco_ios` kartuşunu VRAM'e taktığında model 55 tokenda (`86.5 t/s`) doğrudan `[CISCO-IOS]` formatında eksiksiz `GigabitEthernet0/10` + `vlan 50` + `write memory` + `show interfaces trunk` çıktısı üretti ve ardından kartuşu temizce çıkardı (**BASARILI**).
- **Faz 5 — Saf C++20 Yerel Masaüstü Arayüzü (Tamamlandı):**
  - `external/imgui` (`Dear ImGui`) eklendi ve `CMakeLists.txt` içine `imgui_dx11` + `miniai_gui.exe` (Win32 + DirectX 11, konsolsuz yerel masaüstü penceresi) hedefleri bağlandı (`miniai_core` UI'dan bağımsız kaldığı için `miniai.exe` CLI aynen çalışmaya devam eder).
  - `src/gui_main.cpp` yazıldı: Türkçe `segoeui.ttf` font desteği, karanlık tema, arka planda model yükleme ve donmayan canlı streaming token akışı.
  - **3 Panelli Canlı Görünüm:** Sol panelde Mikro-LoRA kartuş durumları (`ACTIVE`/`STANDBY`/`SLEEPING` + `idle` sayacı + `GGUF`/`Manifest` rozeti), orta panelde sohbet + Router/hız rozeti, sağ panelde canlı LMDB Proje Belleği (Ana Bağlam, Profil, Kararlar, Soğuk Arşiv).
  - **Markdown & Kopyalama Desteği:** `segoeuib.ttf` (kalın) ve `consola.ttf` (monospace) fontlarıyla kod blokları (` ``` `), satır içi kod (`` `...` ``), başlıklar (`#`), kalın metin (`**...**`), madde listeleri ve her kod bloğu/yanıt için tek tıkla **"Kopyala"** butonu eklendi.
  - **4/4 Gerçek Mikro-LoRA Kartuşu & Kritik Hot-Swap Düzeltmesi:**
    - `C:\MiniAI_Trainer\train_cartridge.py` genel kartuş üreticisi ile kalan 3 kartuş (`mikrotik`, `aruba_cx`, `cmake` — her biri 11.27 MB `adapter.gguf`) üretilip `4/4` gerçek `.gguf` kartuş tamamlandı.
    - **Yakalanan ve çözülen kritik mimari hata:** Gerçek 4/4 `.gguf` ile yapılan testte, aktif bir uzman LoRA (`mikrotik`) takılıyken `CatalogRouter` çağrıldığında uzman LoRA'nın yönlendirme kararını bozduğu tespit edildi. `GenerateOptions::bypass_active_lora` RAII koruması eklenerek **Router** ve **Arka Plan Bellek Tazeleyici** çağrılarının her zaman saf Base Model üzerinde çalışması sağlandı; ardından `miniai.exe --test-router` 4/4 gerçek `.gguf` kartuşla **5/5 BASARILI** geçti.
  - **Doğrulama:** Hem `miniai.exe` hem `miniai_gui.exe` sıfır hata ve sıfır uyarı ile derlendi.
- **Faz 6 — Tam Dinamik Mimari & Türkiye MEB Matematik/Fizik (`r=16`) Kartuşları (Tamamlandı):**
  - `include/miniai/config.hpp` & `src/config.cpp` eklendi; tüm yollar ve motor/bellek/router parametreleri otomatik oluşan `C:\MiniAI\config.json` dosyasından dinamik okunur hale getirildi.
  - `context_manager.cpp`, `router.cpp` ve `gui_main.cpp` içindeki tüm alana özgü örnekler temizlenerek çekirdek **%100 alandan bağımsız** hale getirildi; bellek tazeleyici yalnızca kullanıcı mesajını okuyacak şekilde zırhlandı (12 turluk stres testinde soğuk arşiv çöp kaydı 17'den 2'ye indi, `root_context` 12 tur boyunca korundu).
  - Hugging Face açık Türkçe veri setleri (`yusufbaykaloglu/Turkish-STEM-DPO-Dataset` — `lise` + `chosen_score >= 8.5` ve `kilicai/turkish-gsm8k-fixed-15k` — `quality=high`) `C:\MiniAI_Trainer\prepare_meb_datasets.py` ile süzüldü.
  - **4 yeni `r=16` (her biri 22.52 MB `adapter.gguf`) MEB kartuşu** eğitilip `loras/education/tr_meb/` altına eklendi: `math/tyt_problemler`, `math/ayt_cebir_analiz`, `physics/mekanik_termo`, `physics/elektrik_optik` (**toplam 8/8 gerçek `.gguf` kartuş**).
  - **Doğrulama:** 8/8 kartuş otomatik tanındı; TYT havuz problemi (`4 saat`), AYT parabol (`(2, 3), min=3`), Newton (`5 m/s²`) ve Ohm yasası (`3 Amper`) soruları **86–93 t/s** hızla 4/4 doğru çözüldü.
- **Faz 7A — Türkiye 2026 Maarif Modeli (1–12. Sınıf Tüm Dersler Dinamik Müfredat Motoru — Tamamlandı):**
  - `C:\MiniAI\data\curriculum\tr_meb_2026.json` dinamik bilgi deposu oluşturuldu: 2026–2027 resmi geçiş takvimine göre **1, 2, 3, 5, 6, 7, 9, 10, 11. sınıflar (Türkiye Yüzyılı Maarif Modeli)** ve **4, 8 (LGS), 12 (YKS). sınıflar** için tüm ana dersler (Türkçe, Edebiyat, Matematik, Hayat Bilgisi, Fen, Fizik, Kimya, Biyoloji, Sosyal, Tarih, İnkılap, Coğrafya, Felsefe, Din Kültürü, İngilizce), resmi temalar ve yaşa/sınıfa özel pedagojik kısıtlar tanımlandı.
  - Soyut `ICurriculumProvider` ve 0 VRAM `JsonCurriculumProvider` (`include/miniai/curriculum.hpp`, `src/curriculum.cpp`) yazılıp `config.json`, `ContextManager`, `miniai.exe` ve `miniai_gui.exe` içine bağlandı.
  - **Doğrulama:** 1. sınıf Matematik (6–7 yaş düzeyi `5+3=8`, `92.5 t/s`), 9. sınıf Tarih Maarif (*Türkistan'da İlk Türk Devletleri / Göktürkler*, `95.8 t/s`) ve 11. sınıf Biyoloji Maarif (*İnsan Fizyolojisi / Dolaşım*, `109.5 t/s`) 3/3 otomatik algılanıp doğru seviye ve temada üretildi (**sıfır derleme/çalışma hatası**).
  - **Resmi 2026 Maarif PDF Entegrasyonu:** 95/95 resmi MEB 2026 Maarif Modeli Öğretim Programı PDF'i (`299.1 MB`, `12.665` sayfa) `C:\MiniAI_Trainer\meb_pdfs\` altına indirilip `PyMuPDF` ile tarandı (**1.383 tema/ünite**, **2.242 resmi öğrenme çıktısı** → `C:\MiniAI_Trainer\meb_maarif_2026_outcomes.json`); 39 sınıf-ders bloğu (`447` resmi kazanım kodu: `MAT.9.x`, `FİZ.9.x`, `KİM.x`, `BİY.x`, `FB.x`, `TAR.x`, `COĞ.x` vb.) doğrudan `tr_meb_2026.json` ve `JsonCurriculumProvider` içine bağlandı (0 ekstra VRAM).
- **Faz 7B — Saf C++20 DX11 Vektör Geometri & Grafik Çizim Motoru (Tamamlandı):**
  - `src/gui_main.cpp` içine 0 ekstra VRAM tüketen **DirectX 11 `ImDrawList` Vektör Diyagram Motoru (`RenderDiagram`)** eklendi: ` ```diagram ` JSON bloklarını anında yüksek çözünürlüklü şekle çevirir (üçgen/çokgen, kenar uzunluk etiketleri, 90° dik açı karesi, açı etiketleri, çember, fizik kuvvet vektörü oku ve koordinat/parabol grafiği + **"JSON Kopyala"**).
  - `LoraManifest` içine opsiyonel dinamik **`system_hint`** alanı eklendi; aktif kartuşun özel çıktı talimatı sıfır sabit kodla sıcak bağlama aktarılıyor.
  - `education/tr_meb/math/geometri_cizim` (`r=16`, 22.52 MB `adapter.gguf`) kartuşu RTX 5070 Ti'da eğitildi (**toplam 9/9 gerçek `.gguf` kartuş**).
  - **Karşılaşılan ve çözülen sorunlar:** (1) Windows `<windows.h>` `min/max` makro çakışması `#define NOMINMAX` ile çözüldü; (2) çalışma zamanında ` ```diagram ` bloğunu ve ardından adım adım çözümü garantiye almak için `manifest.json` tabanlı dinamik `system_hint` eklendi; (3) `RenderDiagram` içinde veri ön-doğrulaması `BeginChild` öncesine alınarak boş `[SEKIL]` kutusu hatası giderildi, `"type":"vector"` fizik kuvvet/bileşke (`R`) diyagramı, `"type":"parabola"` 60-noktalı pürüzsüz eğri sentezi, dizi+nesne evrensel geometri okuyucu, `TryParseDiagramJson` parantez onarıcı ve çakışan kenar etiketi ofseti eklendi; (4) `PrettifyMathText` uzun komut önceliğiyle (`\left`, `\arctan`, `\arcsin`, `\sin`, `\theta`, `\approx`, `\,`, `_{...}`, `^{...}`, `sqrt{...}`) genişletildi; (5) `ContextManager` içine `sanitize_past_assistant_turn` ve sıkı `[CIKTI FORMATI KURALI]` eklenerek geçmiş çizim JSON'larının sözel/normal sorulara sızması tamamen engellendi; (6) `C:\MiniAI_Trainer\MiniAI_Colab_A100_Trainer.ipynb` notebook'una 5. kartuş olarak parametrik ~400+ örneklik `geometri_cizim` veri üreticisi eklendi.
  - **Doğrulama:** Eğitimde hiç geçmeyen *"8 cm ve 15 cm dik üçgen çiz ve hipotenüsü hesapla"* sorusunda Router `geometri_cizim` kartuşunu seçti, geçerli ` ```diagram ` JSON bloğunu (`A(0,8), B(0,0), C(15,0)`) ve `x = 17 cm` çözümünü **87.9 t/s** hızla üretti.
- **Faz 7C — 0 VRAM Beta Benchmark & Telemetri Modülü (Tamamlandı):**
  - `include/miniai/telemetry.hpp` & `src/telemetry.cpp` (`ITelemetryLogger` / `JsonlTelemetryLogger`) eklendi ve `config.json` üzerinden (`telemetry_enabled`, `telemetry_path`) dinamik yönetilir hale getirildi.
  - Her GUI turunda arka planda (<0.2 ms, 0 VRAM) `C:\MiniAI\data\logs\beta_metrics.jsonl` dosyasına `router_ms`, `lora_switch_ms`, `prefill_ms`, `gen_ms`, `reconcile_ms`, `total_ms`, `gen_tps`, `route_path`, `curriculum`, `has_diagram`, `diagram_ok`, süreç RAM (MB) ve olası hata mesajları kaydediliyor.
  - `miniai.exe --stats` komutu ile GPU yüklemeden anlık beta performans, kartuş dağılımı, diyagram başarı oranı (%) ve son hatalar özeti eklendi.
- **Faz 7D — 0 VRAM DX11 Ders Kitabı Matematik & Seçilebilir Metin Motoru (Tamamlandı):**
  - `segoeui.ttf` Unicode aralıkları Yunan (`0x0370–0x03FF`), Üs/Alt İndis (`0x2070–0x209F`) ve Matematik Operatörleri (`0x2190–0x22FF`) ile genişletildi: gerçek **`Δ, π, θ, α, β, Ω, √, ∞, ∫, ∑, ≤, ≥, ≠, ≈, ±, ×, ·, ⇒, °, x², x₁, 10⁻³`** ders kitabı gösterimi.
  - `RenderInlineMarkdown()` içine DX11 `ImDrawList` tabanlı **gerçek dikey kesir çizici (`\frac`, `\dfrac`, `\tfrac`)** eklendi (üstte pay, ortada kesir çizgisi, altta payda).
  - Tüm kod blokları doğrudan fareyle seçilebilir (`Ctrl+C`), tüm sohbet mesajlarına **`Sec` / `Kopyala`** seçilebilir metin modu, giriş kutusu üstüne **`fx`** aç/kapa butonlu hazır matematik/fizik sembol çubuğu (`x²`, `x³`, `√()`, `a/b`, `π`, `°`, `Δ`, `θ`, `±`, `≤`, `≥`, `≠`, `×`, `∞`, `∫`, `∑`) eklendi ve ` ```markdown ` blokları akıcı metin olarak işlendi.
- **Faz 8A — Google Colab A100 80 GB Tam BF16 (`r=32`) 11 MEB Kartuşu (Tamamlandı):**
  - Edumatik üzerinden **559/559 resmi 2026 MEB dosyası** (`1.91 GB`, `0 hata`: 95 Maarif Modeli PDF + 9 haftalık ders çizelgesi + 218 MTAL ÇÖP PDF + 237 MTAL DBF arşivi) indirildi ve tüm metin/kazanımlar çıkarıldı.
  - Google Colab A100 80 GB üzerinde tam BF16, `r=32` all-linear (`q/k/v/o/gate/up/down_proj`) ile **11 adet 126 MB `adapter.gguf` MEB kartuşu** eğitilip `C:\MiniAI\loras\education\tr_meb\` altına kuruldu (**toplam 15/15 gerçek `.gguf` kartuş**, Leaf-Only mimari sayesinde çalışma zamanı hâlâ ~3.1 GB VRAM).
  - **Canlı 8-Alan Performans & Kalite Denetimi (`run_full_benchmark.py`):** İlk denetimde `mtal_mesleki_teknik` (`İÇİNDEKİLER` sızıntısı), `tyt_problemler` (`Loss: 0.0026` aşırı ezber) ve `turkce_edebiyat` (50 tokenlık aşırı kısa QA) tespit edilip karantinaya alındı; `inference_engine.cpp` içine 256-token `repeat_penalty` + `presence_penalty=0.20`, `lora_manager.cpp` içine `r=32` için dengeli `0.72` ölçeği ve `gui_main.cpp` içine bloklamayan gerçek asenkron LMDB tazeleme eklendi. İkinci tam denetimde **7/8 PASS**, **74.0 t/s ortalama üretim hızı**, `geometri_cizim` (`24 cm / 60 cm² + diyagram`), `ayt_cebir_analiz` (`928 tok`), `turkce_edebiyat` (`495 tok`), `mtal_mesleki_teknik` (`1128 tok` tam sınav) ve 2026 Maarif çıktıları doğrulandı.

---

## 7. Çalışma Prensipleri (Geliştirme Disiplini)

- **Temkinli İlerleme:** Her aşamada önce tasarım/karar netleştirilir, sonra uygulamaya geçilir.
- **Ara Kontrol (Check-in):** Dağılmayı önlemek için her kritik adımda veya yeni bir yapı eklenirken kullanıcıya açıkça *"bu böyle mi olacak?"* diye teyit sorulur; dosya/klasör düzeni her zaman temiz tutulur.
