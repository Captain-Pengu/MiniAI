cmake_minimum_required(VERSION 3.24)
project(MiniAI VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_EXTENSIONS OFF)

# Sadece gerekli llama.cpp hedeflerini derle (hızlı ve temiz build)
set(LLAMA_BUILD_TESTS    OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS    OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER   OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_COMMON   OFF CACHE BOOL "" FORCE)
set(BUILD_SHARED_LIBS    OFF CACHE BOOL "" FORCE)

# CUDA backend (yerel GPU mimarisine özel hızlı derleme)
option(MINIAI_USE_CUDA "Enable CUDA GPU acceleration" ON)
if(MINIAI_USE_CUDA)
    set(GGML_CUDA ON CACHE BOOL "" FORCE)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES native CACHE STRING "" FORCE)
    endif()
endif()

add_subdirectory(external/llama.cpp)

# Gömülü NoSQL motoru: LMDB (sadece 2 C dosyası, sıfır sunucu)
add_library(lmdb STATIC
    external/lmdb/libraries/liblmdb/mdb.c
    external/lmdb/libraries/liblmdb/midl.c
)
target_include_directories(lmdb PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/external/lmdb/libraries/liblmdb
)
if(WIN32)
    target_link_libraries(lmdb PUBLIC ntdll)
endif()

# UI'dan bağımsız çekirdek kütüphane (Karar 5: Genişletilebilirlik)
add_library(miniai_core STATIC
    src/config.cpp
    src/curriculum.cpp
    src/telemetry.cpp
    src/inference_engine.cpp
    src/memory_store.cpp
    src/context_manager.cpp
    src/lora_manager.cpp
    src/router.cpp
)

target_compile_features(miniai_core PUBLIC cxx_std_20)

target_include_directories(miniai_core
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/external
)

target_link_libraries(miniai_core
    PUBLIC
        llama
        lmdb
)
if(WIN32)
    target_link_libraries(miniai_core PRIVATE psapi)
endif()

if(MSVC)
    target_compile_options(miniai_core PRIVATE /utf-8 /W4)
endif()

# CLI çalıştırılabilir dosyası
add_executable(miniai
    src/main.cpp
)

target_compile_features(miniai PRIVATE cxx_std_20)

target_link_libraries(miniai
    PRIVATE
        miniai_core
)

if(MSVC)
    target_compile_options(miniai PRIVATE /utf-8 /W4)
endif()

# Faz 5: Saf C++20 Yerel Masaüstü Arayüzü (Dear ImGui + Win32 + DirectX 11)
if(WIN32 AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/external/imgui/imgui.h")
    add_library(imgui_dx11 STATIC
        external/imgui/imgui.cpp
        external/imgui/imgui_draw.cpp
        external/imgui/imgui_tables.cpp
        external/imgui/imgui_widgets.cpp
        external/imgui/backends/imgui_impl_win32.cpp
        external/imgui/backends/imgui_impl_dx11.cpp
    )
    target_include_directories(imgui_dx11 PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/external/imgui
        ${CMAKE_CURRENT_SOURCE_DIR}/external/imgui/backends
    )

    add_executable(miniai_gui WIN32
        src/gui_main.cpp
    )
    target_compile_features(miniai_gui PRIVATE cxx_std_20)
    target_link_libraries(miniai_gui PRIVATE
        miniai_core
        imgui_dx11
        d3d11
        dxgi
    )
    if(MSVC)
        target_compile_options(miniai_gui PRIVATE /utf-8 /W4)
    endif()
endif()
