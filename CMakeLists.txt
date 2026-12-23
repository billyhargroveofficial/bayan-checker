cmake_minimum_required(VERSION 3.20)
project(bayan-checker LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_C_STANDARD 11)

option(TARGET_NABU "Optimize specifically for Xiaomi Pad 5 Snapdragon 860 (ARMv8.2-A fp16+dotprod+rcpc Cortex-A76)" OFF)

add_library(sqlite3_embed STATIC third_party/sqlite3.c)
target_compile_definitions(sqlite3_embed PRIVATE
    SQLITE_THREADSAFE=1
    SQLITE_ENABLE_FTS5
    SQLITE_DEFAULT_WAL_SYNCHRONOUS=1
    SQLITE_OMIT_LOAD_EXTENSION
)
target_compile_options(sqlite3_embed PRIVATE -O3 -w)

add_executable(bayan-checker
    src/main.cpp
    src/engine/tokenizer.cpp
    src/pipeline/image_ops.cpp
    src/pipeline/cache_store.cpp
    src/pipeline/classifier.cpp
    src/bot/http_client.cpp
    src/bot/tg_bot.cpp
)

target_include_directories(bayan-checker PRIVATE src third_party)
target_link_libraries(bayan-checker PRIVATE sqlite3_embed pthread dl)

if(TARGET_NABU)
    target_compile_options(bayan-checker PRIVATE
        -O3 -march=armv8.2-a+fp16+dotprod+rcpc -mtune=cortex-a76
        -fno-math-errno -funroll-loops -flto=auto
    )
    target_link_options(bayan-checker PRIVATE -static-libstdc++ -static-libgcc -flto=auto -Wl,--strip-all)
elseif(APPLE AND CMAKE_SYSTEM_PROCESSOR MATCHES "arm64")
    target_compile_options(bayan-checker PRIVATE
        -O3 -mcpu=apple-m5 -fno-math-errno -funroll-loops
    )
else()
    target_compile_options(bayan-checker PRIVATE -O3 -fno-math-errno)
endif()
