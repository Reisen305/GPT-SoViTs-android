cmake_minimum_required(VERSION 3.22.1)
project(gsv_cpu_threads LANGUAGES C CXX)

set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
add_subdirectory(third_party/open_jtalk/src openjtalk_build)

add_library(openjtalk_g2p SHARED openjtalk_jni.cpp)
target_link_libraries(openjtalk_g2p openjtalk)
target_include_directories(openjtalk_g2p PRIVATE
    third_party/open_jtalk/src/jpcommon
    third_party/open_jtalk/src/mecab/src
    third_party/open_jtalk/src/mecab2njd
    third_party/open_jtalk/src/njd
    third_party/open_jtalk/src/njd2jpcommon
    third_party/open_jtalk/src/njd_set_accent_phrase
    third_party/open_jtalk/src/njd_set_accent_type
    third_party/open_jtalk/src/njd_set_digit
    third_party/open_jtalk/src/njd_set_long_vowel
    third_party/open_jtalk/src/njd_set_pronunciation
    third_party/open_jtalk/src/njd_set_unvoiced_vowel
    third_party/open_jtalk/src/text2mecab)
target_compile_definitions(openjtalk_g2p PRIVATE
    HAVE_CONFIG_H
    DIC_VERSION=102
    MECAB_DEFAULT_RC=\"dummy\"
    MECAB_WITHOUT_SHARE_DIC
    PACKAGE=\"open_jtalk\"
    VERSION=\"1.11\"
    CHARSET_UTF_8
    MECAB_CHARSET=utf-8
    MECAB_UTF8_USE_ONLY)
target_link_options(openjtalk_g2p PRIVATE "-Wl,-z,max-page-size=16384")
target_link_options(openjtalk_g2p PRIVATE "-Wl,-z,common-page-size=16384")

add_library(gsv_cpu_threads SHARED cpu_threads.cpp)
target_link_libraries(gsv_cpu_threads dl)
# Android 16 KB page alignment for LOAD segments.
target_link_options(gsv_cpu_threads PRIVATE "-Wl,-z,max-page-size=16384")
target_link_options(gsv_cpu_threads PRIVATE "-Wl,-z,common-page-size=16384")
