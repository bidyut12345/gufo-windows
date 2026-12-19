# Mistral NemoChonk Nano model extension.

gufo_extension_target(
  NAME gufo_nemochonk
  SOURCES
    config.cpp
    weights.cpp
    probe.cpp
    extension.cpp
    tool_calls.cpp
    vision/prompt.cpp
    text/chat_template.cpp
    text/gguf_meta.cpp
    text/json.cpp
    text/pretokenizer.cpp
    text/tokenizer.cpp
    text/unicode.cpp
    text/unicode_tables.cpp
  LINK_LIBRARIES
    gufo_ext_runtime
    gufo_core
)
if(TARGET gufo_nemochonk)
  target_include_directories(gufo_nemochonk PUBLIC ${PROJECT_SOURCE_DIR})
endif()

gufo_extension_target(
  NAME gufo_nemochonk_hip
  SOURCES
    engine.cpp
    state_layout.cpp
    cache_adapter.cpp
    runner.cpp
    provider.cpp
    vision/encoder.cpp
  LINK_LIBRARIES
    gufo_nemochonk
    gufo_core
    gufo_ext_hip
    gufo_cache_hip
    roc::hipblas
    hip::host
)
if(TARGET gufo_nemochonk_hip)
  gufo_extension_hip_sources(gufo_nemochonk_hip
    SOURCES
      hip/kernels.hip
      hip/vision_kernels.hip
      hip/wmma_gemm.hip
  )
  target_compile_options(gufo_nemochonk_hip PRIVATE
    $<$<COMPILE_LANGUAGE:HIP>:${GUFO_CLANG_OPTION}-O3;-Wno-unused-command-line-argument>)
  target_include_directories(gufo_nemochonk_hip PUBLIC ${PROJECT_SOURCE_DIR})
endif()

gufo_extension_target(
  NAME nemochonk_test
  SOURCES
    tests/nemochonk_test.cpp
  LINK_LIBRARIES
    gufo_nemochonk
)

if(TARGET nemochonk_test)
  add_test(NAME nemochonk.test COMMAND nemochonk_test)
  set_tests_properties(nemochonk.test PROPERTIES LABELS nemochonk)
endif()
