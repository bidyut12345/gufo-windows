# ACE-Music V1 Flash music generation extension.

gufo_extension_target(
  NAME gufo_ace_music_v1_flash
  SOURCES
    config.cpp
    extension.cpp
    safetensors.cpp
    tokenizer.cpp
  LINK_LIBRARIES
    gufo_ext_runtime
    gufo_core
    ICU::uc
    Threads::Threads
)

if(TARGET gufo_ace_music_v1_flash)
  target_include_directories(gufo_ace_music_v1_flash PUBLIC
    ${PROJECT_SOURCE_DIR}
    ${GUFO_EXTENSION_BUILD_ROOT}
  )
endif()

gufo_extension_target(
  NAME gufo_ace_music_v1_flash_hip
  SOURCES
    ear_vae2_decoder.cpp
    flash_dit.cpp
    hip_gemm.cpp
    provider.cpp
    qwen35_loop_lm.cpp
    qwen35_tower.cpp
  LINK_LIBRARIES
    gufo_ace_music_v1_flash
    hip::host
    roc::rocblas
)

if(TARGET gufo_ace_music_v1_flash_hip)
  gufo_extension_hip_sources(gufo_ace_music_v1_flash_hip
    SOURCES
      decoder_ops.hip
      dit_ops.hip
      qwen35_ops.hip
  )
  target_compile_definitions(gufo_ace_music_v1_flash_hip PUBLIC ENGINE_ENABLE_HIP=1)
  target_include_directories(gufo_ace_music_v1_flash_hip PUBLIC
    ${PROJECT_SOURCE_DIR}
    ${GUFO_EXTENSION_BUILD_ROOT}
    ${GUFO_EXTENSION_BUILD_ROOT}/hip
  )
endif()

if(TARGET gufo_ace_music_v1_flash_hip)
  add_executable(ace_music_v1_flash_parity_test
    ${CMAKE_CURRENT_LIST_DIR}/tests/parity_test.cpp
  )
  target_link_libraries(ace_music_v1_flash_parity_test PRIVATE
    gufo_ace_music_v1_flash_hip
    hip::host
  )
endif()

if(BUILD_TESTING AND TARGET gufo_ace_music_v1_flash)
  add_executable(ace_music_v1_flash_config_test
    ${CMAKE_CURRENT_LIST_DIR}/tests/config_test.cpp
  )
  target_link_libraries(ace_music_v1_flash_config_test PRIVATE
    gufo_ace_music_v1_flash
  )
  add_test(NAME ace_music_v1_flash_config_test
           COMMAND ace_music_v1_flash_config_test)
  set_tests_properties(ace_music_v1_flash_config_test
                       PROPERTIES LABELS "ace-music-v1-flash")
endif()
