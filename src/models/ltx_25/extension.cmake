# LTX-2.5 INT8-ConvRot model extension.

gufo_extension_target(
  NAME gufo_ltx_25
  SOURCES
    extension.cpp
    generation.cpp
    lora.cpp
    runtime.cpp
    tokenizer.cpp
  LINK_LIBRARIES
    gufo_ext_runtime
    gufo_core
)

if(TARGET gufo_ltx_25)
  target_include_directories(gufo_ltx_25 PUBLIC
    ${PROJECT_SOURCE_DIR}
    ${GUFO_EXTENSION_BUILD_ROOT}
  )
endif()

gufo_extension_target(
  NAME gufo_ltx_25_hip
  SOURCES
    provider.cpp
    runtime_hip.cpp
  LINK_LIBRARIES
    gufo_ltx_25
    hip::host
    roc::rocblas
    PkgConfig::AV
)

if(TARGET gufo_ltx_25_hip)
  gufo_extension_hip_sources(gufo_ltx_25_hip
    SOURCES
      dit.hip
      hip_common.hip
      prompt_encoder.hip
      vae.hip
  )
  target_compile_definitions(gufo_ltx_25_hip PUBLIC ENGINE_ENABLE_HIP=1)
  target_include_directories(gufo_ltx_25_hip PUBLIC
    ${PROJECT_SOURCE_DIR}
    ${GUFO_EXTENSION_BUILD_ROOT}
  )
  target_include_directories(gufo_ltx_25_hip SYSTEM PRIVATE
    ${HIPCUB_INCLUDE_DIR}
    ${ROCPRIM_INCLUDE_DIR})
endif()
