# SeedVR2 3B/7B FP16/BF16 video upscaler extension.

gufo_extension_target(
  NAME gufo_seedvr2
  SOURCES
    extension.cpp
    generation.cpp
    media.cpp
    weights.cpp
  LINK_LIBRARIES
    gufo_ext_runtime
    gufo_core
)

if(TARGET gufo_seedvr2)
  target_include_directories(gufo_seedvr2 PUBLIC
    ${PROJECT_SOURCE_DIR}
    ${GUFO_EXTENSION_BUILD_ROOT}
  )
endif()

gufo_extension_target(
  NAME gufo_seedvr2_hip
  SOURCES
    provider.cpp
  LINK_LIBRARIES
    gufo_seedvr2
    hip::host
    roc::rocblas
)

if(TARGET gufo_seedvr2_hip)
  gufo_extension_hip_sources(gufo_seedvr2_hip
    SOURCES
      seedvr2.hip
      vae.hip
  )
  target_compile_definitions(gufo_seedvr2_hip PUBLIC ENGINE_ENABLE_HIP=1)
  target_include_directories(gufo_seedvr2_hip PUBLIC
    ${PROJECT_SOURCE_DIR}
    ${GUFO_EXTENSION_BUILD_ROOT}
  )
  target_include_directories(gufo_seedvr2_hip SYSTEM PRIVATE
    ${HIPCUB_INCLUDE_DIR}
    ${ROCPRIM_INCLUDE_DIR})
endif()
