# Ming-Image-0.2-Design extension.

gufo_extension_target(
  NAME gufo_ming_image_02
  SOURCES
    image.cpp
    lora.cpp
    weights.cpp
    tokenizer.cpp
    extension.cpp
  LINK_LIBRARIES
    gufo_ext_runtime
    gufo_core
    gufo_qwen_text
    ICU::i18n
    PNG::PNG
)

if(TARGET gufo_ming_image_02)
  target_include_directories(gufo_ming_image_02 PUBLIC
    ${PROJECT_SOURCE_DIR}
    ${GUFO_EXTENSION_BUILD_ROOT}
  )
endif()

gufo_extension_target(
  NAME gufo_ming_image_02_hip
  SOURCES
    provider.cpp
  LINK_LIBRARIES
    gufo_ming_image_02
    hip::host
    roc::hipblas
    roc::hipblaslt
)

if(TARGET gufo_ming_image_02_hip)
  gufo_extension_hip_sources(gufo_ming_image_02_hip
    SOURCES
      hip/kernels.hip
      hip/attention.hip
      hip/convolution.hip
      hip/pipeline.cpp
      hip/blas.cpp
  )
  target_compile_definitions(gufo_ming_image_02_hip PUBLIC ENGINE_ENABLE_HIP=1)
  target_compile_options(gufo_ming_image_02_hip PRIVATE
    $<$<COMPILE_LANGUAGE:HIP>:-O3;${GUFO_CLANG_OPTION}-ffp-contract=off>)
  target_include_directories(gufo_ming_image_02_hip PUBLIC
    ${PROJECT_SOURCE_DIR}
    ${GUFO_EXTENSION_BUILD_ROOT}
    ${GUFO_EXTENSION_BUILD_ROOT}/hip
  )
endif()
