# CUDA-only tests for the copy engine's independent and segmented host uploads.
if(STRATA_ENABLE_CUDA AND NOT STRATA_HIP_GFX906)
  add_executable(dma_batch_parity core/dma_batch_parity.cu)
  target_include_directories(dma_batch_parity PRIVATE ${PROJECT_SOURCE_DIR}/include)
  target_link_libraries(dma_batch_parity PRIVATE CUDA::cudart)
  add_test(NAME dma_batch_parity COMMAND dma_batch_parity)
endif()
