# src/models/nemotronh/nemotronh.cmake - Nemotron-H model library, its kernels and unit tests.
# Included from cmake/model_libs.cmake under `if(BASALT_MODEL_NEMOTRONH)`.

# Nemotron-H (nemotronh): Mamba-2, attention and latent-MoE layers. The experts are not gated (relu^2) and live in the shared
# expert tier; the Mamba-2 scan, its conv and gated norm, and the decode's 128-wide attention are the model's own kernels;
# a prompt chunk's attention is the shared one (basalt/kernels/attn128.hpp).
add_library(model_nemotronh STATIC src/models/nemotronh/adapter.cpp src/models/nemotronh/pack.cpp
                                   src/models/nemotronh/model.cpp src/models/nemotronh/session.cpp
                                   src/models/nemotronh/session_head.cpp
                                   src/models/nemotronh/drafter.cpp
                                   src/models/nemotronh/kernels/ops.cu)
target_include_directories(model_nemotronh PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src
  PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/src/program/tokenizer)
target_link_libraries(model_nemotronh PUBLIC model tokenizer core kernels session_core expert_tier expert_prompt mmq attn128 ${_gpu_runtime_target} warnings)
if(BUILD_TESTING)
  # the Mamba-2 conv, scan and gated norm, the attention and the expert sum against double CPU references (GPU)
  add_executable(nemotronh_ops_parity tests/models/nemotronh/ops_parity.cpp)
  target_include_directories(nemotronh_ops_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
  target_link_libraries(nemotronh_ops_parity PRIVATE model_nemotronh ${_gpu_runtime_target})
  basalt_gpu_test(NAME nemotronh_ops_parity COMMAND nemotronh_ops_parity)
  # one drafter block over given inputs, for drafter_block.py
  add_executable(nemotronh_drafter_block tests/models/nemotronh/drafter_block.cpp)
  target_include_directories(nemotronh_drafter_block PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
  target_link_libraries(nemotronh_drafter_block PRIVATE models model_nemotronh ${_gpu_runtime_target} warnings)
  basalt_embed_manifest(nemotronh_drafter_block)
  # the engine over a tiny pack the test makes (GPU; needs numpy, else skipped)
  find_package(Python3 3.12 COMPONENTS Interpreter QUIET)
  if(Python3_Interpreter_FOUND)
    basalt_gpu_test(NAME nemotronh_first_request
                    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/models/nemotronh/first_request.py
                            $<TARGET_FILE:basalt>)
    basalt_gpu_test(NAME nemotronh_prompt_path
                    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/models/nemotronh/prompt_path.py
                            $<TARGET_FILE:basalt>)
    basalt_gpu_test(NAME nemotronh_penalty_request
                    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/models/nemotronh/penalty_request.py
                            $<TARGET_FILE:penalty_window>)
    basalt_gpu_test(NAME nemotronh_resident_parity
                    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/models/nemotronh/resident_parity.py
                            $<TARGET_FILE:basalt> $<TARGET_FILE:penalty_window>)
    basalt_gpu_test(NAME nemotronh_drafted
                    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/models/nemotronh/drafted.py
                            $<TARGET_FILE:basalt>)
    basalt_gpu_test(NAME nemotronh_drafter_block
                    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/models/nemotronh/drafter_block.py
                            $<TARGET_FILE:nemotronh_drafter_block>)
    set_tests_properties(nemotronh_drafter_block nemotronh_drafted nemotronh_first_request nemotronh_prompt_path
                         nemotronh_penalty_request nemotronh_resident_parity
                         PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900)
  endif()
  # the kernels' own cost at Super's geometry: us per call and GB/s over the bytes each moves (GPU)
  if(BASALT_BUILD_BENCH)
    add_executable(nemotronh_kernel_bench tests/models/nemotronh/kernels/bench.cpp)
    target_include_directories(nemotronh_kernel_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
    target_link_libraries(nemotronh_kernel_bench PRIVATE model_nemotronh ${_gpu_runtime_target})
    basalt_gpu_test(NAME nemotronh_kernel_bench COMMAND nemotronh_kernel_bench)
  endif()
endif()
