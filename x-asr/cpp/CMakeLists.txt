cmake_minimum_required(VERSION 3.15)
project(x_asr_bm1684x LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(XASR_HOST_TESTS "Build host-only ContextGraph unit test (no SOPHON_SDK needed)" OFF)

if(XASR_HOST_TESTS)
  add_executable(test_context_graph
    tests/test_context_graph.cpp
    src/context_graph.cpp
  )
  target_include_directories(test_context_graph PRIVATE src)
  return()
endif()

set(SOPHON_SDK "" CACHE PATH "Sophon SDK root")
set(KALDI_FBANK_DIR "${CMAKE_CURRENT_LIST_DIR}/../../1_third_party/kaldi_native_fbank" CACHE PATH "kaldi-native-fbank root")
set(KALDI_FBANK_INCLUDE_DIR "${KALDI_FBANK_DIR}/include" CACHE PATH "kaldi-native-fbank headers")
set(KALDI_FBANK_LIBRARY "${KALDI_FBANK_DIR}/aarch64-linux/libkaldi-native-fbank-core.a" CACHE FILEPATH "kaldi-native-fbank core library")
set(KISSFFT_LIBRARY "${KALDI_FBANK_DIR}/aarch64-linux/libkissfft-float.a" CACHE FILEPATH "kissfft float library")

if(NOT SOPHON_SDK)
  message(FATAL_ERROR "SOPHON_SDK is required")
endif()

# Shared SDK library (allows downstream C++ integration with hotwords & dynamic switching).
add_library(x_asr SHARED
  src/x_asr_frontend.cpp
  src/x_asr_engine.cpp
  src/context_graph.cpp
)

target_include_directories(x_asr
  PUBLIC
    src
  PRIVATE
    ${SOPHON_SDK}/include
    ${KALDI_FBANK_INCLUDE_DIR}
)

target_link_libraries(x_asr PRIVATE
  ${KALDI_FBANK_LIBRARY}
  ${KISSFFT_LIBRARY}
  ${SOPHON_SDK}/lib/libbmrt.so
  ${SOPHON_SDK}/lib/libbmlib.so
  dl
  pthread
  m
)

set_target_properties(x_asr PROPERTIES
  BUILD_RPATH "/opt/sophon/libsophon-current/lib"
  INSTALL_RPATH "/opt/sophon/libsophon-current/lib"
)

add_executable(x_asr_cli
  src/main.cpp
  ${CMAKE_CURRENT_LIST_DIR}/../../2_utils/wav.cpp
)

target_include_directories(x_asr_cli PRIVATE
  src
  ${CMAKE_CURRENT_LIST_DIR}/../../2_utils
)

target_link_libraries(x_asr_cli PRIVATE x_asr)
set_target_properties(x_asr_cli PROPERTIES
  BUILD_RPATH "\$ORIGIN/lib;\$ORIGIN;/opt/sophon/libsophon-current/lib"
  INSTALL_RPATH "\$ORIGIN/lib;\$ORIGIN;/opt/sophon/libsophon-current/lib"
)

add_executable(sdk_example
  examples/sdk_example.cpp
  ${CMAKE_CURRENT_LIST_DIR}/../../2_utils/wav.cpp
)

target_include_directories(sdk_example PRIVATE
  src
  ${CMAKE_CURRENT_LIST_DIR}/../../2_utils
)

target_link_libraries(sdk_example PRIVATE x_asr)
set_target_properties(sdk_example PROPERTIES
  BUILD_RPATH "\$ORIGIN/../lib;\$ORIGIN/lib;\$ORIGIN;/opt/sophon/libsophon-current/lib"
  INSTALL_RPATH "\$ORIGIN/../lib;\$ORIGIN/lib;\$ORIGIN;/opt/sophon/libsophon-current/lib"
)
