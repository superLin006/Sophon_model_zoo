cmake_minimum_required(VERSION 3.15)
project(x_asr_bm1684x LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(SOPHON_SDK "" CACHE PATH "Sophon SDK root")
set(KALDI_FBANK_DIR "${CMAKE_CURRENT_LIST_DIR}/../../1_third_party/kaldi_native_fbank" CACHE PATH "kaldi-native-fbank root")
set(KALDI_FBANK_INCLUDE_DIR "${KALDI_FBANK_DIR}/include" CACHE PATH "kaldi-native-fbank headers")
set(KALDI_FBANK_LIBRARY "${KALDI_FBANK_DIR}/aarch64-linux/libkaldi-native-fbank-core.a" CACHE FILEPATH "kaldi-native-fbank core library")
set(KISSFFT_LIBRARY "${KALDI_FBANK_DIR}/aarch64-linux/libkissfft-float.a" CACHE FILEPATH "kissfft float library")

if(NOT SOPHON_SDK)
  message(FATAL_ERROR "SOPHON_SDK is required")
endif()

add_executable(x_asr_cli
  src/main.cpp
  src/x_asr_frontend.cpp
  src/x_asr_engine.cpp
  ${CMAKE_CURRENT_LIST_DIR}/../../2_utils/wav.cpp
)

target_include_directories(x_asr_cli PRIVATE
  src
  ${SOPHON_SDK}/include
  ${KALDI_FBANK_INCLUDE_DIR}
  ${CMAKE_CURRENT_LIST_DIR}/../../2_utils
)

target_link_libraries(x_asr_cli PRIVATE
  ${KALDI_FBANK_LIBRARY}
  ${KISSFFT_LIBRARY}
  ${SOPHON_SDK}/lib/libbmrt.so
  ${SOPHON_SDK}/lib/libbmlib.so
  dl
  pthread
  m
)
