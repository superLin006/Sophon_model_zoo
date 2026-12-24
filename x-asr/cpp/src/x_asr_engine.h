#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace xasr {

struct EngineConfig {
  // One or more encoder bucket bmodels (any order; sorted ascending by max_t).
  std::vector<std::string> encoder_bmodels;
  std::string decoder_bmodel;
  std::string joiner_bmodel;
  std::string tokens_path;
  int dev_id = 0;
  int blank_id = 0;
  int unk_id = -1;

  // Decoding / hotword options (optional; backward-compatible defaults).
  // "auto": greedy_search when no hotwords loaded, modified_beam_search when hotwords active.
  std::string decoding_method = "auto";
  int beam_size = 4;
  std::string hotwords_file;
  std::string hotwords_text;
  float hotwords_score = 1.5f;
};

struct DecodeResult {
  std::string text;
  std::vector<int> token_ids;
  int bucket_t = 0;
  int num_frames = 0;
  int encoder_out_len = 0;
  double encoder_ms = 0.0;
  double decode_join_ms = 0.0;
  double total_infer_ms = 0.0;
};

class XAsrEngine {
 public:
  XAsrEngine();
  ~XAsrEngine();

  XAsrEngine(const XAsrEngine&) = delete;
  XAsrEngine& operator=(const XAsrEngine&) = delete;

  bool Init(const EngineConfig& cfg, std::string* error);

  // Hotword management (can be updated at runtime without reloading bmodels).
  // Lines follow sherpa-onnx syntax: "热词" or "热词 :2.5" / "热词 2.5".
  bool SetHotwords(const std::string& hotwords_text,
                   float default_score = 1.5f,
                   std::string* error = nullptr);
  bool SetHotwordsFromFile(const std::string& path,
                           float default_score = 1.5f,
                           std::string* error = nullptr);
  void ClearHotwords();
  size_t HotwordCount() const;

  // SDK convenience API: extracts 80-dim Kaldi Fbank from 16 kHz mono float PCM [-1, 1]
  // and runs TranscribeFeatures().
  bool TranscribePcm(const std::vector<float>& pcm_16k,
                     DecodeResult* result,
                     std::string* error);

  // features_raw is row-major [num_frames, 80].
  // Selects the smallest loaded encoder bucket >= num_frames (or largest if exceeded).
  bool TranscribeFeatures(const std::vector<float>& features_raw,
                          int num_frames,
                          DecodeResult* result,
                          std::string* error);

  int ChooseBucket(int num_frames) const;
  std::vector<int> LoadedBuckets() const;

  std::string DecodeTokens(const std::vector<int>& ids) const;

  size_t vocab_size() const { return tokens_.size(); }

 private:
  struct Impl;
  Impl* impl_ = nullptr;
  std::vector<std::string> tokens_;
  int blank_id_ = 0;
  int unk_id_ = -1;
};

}  // namespace xasr
