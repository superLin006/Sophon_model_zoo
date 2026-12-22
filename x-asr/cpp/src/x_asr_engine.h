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
