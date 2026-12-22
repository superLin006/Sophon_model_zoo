#pragma once

#include <string>
#include <vector>

namespace xasr {

struct FbankOptions {
  int sample_rate = 16000;
  int mel_bins = 80;
  float frame_length_ms = 25.0f;
  float frame_shift_ms = 10.0f;
  float dither = 0.0f;
  float preemphasis = 0.97f;
  bool snip_edges = false;
  bool remove_dc = true;
  float low_freq = 20.0f;
  float high_freq = -400.0f;
  float tail_silence_s = 0.30f;
  std::string window = "povey";
};

class Frontend {
 public:
  explicit Frontend(const FbankOptions& opts = FbankOptions());

  // Computes row-major [num_frames, mel_bins] Kaldi Fbank with tail silence.
  std::vector<float> Compute(const std::vector<float>& pcm,
                             int* num_frames) const;

  // Pads or truncates features into a static [bucket_t, mel_bins] buffer.
  // Returns the valid frame count passed to encoder x_lens (clamped to bucket_t).
  int PadToBucket(const std::vector<float>& features,
                  int num_frames,
                  int bucket_t,
                  std::vector<float>* padded_out) const;

  const FbankOptions& opts() const { return opts_; }

 private:
  FbankOptions opts_;
};

}  // namespace xasr
