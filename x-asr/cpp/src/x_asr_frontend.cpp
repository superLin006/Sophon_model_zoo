#include "x_asr_frontend.h"

#include <kaldi-native-fbank/csrc/feature-fbank.h>
#include <kaldi-native-fbank/csrc/online-feature.h>

#include <algorithm>
#include <cmath>
#include <memory>

namespace xasr {

Frontend::Frontend(const FbankOptions& opts) : opts_(opts) {}

std::vector<float> Frontend::Compute(const std::vector<float>& pcm,
                                     int* num_frames) const {
  knf::FbankOptions ko;
  ko.frame_opts.samp_freq = opts_.sample_rate;
  ko.frame_opts.frame_length_ms = opts_.frame_length_ms;
  ko.frame_opts.frame_shift_ms = opts_.frame_shift_ms;
  ko.frame_opts.dither = opts_.dither;
  ko.frame_opts.preemph_coeff = opts_.preemphasis;
  ko.frame_opts.window_type = opts_.window;
  ko.frame_opts.snip_edges = opts_.snip_edges;
  ko.frame_opts.remove_dc_offset = opts_.remove_dc;
  ko.mel_opts.num_bins = opts_.mel_bins;
  ko.mel_opts.low_freq = opts_.low_freq;
  ko.mel_opts.high_freq = opts_.high_freq;
  ko.use_energy = false;
  ko.use_log_fbank = true;
  ko.use_power = true;

  std::vector<float> padded = pcm;
  const size_t tail_samples = static_cast<size_t>(
      std::llround(opts_.sample_rate * opts_.tail_silence_s));
  if (tail_samples > 0) {
    padded.insert(padded.end(), tail_samples, 0.0f);
  }

  knf::OnlineFbank fbank(ko);
  if (!padded.empty()) {
    fbank.AcceptWaveform(opts_.sample_rate, padded.data(), padded.size());
  }
  fbank.InputFinished();

  const int ready = fbank.NumFramesReady();
  if (num_frames) *num_frames = ready;
  std::vector<float> out(static_cast<size_t>(ready) * opts_.mel_bins, 0.0f);
  for (int i = 0; i < ready; ++i) {
    const float* row = fbank.GetFrame(i);
    std::copy(row, row + opts_.mel_bins,
              out.begin() + static_cast<size_t>(i) * opts_.mel_bins);
  }
  return out;
}

int Frontend::PadToBucket(const std::vector<float>& features,
                          int num_frames,
                          int bucket_t,
                          std::vector<float>* padded_out) const {
  const int valid_frames = std::max(1, std::min(num_frames, bucket_t));
  const int copy_frames = std::max(0, std::min(num_frames, bucket_t));
  padded_out->assign(static_cast<size_t>(bucket_t) * opts_.mel_bins, 0.0f);
  if (copy_frames > 0) {
    std::copy(features.begin(),
              features.begin() + static_cast<size_t>(copy_frames) * opts_.mel_bins,
              padded_out->begin());
  }
  return valid_frames;
}

}  // namespace xasr
