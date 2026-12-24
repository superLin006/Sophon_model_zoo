// Minimal C++ SDK integration example for X-ASR on BM1684X (links libx_asr.so).
// Demonstrates runtime hotword updates without reloading bmodels.

#include "wav.h"
#include "x_asr_engine.h"

#include <iostream>
#include <string>

int main(int argc, char** argv) {
  if (argc < 4) {
    std::cerr << "usage: " << argv[0]
              << " <model_dir> <tokens.txt> <input.wav> [hotword_line]\n";
    return 2;
  }
  const std::string model_dir = argv[1];
  const std::string tokens_path = argv[2];
  const std::string wav_path = argv[3];
  const std::string hotword = argc > 4 ? argv[4] : "";

  xasr::EngineConfig cfg;
  cfg.encoder_bmodels = {model_dir + "/x_asr_encoder_1031_w8bf16.bmodel"};
  cfg.decoder_bmodel = model_dir + "/x_asr_decoder_f16.bmodel";
  cfg.joiner_bmodel = model_dir + "/x_asr_joiner_f16.bmodel";
  cfg.tokens_path = tokens_path;
  cfg.beam_size = 4;

  xasr::XAsrEngine engine;
  std::string err;
  if (!engine.Init(cfg, &err)) {
    std::cerr << "Init failed: " << err << "\n";
    return 1;
  }

  Wav wav;
  if (!ReadWav16(wav_path, &wav, &err)) {
    std::cerr << "WAV failed: " << err << "\n";
    return 1;
  }

  xasr::DecodeResult res;
  if (!engine.TranscribePcm(wav.samples, &res, &err)) {
    std::cerr << "Transcribe failed: " << err << "\n";
    return 1;
  }
  std::cout << "[no_hotwords] enc=" << res.encoder_ms
            << "ms dec=" << res.decode_join_ms
            << "ms text=" << res.text << "\n";

  if (!hotword.empty()) {
    if (!engine.SetHotwords(hotword, 2.5f, &err)) {
      std::cerr << "SetHotwords failed: " << err << "\n";
      return 1;
    }
    if (!engine.TranscribePcm(wav.samples, &res, &err)) {
      std::cerr << "Transcribe(hotword) failed: " << err << "\n";
      return 1;
    }
    std::cout << "[with_hotwords count=" << engine.HotwordCount()
              << "] enc=" << res.encoder_ms
              << "ms dec=" << res.decode_join_ms
              << "ms text=" << res.text << "\n";

    engine.ClearHotwords();
    if (!engine.TranscribePcm(wav.samples, &res, &err)) {
      std::cerr << "Transcribe(cleared) failed: " << err << "\n";
      return 1;
    }
    std::cout << "[after_clear count=" << engine.HotwordCount()
              << "] enc=" << res.encoder_ms
              << "ms dec=" << res.decode_join_ms
              << "ms text=" << res.text << "\n";
  }
  return 0;
}
