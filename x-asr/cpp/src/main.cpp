#include "wav.h"
#include "x_asr_engine.h"
#include "x_asr_frontend.h"

#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <vector>

namespace {

void PrintUsage(const char* prog) {
  std::cerr
      << "usage: " << prog
      << " --model-dir <dir> --tokens <tokens.txt> [--buckets 263,519,1031]\n"
         "       [--decoding-method auto|greedy_search|modified_beam_search]"
         " [--beam-size 4]\n"
         "       [--hotwords-file <file> | --hotwords \"词1:2.5,词2:2.0\"]"
         " [--hotwords-score 1.5]\n"
         "       [--dev 0] [--list <wav_list.txt> | <input.wav>]\n";
}

bool FileExists(const std::string& path) {
  struct stat st;
  return ::stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

std::string JsonEscape(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (unsigned char c : s) {
    switch (c) {
      case '\\': out += "\\\\"; break;
      case '"': out += "\\\""; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default: out.push_back(static_cast<char>(c)); break;
    }
  }
  return out;
}

std::string BaseName(const std::string& path) {
  const size_t pos = path.find_last_of('/');
  return pos == std::string::npos ? path : path.substr(pos + 1);
}

std::vector<std::string> SplitCsv(const std::string& csv) {
  std::vector<std::string> out;
  std::istringstream ss(csv);
  std::string tok;
  while (std::getline(ss, tok, ',')) {
    if (!tok.empty()) out.push_back(tok);
  }
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  std::string model_dir;
  std::string tokens_path;
  std::string list_path;
  std::string buckets_csv;
  std::string decoding_method = "auto";
  std::string hotwords_file;
  std::string hotwords_inline;
  int beam_size = 4;
  float hotwords_score = 1.5f;
  std::vector<std::string> wavs;
  int dev_id = 0;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--model-dir" && i + 1 < argc) {
      model_dir = argv[++i];
    } else if (arg == "--tokens" && i + 1 < argc) {
      tokens_path = argv[++i];
    } else if (arg == "--buckets" && i + 1 < argc) {
      buckets_csv = argv[++i];
    } else if (arg == "--decoding-method" && i + 1 < argc) {
      decoding_method = argv[++i];
    } else if (arg == "--beam-size" && i + 1 < argc) {
      beam_size = std::stoi(argv[++i]);
    } else if (arg == "--hotwords-file" && i + 1 < argc) {
      hotwords_file = argv[++i];
    } else if (arg == "--hotwords" && i + 1 < argc) {
      hotwords_inline = argv[++i];
    } else if (arg == "--hotwords-score" && i + 1 < argc) {
      hotwords_score = std::stof(argv[++i]);
    } else if (arg == "--list" && i + 1 < argc) {
      list_path = argv[++i];
    } else if (arg == "--dev" && i + 1 < argc) {
      dev_id = std::stoi(argv[++i]);
    } else if (arg == "--help" || arg == "-h") {
      PrintUsage(argv[0]);
      return 0;
    } else {
      wavs.push_back(arg);
    }
  }

  if (model_dir.empty() || tokens_path.empty()) {
    PrintUsage(argv[0]);
    return 2;
  }

  if (!list_path.empty()) {
    std::ifstream ifs(list_path);
    if (!ifs) {
      std::cerr << "cannot open list: " << list_path << "\n";
      return 2;
    }
    std::string line;
    while (std::getline(ifs, line)) {
      if (!line.empty() && line.back() == '\r') line.pop_back();
      if (!line.empty()) wavs.push_back(line);
    }
  }
  if (wavs.empty()) {
    PrintUsage(argv[0]);
    return 2;
  }

  xasr::EngineConfig cfg;
  auto resolve_encoder = [&](const std::string& b) -> std::string {
    std::string w8 = model_dir + "/x_asr_encoder_" + b + "_w8bf16.bmodel";
    if (FileExists(w8)) return w8;
    std::string bf = model_dir + "/x_asr_encoder_" + b + "_bf16.bmodel";
    if (FileExists(bf)) return bf;
    return "";
  };
  if (!buckets_csv.empty()) {
    for (const auto& b : SplitCsv(buckets_csv)) {
      std::string p = resolve_encoder(b);
      if (p.empty()) {
        std::cerr << "Encoder bmodel not found for bucket " << b << " in " << model_dir << "\n";
        return 2;
      }
      cfg.encoder_bmodels.push_back(std::move(p));
    }
  } else {
    for (const char* b : {"263", "519", "1031"}) {
      std::string p = resolve_encoder(b);
      if (!p.empty()) cfg.encoder_bmodels.push_back(std::move(p));
    }
  }
  if (cfg.encoder_bmodels.empty()) {
    std::cerr << "No encoder bmodels found in " << model_dir << "\n";
    return 2;
  }
  cfg.decoder_bmodel = model_dir + "/x_asr_decoder_f16.bmodel";
  cfg.joiner_bmodel = model_dir + "/x_asr_joiner_f16.bmodel";
  cfg.tokens_path = tokens_path;
  cfg.dev_id = dev_id;
  cfg.decoding_method = decoding_method;
  cfg.beam_size = beam_size;
  cfg.hotwords_file = hotwords_file;
  cfg.hotwords_score = hotwords_score;
  if (!hotwords_inline.empty()) {
    for (char& c : hotwords_inline) {
      if (c == ',') c = '\n';
    }
    cfg.hotwords_text = hotwords_inline;
  }

  xasr::XAsrEngine engine;
  std::string error;
  const auto load_t0 = std::chrono::steady_clock::now();
  if (!engine.Init(cfg, &error)) {
    std::cerr << "Init failed: " << error << "\n";
    return 1;
  }
  const double load_ms = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - load_t0).count();
  std::cerr << "[x-asr] Loaded buckets=[";
  const auto loaded = engine.LoadedBuckets();
  for (size_t i = 0; i < loaded.size(); ++i) {
    std::cerr << (i ? "," : "") << loaded[i];
  }
  std::cerr << "] decoding=" << decoding_method
            << " hotwords=" << engine.HotwordCount()
            << " in " << std::fixed << std::setprecision(1) << load_ms << " ms\n";

  xasr::Frontend frontend;
  for (const auto& wav_path : wavs) {
    Wav wav;
    if (!ReadWav16(wav_path, &wav, &error)) {
      std::cerr << "WAV error (" << wav_path << "): " << error << "\n";
      return 1;
    }
    const auto fe_t0 = std::chrono::steady_clock::now();
    int num_frames = 0;
    std::vector<float> feats = frontend.Compute(wav.samples, &num_frames);
    const double fe_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - fe_t0).count();

    xasr::DecodeResult res;
    if (!engine.TranscribeFeatures(feats, num_frames, &res, &error)) {
      std::cerr << "Transcribe failed (" << wav_path << "): " << error << "\n";
      return 1;
    }
    const double audio_s = wav.samples.empty()
                               ? 0.0
                               : static_cast<double>(wav.samples.size()) /
                                     wav.sample_rate;
    const double total_ms = fe_ms + res.total_infer_ms;
    const double rtf = audio_s > 0.0 ? (total_ms / 1000.0) / audio_s : 0.0;

    std::cout << "{\"file\":\"" << JsonEscape(BaseName(wav_path))
              << "\",\"audio_s\":" << std::fixed << std::setprecision(3) << audio_s
              << ",\"bucket\":" << res.bucket_t
              << ",\"frames\":" << res.num_frames
              << ",\"enc_out_len\":" << res.encoder_out_len
              << ",\"fe_ms\":" << std::setprecision(2) << fe_ms
              << ",\"enc_ms\":" << res.encoder_ms
              << ",\"dec_join_ms\":" << res.decode_join_ms
              << ",\"infer_ms\":" << total_ms
              << ",\"rtf\":" << std::setprecision(4) << rtf
              << ",\"text\":\"" << JsonEscape(res.text) << "\"}\n";
  }
  return 0;
}
