#include "x_asr_engine.h"
#include "context_graph.h"
#include "x_asr_frontend.h"

#include <bmruntime_interface.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace xasr {

namespace {

void SetErr(std::string* err, const std::string& msg) {
  if (err) *err = msg;
}

uint16_t FloatToHalf(float value) {
  uint32_t f;
  std::memcpy(&f, &value, sizeof(f));
  uint32_t sign = (f >> 16) & 0x8000u;
  int32_t exp = static_cast<int32_t>((f >> 23) & 0xffu) - 127 + 15;
  uint32_t mant = f & 0x7fffffu;
  if (exp <= 0) {
    if (exp < -10) return static_cast<uint16_t>(sign);
    mant |= 0x800000u;
    uint32_t shift = static_cast<uint32_t>(14 - exp);
    uint32_t h = (mant + (1u << (shift - 1))) >> shift;
    return static_cast<uint16_t>(sign | h);
  }
  if (exp >= 31) {
    return static_cast<uint16_t>(sign | 0x7c00u);
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) |
                               ((mant + 0x1000u) >> 13));
}

float HalfToFloat(uint16_t h) {
  uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
  uint32_t exp = (h >> 10) & 0x1fu;
  uint32_t mant = h & 0x3ffu;
  uint32_t f;
  if (exp == 0) {
    if (mant == 0) {
      f = sign;
    } else {
      exp = 1;
      while ((mant & 0x400u) == 0) {
        mant <<= 1;
        --exp;
      }
      mant &= 0x3ffu;
      f = sign | ((exp + 112u) << 23) | (mant << 13);
    }
  } else if (exp == 31) {
    f = sign | 0x7f800000u | (mant << 13);
  } else {
    f = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float out;
  std::memcpy(&out, &f, sizeof(out));
  return out;
}

size_t ShapeCount(const bm_shape_t& s) {
  size_t n = 1;
  for (int i = 0; i < s.num_dims; ++i) n *= static_cast<size_t>(s.dims[i]);
  return n;
}

size_t DtypeBytes(bm_data_type_t t) {
  switch (t) {
    case BM_FLOAT32:
    case BM_INT32:
    case BM_UINT32:
      return 4;
    case BM_FLOAT16:
    case BM_BFLOAT16:
    case BM_INT16:
    case BM_UINT16:
      return 2;
    case BM_INT8:
    case BM_UINT8:
      return 1;
    default:
      return 4;
  }
}

struct NetHandle {
  void* bmrt = nullptr;
  const bm_net_info_t* info = nullptr;
  std::string name;
  std::vector<bm_tensor_t> inputs;
  std::vector<bm_tensor_t> outputs;

  void Release(bm_handle_t handle) {
    for (auto& t : inputs) {
      if (t.device_mem.size > 0) bm_free_device(handle, t.device_mem);
      t.device_mem.size = 0;
    }
    for (auto& t : outputs) {
      if (t.device_mem.size > 0) bm_free_device(handle, t.device_mem);
      t.device_mem.size = 0;
    }
    inputs.clear();
    outputs.clear();
    info = nullptr;
    if (bmrt) {
      bmrt_destroy(bmrt);
      bmrt = nullptr;
    }
  }

  bool Load(bm_handle_t handle, const std::string& path, std::string* error) {
    bmrt = bmrt_create(handle);
    if (!bmrt) {
      SetErr(error, "bmrt_create failed for " + path);
      return false;
    }
    if (!bmrt_load_bmodel(bmrt, path.c_str())) {
      SetErr(error, "bmrt_load_bmodel failed for " + path);
      return false;
    }
    const char** net_names = nullptr;
    int net_num = bmrt_get_network_number(bmrt);
    if (net_num <= 0) {
      SetErr(error, "no networks in " + path);
      return false;
    }
    bmrt_get_network_names(bmrt, &net_names);
    name = net_names[0];
    std::free(net_names);
    info = bmrt_get_network_info(bmrt, name.c_str());
    if (!info || info->stage_num < 1) {
      SetErr(error, "invalid network info for " + path);
      return false;
    }
    const char* dbg_env = std::getenv("XASR_DEBUG");
    if (dbg_env && dbg_env[0] == '1') {
      std::fprintf(stderr, "[net] %s inputs:", name.c_str());
      for (int i = 0; i < info->input_num; ++i) {
        std::fprintf(stderr, " [%d]=%s(dtype=%d,shape=", i, info->input_names[i],
                     static_cast<int>(info->input_dtypes[i]));
        for (int d = 0; d < info->stages[0].input_shapes[i].num_dims; ++d) {
          std::fprintf(stderr, "%s%d", d ? "x" : "",
                       info->stages[0].input_shapes[i].dims[d]);
        }
        std::fprintf(stderr, ")");
      }
      std::fprintf(stderr, " outputs:");
      for (int i = 0; i < info->output_num; ++i) {
        std::fprintf(stderr, " [%d]=%s(dtype=%d,shape=", i, info->output_names[i],
                     static_cast<int>(info->output_dtypes[i]));
        for (int d = 0; d < info->stages[0].output_shapes[i].num_dims; ++d) {
          std::fprintf(stderr, "%s%d", d ? "x" : "",
                       info->stages[0].output_shapes[i].dims[d]);
        }
        std::fprintf(stderr, ")");
      }
      std::fprintf(stderr, "\n");
    }
    const auto& stage = info->stages[0];
    inputs.resize(info->input_num);
    for (int i = 0; i < info->input_num; ++i) {
      inputs[i].dtype = info->input_dtypes[i];
      inputs[i].st_mode = BM_STORE_1N;
      inputs[i].shape = stage.input_shapes[i];
      size_t bytes = ShapeCount(inputs[i].shape) * DtypeBytes(inputs[i].dtype);
      if (bm_malloc_device_byte(handle, &inputs[i].device_mem, bytes) != BM_SUCCESS) {
        SetErr(error, "bm_malloc_device_byte input failed for " + path);
        return false;
      }
    }
    outputs.resize(info->output_num);
    for (int i = 0; i < info->output_num; ++i) {
      outputs[i].dtype = info->output_dtypes[i];
      outputs[i].st_mode = BM_STORE_1N;
      outputs[i].shape = stage.output_shapes[i];
      size_t bytes = ShapeCount(outputs[i].shape) * DtypeBytes(outputs[i].dtype);
      if (bm_malloc_device_byte(handle, &outputs[i].device_mem, bytes) != BM_SUCCESS) {
        SetErr(error, "bm_malloc_device_byte output failed for " + path);
        return false;
      }
    }
    return true;
  }

  bool WriteFloats(bm_handle_t handle, int idx, const std::vector<float>& src,
                   std::string* error) {
    auto& t = inputs[idx];
    const size_t n = ShapeCount(t.shape);
    if (src.size() != n) {
      SetErr(error, "float input size mismatch for " + name);
      return false;
    }
    if (t.dtype == BM_FLOAT32) {
      if (bm_memcpy_s2d(handle, t.device_mem,
                        const_cast<float*>(src.data())) != BM_SUCCESS) {
        SetErr(error, "s2d f32 failed for " + name);
        return false;
      }
      return true;
    }
    if (t.dtype == BM_FLOAT16) {
      std::vector<uint16_t> tmp(n);
      for (size_t i = 0; i < n; ++i) tmp[i] = FloatToHalf(src[i]);
      if (bm_memcpy_s2d(handle, t.device_mem, tmp.data()) != BM_SUCCESS) {
        SetErr(error, "s2d f16 failed for " + name);
        return false;
      }
      return true;
    }
    SetErr(error, "unsupported float input dtype for " + name);
    return false;
  }

  bool WriteInts(bm_handle_t handle, int idx, const std::vector<int32_t>& src,
                 std::string* error) {
    auto& t = inputs[idx];
    const size_t n = ShapeCount(t.shape);
    if (src.size() != n) {
      SetErr(error, "int input size mismatch for " + name);
      return false;
    }
    if (t.dtype == BM_INT32 || t.dtype == BM_UINT32) {
      if (bm_memcpy_s2d(handle, t.device_mem,
                        const_cast<int32_t*>(src.data())) != BM_SUCCESS) {
        SetErr(error, "s2d i32 failed for " + name);
        return false;
      }
      return true;
    }
    if (t.dtype == BM_FLOAT32) {
      std::vector<float> tmp(n);
      for (size_t i = 0; i < n; ++i) tmp[i] = static_cast<float>(src[i]);
      return WriteFloats(handle, idx, tmp, error);
    }
    SetErr(error, "unsupported int input dtype for " + name);
    return false;
  }

  bool ReadFloats(bm_handle_t handle, int idx, std::vector<float>* dst,
                  std::string* error) const {
    const auto& t = outputs[idx];
    const size_t n = ShapeCount(t.shape);
    dst->resize(n);
    if (t.dtype == BM_FLOAT32) {
      if (bm_memcpy_d2s(handle, dst->data(), t.device_mem) != BM_SUCCESS) {
        SetErr(error, "d2s f32 failed for " + name);
        return false;
      }
      return true;
    }
    if (t.dtype == BM_FLOAT16) {
      std::vector<uint16_t> tmp(n);
      if (bm_memcpy_d2s(handle, tmp.data(), t.device_mem) != BM_SUCCESS) {
        SetErr(error, "d2s f16 failed for " + name);
        return false;
      }
      for (size_t i = 0; i < n; ++i) (*dst)[i] = HalfToFloat(tmp[i]);
      return true;
    }
    SetErr(error, "unsupported float output dtype for " + name);
    return false;
  }

  bool ReadIntScalar(bm_handle_t handle, int idx, int32_t* val,
                     std::string* error) const {
    const auto& t = outputs[idx];
    if (t.dtype == BM_INT32 || t.dtype == BM_UINT32) {
      if (bm_memcpy_d2s(handle, val, t.device_mem) != BM_SUCCESS) {
        SetErr(error, "d2s i32 failed for " + name);
        return false;
      }
      return true;
    }
    if (t.dtype == BM_FLOAT32) {
      float f = 0.0f;
      if (bm_memcpy_d2s(handle, &f, t.device_mem) != BM_SUCCESS) {
        SetErr(error, "d2s f32 scalar failed for " + name);
        return false;
      }
      *val = static_cast<int32_t>(std::llround(f));
      return true;
    }
    SetErr(error, "unsupported int scalar output dtype for " + name);
    return false;
  }

  bool Launch(bm_handle_t handle, std::string* error) {
    if (!bmrt_launch_tensor_ex(bmrt, name.c_str(), inputs.data(),
                               static_cast<int>(inputs.size()), outputs.data(),
                               static_cast<int>(outputs.size()), true, false)) {
      SetErr(error, "bmrt_launch_tensor_ex failed for " + name);
      return false;
    }
    if (bm_thread_sync(handle) != BM_SUCCESS) {
      SetErr(error, "bm_thread_sync failed for " + name);
      return false;
    }
    return true;
  }
};

float LogAdd(float a, float b) {
  if (a == -std::numeric_limits<float>::infinity()) return b;
  if (b == -std::numeric_limits<float>::infinity()) return a;
  if (a > b) return a + std::log1p(std::exp(b - a));
  return b + std::log1p(std::exp(a - b));
}

void ComputeLogSoftmax(const std::vector<float>& logits,
                       std::vector<float>* log_probs) {
  log_probs->resize(logits.size());
  if (logits.empty()) return;
  float max_v = logits[0];
  for (size_t i = 1; i < logits.size(); ++i) {
    if (logits[i] > max_v) max_v = logits[i];
  }
  double sum_exp = 0.0;
  for (size_t i = 0; i < logits.size(); ++i) {
    sum_exp += std::exp(static_cast<double>(logits[i] - max_v));
  }
  const float log_sum = max_v + static_cast<float>(std::log(sum_exp));
  for (size_t i = 0; i < logits.size(); ++i) {
    (*log_probs)[i] = logits[i] - log_sum;
  }
}

uint64_t PackCtxKey(int32_t c0, int32_t c1) {
  return (static_cast<uint64_t>(static_cast<uint32_t>(c0)) << 32) |
         static_cast<uint32_t>(c1);
}

struct EncoderBucket {
  int max_t = 0;
  std::unique_ptr<NetHandle> net;
};

}  // namespace

struct XAsrEngine::Impl {
  bm_handle_t handle = nullptr;
  std::vector<EncoderBucket> encoders;
  NetHandle decoder;
  NetHandle joiner;
  int enc_dim = 512;
  int vocab_size = 5000;

  std::string decoding_method = "auto";
  int beam_size = 4;
  float hotwords_score = 1.5f;
  std::unique_ptr<ContextGraph> context_graph;

  bool RunDecoderCached(int32_t c0,
                        int32_t c1,
                        std::unordered_map<uint64_t, std::vector<float>>* cache,
                        const std::vector<float>** out,
                        std::string* error) {
    const uint64_t key = PackCtxKey(c0, c1);
    auto it = cache->find(key);
    if (it != cache->end()) {
      *out = &it->second;
      return true;
    }
    std::vector<int32_t> ctx = {c0, c1};
    std::vector<float> dec_out;
    if (!decoder.WriteInts(handle, 0, ctx, error) ||
        !decoder.Launch(handle, error) ||
        !decoder.ReadFloats(handle, 0, &dec_out, error)) {
      return false;
    }
    auto inserted = cache->emplace(key, std::move(dec_out));
    *out = &inserted.first->second;
    return true;
  }

  ~Impl() {
    if (handle) {
      for (auto& b : encoders) {
        if (b.net) b.net->Release(handle);
      }
      encoders.clear();
      decoder.Release(handle);
      joiner.Release(handle);
      bm_dev_free(handle);
      handle = nullptr;
    }
  }
};

XAsrEngine::XAsrEngine() : impl_(new Impl()) {}
XAsrEngine::~XAsrEngine() { delete impl_; }

static bool LoadTokens(const std::string& path,
                       std::vector<std::string>* tokens,
                       std::string* error) {
  tokens->clear();
  std::ifstream ifs(path);
  if (!ifs) {
    SetErr(error, "cannot open tokens: " + path);
    return false;
  }
  std::string line;
  while (std::getline(ifs, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.empty()) continue;
    std::istringstream ss(line);
    std::string sym;
    int id = -1;
    if (!(ss >> sym >> id) || id < 0) continue;
    if (static_cast<size_t>(id) >= tokens->size()) {
      tokens->resize(static_cast<size_t>(id) + 1);
    }
    (*tokens)[id] = sym;
  }
  if (tokens->empty()) {
    SetErr(error, "empty tokens file: " + path);
    return false;
  }
  return true;
}

bool XAsrEngine::Init(const EngineConfig& cfg, std::string* error) {
  blank_id_ = cfg.blank_id;
  unk_id_ = cfg.unk_id;
  if (!LoadTokens(cfg.tokens_path, &tokens_, error)) return false;
  if (cfg.encoder_bmodels.empty()) {
    SetErr(error, "at least one encoder bmodel is required");
    return false;
  }

  if (bm_dev_request(&impl_->handle, cfg.dev_id) != BM_SUCCESS) {
    SetErr(error, "bm_dev_request failed");
    return false;
  }

  for (const auto& path : cfg.encoder_bmodels) {
    EncoderBucket bucket;
    bucket.net = std::make_unique<NetHandle>();
    if (!bucket.net->Load(impl_->handle, path, error)) {
      return false;
    }
    bucket.max_t = static_cast<int>(bucket.net->inputs[0].shape.dims[1]);
    impl_->enc_dim = static_cast<int>(bucket.net->outputs[0].shape.dims[2]);
    impl_->encoders.push_back(std::move(bucket));
  }
  std::sort(impl_->encoders.begin(), impl_->encoders.end(),
            [](const EncoderBucket& a, const EncoderBucket& b) {
              return a.max_t < b.max_t;
            });

  if (!impl_->decoder.Load(impl_->handle, cfg.decoder_bmodel, error)) return false;
  if (!impl_->joiner.Load(impl_->handle, cfg.joiner_bmodel, error)) return false;
  impl_->vocab_size = static_cast<int>(
      impl_->joiner.outputs[0].shape.dims[impl_->joiner.outputs[0].shape.num_dims - 1]);

  // Auto-detect <unk> token ID when not explicitly specified.
  if (unk_id_ < 0) {
    for (size_t id = 0; id < tokens_.size(); ++id) {
      if (tokens_[id] == "<unk>") {
        unk_id_ = static_cast<int>(id);
        break;
      }
    }
  }

  impl_->decoding_method = cfg.decoding_method.empty() ? "auto" : cfg.decoding_method;
  impl_->beam_size = std::max(1, cfg.beam_size);
  impl_->hotwords_score = cfg.hotwords_score;
  impl_->context_graph.reset();

  if (!cfg.hotwords_file.empty()) {
    if (!SetHotwordsFromFile(cfg.hotwords_file, cfg.hotwords_score, error)) {
      return false;
    }
  } else if (!cfg.hotwords_text.empty()) {
    if (!SetHotwords(cfg.hotwords_text, cfg.hotwords_score, error)) {
      return false;
    }
  }
  return true;
}

bool XAsrEngine::SetHotwords(const std::string& hotwords_text,
                             float default_score,
                             std::string* error) {
  impl_->hotwords_score = default_score;
  if (hotwords_text.empty()) {
    impl_->context_graph.reset();
    return true;
  }
  auto graph = std::make_unique<ContextGraph>(default_score);
  if (!graph->BuildFromText(hotwords_text, tokens_, unk_id_, error)) {
    return false;
  }
  if (graph->Empty()) {
    impl_->context_graph.reset();
  } else {
    impl_->context_graph = std::move(graph);
  }
  return true;
}

bool XAsrEngine::SetHotwordsFromFile(const std::string& path,
                                     float default_score,
                                     std::string* error) {
  impl_->hotwords_score = default_score;
  if (path.empty()) {
    impl_->context_graph.reset();
    return true;
  }
  auto graph = std::make_unique<ContextGraph>(default_score);
  if (!graph->BuildFromFile(path, tokens_, unk_id_, error)) {
    return false;
  }
  if (graph->Empty()) {
    impl_->context_graph.reset();
  } else {
    impl_->context_graph = std::move(graph);
  }
  return true;
}

void XAsrEngine::ClearHotwords() {
  impl_->context_graph.reset();
}

size_t XAsrEngine::HotwordCount() const {
  return impl_->context_graph ? impl_->context_graph->NumPhrases() : 0;
}

bool XAsrEngine::TranscribePcm(const std::vector<float>& pcm_16k,
                               DecodeResult* result,
                               std::string* error) {
  Frontend fe;
  int num_frames = 0;
  std::vector<float> feats = fe.Compute(pcm_16k, &num_frames);
  return TranscribeFeatures(feats, num_frames, result, error);
}

std::vector<int> XAsrEngine::LoadedBuckets() const {
  std::vector<int> out;
  out.reserve(impl_->encoders.size());
  for (const auto& b : impl_->encoders) out.push_back(b.max_t);
  return out;
}

int XAsrEngine::ChooseBucket(int num_frames) const {
  for (const auto& b : impl_->encoders) {
    if (num_frames <= b.max_t) return b.max_t;
  }
  return impl_->encoders.back().max_t;
}

bool XAsrEngine::TranscribeFeatures(const std::vector<float>& features_raw,
                                    int num_frames,
                                    DecodeResult* result,
                                    std::string* error) {
  if (!result) {
    SetErr(error, "result is null");
    return false;
  }
  *result = DecodeResult{};
  result->num_frames = num_frames;

  const auto t0 = std::chrono::steady_clock::now();
  const int bucket_t = ChooseBucket(num_frames);
  NetHandle* enc_ptr = impl_->encoders.back().net.get();
  for (auto& b : impl_->encoders) {
    if (b.max_t == bucket_t) {
      enc_ptr = b.net.get();
      break;
    }
  }
  NetHandle& enc = *enc_ptr;
  result->bucket_t = bucket_t;

  Frontend fe;
  std::vector<float> padded_x;
  const int valid_frames = fe.PadToBucket(features_raw, num_frames, bucket_t, &padded_x);
  std::vector<int32_t> x_lens = {valid_frames};

  if (!enc.WriteFloats(impl_->handle, 0, padded_x, error) ||
      !enc.WriteInts(impl_->handle, 1, x_lens, error) ||
      !enc.Launch(impl_->handle, error)) {
    return false;
  }

  std::vector<float> enc_out;
  int32_t enc_out_len = 0;
  if (!enc.ReadFloats(impl_->handle, 0, &enc_out, error)) return false;
  if (enc.outputs.size() >= 2) {
    if (!enc.ReadIntScalar(impl_->handle, 1, &enc_out_len, error)) return false;
  } else {
    enc_out_len = static_cast<int32_t>(enc.outputs[0].shape.dims[1]);
  }
  const int max_out_t = static_cast<int>(enc.outputs[0].shape.dims[1]);
  enc_out_len = std::max(0, std::min(enc_out_len, max_out_t));
  result->encoder_out_len = enc_out_len;

  const char* dbg_env = std::getenv("XASR_DEBUG");
  const bool dbg = dbg_env && dbg_env[0] == '1';
  if (dbg) {
    int nan_e = 0;
    float min_e = 1e30f, max_e = -1e30f;
    for (float v : enc_out) {
      if (!std::isfinite(v)) ++nan_e;
      else { if (v < min_e) min_e = v; if (v > max_e) max_e = v; }
    }
    std::fprintf(stderr, "[dbg] enc_out bucket=%d n=%zu nan=%d min=%.3f max=%.3f len=%d\n",
                 bucket_t, enc_out.size(), nan_e, min_e, max_e, enc_out_len);
  }

  const auto t1 = std::chrono::steady_clock::now();

  const bool has_hotwords = impl_->context_graph && !impl_->context_graph->Empty();
  const bool use_beam =
      (impl_->decoding_method == "modified_beam_search") ||
      (impl_->decoding_method == "auto" && has_hotwords);

  const size_t dim = static_cast<size_t>(impl_->enc_dim);
  std::vector<float> frame(dim);
  std::vector<float> logits;
  std::unordered_map<uint64_t, std::vector<float>> dec_cache;
  int skipped_nonfinite = 0;

  if (!use_beam) {
    // Greedy transducer decode (context_size=2, blank=0).
    int32_t c0 = blank_id_;
    int32_t c1 = blank_id_;
    const std::vector<float>* dec_out = nullptr;
    if (!impl_->RunDecoderCached(c0, c1, &dec_cache, &dec_out, error)) {
      return false;
    }

    for (int t = 0; t < enc_out_len; ++t) {
      std::copy(enc_out.begin() + static_cast<size_t>(t) * dim,
                enc_out.begin() + static_cast<size_t>(t + 1) * dim,
                frame.begin());
      bool finite_ok = true;
      for (float v : frame) {
        if (!std::isfinite(v)) {
          finite_ok = false;
          break;
        }
      }
      if (!finite_ok) {
        ++skipped_nonfinite;
        continue;
      }
      if (!impl_->joiner.WriteFloats(impl_->handle, 0, frame, error) ||
          !impl_->joiner.WriteFloats(impl_->handle, 1, *dec_out, error) ||
          !impl_->joiner.Launch(impl_->handle, error) ||
          !impl_->joiner.ReadFloats(impl_->handle, 0, &logits, error)) {
        return false;
      }
      const int best = static_cast<int>(
          std::max_element(logits.begin(), logits.end()) - logits.begin());
      if (best == blank_id_ || best == unk_id_ || best >= impl_->vocab_size) {
        continue;
      }
      result->token_ids.push_back(best);
      c0 = c1;
      c1 = best;
      if (!impl_->RunDecoderCached(c0, c1, &dec_cache, &dec_out, error)) {
        return false;
      }
    }
  } else {
    // Modified beam search with Aho-Corasick ContextGraph shallow fusion.
    struct Hyp {
      std::vector<int> ys;
      float log_prob = 0.0f;
      const ContextState* ctx = nullptr;
    };
    const ContextGraph* cg = has_hotwords ? impl_->context_graph.get() : nullptr;
    const int beam_size = std::max(1, impl_->beam_size);
    const int top_expand = std::max(beam_size, 8);
    const int vocab_lim = std::min(impl_->vocab_size, static_cast<int>(tokens_.size()));

    std::vector<Hyp> cur_hyps;
    cur_hyps.push_back(Hyp{{blank_id_, blank_id_}, 0.0f, cg ? cg->Root() : nullptr});
    std::vector<float> log_probs;
    std::vector<int> order;

    for (int t = 0; t < enc_out_len; ++t) {
      std::copy(enc_out.begin() + static_cast<size_t>(t) * dim,
                enc_out.begin() + static_cast<size_t>(t + 1) * dim,
                frame.begin());
      bool finite_ok = true;
      for (float v : frame) {
        if (!std::isfinite(v)) {
          finite_ok = false;
          break;
        }
      }
      if (!finite_ok) {
        ++skipped_nonfinite;
        continue;
      }

      std::map<std::vector<int>, Hyp> next_map;
      for (const auto& hyp : cur_hyps) {
        const int32_t c0 = static_cast<int32_t>(hyp.ys[hyp.ys.size() - 2]);
        const int32_t c1 = static_cast<int32_t>(hyp.ys[hyp.ys.size() - 1]);
        const std::vector<float>* dec_out = nullptr;
        if (!impl_->RunDecoderCached(c0, c1, &dec_cache, &dec_out, error)) {
          return false;
        }
        if (!impl_->joiner.WriteFloats(impl_->handle, 0, frame, error) ||
            !impl_->joiner.WriteFloats(impl_->handle, 1, *dec_out, error) ||
            !impl_->joiner.Launch(impl_->handle, error) ||
            !impl_->joiner.ReadFloats(impl_->handle, 0, &logits, error)) {
          return false;
        }
        ComputeLogSoftmax(logits, &log_probs);
        const int n_cls = std::min(vocab_lim, static_cast<int>(log_probs.size()));
        if (order.size() != static_cast<size_t>(n_cls)) {
          order.resize(static_cast<size_t>(n_cls));
        }
        std::iota(order.begin(), order.end(), 0);
        const int k = std::min(top_expand, n_cls);
        std::partial_sort(order.begin(), order.begin() + k, order.end(),
                          [&](int a, int b) { return log_probs[a] > log_probs[b]; });

        std::vector<int> cands;
        cands.reserve(static_cast<size_t>(k) + 8);
        std::unordered_set<int> seen;
        auto push_cand = [&](int tok) {
          if (tok < 0 || tok >= n_cls || tok == unk_id_) return;
          if (seen.insert(tok).second) cands.push_back(tok);
        };
        push_cand(blank_id_);
        for (int i = 0; i < k; ++i) push_cand(order[i]);
        // Keep outgoing hotword continuations alive during partial phrase matches.
        if (cg && hyp.ctx && hyp.ctx != cg->Root()) {
          for (const auto& kv : hyp.ctx->next) {
            push_cand(kv.first);
          }
        }

        for (int tok : cands) {
          if (tok == blank_id_) {
            const float lp = hyp.log_prob + log_probs[tok];
            auto it = next_map.find(hyp.ys);
            if (it == next_map.end()) {
              next_map.emplace(hyp.ys, Hyp{hyp.ys, lp, hyp.ctx});
            } else {
              it->second.log_prob = LogAdd(it->second.log_prob, lp);
            }
          } else {
            float ctx_score = 0.0f;
            const ContextState* next_ctx = hyp.ctx;
            if (cg) {
              const auto step = cg->ForwardOneStep(hyp.ctx, tok);
              ctx_score = step.first;
              next_ctx = step.second;
            }
            std::vector<int> ys = hyp.ys;
            ys.push_back(tok);
            const float lp = hyp.log_prob + log_probs[tok] + ctx_score;
            auto it = next_map.find(ys);
            if (it == next_map.end()) {
              next_map.emplace(std::move(ys), Hyp{ys, lp, next_ctx});
            } else {
              it->second.log_prob = LogAdd(it->second.log_prob, lp);
              if (next_ctx && (!it->second.ctx || next_ctx->node_score > it->second.ctx->node_score)) {
                it->second.ctx = next_ctx;
              }
            }
          }
        }
      }

      cur_hyps.clear();
      cur_hyps.reserve(next_map.size());
      for (auto& kv : next_map) {
        cur_hyps.push_back(std::move(kv.second));
      }
      if (static_cast<int>(cur_hyps.size()) > beam_size) {
        std::partial_sort(cur_hyps.begin(), cur_hyps.begin() + beam_size, cur_hyps.end(),
                          [](const Hyp& a, const Hyp& b) { return a.log_prob > b.log_prob; });
        cur_hyps.resize(static_cast<size_t>(beam_size));
      } else {
        std::sort(cur_hyps.begin(), cur_hyps.end(),
                  [](const Hyp& a, const Hyp& b) { return a.log_prob > b.log_prob; });
      }
    }

    if (!cur_hyps.empty()) {
      size_t best_idx = 0;
      float best_score = -std::numeric_limits<float>::infinity();
      for (size_t i = 0; i < cur_hyps.size(); ++i) {
        const float final_score =
            cur_hyps[i].log_prob + (cg ? cg->Finalize(cur_hyps[i].ctx) : 0.0f);
        if (final_score > best_score) {
          best_score = final_score;
          best_idx = i;
        }
      }
      const auto& ys = cur_hyps[best_idx].ys;
      if (ys.size() > 2) {
        result->token_ids.assign(ys.begin() + 2, ys.end());
      }
    }
  }

  if (dbg && skipped_nonfinite > 0) {
    std::fprintf(stderr, "[dbg] skipped_nonfinite_frames=%d\n", skipped_nonfinite);
  }
  const auto t2 = std::chrono::steady_clock::now();
  result->encoder_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  result->decode_join_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
  result->total_infer_ms = std::chrono::duration<double, std::milli>(t2 - t0).count();
  result->text = DecodeTokens(result->token_ids);
  return true;
}

std::string XAsrEngine::DecodeTokens(const std::vector<int>& ids) const {
  std::string out;
  for (int id : ids) {
    if (id < 0 || id == blank_id_ || id == unk_id_) continue;
    if (static_cast<size_t>(id) >= tokens_.size()) continue;
    out += tokens_[id];
  }
  size_t pos = 0;
  while ((pos = out.find("\xe2\x96\x81", pos)) != std::string::npos) {
    out.replace(pos, 3, " ");
    ++pos;
  }
  // Collapse spaces between adjacent non-ASCII (CJK) characters while keeping
  // spaces around English/ASCII words (e.g. "昨天是 MONDAY TODAY IS").
  std::string cleaned;
  cleaned.reserve(out.size());
  auto is_ascii_word = [](unsigned char c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
           (c >= '0' && c <= '9') || c == '\'';
  };
  for (size_t i = 0; i < out.size(); ++i) {
    if (out[i] == ' ') {
      if (cleaned.empty() || cleaned.back() == ' ') continue;
      size_t j = i + 1;
      while (j < out.size() && out[j] == ' ') ++j;
      if (j >= out.size()) break;
      const unsigned char prev = static_cast<unsigned char>(cleaned.back());
      const unsigned char next = static_cast<unsigned char>(out[j]);
      if (is_ascii_word(prev) || is_ascii_word(next)) {
        cleaned.push_back(' ');
      }
      i = j - 1;
    } else {
      cleaned.push_back(out[i]);
    }
  }
  return cleaned;
}

}  // namespace xasr
