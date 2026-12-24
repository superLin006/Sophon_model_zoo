#include "context_graph.h"

#include <cassert>
#include <cmath>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

using xasr::ContextGraph;
using xasr::ContextState;

namespace {

int g_failed = 0;

void Check(bool ok, const std::string& name, const std::string& detail = "") {
  if (ok) {
    std::cout << "[PASS] " << name << "\n";
  } else {
    ++g_failed;
    std::cerr << "[FAIL] " << name << (detail.empty() ? "" : ": " + detail) << "\n";
  }
}

bool Near(float a, float b, float eps = 1e-4f) {
  return std::fabs(a - b) <= eps;
}

std::vector<std::string> LoadTokens(const std::string& path) {
  std::vector<std::string> tokens;
  std::ifstream ifs(path);
  assert(ifs.is_open());
  std::string line;
  while (std::getline(ifs, line)) {
    std::istringstream ss(line);
    std::string sym;
    int id = -1;
    if (ss >> sym >> id && id >= 0) {
      if (static_cast<size_t>(id) >= tokens.size()) {
        tokens.resize(static_cast<size_t>(id) + 1);
      }
      tokens[id] = sym;
    }
  }
  return tokens;
}

float ScoreSequence(const ContextGraph& g, const std::vector<int>& seq) {
  const ContextState* st = g.Root();
  float total = 0.0f;
  for (int tok : seq) {
    auto step = g.ForwardOneStep(st, tok);
    total += step.first;
    st = step.second;
  }
  total += g.Finalize(st);
  return total;
}

}  // namespace

int main(int argc, char** argv) {
  const std::string tok_path = argc > 1 ? argv[1] : "x-asr/configs/tokens.txt";
  const auto tokens = LoadTokens(tok_path);
  std::unordered_map<std::string, int> tok2id;
  int unk_id = -1;
  for (size_t i = 0; i < tokens.size(); ++i) {
    if (!tokens[i].empty()) tok2id.emplace(tokens[i], static_cast<int>(i));
    if (tokens[i] == "<unk>") unk_id = static_cast<int>(i);
  }
  Check(!tokens.empty() && unk_id >= 0, "loaded tokens.txt", std::to_string(tokens.size()));

  // Tokenization checks: CJK, English, acronyms, mixed
  for (const std::string phrase : {"一般现在时", "李海腾", "攀爬识别", "MONDAY", "DEEPSEEK", "HDMI", "会议室b"}) {
    auto ids = ContextGraph::TokenizePhrase(phrase, tok2id, unk_id);
    Check(!ids.empty(), "tokenize " + phrase, "len=" + std::to_string(ids.size()));
  }

  // Exact Aho-Corasick score accounting
  ContextGraph cg(1.5f);
  std::string err;
  const std::string hw =
      "# comment\n"
      "一般现在时 :2.5\n"
      "会议室\n"
      "会议室大屏 2.0\n";
  Check(cg.BuildFromText(hw, tokens, unk_id, &err), "BuildFromText succeeded", err);
  Check(cg.NumPhrases() == 3, "3 hotword phrases loaded", std::to_string(cg.NumPhrases()));

  const auto p_tense = ContextGraph::TokenizePhrase("一般现在时", tok2id, unk_id);
  const auto p_tense_miss = ContextGraph::TokenizePhrase("一般现代时", tok2id, unk_id);
  const auto p_tense_prefix = ContextGraph::TokenizePhrase("一般现", tok2id, unk_id);
  const auto p_room = ContextGraph::TokenizePhrase("会议室", tok2id, unk_id);
  const auto p_room_big = ContextGraph::TokenizePhrase("会议室大屏", tok2id, unk_id);
  const auto p_room_other = ContextGraph::TokenizePhrase("会议室灯", tok2id, unk_id);

  Check(Near(ScoreSequence(cg, p_tense), 5 * 2.5f),
        "exact full match score = 12.5", std::to_string(ScoreSequence(cg, p_tense)));
  Check(Near(ScoreSequence(cg, p_tense_miss), 0.0f),
        "partial + mismatch rolls back to 0.0", std::to_string(ScoreSequence(cg, p_tense_miss)));
  Check(Near(ScoreSequence(cg, p_tense_prefix), 0.0f),
        "partial + Finalize rolls back to 0.0", std::to_string(ScoreSequence(cg, p_tense_prefix)));
  Check(Near(ScoreSequence(cg, p_room), 3 * 2.0f),
        "shared prefix room inherits max token score 2.0", std::to_string(ScoreSequence(cg, p_room)));
  Check(Near(ScoreSequence(cg, p_room_big), 5 * 2.0f),
        "nested longer match score = 10.0", std::to_string(ScoreSequence(cg, p_room_big)));
  Check(Near(ScoreSequence(cg, p_room_other), 3 * 2.0f),
        "banked shorter match preserved on longer mismatch", std::to_string(ScoreSequence(cg, p_room_other)));

  // Fallback chain: unrelated prefix immediately followed by exact match
  std::vector<int> combined = ContextGraph::TokenizePhrase("今天", tok2id, unk_id);
  combined.insert(combined.end(), p_tense.begin(), p_tense.end());
  Check(Near(ScoreSequence(cg, combined), 5 * 2.5f),
        "prefix noise + exact match scores cleanly", std::to_string(ScoreSequence(cg, combined)));

  if (g_failed == 0) {
    std::cout << "ALL CONTEXT GRAPH TESTS PASSED\n";
    return 0;
  }
  return 1;
}
