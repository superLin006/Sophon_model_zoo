#include "context_graph.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <queue>
#include <sstream>

namespace xasr {

namespace {

constexpr const char* kSpaceMarker = "\xe2\x96\x81";  // UTF-8 '▁'

std::string Trim(const std::string& s) {
  size_t start = 0;
  while (start < s.size() &&
         std::isspace(static_cast<unsigned char>(s[start]))) {
    ++start;
  }
  size_t end = s.size();
  while (end > start &&
         std::isspace(static_cast<unsigned char>(s[end - 1]))) {
    --end;
  }
  return s.substr(start, end - start);
}

bool ParseFloatStrict(const std::string& s, float* out) {
  if (s.empty()) return false;
  char* end = nullptr;
  const float val = std::strtof(s.c_str(), &end);
  if (end == s.c_str() || *end != '\0') return false;
  *out = val;
  return true;
}

bool ParseLine(const std::string& raw_line,
               float default_score,
               std::string* phrase,
               float* score) {
  std::string line = Trim(raw_line);
  if (line.empty() || line[0] == '#') return false;

  *score = default_score;
  *phrase = line;

  // Format 1: "phrase :2.5" or "phrase:2.5"
  const size_t colon = line.rfind(':');
  if (colon != std::string::npos && colon > 0) {
    float parsed = 0.0f;
    if (ParseFloatStrict(Trim(line.substr(colon + 1)), &parsed)) {
      *phrase = Trim(line.substr(0, colon));
      *score = parsed;
      return !phrase->empty();
    }
  }

  // Format 2: "phrase 2.0" (trailing whitespace-separated float token)
  const size_t sp = line.find_last_of(" \t");
  if (sp != std::string::npos && sp > 0) {
    float parsed = 0.0f;
    const std::string tail = Trim(line.substr(sp + 1));
    if (ParseFloatStrict(tail, &parsed) &&
        (tail.find('.') != std::string::npos || tail[0] == '+' || tail[0] == '-' ||
         std::isdigit(static_cast<unsigned char>(tail[0])))) {
      *phrase = Trim(line.substr(0, sp));
      *score = parsed;
      return !phrase->empty();
    }
  }

  return !phrase->empty();
}

size_t Utf8CharLen(unsigned char lead) {
  if ((lead & 0x80u) == 0) return 1;
  if ((lead & 0xe0u) == 0xc0u) return 2;
  if ((lead & 0xf0u) == 0xe0u) return 3;
  if ((lead & 0xf8u) == 0xf0u) return 4;
  return 1;
}

bool IsAsciiWordChar(unsigned char c) {
  return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == '\'';
}

bool FlushAsciiWord(const std::string& word_upper,
                    const std::unordered_map<std::string, int>& token_to_id,
                    int unk_id,
                    std::vector<int>* out) {
  if (word_upper.empty()) return true;
  const std::string prefixed = std::string(kSpaceMarker) + word_upper;
  size_t pos = 0;
  while (pos < prefixed.size()) {
    int found_id = -1;
    size_t best_len = 0;
    for (size_t end = prefixed.size(); end > pos; --end) {
      const auto it = token_to_id.find(prefixed.substr(pos, end - pos));
      if (it != token_to_id.end() && it->second != unk_id) {
        found_id = it->second;
        best_len = end - pos;
        break;
      }
    }
    if (found_id < 0) {
      // Allow skipping leading '▁' when no token begins with '▁'.
      if (pos == 0 && prefixed.compare(0, 3, kSpaceMarker) == 0) {
        pos = 3;
        continue;
      }
      return false;
    }
    out->push_back(found_id);
    pos += best_len;
  }
  return true;
}

}  // namespace

ContextGraph::ContextGraph(float default_context_score)
    : default_score_(default_context_score) {
  root_ = NewState(-1);
  root_->fail = root_;
}

ContextState* ContextGraph::NewState(int token) {
  auto st = std::make_unique<ContextState>();
  st->id = static_cast<int>(nodes_.size());
  st->token = token;
  ContextState* raw = st.get();
  nodes_.push_back(std::move(st));
  return raw;
}

std::vector<int> ContextGraph::TokenizePhrase(
    const std::string& phrase,
    const std::unordered_map<std::string, int>& token_to_id,
    int unk_id) {
  std::vector<int> ids;
  std::string ascii_word;

  auto flush = [&]() -> bool {
    if (ascii_word.empty()) return true;
    const bool ok = FlushAsciiWord(ascii_word, token_to_id, unk_id, &ids);
    ascii_word.clear();
    return ok;
  };

  size_t i = 0;
  while (i < phrase.size()) {
    const unsigned char lead = static_cast<unsigned char>(phrase[i]);
    const size_t len = std::min(Utf8CharLen(lead), phrase.size() - i);
    if (len == 1) {
      if (IsAsciiWordChar(lead)) {
        ascii_word.push_back(static_cast<char>(std::toupper(lead)));
      } else {
        if (!flush()) return {};
        // Skip whitespace and common ASCII punctuation separators.
        if (std::isspace(lead) || lead == '-' || lead == '_' || lead == ',' ||
            lead == '.' || lead == ';' || lead == '!' || lead == '?') {
          i += len;
          continue;
        }
        // Digits or other symbols: try "▁c" then bare "c".
        const std::string ch = phrase.substr(i, len);
        auto it = token_to_id.find(std::string(kSpaceMarker) + ch);
        if (it == token_to_id.end() || it->second == unk_id) {
          it = token_to_id.find(ch);
        }
        if (it == token_to_id.end() || it->second == unk_id) return {};
        ids.push_back(it->second);
      }
    } else {
      if (!flush()) return {};
      const std::string ch = phrase.substr(i, len);
      // Ignore full-width punctuation separators.
      if (ch == "\xef\xbc\x8c" || ch == "\xe3\x80\x82" || ch == "\xef\xbc\x9b" ||
          ch == "\xe3\x80\x81" || ch == "\xef\xbc\x81" || ch == "\xef\xbc\x9f") {
        i += len;
        continue;
      }
      auto it = token_to_id.find(std::string(kSpaceMarker) + ch);
      if (it == token_to_id.end() || it->second == unk_id) {
        it = token_to_id.find(ch);
      }
      if (it == token_to_id.end() || it->second == unk_id) return {};
      ids.push_back(it->second);
    }
    i += len;
  }

  if (!flush()) return {};
  return ids;
}

bool ContextGraph::BuildFromText(const std::string& hotwords_text,
                                 const std::vector<std::string>& tokens,
                                 int unk_id,
                                 std::string* error) {
  (void)error;
  nodes_.clear();
  num_phrases_ = 0;
  skipped_phrases_ = 0;
  root_ = NewState(-1);
  root_->fail = root_;

  if (hotwords_text.empty()) return true;

  std::unordered_map<std::string, int> token_to_id;
  token_to_id.reserve(tokens.size() * 2);
  for (size_t id = 0; id < tokens.size(); ++id) {
    if (!tokens[id].empty()) {
      token_to_id.emplace(tokens[id], static_cast<int>(id));
    }
  }

  std::istringstream iss(hotwords_text);
  std::string raw_line;
  while (std::getline(iss, raw_line)) {
    std::string phrase;
    float phrase_score = default_score_;
    if (!ParseLine(raw_line, default_score_, &phrase, &phrase_score)) {
      continue;
    }
    const std::vector<int> ids = TokenizePhrase(phrase, token_to_id, unk_id);
    if (ids.empty()) {
      ++skipped_phrases_;
      continue;
    }
    ContextState* cur = root_;
    float expected_node_score = 0.0f;
    for (int tok : ids) {
      expected_node_score += phrase_score;
      auto it = cur->next.find(tok);
      ContextState* next = nullptr;
      if (it == cur->next.end()) {
        next = NewState(tok);
        next->token_score = phrase_score;
        next->node_score = expected_node_score;
        cur->next.emplace(tok, next);
      } else {
        next = it->second;
        if (phrase_score > next->token_score) {
          next->token_score = phrase_score;
        }
        if (expected_node_score > next->node_score) {
          next->node_score = expected_node_score;
        }
      }
      cur = next;
    }
    cur->is_end = true;
    ++num_phrases_;
  }

  // BFS to propagate banked_score and build Aho-Corasick failure links.
  std::queue<ContextState*> q;
  for (const auto& kv : root_->next) {
    ContextState* child = kv.second;
    child->fail = root_;
    child->banked_score = child->is_end ? child->node_score : 0.0f;
    q.push(child);
  }
  while (!q.empty()) {
    ContextState* u = q.front();
    q.pop();
    for (const auto& kv : u->next) {
      const int tok = kv.first;
      ContextState* v = kv.second;
      ContextState* f = u->fail;
      while (f != root_ && f->next.find(tok) == f->next.end()) {
        f = f->fail;
      }
      auto fit = f->next.find(tok);
      v->fail = (fit != f->next.end() && fit->second != v) ? fit->second : root_;
      v->banked_score = v->is_end ? v->node_score : u->banked_score;
      q.push(v);
    }
  }

  const char* dbg = std::getenv("XASR_DEBUG");
  if (dbg && dbg[0] == '1') {
    std::fprintf(stderr,
                 "[context_graph] phrases=%zu skipped=%zu states=%zu\n",
                 num_phrases_, skipped_phrases_, nodes_.size());
  }
  return true;
}

bool ContextGraph::BuildFromFile(const std::string& path,
                                 const std::vector<std::string>& tokens,
                                 int unk_id,
                                 std::string* error) {
  std::ifstream ifs(path);
  if (!ifs) {
    if (error) *error = "cannot open hotwords file: " + path;
    return false;
  }
  std::ostringstream oss;
  oss << ifs.rdbuf();
  return BuildFromText(oss.str(), tokens, unk_id, error);
}

std::pair<float, const ContextState*> ContextGraph::ForwardOneStep(
    const ContextState* state,
    int token) const {
  if (!root_) return {0.0f, nullptr};
  if (!state) state = root_;

  auto it = state->next.find(token);
  if (it != state->next.end()) {
    const ContextState* next = it->second;
    return {next->node_score - state->node_score, next};
  }

  const ContextState* cur = state->fail ? state->fail : root_;
  while (cur != root_ && cur->next.find(token) == cur->next.end()) {
    cur = cur->fail ? cur->fail : root_;
  }
  auto fit = cur->next.find(token);
  const ContextState* next = (fit != cur->next.end()) ? fit->second : root_;
  // Refund any unbanked bonus from the abandoned partial prefix and grant any
  // prefix bonus earned by the fallback destination.
  return {next->node_score - state->unbanked(), next};
}

float ContextGraph::Finalize(const ContextState* state) const {
  if (!state || state == root_) return 0.0f;
  return -state->unbanked();
}

}  // namespace xasr
