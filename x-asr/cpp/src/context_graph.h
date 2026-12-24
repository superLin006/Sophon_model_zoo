#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace xasr {

struct ContextState {
  int id = 0;
  int token = -1;
  float token_score = 0.0f;
  float node_score = 0.0f;
  float banked_score = 0.0f;
  bool is_end = false;
  std::unordered_map<int, ContextState*> next;
  ContextState* fail = nullptr;

  // Score accumulated on an active partial match that has not yet reached a complete phrase.
  float unbanked() const { return node_score - banked_score; }
};

/**
 * Aho-Corasick prefix-tree hotword boosting graph (sherpa-onnx ContextGraph semantics).
 *
 * Complete phrase match yields exact total bonus `sum(token_scores)`.
 * Partial match that diverges or ends at utterance Finalize() rolls back its `unbanked()`
 * bonus so non-matching prefixes cause zero false bias.
 */
class ContextGraph {
 public:
  explicit ContextGraph(float default_context_score = 1.5f);

  bool BuildFromText(const std::string& hotwords_text,
                     const std::vector<std::string>& tokens,
                     int unk_id,
                     std::string* error);

  bool BuildFromFile(const std::string& path,
                     const std::vector<std::string>& tokens,
                     int unk_id,
                     std::string* error);

  const ContextState* Root() const { return root_; }

  std::pair<float, const ContextState*> ForwardOneStep(const ContextState* state,
                                                       int token) const;

  float Finalize(const ContextState* state) const;

  bool Empty() const { return num_phrases_ == 0; }
  size_t NumPhrases() const { return num_phrases_; }
  size_t SkippedPhrases() const { return skipped_phrases_; }

  // Tokenize a hotword phrase using the X-ASR tokens.txt SentencePiece vocabulary.
  // Returns empty vector if the phrase is empty or contains any OOV character.
  static std::vector<int> TokenizePhrase(
      const std::string& phrase,
      const std::unordered_map<std::string, int>& token_to_id,
      int unk_id = -1);

 private:
  ContextState* NewState(int token);

  float default_score_ = 1.5f;
  size_t num_phrases_ = 0;
  size_t skipped_phrases_ = 0;
  std::vector<std::unique_ptr<ContextState>> nodes_;
  ContextState* root_ = nullptr;
};

}  // namespace xasr
