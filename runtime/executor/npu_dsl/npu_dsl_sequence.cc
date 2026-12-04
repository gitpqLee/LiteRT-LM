// Copyright 2026 The ODML Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "runtime/executor/npu_dsl/npu_dsl_sequence.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "runtime/executor/npu_dsl/npudsl/npudsl_host.h"

namespace litert::lm::npu_dsl {

Sequence::Error Sequence::Prefill(const int* ids, size_t n) {
  if (n == 0) return {};
  for (size_t i = 0; i < n; ++i) {
    if (ids[i] < 0) {
      return {NPUDSL_EINVAL,
              "the NPU DSL backend takes token ids only (no multimodal "
              "embeddings)"};
    }
  }
  // A step counted for a sampled token that was never fed holds no token.
  if (step_ > static_cast<int>(tokens_.size())) step_ = tokens_.size();
  // Every token takes a position once evaluated, the new pending one included.
  if (tokens_.size() + n > n_ctx()) {
    return {NPUDSL_EINVAL,
            std::to_string(tokens_.size() + n) + " tokens exceed the context of " +
                std::to_string(n_ctx())};
  }
  std::vector<uint32_t> run;
  run.reserve(n);
  const size_t fed_now = fed();
  for (size_t i = fed_now; i < tokens_.size(); ++i) run.push_back(tokens_[i]);
  for (size_t i = 0; i + 1 < n; ++i) run.push_back(static_cast<uint32_t>(ids[i]));
  if (!run.empty()) {
    // The tokens' logits are never read (the pending one's come from the next
    // Decode): fill the state only, no decode launch per prompt chunk.
    const int rc = HasFill() ? api_->lm_fill(lm_, run.data(), run.size())
                             : api_->lm_append(lm_, run.data(), run.size());
    if (rc != NPUDSL_OK) {
      // the lm keeps the chunks it completed: the context is what it evaluated
      const Error error = LmError(rc);
      size_t n_fed = 0;
      const uint32_t* done = api_->lm_tokens(lm_, &n_fed);
      tokens_.assign(done, done + n_fed);
      step_ = tokens_.size();
      return error;
    }
  }
  tokens_.insert(tokens_.end(), ids, ids + n);
  step_ = tokens_.size();
  return {};
}

Sequence::Error Sequence::Decode(int id, const float** logits) {
  const size_t fed_now = fed();
  // refusals first: they leave the context as it was
  if (id < 0 && tokens_.size() <= fed_now) {
    return {NPUDSL_ESTATE, "decode without an input or a pending token"};
  }
  if (fed_now + 1 > n_ctx()) {
    return {NPUDSL_EINVAL, "the context of " + std::to_string(n_ctx()) +
                               " tokens is full"};
  }
  if (id >= 0) {
    if (tokens_.size() > fed_now) {
      tokens_[fed_now] = id;  // the caller's token replaces the pending one
    } else {
      tokens_.push_back(id);
    }
  }
  const uint32_t token = static_cast<uint32_t>(tokens_[fed_now]);
  const int rc = api_->lm_append(lm_, &token, 1);
  if (rc != NPUDSL_OK) return LmError(rc);
  step_ = tokens_.size() + 1;
  *logits = api_->lm_logits(lm_);  // converted here, at the first read
  if (!*logits) return {NPUDSL_EDEVICE, api_->lm_error(lm_)};
  return {};
}

Sequence::Error Sequence::SetStep(int new_step) {
  if (new_step == step_) return {};
  const int count = tokens_.size();
  if (new_step < 0 || new_step > count) {
    return {NPUDSL_EINVAL, "step " + std::to_string(new_step) +
                               " outside the context of " +
                               std::to_string(count) + " tokens"};
  }
  if (new_step == count) {
    step_ = new_step;
    return {};
  }
  if (new_step == 0) return Reset();
  // tokens[0..new_step) stay; the last of them becomes pending, so the lm
  // keeps exactly the first new_step - 1 (fed() >= count - 1 >= new_step).
  const int rc = api_->lm_rewind(lm_, new_step - 1);
  if (rc != NPUDSL_OK) return LmError(rc);
  tokens_.resize(new_step);
  step_ = new_step;
  return {};
}

Sequence::Error Sequence::Reset() {
  const int rc = api_->lm_reset(lm_);
  if (rc != NPUDSL_OK) return LmError(rc);
  tokens_.clear();
  step_ = 0;
  return {};
}

Sequence::Error Sequence::Save(Saved* out) {
  out->state.resize(api_->lm_snapshot_bytes(lm_));
  const int rc =
      api_->lm_snapshot(lm_, out->state.data(), out->state.size());
  if (rc != NPUDSL_OK) return LmError(rc);
  out->tokens = tokens_;
  out->step = step_;
  return {};
}

Sequence::Error Sequence::Load(const Saved& saved) {
  const int rc =
      api_->lm_restore(lm_, saved.state.data(), saved.state.size());
  if (rc != NPUDSL_OK) return LmError(rc);
  const size_t fed_now = fed();
  if (saved.tokens.size() < fed_now || saved.tokens.size() > fed_now + 1) {
    Reset();
    return {NPUDSL_EINVAL, "a saved context whose tokens do not match its state"};
  }
  tokens_ = saved.tokens;
  step_ = saved.step;
  return {};
}

}  // namespace litert::lm::npu_dsl
