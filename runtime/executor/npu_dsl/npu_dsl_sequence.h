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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NPU_DSL_NPU_DSL_SEQUENCE_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NPU_DSL_NPU_DSL_SEQUENCE_H_

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "runtime/executor/npu_dsl/npudsl/npudsl_host.h"

namespace litert::lm::npu_dsl {

// LiteRT-LM's step bookkeeping over one npudsl_lm, in plain C++ (no LiteRT or
// absl types, so it is testable against the npudsl library alone).
//
// The context is `tokens()`: the tokens the lm has evaluated (`fed()` of them)
// and possibly one pending token after them -- the compiled executor's
// convention, which the engine relies on:
//   Prefill(ids)  evaluates the pending token and ids[0..n-2]; ids[n-1] becomes
//                 pending; step = tokens().size().
//   Decode(id)    id (if any) becomes the pending token; it is evaluated, its
//                 logits returned; step = tokens().size() + 1 (the step counts
//                 the token the caller samples and feeds next).
//   SetStep(s)    s == tokens().size(): drop that counted slot; 0: reset;
//                 0 < s < tokens().size(): the context becomes tokens[0..s),
//                 the last of them pending (the lm rewinds, exactly).
class Sequence {
 public:
  struct Error {
    int rc = NPUDSL_OK;  // NPUDSL_* code
    std::string message;
    bool ok() const { return rc == NPUDSL_OK; }
  };

  // A saved context: the lm's state snapshot and the bookkeeping around it.
  struct Saved {
    std::vector<uint8_t> state;
    std::vector<int> tokens;
    int step = 0;
  };

  Sequence(const npudsl_host_api* api, npudsl_lm* lm) : api_(api), lm_(lm) {}

  int step() const { return step_; }
  const std::vector<int>& tokens() const { return tokens_; }
  size_t fed() const { return api_->lm_position(lm_); }
  bool has_pending() const { return tokens_.size() > fed(); }
  uint32_t n_ctx() const { return api_->lm_n_ctx(lm_); }
  uint32_t vocab() const { return api_->lm_info(lm_)->vocab; }

  Error Prefill(const int* ids, size_t n);
  // `id` < 0: decode the pending token as it is. On success `*logits` points at
  // vocab() floats, valid until the next call.
  Error Decode(int id, const float** logits);
  Error SetStep(int new_step);
  Error Reset();
  Error Save(Saved* out);
  Error Load(const Saved& saved);

 private:
  Error LmError(int rc) const { return {rc, api_->lm_error(lm_)}; }
  // lm_fill is a later member of the table: older libraries lack it
  bool HasFill() const {
    return api_->struct_size >= offsetof(npudsl_host_api, lm_fill) +
                                    sizeof(api_->lm_fill) &&
           api_->lm_fill != nullptr;
  }

  const npudsl_host_api* api_;
  npudsl_lm* lm_;
  std::vector<int> tokens_;
  int step_ = 0;
};

}  // namespace litert::lm::npu_dsl

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NPU_DSL_NPU_DSL_SEQUENCE_H_
