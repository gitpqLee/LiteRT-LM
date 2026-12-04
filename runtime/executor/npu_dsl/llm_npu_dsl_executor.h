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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NPU_DSL_LLM_NPU_DSL_EXECUTOR_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NPU_DSL_LLM_NPU_DSL_EXECUTOR_H_

#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "runtime/components/model_resources.h"
#include "runtime/executor/llm_executor.h"
#include "runtime/executor/llm_executor_io_types.h"
#include "runtime/executor/llm_executor_processed_tokens.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/npu_dsl/npu_dsl_sequence.h"
#include "runtime/executor/npu_dsl/npudsl/npudsl_host.h"

namespace litert::lm {

// Whole-model Intel NPU kernels written with the NPU DSL, as LiteRT-LM backend
// "npu_dsl". The model is a DSL package (model.json and its kernel ELFs) with
// its weights; the backend knows no model.
//
// Where the package and weights come from (first found wins):
//   - GenericBinaryData sections of the .litertlm: "npudsl/<package>/<file>"
//     for each package's files (several packages may target several NPUs),
//     "npudsl/weights.gguf" for the GGUF the packages' sources name;
//   - options npu_dsl.models (package directories, ':' separated, ';' on
//     Windows) and npu_dsl.gguf, or $NPUDSL_MODELS and $NPUDSL_GGUF.
// The .litertlm always supplies the tokenizer and LlmMetadata; its TFLite
// sections, if any, are not used.
// npu_dsl.library (or $NPUDSL_LIBRARY) names the npudsl library to load.
//
// Text tokens only, one sequence, the engine's (CPU) sampler. Rewinding is
// exact (positional state is dropped; recurrent state is re-evaluated);
// switching between sessions saves and restores the NPU state.
class LlmNpuDslExecutor : public LlmExecutor {
 public:
  static constexpr absl::string_view kBackendName = "npu_dsl";
  static constexpr absl::string_view kSectionPrefix = "npudsl/";
  static constexpr absl::string_view kGgufSection = "npudsl/weights.gguf";

  static absl::StatusOr<std::unique_ptr<LlmExecutor>> Create(
      const LlmExecutorSettings& executor_settings,
      ModelResources& model_resources);

  ~LlmNpuDslExecutor() override;

  absl::Status Prefill(const ExecutorInputs& inputs) override;
  absl::Status Prefill(const ExecutorInputs& inputs,
                       const ExecutorPrefillParams& prefill_params) override;
  // The engine samples (BackendTraits.use_external_sampler): only the logits
  // calls are implemented.
  absl::StatusOr<std::vector<std::vector<int>>> Decode() override;
  absl::Status Decode(const ExecutorInputs& inputs,
                      ::litert::TensorBuffer& output_logits) override;
  absl::StatusOr<::litert::TensorBuffer> DecodeLogits(
      const ExecutorInputs& inputs) override;

  absl::string_view ExecutorBackendName() const override { return "NPU_DSL"; }
  absl::StatusOr<int> GetVocabSize() override;
  absl::StatusOr<int> GetCurrentStep() const override;
  absl::Status SetCurrentStep(int current_step) override;
  absl::StatusOr<LlmExecutorSettings> GetExecutorSettings() const override;
  absl::Status UpdateExecutorSettings(
      const LlmExecutorSettings& executor_settings) override;
  absl::StatusOr<RuntimeConfig> GetRuntimeConfig() const override;
  absl::Status UpdateRuntimeConfig(const RuntimeConfig& runtime_config) override;
  absl::StatusOr<RuntimeState> GetRuntimeState() const override;
  absl::Status UpdateRuntimeState(const RuntimeState& runtime_state) override;
  absl::StatusOr<const ProcessedTokens*> GetProcessedTokens() const override;
  absl::Status Reset() override;

  absl::StatusOr<std::unique_ptr<LlmContext>> CreateNewContext(
      std::optional<uint32_t> lora_id,
      RuntimeConfig runtime_config) const override;
  absl::StatusOr<std::unique_ptr<LlmContext>> CloneContext() const override;
  absl::Status RestoreContext(std::unique_ptr<LlmContext> context) override;

 private:
  LlmNpuDslExecutor(const npudsl_host_api* api, npudsl_lm* lm,
                    LlmExecutorSettings settings);

  absl::Status Check(const npu_dsl::Sequence::Error& error) const;
  absl::StatusOr<int> InputToken(const ExecutorInputs& inputs) const;
  absl::Status DecodeInto(const ExecutorInputs& inputs,
                          ::litert::TensorBuffer& output_logits);
  void SyncProcessedTokens();

  const npudsl_host_api* api_;
  npudsl_lm* lm_;
  // the sequence mutates through the const context calls' snapshots
  mutable npu_dsl::Sequence sequence_;
  LlmExecutorSettings settings_;
  RuntimeConfig runtime_config_;
  ProcessedTokens processed_tokens_;
  bool ran_decode_ = false;
  // DecodeLogits' buffer (vocab floats), allocated once: each call returns a
  // reference to it, valid until the next decode step overwrites it (the
  // engine samples from it before it decodes again)
  std::optional<::litert::TensorBuffer> logits_buffer_;
  // npu_dsl.trace / NPUDSL_TRACE: the ids evaluated, on stderr (the CLI hides
  // INFO logs)
  bool trace_ = false;
};

}  // namespace litert::lm

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NPU_DSL_LLM_NPU_DSL_EXECUTOR_H_
