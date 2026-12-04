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

#include "runtime/executor/npu_dsl/llm_npu_dsl_executor.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/log/log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/numbers.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "runtime/components/model_resources.h"
#include "runtime/executor/executor_backend_registry.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/llm_executor.h"
#include "runtime/executor/llm_executor_io_types.h"
#include "runtime/executor/llm_executor_processed_tokens.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/npu_dsl/npu_dsl_library.h"
#include "runtime/executor/npu_dsl/npu_dsl_sequence.h"
#include "runtime/executor/npu_dsl/npudsl/npudsl_host.h"
#include "runtime/util/convert_tensor_buffer.h"

namespace litert::lm {
namespace {

using npu_dsl::LoadHostApi;
using npu_dsl::Sequence;
using npu_dsl::ToStatus;

// One package's files among the .litertlm's sections: "npudsl/<package>/" +
// the file name. Owned by the library once handed over (released through
// `Release`); the ModelResources outlive every executor and so every runner.
struct SectionFiles {
  ModelResources* resources;
  std::string prefix;

  static int Get(void* ctx, const char* name, const void** data,
                 uint64_t* bytes) {
    auto* self = static_cast<SectionFiles*>(ctx);
    auto buffer = self->resources->GetGenericBinaryDataBuffer(
        absl::StrCat(self->prefix, name));
    if (!buffer.ok()) return NPUDSL_ENOTFOUND;
    *data = buffer->data();
    *bytes = buffer->size();
    return NPUDSL_OK;
  }
  static void Release(void* ctx) { delete static_cast<SectionFiles*>(ctx); }
};

// A context saved by CloneContext: the NPU state and the token bookkeeping.
class NpuDslProcessedContext : public ProcessedContext {
 public:
  explicit NpuDslProcessedContext(ProcessedTokens tokens = {},
                                  std::optional<Sequence::Saved> saved = {})
      : processed_tokens_(std::move(tokens)), saved_(std::move(saved)) {}
  std::optional<uint32_t> lora_id() const override { return std::nullopt; }
  void set_lora_id(std::optional<uint32_t>) override {}
  ProcessedTokens& processed_tokens() override { return processed_tokens_; }
  const std::optional<Sequence::Saved>& saved() const { return saved_; }

 private:
  ProcessedTokens processed_tokens_;
  std::optional<Sequence::Saved> saved_;
};

std::string Option(const LlmExecutorSettings& settings, absl::string_view key,
                   const char* env) {
  if (auto v = settings.GetCustomBackendOption(key); v.has_value()) {
    return std::string(*v);
  }
  const char* e = std::getenv(env);
  return e ? std::string(e) : std::string();
}

void Log(void*, int level, const char* message) {
  if (level == NPUDSL_LOG_ERROR) {
    ABSL_LOG(ERROR) << message;
  } else if (level == NPUDSL_LOG_WARN) {
    ABSL_LOG(WARNING) << message;
  } else {
    ABSL_LOG(INFO) << message;
  }
}

}  // namespace

absl::StatusOr<std::unique_ptr<LlmExecutor>> LlmNpuDslExecutor::Create(
    const LlmExecutorSettings& executor_settings,
    ModelResources& model_resources) {
  ABSL_ASSIGN_OR_RETURN(
      const npudsl_host_api* api,
      LoadHostApi(Option(executor_settings, "library", "NPUDSL_LIBRARY")));

  // the packages: the .litertlm's own, then the configured directories
  std::unique_ptr<npudsl_catalog, void (*)(npudsl_catalog*)> catalog(
      api->catalog_create(), api->catalog_free);
  if (!catalog) return absl::ResourceExhaustedError("npudsl catalog");
  const std::vector<std::string> sections =
      model_resources.GetGenericBinaryDataNames();
  for (const std::string& name : sections) {
    if (!absl::StartsWith(name, kSectionPrefix) ||
        !absl::EndsWith(name, "/model.json")) {
      continue;
    }
    auto* files = new SectionFiles{
        &model_resources, name.substr(0, name.size() - strlen("model.json"))};
    const std::string label = absl::StrCat("litertlm:", files->prefix);
    const npudsl_files f{sizeof(npudsl_files), files, &SectionFiles::Get,
                         &SectionFiles::Release, label.c_str()};
    api->catalog_add_files(catalog.get(), &f);  // releases `files` on failure
  }
  const std::string models =
      Option(executor_settings, "models", "NPUDSL_MODELS");
  if (!models.empty()) api->catalog_add_path_list(catalog.get(), models.c_str());
  ABSL_LOG(INFO) << "npu_dsl packages:\n" << api->catalog_log(catalog.get());

  // the weights: the .litertlm's GGUF, else the configured file
  npudsl_gguf* gguf = nullptr;
  char err[4096] = "";
  if (std::find(sections.begin(), sections.end(), kGgufSection) !=
      sections.end()) {
    ABSL_ASSIGN_OR_RETURN(
        absl::string_view bytes,
        model_resources.GetGenericBinaryDataBuffer(kGgufSection));
    const int rc = api->gguf_open_memory(bytes.data(), bytes.size(), &gguf,
                                         err, sizeof(err));
    if (rc != NPUDSL_OK) return ToStatus(rc, absl::StrCat(kGgufSection, ": ", err));
  } else if (const std::string path =
                 Option(executor_settings, "gguf", "NPUDSL_GGUF");
             !path.empty()) {
    const int rc = api->gguf_open(path.c_str(), &gguf, err, sizeof(err));
    if (rc != NPUDSL_OK) return ToStatus(rc, err);
  }
  npudsl_tensor_source source{};
  if (gguf) {
    source = api->gguf_source(gguf);
    source.file_backed = 1;  // a file mapping either way: the section is mmap'd
  }

  uint32_t n_ctx = 0;
  if (const std::string v = Option(executor_settings, "n_ctx", "NPUDSL_N_CTX");
      !v.empty() && !absl::SimpleAtoi(v, &n_ctx)) {
    if (gguf) api->gguf_free(gguf);
    return absl::InvalidArgumentError(absl::StrCat("npu_dsl.n_ctx: ", v));
  }
  const npudsl_lm_options options{sizeof(npudsl_lm_options), n_ctx, -1, &Log,
                                  nullptr};
  npudsl_lm* lm = nullptr;
  const int rc = api->lm_open(catalog.get(), gguf ? &source : nullptr, &options,
                              &lm, err, sizeof(err));
  // the runner holds the converted weights: the GGUF (and its mapping of a
  // file) is not read again
  if (gguf) api->gguf_free(gguf);
  if (rc != NPUDSL_OK) return ToStatus(rc, absl::StrCat("npu_dsl: ", err));
  return std::unique_ptr<LlmExecutor>(
      new LlmNpuDslExecutor(api, lm, executor_settings));
}

LlmNpuDslExecutor::LlmNpuDslExecutor(const npudsl_host_api* api,
                                     npudsl_lm* lm, LlmExecutorSettings settings)
    : api_(api),
      lm_(lm),
      sequence_(api, lm),
      settings_(std::move(settings)) {
  trace_ = !Option(settings_, "trace", "NPUDSL_TRACE").empty();
  // the engine bounds prompts and generation by the executor's context
  const uint32_t n_ctx = sequence_.n_ctx();
  if (settings_.GetMaxNumTokens() == 0 || settings_.GetMaxNumTokens() > n_ctx) {
    settings_.SetMaxNumTokens(n_ctx);
  }
  const npudsl_model_info* info = api_->lm_info(lm_);
  ABSL_LOG(INFO) << "npu_dsl: running " << info->name << " from "
                 << api_->lm_origin(lm_) << " (vocabulary " << info->vocab
                 << ", context " << n_ctx << ", "
                 << (api_->lm_rewindable(lm_) ? "rewind by position"
                                              : "rewind by re-evaluation")
                 << ")";
  if (trace_) {
    std::cerr << "npu_dsl: running " << info->name << " from "
              << api_->lm_origin(lm_) << ", context " << n_ctx << std::endl;
  }
}

LlmNpuDslExecutor::~LlmNpuDslExecutor() { api_->lm_free(lm_); }

absl::Status LlmNpuDslExecutor::Check(const Sequence::Error& error) const {
  return ToStatus(error.rc, absl::StrCat("npu_dsl: ", error.message));
}

void LlmNpuDslExecutor::SyncProcessedTokens() {
  const std::vector<int>& tokens = sequence_.tokens();
  const size_t fed = sequence_.fed();
  ProcessedTokens p;
  p.AddProcessedTokens(std::vector<int>(tokens.begin(), tokens.begin() + fed));
  if (tokens.size() > fed) {
    p.AddPendingInputToken({std::make_shared<TokenData>(tokens[fed])})
        .IgnoreError();
  }
  processed_tokens_ = std::move(p);
}

absl::Status LlmNpuDslExecutor::Prefill(const ExecutorInputs& inputs) {
  return Prefill(inputs, ExecutorPrefillParams());
}

absl::Status LlmNpuDslExecutor::Prefill(
    const ExecutorInputs& inputs, const ExecutorPrefillParams& prefill_params) {
  ABSL_ASSIGN_OR_RETURN(const ::litert::TensorBuffer* ids,
                        inputs.GetTextTokenIdsPtr());
  LITERT_ASSIGN_OR_RETURN(auto span, ReferTensorBufferAsSpan<int>(*ids));
  if (trace_) {
    std::cerr << "npu_dsl: prefill at step " << sequence_.step() << " ids ";
    for (size_t i = 0; i < span.size(); ++i) {
      std::cerr << (i ? "," : "") << span[i];
    }
    std::cerr << std::endl;
  }
  const absl::Status status = Check(sequence_.Prefill(span.data(), span.size()));
  SyncProcessedTokens();
  return status;
}

absl::StatusOr<int> LlmNpuDslExecutor::InputToken(
    const ExecutorInputs& inputs) const {
  auto ids = inputs.GetTextTokenIdsPtr();
  if (!ids.ok()) return -1;  // no input: decode the pending token
  LITERT_ASSIGN_OR_RETURN(auto span, ReferTensorBufferAsSpan<int>(**ids));
  if (span.size() != 1) {
    return absl::InvalidArgumentError(absl::StrCat(
        "npu_dsl decodes one token of one candidate, got ", span.size()));
  }
  return span[0];
}

absl::Status LlmNpuDslExecutor::DecodeInto(const ExecutorInputs& inputs,
                                           ::litert::TensorBuffer& out) {
  ABSL_ASSIGN_OR_RETURN(const int token, InputToken(inputs));
  if (trace_) {
    std::cerr << "npu_dsl: decode at step " << sequence_.step() << " id "
              << token << std::endl;
  }
  const float* logits = nullptr;
  const absl::Status status = Check(sequence_.Decode(token, &logits));
  SyncProcessedTokens();
  ABSL_RETURN_IF_ERROR(status);
  ran_decode_ = true;
  LITERT_ASSIGN_OR_RETURN(auto dst, ReferTensorBufferAsSpan<float>(out));
  const uint32_t vocab = sequence_.vocab();
  if (dst.size() < vocab) {
    return absl::InvalidArgumentError(absl::StrCat(
        "logits buffer of ", dst.size(), " floats, the vocabulary is ", vocab));
  }
  std::memcpy(dst.data(), logits, vocab * sizeof(float));
  return absl::OkStatus();
}

absl::StatusOr<std::vector<std::vector<int>>> LlmNpuDslExecutor::Decode() {
  return absl::UnimplementedError(
      "npu_dsl returns logits; the engine's sampler picks the token");
}

absl::Status LlmNpuDslExecutor::Decode(const ExecutorInputs& inputs,
                                       ::litert::TensorBuffer& output_logits) {
  return DecodeInto(inputs, output_logits);
}

absl::StatusOr<::litert::TensorBuffer> LlmNpuDslExecutor::DecodeLogits(
    const ExecutorInputs& inputs) {
  if (!logits_buffer_.has_value()) {
    const int vocab = static_cast<int>(sequence_.vocab());
    LITERT_ASSIGN_OR_RETURN(auto logits,
                            CreateTensorBuffer<float>({1, 1, vocab}));
    logits_buffer_ = std::move(logits);
  }
  ABSL_RETURN_IF_ERROR(DecodeInto(inputs, *logits_buffer_));
  LITERT_ASSIGN_OR_RETURN(auto logits, logits_buffer_->Duplicate());
  return logits;
}

absl::StatusOr<int> LlmNpuDslExecutor::GetVocabSize() {
  return static_cast<int>(sequence_.vocab());
}

absl::StatusOr<int> LlmNpuDslExecutor::GetCurrentStep() const {
  return sequence_.step();
}

absl::Status LlmNpuDslExecutor::SetCurrentStep(int current_step) {
  const absl::Status status = Check(sequence_.SetStep(current_step));
  SyncProcessedTokens();
  return status;
}

absl::StatusOr<LlmExecutorSettings> LlmNpuDslExecutor::GetExecutorSettings()
    const {
  return settings_;
}

absl::Status LlmNpuDslExecutor::UpdateExecutorSettings(
    const LlmExecutorSettings& executor_settings) {
  settings_ = executor_settings;
  const uint32_t n_ctx = sequence_.n_ctx();
  if (settings_.GetMaxNumTokens() == 0 || settings_.GetMaxNumTokens() > n_ctx) {
    settings_.SetMaxNumTokens(n_ctx);
  }
  return absl::OkStatus();
}

absl::StatusOr<RuntimeConfig> LlmNpuDslExecutor::GetRuntimeConfig() const {
  return runtime_config_;
}

absl::Status LlmNpuDslExecutor::UpdateRuntimeConfig(
    const RuntimeConfig& runtime_config) {
  if (runtime_config.output_heads.value_or(1) != 1) {
    return absl::InvalidArgumentError("npu_dsl runs one output candidate");
  }
  runtime_config_ = runtime_config;
  return absl::OkStatus();
}

absl::StatusOr<RuntimeState> LlmNpuDslExecutor::GetRuntimeState() const {
  return RuntimeState{sequence_.step(), ran_decode_};
}

absl::Status LlmNpuDslExecutor::UpdateRuntimeState(
    const RuntimeState& runtime_state) {
  ABSL_RETURN_IF_ERROR(SetCurrentStep(runtime_state.current_step));
  ran_decode_ = runtime_state.ran_decode;
  return absl::OkStatus();
}

absl::StatusOr<const ProcessedTokens*> LlmNpuDslExecutor::GetProcessedTokens()
    const {
  return &processed_tokens_;
}

absl::Status LlmNpuDslExecutor::Reset() {
  const absl::Status status = Check(sequence_.Reset());
  ran_decode_ = false;
  SyncProcessedTokens();
  return status;
}

absl::StatusOr<std::unique_ptr<LlmContext>> LlmNpuDslExecutor::CreateNewContext(
    std::optional<uint32_t> lora_id, RuntimeConfig runtime_config) const {
  if (lora_id.has_value()) {
    return absl::UnimplementedError("npu_dsl packages carry no LoRA adapters");
  }
  if (runtime_config.output_heads.value_or(1) != 1) {
    return absl::InvalidArgumentError("npu_dsl runs one output candidate");
  }
  return std::make_unique<LlmContext>(
      std::make_unique<NpuDslProcessedContext>(),
      std::make_unique<RuntimeConfig>(std::move(runtime_config)),
      std::make_unique<RuntimeState>());
}

absl::StatusOr<std::unique_ptr<LlmContext>> LlmNpuDslExecutor::CloneContext()
    const {
  Sequence::Saved saved;
  ABSL_RETURN_IF_ERROR(Check(sequence_.Save(&saved)));
  return std::make_unique<LlmContext>(
      std::make_unique<NpuDslProcessedContext>(processed_tokens_,
                                               std::move(saved)),
      std::make_unique<RuntimeConfig>(runtime_config_),
      std::make_unique<RuntimeState>(GetRuntimeState().value()));
}

absl::Status LlmNpuDslExecutor::RestoreContext(
    std::unique_ptr<LlmContext> context) {
  if (!context) return absl::InvalidArgumentError("null context");
  ABSL_RETURN_IF_ERROR(UpdateRuntimeConfig(context->runtime_config()));
  const RuntimeState state = context->runtime_state();
  auto* ours =
      dynamic_cast<NpuDslProcessedContext*>(&context->processed_context());
  if (ours && ours->saved().has_value()) {
    const absl::Status status = Check(sequence_.Load(*ours->saved()));
    SyncProcessedTokens();
    ABSL_RETURN_IF_ERROR(status);
    ran_decode_ = state.ran_decode;
    return SetCurrentStep(state.current_step);
  }
  if (state.current_step == 0) return Reset();  // a new context
  return absl::UnimplementedError(
      "npu_dsl restores only contexts it created or cloned");
}

LITERT_LM_REGISTER_EXECUTOR_BACKEND(
    LlmNpuDslExecutor::kBackendName, &LlmNpuDslExecutor::Create,
    BackendTraits{.use_external_sampler = true,
                  .default_sampler_backend = Backend::CPU});

}  // namespace litert::lm
