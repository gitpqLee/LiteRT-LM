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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NPU_DSL_NPU_DSL_LIBRARY_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NPU_DSL_NPU_DSL_LIBRARY_H_

#include <string>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "runtime/executor/npu_dsl/npudsl/npudsl_host.h"

namespace litert::lm::npu_dsl {

// The NPU DSL host library (npudsl.dll / libnpudsl.so), loaded at run time.
// LiteRT-LM is built with the C headers only; the library carries the runner,
// the NPU runtime and everything else of the DSL build.
//
// `path` empty: $NPUDSL_LIBRARY, else the library next to the executable, else
// the platform's library search. A library stays loaded for the process (the
// NPU runtime inside it may keep threads and kernel registrations).
absl::StatusOr<const npudsl_host_api*> LoadHostApi(absl::string_view path);

// The absl status of an npudsl error code with its message.
absl::Status ToStatus(int rc, absl::string_view message);

}  // namespace litert::lm::npu_dsl

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NPU_DSL_NPU_DSL_LIBRARY_H_
