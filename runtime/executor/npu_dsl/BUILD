# Copyright 2026 The ODML Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Backend "npu_dsl": Intel NPU kernels written with the NPU DSL. The npudsl
# library (npudsl.dll / libnpudsl.so, from frameworks.ai.npu.dsl model_runner)
# is loaded at run time; only its C headers are built in.

package(
    default_hdrs_check = "strict",
    default_visibility = [
        "//visibility:public",
    ],
)

licenses(["notice"])

cc_library(
    name = "npudsl_headers",
    hdrs = [
        "npudsl/npudsl_host.h",
        "npudsl/npudsl_runner.h",
    ],
)

cc_library(
    name = "npu_dsl_library",
    srcs = ["npu_dsl_library.cc"],
    hdrs = ["npu_dsl_library.h"],
    linkopts = select({
        "@platforms//os:windows": [],
        "//conditions:default": ["-ldl"],
    }),
    deps = [
        ":npudsl_headers",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
    ],
)

cc_library(
    name = "npu_dsl_sequence",
    srcs = ["npu_dsl_sequence.cc"],
    hdrs = ["npu_dsl_sequence.h"],
    deps = [":npudsl_headers"],
)

cc_test(
    name = "npu_dsl_sequence_test",
    srcs = ["npu_dsl_sequence_test.cc"],
    linkopts = select({
        "@platforms//os:windows": [],
        "//conditions:default": ["-ldl"],
    }),
    # Skipped unless $NPUDSL_LIBRARY names an npudsl built with the mock NPU
    # runtime (bazel test --test_env=NPUDSL_LIBRARY=...).
    deps = [
        ":npu_dsl_sequence",
        ":npudsl_headers",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "llm_npu_dsl_executor",
    srcs = ["llm_npu_dsl_executor.cc"],
    hdrs = ["llm_npu_dsl_executor.h"],
    # registers the backend from a static initializer
    alwayslink = 1,
    deps = [
        ":npu_dsl_library",
        ":npu_dsl_sequence",
        ":npudsl_headers",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@litert//litert/cc:litert_macros",
        "@litert//litert/cc:litert_tensor_buffer",
        "//runtime/components:model_resources",
        "//runtime/executor:executor_backend_registry",
        "//runtime/executor:executor_settings_base",
        "//runtime/executor:llm_executor",
        "//runtime/executor:llm_executor_io_types",
        "//runtime/executor:llm_executor_processed_tokens",
        "//runtime/executor:llm_executor_settings",
        "//runtime/util:convert_tensor_buffer",
    ],
)

# bazel build --define=LITERT_LM_NPU_DSL=1 //runtime/engine:litert_lm_main
config_setting(
    name = "enabled",
    define_values = {"LITERT_LM_NPU_DSL": "1"},
)
