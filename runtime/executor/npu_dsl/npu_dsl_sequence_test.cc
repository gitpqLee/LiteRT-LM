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

// The step bookkeeping against the engine's call sequences (runtime/core/
// tasks.cc, resource_manager.cc), on an npudsl library built with the mock NPU
// runtime (frameworks.ai.npu.dsl model_runner, NPUDSL_RUNNER_MOCK=ON): its
// kernels compute nothing, but npudsl_lm_tokens says exactly which tokens
// reached the NPU, which is what the pending-token convention is about.
// $NPUDSL_LIBRARY names the library; without it the tests are skipped.

#include "runtime/executor/npu_dsl/npu_dsl_sequence.h"

#include <cstdint>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include "runtime/executor/npu_dsl/npudsl/npudsl_host.h"

#if defined(_WIN32)
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace litert::lm::npu_dsl {
namespace {

// one layer, one state column of 16 positions (or none, as recurrent state),
// prefill chunks of 4, no weights (an empty blob package)
std::string Manifest(bool positional) {
  return std::string(R"({
 "format": "npudsl-model", "version": 1, "name": "seq-lm", "arch": "toyarch",
 "target": {"device_key": "5010", "tiles": 3, "shaves_per_tile": 2, "workers": 6},
 "status": {"slot_bytes": 32, "profile_bytes": 64, "ok": 1, "cmx_error": 3},
 "limits": {"vocab": 50, "max_seq": 16, "max_tokens": 4},
 "table": {"header_words": 1, "rows": 1, "columns": [
   {"name": "K", "bytes": 64, "role": "state", "dtype": "f32")") +
         (positional ? R"(, "positions": {"dims": [16], "axis": 0})" : "") +
         R"(}]},
 "kinds": [{"name": "blk", "id": 1, "columns": ["K"]}],
 "layers": ["blk"],
 "kernels": {
  "decode": {"name": "s", "config_bytes": 16, "config": [{"name": "nl", "offset": 0, "bytes": 4, "bind": "n_layers"},
     {"name": "pos", "offset": 4, "bytes": 4, "bind": "position"}, {"name": "tok", "offset": 8, "bytes": 4, "bind": "token"}],
   "params": [{"name": "T", "role": "table", "bytes": 12, "dtype": "u32"},
     {"name": "Out", "role": "io", "bind": "logits", "bytes": 200, "dtype": "f32"}]},
  "prefill": {"name": "f", "config_bytes": 16, "config": [{"name": "nl", "offset": 0, "bytes": 4, "bind": "n_layers"},
     {"name": "n", "offset": 4, "bytes": 4, "bind": "n_tokens"}, {"name": "at", "offset": 8, "bytes": 4, "bind": "position"}],
   "params": [{"name": "T", "role": "table", "bytes": 12, "dtype": "u32"},
     {"name": "In", "role": "io", "bind": "tokens", "bytes": 16, "dtype": "u32"},
     {"name": "Out", "role": "io", "bind": "logits", "bytes": 200, "dtype": "f32"}]}},
 "package": {"index": "idx.txt", "globals": "g.bin", "alignment": 16, "layers": ["l0.bin"]}
})";
}

struct Files {
  std::map<std::string, std::string> files;
  static int Get(void* ctx, const char* name, const void** data,
                 uint64_t* bytes) {
    auto& f = static_cast<Files*>(ctx)->files;
    auto it = f.find(name);
    if (it == f.end()) return NPUDSL_ENOTFOUND;
    *data = it->second.data();
    *bytes = it->second.size();
    return NPUDSL_OK;
  }
};

const npudsl_host_api* Api() {
  static const npudsl_host_api* api = [] () -> const npudsl_host_api* {
    const char* path = std::getenv("NPUDSL_LIBRARY");
    if (!path) return nullptr;
#if defined(_WIN32)
    HMODULE lib = LoadLibraryA(path);
    auto get = lib ? reinterpret_cast<npudsl_get_host_api_fn>(
                         reinterpret_cast<void*>(
                             GetProcAddress(lib, NPUDSL_GET_HOST_API_SYMBOL)))
                   : nullptr;
#else
    void* lib = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    auto get = lib ? reinterpret_cast<npudsl_get_host_api_fn>(
                         dlsym(lib, NPUDSL_GET_HOST_API_SYMBOL))
                   : nullptr;
#endif
    return get ? get() : nullptr;
  }();
  return api;
}

class SequenceTest : public ::testing::TestWithParam<bool> {
 protected:
  void SetUp() override {
    api_ = Api();
    if (!api_) GTEST_SKIP() << "set NPUDSL_LIBRARY to a mock-runtime npudsl";
    files_.files = {{"model.json", Manifest(GetParam())},
                    {"idx.txt", ""},
                    {"g.bin", ""},
                    {"l0.bin", ""}};
    npudsl_catalog* c = api_->catalog_create();
    const npudsl_files f{sizeof(npudsl_files), &files_, &Files::Get, nullptr,
                         "test"};
    ASSERT_EQ(api_->catalog_add_files(c, &f), 1) << api_->catalog_log(c);
    char err[1024] = "";
    const npudsl_lm_options o{sizeof(o), 0, 0, nullptr, nullptr};
    ASSERT_EQ(api_->lm_open(c, nullptr, &o, &lm_, err, sizeof(err)), NPUDSL_OK)
        << err;
    api_->catalog_free(c);
    seq_ = std::make_unique<Sequence>(api_, lm_);
  }
  void TearDown() override {
    seq_.reset();
    if (lm_) api_->lm_free(lm_);
  }

  // the tokens that reached the NPU
  std::vector<int> Fed() const {
    size_t n = 0;
    const uint32_t* t = api_->lm_tokens(lm_, &n);
    return std::vector<int>(t, t + n);
  }
  void Prefill(std::vector<int> ids) {
    auto e = seq_->Prefill(ids.data(), ids.size());
    ASSERT_TRUE(e.ok()) << e.message;
  }
  void Decode(int id) {
    const float* logits = nullptr;
    auto e = seq_->Decode(id, &logits);
    ASSERT_TRUE(e.ok()) << e.message;
    ASSERT_NE(logits, nullptr);
  }

  const npudsl_host_api* api_ = nullptr;
  npudsl_lm* lm_ = nullptr;
  Files files_;
  std::unique_ptr<Sequence> seq_;
};

// SessionAdvanced with the external sampler: prefill, decode loop, end of turn
// (SetCurrentStep(step - 1) + 1-token prefill of the last sampled token), the
// next turn's prefill.
TEST_P(SequenceTest, TurnsKeepThePendingTokenConvention) {
  Prefill({1, 2, 3, 4, 5});
  EXPECT_EQ(Fed(), (std::vector<int>{1, 2, 3, 4}));
  EXPECT_EQ(seq_->step(), 5);  // fed + 1: the pending token counted
  EXPECT_EQ(seq_->tokens().back(), 5);
  EXPECT_TRUE(seq_->has_pending());

  // the managers feed the token at step - 1 (the pending one) first
  Decode(seq_->tokens()[seq_->step() - 1]);
  EXPECT_EQ(Fed(), (std::vector<int>{1, 2, 3, 4, 5}));
  EXPECT_EQ(seq_->step(), 6);
  EXPECT_FALSE(seq_->has_pending());
  // MaybeTruncateProcessedTokens: TokenCount (5) != step (6) -> same step
  EXPECT_TRUE(seq_->SetStep(6).ok());
  Decode(7);
  Decode(8);
  EXPECT_EQ(Fed(), (std::vector<int>{1, 2, 3, 4, 5, 7, 8}));
  EXPECT_EQ(seq_->step(), 8);

  // end of turn: 9 was sampled last
  ASSERT_TRUE(seq_->SetStep(seq_->step() - 1).ok());
  Prefill({9});
  EXPECT_EQ(Fed(), (std::vector<int>{1, 2, 3, 4, 5, 7, 8}));  // 9 pending only
  EXPECT_EQ(seq_->step(), 8);
  EXPECT_EQ(seq_->tokens().back(), 9);

  // next turn: the pending 9 goes first
  Prefill({10, 11, 12});
  EXPECT_EQ(Fed(), (std::vector<int>{1, 2, 3, 4, 5, 7, 8, 9, 10, 11}));
  EXPECT_EQ(seq_->step(), 11);
}

// RewindToCheckpoint / prefix reuse: a real step back keeps tokens[0..s) with
// the last of them pending, whether the state rewinds or is re-evaluated.
// Prefill's tokens only fill the state (lm_fill): nothing computes or
// converts logits until the pending token's Decode.
TEST_P(SequenceTest, PrefillFillsTheStateOnly) {
  Prefill({1, 2, 3, 4, 5});
  EXPECT_EQ(Fed(), (std::vector<int>{1, 2, 3, 4}));
  EXPECT_EQ(api_->lm_logits(lm_), nullptr);
  EXPECT_EQ(api_->lm_argmax(lm_), -1);
  npudsl_counts counts{sizeof(counts), 0, 0, 0};
  ASSERT_EQ(api_->runner_counts(api_->lm_runner(lm_), &counts), NPUDSL_OK);
  EXPECT_EQ(counts.prefill, 1u);
  EXPECT_EQ(counts.decode, 0u);
  Decode(seq_->tokens()[seq_->step() - 1]);
  ASSERT_EQ(api_->runner_counts(api_->lm_runner(lm_), &counts), NPUDSL_OK);
  EXPECT_EQ(counts.decode, 1u);
  EXPECT_NE(api_->lm_logits(lm_), nullptr);
}

TEST_P(SequenceTest, RewindKeepsAPrefixWithItsLastTokenPending) {
  Prefill({1, 2, 3, 4, 5, 6, 7});
  Decode(7);
  Decode(20);
  ASSERT_TRUE(seq_->SetStep(4).ok());
  EXPECT_EQ(Fed(), (std::vector<int>{1, 2, 3}));
  EXPECT_EQ(seq_->tokens(), (std::vector<int>{1, 2, 3, 4}));
  EXPECT_EQ(seq_->step(), 4);
  Prefill({30, 31});
  EXPECT_EQ(Fed(), (std::vector<int>{1, 2, 3, 4, 30}));
  EXPECT_EQ(seq_->tokens().back(), 31);
  // to 0 is a reset; ahead is refused
  EXPECT_EQ(seq_->SetStep(7).rc, NPUDSL_EINVAL);
  ASSERT_TRUE(seq_->SetStep(0).ok());
  EXPECT_TRUE(Fed().empty());
  EXPECT_TRUE(seq_->tokens().empty());
}

TEST_P(SequenceTest, SaveAndLoadAContext) {
  Prefill({1, 2, 3});
  Decode(3);
  Sequence::Saved saved;
  ASSERT_TRUE(seq_->Save(&saved).ok());
  ASSERT_TRUE(seq_->Reset().ok());
  Prefill({9, 9, 9, 9, 9});
  auto e = seq_->Load(saved);
  ASSERT_TRUE(e.ok()) << e.message;
  EXPECT_EQ(Fed(), (std::vector<int>{1, 2, 3}));
  EXPECT_EQ(seq_->step(), 4);
  Decode(4);
  EXPECT_EQ(Fed(), (std::vector<int>{1, 2, 3, 4}));
}

TEST_P(SequenceTest, RefusalsChangeNothing) {
  Prefill({1, 2});
  const std::vector<int> mixed = {3, -1};  // a vision placeholder
  EXPECT_EQ(seq_->Prefill(mixed.data(), mixed.size()).rc, NPUDSL_EINVAL);
  EXPECT_EQ(Fed(), (std::vector<int>{1}));
  EXPECT_EQ(seq_->step(), 2);
  const std::vector<int> long_input(15, 1);  // 2 + 15 > 16 positions
  EXPECT_EQ(seq_->Prefill(long_input.data(), long_input.size()).rc,
            NPUDSL_EINVAL);
  EXPECT_EQ(seq_->step(), 2);
  Decode(-1);  // the pending 2 itself
  const float* logits = nullptr;
  EXPECT_EQ(seq_->Decode(-1, &logits).rc, NPUDSL_ESTATE);  // nothing pending
  EXPECT_EQ(Fed(), (std::vector<int>{1, 2}));
}

TEST_P(SequenceTest, AFullContextStopsDecoding) {
  Prefill(std::vector<int>(15, 1));
  Decode(1);  // position 14
  Decode(1);  // position 15, the last
  const float* logits = nullptr;
  EXPECT_EQ(seq_->Decode(1, &logits).rc, NPUDSL_EINVAL);
  EXPECT_EQ(Fed().size(), 16u);
}

INSTANTIATE_TEST_SUITE_P(PositionalAndRecurrentState, SequenceTest,
                         ::testing::Bool());

}  // namespace
}  // namespace litert::lm::npu_dsl
