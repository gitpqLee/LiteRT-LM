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

#include "runtime/executor/npu_dsl/npu_dsl_library.h"

#include <cstdlib>
#include <filesystem>  // NOLINT
#include <map>
#include <mutex>  // NOLINT
#include <string>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "runtime/executor/npu_dsl/npudsl/npudsl_host.h"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#include <unistd.h>
#endif

namespace litert::lm::npu_dsl {
namespace {

#if defined(_WIN32)
constexpr char kLibraryName[] = "npudsl.dll";
#elif defined(__APPLE__)
constexpr char kLibraryName[] = "libnpudsl.dylib";
#else
constexpr char kLibraryName[] = "libnpudsl.so";
#endif

std::string ExecutableDir() {
#if defined(_WIN32)
  std::wstring exe(32768, L'\0');
  const DWORD n = GetModuleFileNameW(nullptr, exe.data(), DWORD(exe.size()));
  if (n == 0 || n >= exe.size()) return "";
  exe.resize(n);
  // u8string() is std::u8string from C++20 on: copy its bytes into a std::string
  const auto dir = std::filesystem::path(exe).parent_path().u8string();
  return std::string(dir.begin(), dir.end());
#else
  std::error_code ec;
  const auto exe = std::filesystem::read_symlink("/proc/self/exe", ec);
  return ec ? "" : exe.parent_path().string();
#endif
}

// Loads `path` and resolves the table symbol; "" on success, else why not.
std::string TryLoad(const std::string& path, npudsl_get_host_api_fn* out) {
#if defined(_WIN32)
  HMODULE lib = LoadLibraryExW(std::filesystem::u8path(path).wstring().c_str(),
                               nullptr,
                               std::filesystem::u8path(path).is_absolute()
                                   ? LOAD_WITH_ALTERED_SEARCH_PATH
                                   : 0);
  if (!lib) {
    return absl::StrCat("LoadLibrary(", path, ") failed with error ",
                        GetLastError());
  }
  *out = reinterpret_cast<npudsl_get_host_api_fn>(reinterpret_cast<void*>(
      GetProcAddress(lib, NPUDSL_GET_HOST_API_SYMBOL)));
#else
  void* lib = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (!lib) return absl::StrCat("dlopen(", path, "): ", dlerror());
  *out = reinterpret_cast<npudsl_get_host_api_fn>(
      dlsym(lib, NPUDSL_GET_HOST_API_SYMBOL));
#endif
  if (!*out) {
    return absl::StrCat(path, " does not export ", NPUDSL_GET_HOST_API_SYMBOL);
  }
  return "";
}

}  // namespace

absl::StatusOr<const npudsl_host_api*> LoadHostApi(absl::string_view path) {
  static std::mutex mutex;
  static std::map<std::string, const npudsl_host_api*> loaded;
  std::lock_guard<std::mutex> lock(mutex);

  std::vector<std::string> candidates;
  if (!path.empty()) {
    candidates.emplace_back(path);
  } else if (const char* env = std::getenv("NPUDSL_LIBRARY"); env && *env) {
    candidates.emplace_back(env);
  } else {
    if (const std::string dir = ExecutableDir(); !dir.empty()) {
      candidates.push_back((std::filesystem::path(dir) / kLibraryName).string());
    }
    candidates.emplace_back(kLibraryName);  // the platform's search
  }

  std::string tried;
  for (const auto& candidate : candidates) {
    if (auto it = loaded.find(candidate); it != loaded.end()) return it->second;
    npudsl_get_host_api_fn get = nullptr;
    const std::string why = TryLoad(candidate, &get);
    if (!why.empty()) {
      absl::StrAppend(&tried, "\n  ", why);
      continue;
    }
    const npudsl_host_api* api = get();
    if (!api || api->struct_size < sizeof(npudsl_host_api) ||
        api->version != NPUDSL_HOST_API_VERSION) {
      return absl::FailedPreconditionError(absl::StrCat(
          candidate, " is npudsl host API version ", api ? api->version : 0,
          " (table of ", api ? api->struct_size : 0,
          " B); this build needs version ", NPUDSL_HOST_API_VERSION, " (",
          sizeof(npudsl_host_api), " B)"));
    }
    loaded.emplace(candidate, api);
    return api;
  }
  return absl::NotFoundError(absl::StrCat(
      "the NPU DSL library is not available (set npu_dsl.library or "
      "NPUDSL_LIBRARY):",
      tried));
}

absl::Status ToStatus(int rc, absl::string_view message) {
  switch (rc) {
    case NPUDSL_OK:
      return absl::OkStatus();
    case NPUDSL_EINVAL:
      return absl::InvalidArgumentError(message);
    case NPUDSL_ESTATE:
    case NPUDSL_EPACKAGE:
    case NPUDSL_ETARGET:
      return absl::FailedPreconditionError(message);
    case NPUDSL_ENOMEM:
      return absl::ResourceExhaustedError(message);
    case NPUDSL_ENOTFOUND:
      return absl::NotFoundError(message);
    case NPUDSL_EDEVICE:
    case NPUDSL_EPOISONED:
    default:
      return absl::InternalError(message);
  }
}

}  // namespace litert::lm::npu_dsl
