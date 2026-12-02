# npu_dsl backend

Runs LLMs on the Intel NPU with whole-model kernels written in the NPU DSL
(frameworks.ai.npu.dsl). The model is a DSL package (`model.json` and its
kernel ELFs) with its weights (a GGUF); this backend knows no model. The DSL's
`npudsl` shared library is loaded at run time; only `npudsl/*.h` (copies of the
DSL's `model_runner/include`) are built in.

| file | |
|---|---|
| `llm_npu_dsl_executor.*` | the `LlmExecutor`, registered as backend `npu_dsl` |
| `npu_dsl_sequence.*` | step / pending-token bookkeeping over one `npudsl_lm` (no LiteRT types) |
| `npu_dsl_library.*` | loading the library, error codes to `absl::Status` |
| `tools/pack_npudsl.py` | adds packages and the GGUF to a `.litertlm` |

```
bazel build --define=LITERT_LM_NPU_DSL=1 //runtime/engine:litert_lm_main
litert_lm_main --model_path=model.litertlm --backend=npu_dsl \
    --custom_backend_options=npu_dsl.library=/path/libnpudsl.so,npu_dsl.models=<package dir>,npu_dsl.gguf=model.gguf \
    --input_prompt="Hello"
```

Options (`npu_dsl.<key>`, or the environment): `library` (`NPUDSL_LIBRARY`),
`models` (`NPUDSL_MODELS`, a path list), `gguf` (`NPUDSL_GGUF`), `n_ctx`
(`NPUDSL_N_CTX`). Packages and weights in the `.litertlm` itself are
GenericBinaryData sections `npudsl/<package>/<file>` and `npudsl/weights.gguf`
(see `tools/pack_npudsl.py`).

Text only, one output candidate, no LoRA; the engine samples on CPU.

Tests: build the DSL model_runner with `NPUDSL_RUNNER_MOCK=ON`, then
`bazel test --test_env=NPUDSL_LIBRARY=<build>/libnpudsl.so //runtime/executor/npu_dsl:npu_dsl_sequence_test`.

Details, the mapping of engine calls and the validation steps:
`model_runner/LITERT_LM.md` in the DSL repository.
