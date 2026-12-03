# npu_dsl backend

Runs LLMs on the Intel NPU with whole-model kernels written in the NPU DSL
(frameworks.ai.npu.dsl). The model is a DSL **model package**, a directory the
DSL's export writes: `model.json` (manifest version 2), the kernel ELFs
`npu<device>_<kernel>.elf` and the device weights (`manifest.txt`,
`globals.bin`, `layer_NN.bin`). This backend knows no model. The DSL's `npudsl`
shared library is loaded at run time; only `npudsl/*.h` (copies of the DSL's
`model_runner/include`) are built in.

| file | |
|---|---|
| `llm_npu_dsl_executor.*` | the `LlmExecutor`, registered as backend `npu_dsl` |
| `npu_dsl_sequence.*` | step / pending-token bookkeeping over one `npudsl_lm` (no LiteRT types) |
| `npu_dsl_library.*` | loading the library, error codes to `absl::Status` |
| `tools/pack_npudsl.py` | writes the `.litertlm`: tokenizer + LlmMetadata from the model's HF / OV IR directory, optionally the packages |

```
pip install litert-lm-builder
python runtime/executor/npu_dsl/tools/pack_npudsl.py --hf-dir <OV IR or HF dir> --no-embed --output model.litertlm
bazel build --define=LITERT_LM_NPU_DSL=1 //runtime/engine:litert_lm_main
litert_lm_main --model_path=model.litertlm --backend=npu_dsl \
    --custom_backend_options=npu_dsl.library=/path/npudsl.dll,npu_dsl.models=<package dir> \
    --input_prompt="Hello"
```

Options (`npu_dsl.<key>`, or the environment): `library` (`NPUDSL_LIBRARY`),
`models` (`NPUDSL_MODELS`, a path list), `n_ctx` (`NPUDSL_N_CTX`), and `gguf`
(`NPUDSL_GGUF`) only for packages that import GGUF tensors. Without
`--no-embed` the packer puts the packages into the `.litertlm` as
GenericBinaryData sections `npudsl/<package>/<file>` and `npu_dsl.models` is
not needed.

Text only, one output candidate, no LoRA; the engine samples on CPU (the packer
writes a greedy `sampler_params` unless `--sampler default`).

Tests: build the DSL model_runner with `NPUDSL_RUNNER_MOCK=ON`, then
`bazel test --test_env=NPUDSL_LIBRARY=<build>/libnpudsl.so //runtime/executor/npu_dsl:npu_dsl_sequence_test`.

Details, the mapping of engine calls and the validation steps:
`model_runner/LITERT_LM.md` in the DSL repository; the end-to-end bring-up of
Gemma-4-12B on NVL: `model_runner/RUNBOOK_gemma4_12b_nvl_litert_lm.md` there.
