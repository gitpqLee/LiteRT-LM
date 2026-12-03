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

"""Builds a .litertlm for the npu_dsl backend.

A .litertlm for npu_dsl holds the tokenizer and the LlmMetadata (prompt template, start and stop tokens, model type)
and, unless --no-embed, the NPU DSL model packages: each package directory (model.json, its kernel ELFs
npu<device>_<kernel>.elf and its device weights: manifest.txt, globals.bin, layer_NN.bin) becomes GenericBinaryData
sections "npudsl/<package>/<file>". Without the packages in it, the backend takes them from npu_dsl.models.

The tokenizer and metadata come from a Hugging Face style model directory (--hf-dir: tokenizer.json,
chat_template.jinja or tokenizer_config.json's chat_template, generation_config.json, config.json; an OV GenAI IR
directory is one), from an existing .litertlm (--base), or from explicit options.

  pip install litert-lm-builder
  # Gemma-4-12B for NVL, everything in one file:
  python pack_npudsl.py --hf-dir Google-Gemma-4-12B-it_int4_sym_group-1_dyn_stateful \
      --package Google-Gemma-4-12B-it_int4_sym_group-1_npu6010 --output gemma4-12b.npudsl.litertlm
  # the tokenizer and metadata only (packages from npu_dsl.models):
  python pack_npudsl.py --hf-dir ... --no-embed --output gemma4-12b.tokenizer.litertlm
"""

import argparse
import json
import pathlib
import re
import sys
import tempfile

from litert_lm_builder import litertlm_builder
from litert_lm_builder import litertlm_header_schema_py_generated as schema

SECTION_PREFIX = "npudsl/"
GGUF_SECTION = "npudsl/weights.gguf"
TFLITE_TYPES = (
    schema.AnySectionDataType.TFLiteModel,
    schema.AnySectionDataType.TFLiteWeights,
)
# config.json model_type -> LlmModelType oneof field (runtime/proto/llm_model_type.proto)
MODEL_TYPES = {
    "gemma4": "gemma4",
    "gemma4_text": "gemma4",
    "gemma4_unified": "gemma4",  # the OV IR exports (Gemma4UnifiedForConditionalGeneration)
    "gemma4_unified_text": "gemma4",
    "gemma3": "gemma3",
    "gemma3_text": "gemma3",
    "gemma3n": "gemma3n",
    "qwen3": "qwen3",
    "qwen2": "qwen2p5",
    "lfm2": "lfm2",
}


def package_files(directory: pathlib.Path) -> list[str]:
  """The files of a package: model.json, its kernels and its blob package."""
  manifest = json.loads((directory / "model.json").read_text())
  if manifest.get("format") != "npudsl-model":
    raise ValueError(f"{directory}/model.json is not an npudsl-model manifest")
  key = manifest["target"]["device_key"]
  files = ["model.json"]
  for k in ("decode", "prefill"):
    elf = f"npu{key}_{manifest['kernels'][k]['name']}.elf"
    if not (directory / elf).is_file():
      raise ValueError(
          f"{directory}: no {elf} (copy the kernels in: models_e2e <model>"
          " npudsl_package --build ...)"
      )
    files.append(elf)
  package = manifest.get("package")
  if package:
    names = [package.get("index"), package.get("globals"), package.get("kinds")]
    names += package.get("layers", [])
    for n in names:
      if n and not (directory / n).is_file():
        raise ValueError(f"{directory}: the blob package has no {n}")
    files += [n for n in names if n]
  return list(dict.fromkeys(files))


def section_name(section) -> str | None:
  for m in section.metadata:
    if m.key == "name":
      return m.value
  return None


def name_metadata(name: str) -> list[litertlm_builder.Metadata]:
  return [
      litertlm_builder.Metadata(
          key="name", value=name, dtype=litertlm_builder.DType.STRING
      )
  ]


def ids_of(value) -> list[int]:
  if value is None:
    return []
  if isinstance(value, int):
    return [value]
  return [int(v) for v in value]


def hf_metadata(hf: pathlib.Path) -> dict:
  """Start / stop tokens, model type and chat template of a model directory."""
  def load(name):
    p = hf / name
    return json.loads(p.read_text()) if p.is_file() else {}

  config, gen, tok = (
      load("config.json"),
      load("generation_config.json"),
      load("tokenizer_config.json"),
  )
  text = config.get("text_config", {})
  model_type = MODEL_TYPES.get(config.get("model_type", ""), "") or MODEL_TYPES.get(
      text.get("model_type", ""), ""
  )
  bos = ids_of(gen.get("bos_token_id", config.get("bos_token_id", text.get("bos_token_id"))))
  eos = ids_of(gen.get("eos_token_id", config.get("eos_token_id", text.get("eos_token_id"))))
  template = None
  if (hf / "chat_template.jinja").is_file():
    template = (hf / "chat_template.jinja").read_text(encoding="utf-8")
  elif isinstance(tok.get("chat_template"), str):
    template = tok["chat_template"]
  return {"model_type": model_type, "start": bos, "stop": eos, "template": template}


# The engine renders the template with minijinja, which has no Python dict methods; its own rewrites
# (runtime/components/prompt_template.cc, EditTemplateForMinijinja) cover str methods only. The Gemma-4
# templates of the HF / OV IR exports call `message.get('key')`: `message['key']` is the same there (a
# missing key is undefined, falsy, and iterates as empty in minijinja's lenient mode).
_DICT_GET = re.compile(r"""\.get\(\s*('[^']*'|"[^"]*")\s*\)""")


def for_minijinja(template: str) -> str:
  return _DICT_GET.sub(r"[\1]", template)


def metadata_textproto(model_type: str, start: list[int], stop: list[int],
                       max_num_tokens: int, sampler: str) -> str:
  lines = []
  if start:
    lines.append("start_token { token_ids { %s } }" % " ".join(f"ids: {i}" for i in start))
  for s in stop:
    lines.append(f"stop_tokens {{ token_ids {{ ids: {s} }} }}")
  if max_num_tokens:
    lines.append(f"max_num_tokens: {max_num_tokens}")
  if sampler == "greedy":
    lines.append("sampler_params { type: GREEDY k: 1 }")
  lines.append("llm_model_type { %s {} }" % (model_type or "generic_model"))
  return "\n".join(lines) + "\n"


def main() -> int:
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument("--hf-dir", help="tokenizer.json, chat template and configs of the model")
  parser.add_argument("--base", help="a .litertlm to take the tokenizer and metadata (and other sections) from")
  parser.add_argument("--tokenizer", help="a Hugging Face tokenizer.json (instead of --hf-dir's)")
  parser.add_argument("--llm-metadata", help="an LlmMetadata (binary or textproto) to use as it is")
  parser.add_argument("--jinja", help="the chat template (instead of --hf-dir's)")
  parser.add_argument("--model-type", help="LlmModelType: gemma4, gemma3, qwen3, ... (default: config.json's)")
  parser.add_argument("--start-token", help="start token id(s), comma separated, or none (default: the BOS of generation_config.json)")
  parser.add_argument("--stop-tokens", help="stop token ids, comma separated")
  parser.add_argument("--max-num-tokens", type=int, default=0, help="the context (default: the package's max_seq)")
  parser.add_argument("--sampler", choices=("greedy", "default"), default="greedy",
                      help="greedy (argmax: comparable with the DSL's own runner) or the engine's default")
  parser.add_argument("--package", action="append", default=[],
                      help="an NPU DSL model package directory (repeatable: several NPUs)")
  parser.add_argument("--no-embed", action="store_true",
                      help="leave the packages out (the backend reads them from npu_dsl.models)")
  parser.add_argument("--gguf", help="GGUF weights for packages whose model.json names GGUF sources")
  parser.add_argument("--drop-tflite", action="store_true", help="leave out --base's TFLite models and weights")
  parser.add_argument("--output", required=True)
  args = parser.parse_args()
  if not (args.hf_dir or args.base or (args.tokenizer and (args.llm_metadata or args.stop_tokens))):
    parser.error("give --hf-dir, --base, or --tokenizer with --llm-metadata / --stop-tokens")

  with tempfile.TemporaryDirectory(prefix="pack_npudsl_") as work:
    work = pathlib.Path(work)
    if args.base:
      builder = litertlm_builder.LitertLmFileBuilder.unpack(args.base, str(work / "base"))
      # sections of an earlier packing are replaced
      kept = []
      for s in builder._sections:  # pylint: disable=protected-access
        if (section_name(s) or "").startswith(SECTION_PREFIX):
          continue
        if args.drop_tflite and s.data_type in TFLITE_TYPES:
          continue
        kept.append(s)
      builder._sections = kept  # pylint: disable=protected-access
    else:
      builder = litertlm_builder.LitertLmFileBuilder()
      builder.add_system_metadata(
          litertlm_builder.Metadata(key="Authors", value="NPU DSL",
                                    dtype=litertlm_builder.DType.STRING))
      hf = hf_metadata(pathlib.Path(args.hf_dir)) if args.hf_dir else {}
      tokenizer = args.tokenizer or (str(pathlib.Path(args.hf_dir) / "tokenizer.json") if args.hf_dir else None)
      if not tokenizer or not pathlib.Path(tokenizer).is_file():
        parser.error(f"no tokenizer.json ({tokenizer})")
      builder.add_hf_tokenizer(tokenizer)
      template = (pathlib.Path(args.jinja).read_text(encoding="utf-8") if args.jinja
                  else hf.get("template"))
      jinja = None
      if template:
        jinja = str(work / "chat_template.jinja")
        pathlib.Path(jinja).write_text(for_minijinja(template), encoding="utf-8", newline="\n")
      if args.llm_metadata:
        metadata = args.llm_metadata
      else:
        max_seq = 0
        for d in args.package:
          max_seq = max(max_seq, json.loads((pathlib.Path(d) / "model.json").read_text())["limits"]["max_seq"])
        if args.start_token == "none":   # the chat template writes the BOS itself
          start = []
        elif args.start_token:
          start = [int(x) for x in args.start_token.split(",")]
        else:
          start = hf.get("start", [])
        stop = [int(x) for x in args.stop_tokens.split(",")] if args.stop_tokens else hf.get("stop", [])
        model_type = args.model_type or hf.get("model_type", "")
        if not stop:
          parser.error("no stop tokens (generation_config.json eos_token_id, or --stop-tokens)")
        metadata = str(work / "llm_metadata.textproto")
        text = metadata_textproto(model_type, start, stop, args.max_num_tokens or max_seq, args.sampler)
        pathlib.Path(metadata).write_text(text)
        print("LlmMetadata:\n" + "".join(f"  {l}\n" for l in text.splitlines())
              + f"  chat template: {'yes' if jinja else 'none'}")
      builder.add_llm_metadata(metadata, jinja_prompt_template_path=jinja)

    seen = set()
    for d in [] if args.no_embed else args.package:
      directory = pathlib.Path(d)
      label = directory.resolve().name
      if label in seen:
        raise ValueError(f"two packages named {label}")
      seen.add(label)
      for f in package_files(directory):
        name = f"{SECTION_PREFIX}{label}/{f}"
        builder.add_generic_binary_data(str(directory / f), additional_metadata=name_metadata(name))
        print(f"  {name} ({(directory / f).stat().st_size} B)")
    if args.gguf:
      builder.add_generic_binary_data(args.gguf, additional_metadata=name_metadata(GGUF_SECTION))
      print(f"  {GGUF_SECTION}")

    with open(args.output, "wb") as out:
      builder.build(out)
  print(f"wrote {args.output}")
  return 0


if __name__ == "__main__":
  sys.exit(main())
