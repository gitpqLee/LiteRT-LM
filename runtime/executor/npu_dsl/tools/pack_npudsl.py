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

"""Packs NPU DSL packages and their GGUF weights into a .litertlm.

The base .litertlm supplies the tokenizer and LlmMetadata (and, unless
--drop-tflite, its TFLite sections, which the npu_dsl backend does not use).
Each package directory (model.json and its kernel ELFs, and its blob package
files if it has one) becomes GenericBinaryData sections named
"npudsl/<package>/<file>"; the GGUF becomes "npudsl/weights.gguf".

  pip install litert-lm-builder
  python pack_npudsl.py --base gemma.litertlm --package out/qwen3-4b-ptl \
      --gguf qwen3-4b-q4_0.gguf --drop-tflite --output qwen3-4b.npudsl.litertlm
"""

import argparse
import json
import pathlib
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


def package_files(directory: pathlib.Path) -> list[str]:
  """The files of a package: its manifest, kernels and blob package."""
  manifest = json.loads((directory / "model.json").read_text())
  if manifest.get("format") != "npudsl-model":
    raise ValueError(f"{directory}/model.json is not an npudsl-model manifest")
  files = ["model.json"]
  files += sorted(p.name for p in directory.glob("npu*_*.elf"))
  package = manifest.get("package")
  if package:
    names = [package.get("index"), package.get("globals")]
    names += package.get("layers", [])
    files += [n for n in names if n and (directory / n).is_file()]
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


def main() -> int:
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument("--base", required=True, help="a .litertlm of the model")
  parser.add_argument(
      "--package",
      action="append",
      default=[],
      help="an NPU DSL package directory (repeatable: several NPUs)",
  )
  parser.add_argument("--gguf", help="the weights the packages' sources name")
  parser.add_argument(
      "--drop-tflite",
      action="store_true",
      help="leave out the base's TFLite models and weights",
  )
  parser.add_argument("--output", required=True)
  args = parser.parse_args()
  if not args.package:
    parser.error("give at least one --package")

  with tempfile.TemporaryDirectory(prefix="pack_npudsl_") as work:
    builder = litertlm_builder.LitertLmFileBuilder.unpack(args.base, work)
    # sections of an earlier packing are replaced
    sections = []
    for s in builder._sections:  # pylint: disable=protected-access
      name = section_name(s) or ""
      if name.startswith(SECTION_PREFIX):
        continue
      if args.drop_tflite and s.data_type in TFLITE_TYPES:
        continue
      sections.append(s)
    builder._sections = sections  # pylint: disable=protected-access

    seen = set()
    for d in args.package:
      directory = pathlib.Path(d)
      label = directory.resolve().name
      if label in seen:
        raise ValueError(f"two packages named {label}")
      seen.add(label)
      for f in package_files(directory):
        name = f"{SECTION_PREFIX}{label}/{f}"
        builder.add_generic_binary_data(
            str(directory / f), additional_metadata=name_metadata(name)
        )
        print(f"  {name}")
    if args.gguf:
      builder.add_generic_binary_data(
          args.gguf, additional_metadata=name_metadata(GGUF_SECTION)
      )
      print(f"  {GGUF_SECTION}")

    with open(args.output, "wb") as out:
      builder.build(out)
  print(f"wrote {args.output}")
  return 0


if __name__ == "__main__":
  sys.exit(main())
