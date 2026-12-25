# SPDX-License-Identifier: AGPL-3.0-or-later
"""Turn a finished GGUF of an edited model back into the unedited one, for a fair comparison.

The edit only changes the layers a merge saves in the undo folder. Those are quantized again
from the saved originals, in the same way, and written into a copy of the file. Everything
else stays the same byte for byte, so any difference between the two files is the edit.

Proof that the way is the same: the edited layers are rebuilt first, and must match the file.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import gguf
import numpy as np
import torch
from gguf import GGMLQuantizationType as Type
from safetensors import safe_open

NAMES = {
    "linear_attn.out_proj": "ssm_out",
    "self_attn.o_proj": "attn_output",
    "mlp.shared_expert.down_proj": "ffn_down_shexp",
    "mlp.down_proj": "ffn_down",
}


def gguf_name(name):
    match = re.search(r"layers\.(\d+)\.(.+)\.weight$", name)
    if not match or match[2] not in NAMES:
        sys.exit(f"Do not know the GGUF name of {name}.")
    return f"blk.{match[1]}.{NAMES[match[2]]}.weight"


def arrange(name, data, config):
    """llama.cpp stores the value heads of linear attention in another order than Transformers."""
    keys, values = config.get("linear_num_key_heads"), config.get("linear_num_value_heads")
    if "linear_attn." not in name or not keys or keys == values:
        return data
    rows, columns = data.shape
    return data.reshape(rows, keys, values // keys, -1).swapaxes(1, 2).reshape(rows, columns).copy()


def read(folder, files, config):
    """The layers in `files` (names from the undo folder), read from `folder`."""
    out = {}
    for file in files:
        with safe_open(file, framework="pt") as names, safe_open(folder / file.name, framework="pt") as f:
            for name in names.keys():
                out[gguf_name(name)] = arrange(name, f.get_tensor(name).to(torch.float32).numpy(), config)
    return out


def quantize(layers, source, a, label):
    """Quantize only these layers, with the header and the exact types of the finished file."""
    small, done = a.work / f"{label}-q8.gguf", a.work / f"{label}.gguf"
    writer = gguf.GGUFWriter(small, source.fields["general.architecture"].contents())
    for key, field in source.fields.items():
        if key.startswith(("GGUF.", "quantize.")) or key in (
                "general.architecture", "general.file_type", "general.quantization_version"):
            continue
        kind = field.types[0]
        writer.add_key_value(key, field.contents(), kind,
                             sub_type=field.types[-1] if kind == gguf.GGUFValueType.ARRAY else None)
    writer.add_file_type(gguf.LlamaFileType.MOSTLY_Q8_0)
    writer.add_quantization_version(gguf.GGML_QUANT_VERSION)
    command = [a.quantizer, "--allow-requantize"]
    if a.imatrix:
        command += ["--imatrix", a.imatrix]
    types = {t.name: t.tensor_type for t in source.tensors}
    for name, data in layers.items():
        # The same two steps as the finished file: first 8 bits, then the final type
        first = Type.F32 if types[name] == Type.F32 else Type.F16 if types[name] == Type.F16 else Type.Q8_0
        writer.add_tensor(name, gguf.quantize(data, first), raw_dtype=first)
        command += ["--tensor-type", f"^{re.escape(name)}$={types[name].name.lower()}"]
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    result = subprocess.run([str(c) for c in [*command, small, done, a.quant]], capture_output=True,
                            text=True, encoding="utf-8", errors="replace")
    if result.returncode:
        sys.exit(f"{result.stdout[-1500:]}\n{result.stderr[-1500:]}\nllama-quantize failed.")
    return {t.name: (t.tensor_type, np.array(t.data).tobytes()) for t in gguf.GGUFReader(done).tensors}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--edited", type=Path, required=True, help="finished GGUF of the edited model")
    parser.add_argument("--base", type=Path, required=True, help="weights with the merged adapter")
    parser.add_argument("--undo-dir", type=Path, required=True)
    parser.add_argument("--quantizer", type=Path, required=True)
    parser.add_argument("--quant", required=True)
    parser.add_argument("--imatrix", type=Path)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--check-only", action="store_true", help="only prove that the way is the same")
    a = parser.parse_args()

    files = sorted(a.undo_dir.glob("*.safetensors"))
    if not files:
        sys.exit(f"No saved originals in {a.undo_dir}.")
    config = json.loads((a.base / "config.json").read_text("utf-8"))
    config = config.get("text_config", config)
    a.work.mkdir(parents=True, exist_ok=True)
    print("Reading the finished file...", flush=True)
    source = gguf.GGUFReader(a.edited)
    places = {t.name: (int(t.data_offset), int(t.n_bytes), t.tensor_type) for t in source.tensors}

    print("Rebuilding the edited layers, to check that they match the file...", flush=True)
    edited = quantize(read(a.base, files, config), source, a, "edited")
    with open(a.edited, "rb") as f:
        for name, (kind, data) in edited.items():
            offset, size, want = places[name]
            f.seek(offset)
            if kind != want or f.read(size) != data:
                sys.exit(f"{name} does not match the finished file. Was it made from these weights? Nothing was written.")
    print(f"All {len(edited)} match.", flush=True)

    original = quantize(read(a.undo_dir, files, config), source, a, "original")
    changed = [n for n in original if original[n] != edited[n]]
    print(f"{len(changed)} layers differ in the original.", flush=True)
    del source
    if not a.check_only:
        print("Copying the file and putting the original layers in...", flush=True)
        part = a.out.with_suffix(".part")
        shutil.copyfile(a.edited, part)
        with open(part, "r+b") as f:
            for name in changed:
                f.seek(places[name][0])
                f.write(original[name][1])
        os.replace(part, a.out)
        print(f"\nDone: {a.out} ({a.out.stat().st_size / 1e9:.1f} GB)")
    for path in a.work.glob("*.gguf"):
        path.unlink()


if __name__ == "__main__":
    main()
