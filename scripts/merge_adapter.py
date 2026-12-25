# SPDX-License-Identifier: AGPL-3.0-or-later
"""Apply a Heretic LoRA adapter to a model's weight files, in place, one file at a time.

Needs RAM for one file instead of the whole model. The original tensors are saved
first, so --undo restores the untouched model. Safe to interrupt and run again:
every rewritten file carries the adapter's hash in its own metadata.
"""
import argparse
import gc
import hashlib
import json
import os
import re
import sys
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import load_file, save_file

MARK = "heretic_adapter"
KEY = re.compile(r"^base_model\.model\.(.+)\.lora_([AB])\.weight$")


def metadata(path):
    with safe_open(path, framework="pt") as f:
        return dict(f.metadata() or {})


def is_merged(base):
    return any(MARK in metadata(p) for p in Path(base).glob("*.safetensors"))


def tensor_map(base):
    index = base / "model.safetensors.index.json"
    if index.is_file():
        return {k: base / v for k, v in json.loads(index.read_text("utf-8"))["weight_map"].items()}
    found = {}
    for path in base.glob("*.safetensors"):
        with safe_open(path, framework="pt") as f:
            found.update(dict.fromkeys(f.keys(), path))
    return found


def rewrite(path, change, meta):
    """Load, change and replace one file. Windows refuses to replace a file that is
    still mapped, so every tensor has to be gone before the final step."""
    tensors = load_file(path)
    change(tensors)
    tmp = path.with_suffix(".tmp")
    save_file(tensors, tmp, metadata=meta or None)
    tensors.clear()
    del tensors
    gc.collect()
    os.replace(tmp, path)


def undo(base, undo_dir):
    saved = sorted(undo_dir.glob("*.safetensors"))
    if not saved:
        sys.exit(f"Nothing to undo in {undo_dir}.")
    for original in saved:
        path = base / original.name
        meta = metadata(path)
        if meta.pop(MARK, None) is None:
            continue
        rewrite(path, lambda t: t.update(load_file(original)), meta)
        print(f"restored {path.name}", flush=True)


def merge(base, adapter, undo_dir):
    cfg = json.loads((adapter / "adapter_config.json").read_text("utf-8"))
    for option in ("use_dora", "use_rslora", "fan_in_fan_out", "lora_bias", "alpha_pattern",
                   "rank_pattern", "modules_to_save"):
        if cfg.get(option):
            sys.exit(f"The adapter uses {option}, which this merge does not support.")
    if (adapter / "expert_ablation.safetensors").exists():
        sys.exit("The adapter also changes routed experts, which this merge does not support.")
    scale = cfg["lora_alpha"] / cfg["r"]
    file = adapter / "adapter_model.safetensors"
    digest = hashlib.sha256(file.read_bytes()).hexdigest()[:16]

    factors = {}
    for key, value in load_file(file).items():
        match = KEY.match(key)
        if not match:
            sys.exit(f"Unexpected tensor in the adapter: {key}")
        factors.setdefault(match[1] + ".weight", {})[match[2]] = value.float()

    # Check everything before the first file is touched.
    where, plan = tensor_map(base), {}
    for name, f in factors.items():
        if name not in where:
            sys.exit(f"The model has no tensor {name}. Is this the adapter's base model?")
        with safe_open(where[name], framework="pt") as weights:
            shape = list(weights.get_slice(name).get_shape())
        if shape != [f["B"].shape[0], f["A"].shape[1]]:
            sys.exit(f"{name} has another shape than the adapter expects.")
        plan.setdefault(where[name], []).append(name)
    for path in base.glob("*.safetensors"):
        if metadata(path).get(MARK, digest) != digest:
            sys.exit("Another adapter is already merged. Run 'unmerge' first.")

    changed = 0
    undo_dir.mkdir(parents=True, exist_ok=True)
    for number, (path, names) in enumerate(sorted(plan.items()), 1):
        meta = metadata(path)
        if MARK in meta:
            print(f"[{number}/{len(plan)}] {path.name}: already merged", flush=True)
            continue

        def change(tensors):
            nonlocal changed
            save_file({k: tensors[k].clone() for k in names}, undo_dir / path.name)
            for k in names:
                delta = scale * (factors[k]["B"] @ factors[k]["A"])
                changed += bool(delta.abs().max() > 0)
                tensors[k] = (tensors[k].float() + delta).to(tensors[k].dtype)

        rewrite(path, change, {**meta, "format": "pt", MARK: digest})
        print(f"[{number}/{len(plan)}] {path.name}: {len(names)} tensors", flush=True)
    print(f"Merge complete, {changed} tensors changed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--undo-dir", type=Path, required=True)
    parser.add_argument("--undo", action="store_true")
    parser.add_argument("--check", action="store_true", help="exit with 3 if an adapter is merged")
    a = parser.parse_args()
    if a.check:
        sys.exit(3 if is_merged(a.base) else 0)
    if a.undo:
        undo(a.base, a.undo_dir)
    elif a.adapter:
        merge(a.base, a.adapter, a.undo_dir)
    else:
        parser.error("--adapter is required")


if __name__ == "__main__":
    main()
