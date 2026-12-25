# SPDX-License-Identifier: AGPL-3.0-or-later
"""the-box: search, merge and quantize in one place. Started through run.ps1 or run.sh.

Everything (Python, caches, sources, weights, results) stays in this folder.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LLAMA = ("https://github.com/ggml-org/llama.cpp", "6db905fd7330a1684474c418282effaf8f418a6a")
WINDOWS, MAC = os.name == "nt", sys.platform == "darwin"
VENV = ROOT / ".venv"
BIN = VENV / ("Scripts" if WINDOWS else "bin")
PY = BIN / ("python.exe" if WINDOWS else "python")
EXE = ".exe" if WINDOWS else ""
QWEN4 = "Qwen/Qwen4-35B-A3B"

ENV = os.environ | {
    "HF_HOME": str(ROOT / "cache" / "hf"),
    "TORCH_HOME": str(ROOT / "cache" / "torch"),
    "UV_CACHE_DIR": str(ROOT / "cache" / "uv"),
    "UV_PYTHON_INSTALL_DIR": str(ROOT / "tools" / "python"),
    "PYTHONUTF8": "1",
    # The optional speed-up kernels from the Hub need triton, which is missing on Windows.
    # Without them Transformers uses its own PyTorch code: same result, somewhat slower.
    "USE_HUB_KERNELS": os.environ.get("USE_HUB_KERNELS", "NO"),
    "HF_HUB_DISABLE_SYMLINKS_WARNING": "1",
}


def run(*command, cwd=ROOT, env=None):
    result = subprocess.run([str(c) for c in command], cwd=cwd, env=ENV | (env or {}))
    if result.returncode:
        sys.exit(f"\nFailed with code {result.returncode}: {Path(str(command[0])).name} {command[1] if len(command) > 1 else ''}")


def need(path, step):
    if not Path(path).exists():
        sys.exit(f"Missing {path}. Run '{step}' first.")
    return path


def free_space(gigabytes):
    free = shutil.disk_usage(ROOT).free / 1e9
    if free < gigabytes:
        sys.exit(f"This step needs about {gigabytes} GB of free space, {free:.0f} GB are left.")


def checkout(name, repo, commit):
    path = ROOT / "src" / name
    if not (path / ".git").exists():
        path.mkdir(parents=True, exist_ok=True)
        run("git", "init", "-q", path)
        run("git", "-C", path, "config", "core.autocrlf", "false")
        run("git", "-C", path, "remote", "add", "origin", repo)
    run("git", "-C", path, "fetch", "-q", "--depth", "1", "origin", commit)
    run("git", "-C", path, "checkout", "-q", "-f", commit)
    return path


def setup(a):
    llama = checkout("llama.cpp", *LLAMA)
    uv = os.environ.get("KIT_UV") or shutil.which("uv") or sys.exit("uv not found. Start this through run.ps1 or run.sh.")
    if not PY.exists():
        run(uv, "venv", "--python", "3.12", VENV)
    # --no-sources: pyproject.toml points PyTorch at a CPU-only index for tests.
    run(uv, "pip", "install", "--python", PY, "--no-sources", "--torch-backend=auto",
        "--override", ROOT / "overrides.txt", "-e", ROOT, llama / "gguf-py", "sentencepiece")
    get_quantizer()
    run(PY, "-c", "import torch, heretic, transformers.models.qwen4_moe; "
                  "print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else "
                  "'Apple MPS' if torch.backends.mps.is_available() else 'none')")


def quantizer():
    return next((ROOT / "tools" / "llama.cpp").rglob("llama-quantize" + EXE), None)


def get_quantizer():
    if quantizer():
        return
    want = r"bin-win-cpu-x64\.zip$" if WINDOWS else r"bin-macos-arm64\.tar\.gz$" if MAC else r"bin-ubuntu-x64\.tar\.gz$"
    # Not /releases/latest: llama.cpp marks its builds as pre-releases, which that leaves out.
    api = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=30"
    releases = json.load(urllib.request.urlopen(api, timeout=60))
    assets = [asset for release in releases for asset in release["assets"]]
    asset = next((x for x in assets if re.search("^llama-.*" + want, x["name"])), None)
    if not asset:
        sys.exit("No matching llama.cpp build in the latest releases.")
    target = ROOT / "tools" / "llama.cpp"
    target.mkdir(parents=True, exist_ok=True)
    archive = ROOT / "tools" / asset["name"]
    urllib.request.urlretrieve(asset["browser_download_url"], archive)
    if archive.suffix == ".zip":
        zipfile.ZipFile(archive).extractall(target)
    else:
        with tarfile.open(archive) as tar:
            tar.extractall(target, filter="data")
    archive.unlink()


def paths(a):
    name = a.model.split("/")[-1]
    return ROOT / "models" / name, ROOT / "work" / name, ROOT / "output" / name


def merged(base):
    code = subprocess.run([PY, ROOT / "scripts" / "merge_adapter.py", "--base", base, "--undo-dir", base, "--check"], env=ENV).returncode
    if code not in (0, 3):
        sys.exit("Could not read the weight files. Run 'download' again.")
    return code == 3


def download(a):
    need(PY, "setup")
    base, _, _ = paths(a)
    if any(base.glob("*.safetensors")) and merged(base):
        sys.exit("These weights already contain an adapter. Run 'unmerge' before downloading again.")
    if a.model == QWEN4 and not any(base.glob("*.safetensors")):
        free_space(165)  # 114 GB weights + 41 GB table + some room
    run(BIN / ("hf" + EXE), "download", a.model, "--local-dir", base)


def is_qwen4(base):
    return json.loads((base / "config.json").read_text("utf-8"))["model_type"].startswith("qwen4")


def search(a):
    base, work, _ = paths(a)
    need(base / "config.json", "download")
    if merged(base):
        sys.exit("These weights already contain an adapter. Run 'unmerge' first.")
    big = is_qwen4(base)
    if big and MAC:
        sys.exit("Qwen4 needs an NVIDIA GPU here. On a Mac use a small model, for example:\n"
                 "  bash run.sh all --model Qwen/Qwen3-4B-Instruct-2507")
    config = Path(a.config) if a.config else ROOT / "config" / ("qwen4-24gb.toml" if big else "small-model.toml")
    work.mkdir(parents=True, exist_ok=True)
    print("\nWhen the search is done, pick a trial: few refusals AND a KL divergence below about 0.1.\n"
          "It is saved automatically. Then choose 'Exit program'.\n\n"
          "Starting. The first start can stay silent for a few minutes.\n", flush=True)
    command = [BIN / ("the-box" + EXE), "--model", base, "--model-action", "save",
               "--save-directory", work / "adapter"]
    if a.fast:
        command += ["--max-response-length", 30]
    if a.trials:
        command += ["--n-trials", a.trials]
    if a.trial is not None:
        command += ["--trial-index", a.trial]
    run(*command, cwd=work, env={"HERETIC_CONFIG_FILE": str(config.resolve()),
                                 "HERETIC_MMAP_DIR": str(work / "table"),
                                 "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    need(work / "adapter" / "adapter_model.safetensors", "search")
    # A healed version of an earlier result does not belong to this one.
    shutil.rmtree(work / "adapter-healed", ignore_errors=True)


def heal(a):
    base, work, _ = paths(a)
    need(work / "adapter" / "adapter_model.safetensors", "search")
    if merged(base):
        sys.exit("These weights already contain an adapter. Run 'unmerge' first.")
    config = Path(a.config) if a.config else ROOT / "config" / ("qwen4-24gb.toml" if is_qwen4(base) else "small-model.toml")
    shutil.rmtree(work / "adapter-healed", ignore_errors=True)
    command = [PY, "-m", "heretic.heal", "--model", base, "--adapter", work / "adapter",
               "--output", work / "adapter-healed", "--steps", a.steps, "--micro-batch", a.micro_batch]
    if a.prompts:
        command += ["--prompts", Path(a.prompts).resolve()]
    run(*command, cwd=work, env={"HERETIC_CONFIG_FILE": str(config.resolve()),
                                 "HERETIC_MMAP_DIR": str(work / "table"),
                                 "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})


def merge(a):
    base, work, _ = paths(a)
    need(work / "adapter" / "adapter_model.safetensors", "search")
    healed = work / "adapter-healed"
    adapter = healed if (healed / "adapter_model.safetensors").exists() and not a.no_heal else work / "adapter"
    print(f"Merging {adapter.name}", flush=True)
    shutil.rmtree(work / "table", ignore_errors=True)  # only used during the search
    run(PY, ROOT / "scripts" / "merge_adapter.py", "--base", base, "--adapter", adapter, "--undo-dir", work / "undo")


def unmerge(a):
    base, work, _ = paths(a)
    run(PY, ROOT / "scripts" / "merge_adapter.py", "--base", base, "--undo-dir", work / "undo", "--undo")


def importance_matrix(a, base):
    if a.imatrix:
        return Path(a.imatrix).resolve()
    # Calibration data for the unmodified model; the edit is small enough to reuse it.
    folder = ROOT / "models" / "imatrix" / base.name

    def find():
        return next((p for p in sorted(folder.rglob("*imatrix*")) if p.is_file() and ".cache" not in p.parts), None)

    if not find():
        run(BIN / ("hf" + EXE), "download", f"unsloth/{base.name}-GGUF", "--include", "*imatrix*", "--local-dir", folder)
    return find() or sys.exit("No importance matrix found. Pass one with --imatrix, or use --quant Q3_K_M.")


# Qwen4 steers every layer through small ones: the mixing between its four streams (hc), the shared expert, the
# keys of the lookup table and the decay of the linear attention. They are tiny but matter a lot, so they are not squeezed to 2 or 3 bits: at 8
# bits all of them together take 0.7 GB. The experts, which are 90% of the model in memory, get the chosen type.
KEEP = {
    r"hc_[a-z_]*(up|down|inject)\.weight": "q8_0",
    r"\.ffn_(up|down|gate)_shexp\.weight": "q8_0",
    r"\.attn_(q|k|v|output)\.weight": "q8_0",
    r"\.ssm_beta_alpha\.weight": "q8_0",
    r"ple_(key|value)\.weight": "q8_0",
    r"\.ssm_out\.weight": "q6_k",
    r"\.attn_qkv_gate\.weight": "q6_k",
    r"^output\.weight": "q6_k",
    r"^token_embd\.weight": "q4_k",
}


def gguf(a):
    base, work, out = paths(a)
    if not merged(need(base, "download")):
        sys.exit("The adapter is not merged yet. Run 'merge' first.")
    out.mkdir(parents=True, exist_ok=True)
    q8 = work / "q8_0.gguf"
    final = out / f"{base.name}-the-box-{a.quant}.gguf"
    if a.model == QWEN4 and not q8.exists():
        free_space(95)
    if not q8.exists():
        part = work / "q8_0.part.gguf"
        command = [PY, ROOT / "src" / "llama.cpp" / "convert_hf_to_gguf.py", base, "--outtype", "q8_0", "--outfile", part]
        run(*command, *(["--no-mtp"] if is_qwen4(base) else []))
        part.replace(q8)
    command = [quantizer() or sys.exit("Run 'setup' first."), "--allow-requantize"]
    if a.quant.upper().startswith("IQ"):
        matrix = importance_matrix(a, base)
        command += ["--imatrix", matrix]
    if is_qwen4(base):
        for layers, kind in KEEP.items():
            command += ["--tensor-type", f"{layers}={kind}"]
    part = final.with_suffix(".part")
    run(*command, q8, part, a.quant)
    part.replace(final)
    print(f"\nDone: {final} ({final.stat().st_size / 1e9:.1f} GB)\n{q8} is no longer needed and can be deleted.")


def original(a):
    base, work, out = paths(a)
    edited = need(out / f"{base.name}-the-box-{a.quant}.gguf", "gguf")
    if not merged(base):
        sys.exit("The adapter is not merged any more, so the check would fail. Run 'merge' first.")
    command = [PY, ROOT / "scripts" / "original_gguf.py", "--edited", edited, "--base", base, "--undo-dir", work / "undo",
               "--quantizer", quantizer() or sys.exit("Run 'setup' first."), "--quant", a.quant,
               "--work", work / "original", "--out", out / f"{base.name}-original-{a.quant}.gguf"]
    if a.quant.upper().startswith("IQ"):
        command += ["--imatrix", importance_matrix(a, base)]
    run(*command)


def vision(a):
    """The part that reads images. The edit never touches it, so one file fits every version of the model."""
    base, _, out = paths(a)
    need(base / "config.json", "download")
    if "vision_config" not in json.loads((base / "config.json").read_text("utf-8")):
        sys.exit("This model cannot read images.")
    out.mkdir(parents=True, exist_ok=True)
    # Apps look for this name beside the model
    final = out / "mmproj-F16.gguf"
    part = out / "vision.part"
    run(PY, ROOT / "src" / "llama.cpp" / "convert_hf_to_gguf.py", base, "--mmproj", "--outtype", "f16", "--outfile", part)
    made = [f for f in (part, out / f"mmproj-{part.name}") if f.exists()]
    made[0].replace(final)
    print(f"\nDone: {final} ({final.stat().st_size / 1e9:.1f} GB). Keep it in the same folder as the model files.")


def everything(a):
    for step in (setup, download, search, merge, gguf):
        print(f"\n=== {step.__name__} ===", flush=True)
        step(a)


STEPS = {"setup": setup, "download": download, "search": search, "heal": heal, "merge": merge,
         "unmerge": unmerge, "gguf": gguf, "original": original, "vision": vision, "all": everything}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=STEPS)
    p.add_argument("--model", default=QWEN4)
    p.add_argument("--quant", default="IQ3_XXS", help="llama.cpp type (default: %(default)s)")
    p.add_argument("--imatrix", help="importance matrix to use instead of downloading one")
    p.add_argument("--config", help="search config to use instead of the one in config/")
    p.add_argument("--fast", action="store_true", help="judge answers by their first 30 tokens instead of 100")
    p.add_argument("--steps", type=int, default=200, help="training steps of 'heal' (default: %(default)s)")
    p.add_argument("--micro-batch", type=int, default=4, help="prompts per training step of 'heal' (default: %(default)s)")
    p.add_argument("--prompts", help="text file with your own harmless prompts for 'heal', one per line")
    p.add_argument("--no-heal", action="store_true", help="merge the result of the search even if a healed one exists")
    p.add_argument("--trials", type=int, help="number of trials")
    p.add_argument("--trial", type=int, help="pick this entry of the result list without asking (0 = first)")
    a = p.parse_args()
    STEPS[a.step](a)


if __name__ == "__main__":
    main()
