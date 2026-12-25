# the-box

A fork of [Heretic](https://github.com/p-e-w/heretic) that is built for one job: processing a large
mixture-of-experts model such as **Qwen4-35B-A3B** on a single 24 GB consumer GPU, and doing it faster.

Like Heretic, it removes most of a model's built-in refusals while trying to change as little else as
possible. It searches for the best edit automatically and can then merge and quantize the result.

> [!WARNING]
> The result refuses far less than the original model. You are responsible for what you use it for.
> Do security work only on systems you own or are authorized to test, and do not offer such a model to
> others without safeguards of your own.

## What is different from Heretic

| Change | Effect |
|---|---|
| Fused experts are loaded in 4-bit, the 41 GB n-gram table is read from disk | Qwen4-35B-A3B fits in 24 GB of VRAM and 32 GB of RAM |
| Answers stop as soon as they are clearly a refusal | Same scores, fewer steps |
| Trials that break the model (KL divergence above `max_kl_divergence`) skip the refusal test | Failed trials end early, and no longer count as good |
| Counting refusals ends once an earlier trial is known to be better in both scores | Losing trials end within seconds |
| Up to 16 modules are edited side by side | Better GPU use during editing |
| One script for setup, download, search, merge and GGUF | The merge needs RAM for one file instead of the whole model |

**Measured on an RTX 4090** with Qwen4-35B-A3B on Windows: 7.5 minutes per trial at batch size 8 and about
2 min 45 s at batch size 32 with the early stop. The last two speed-ups in the table are **not measured on a
GPU yet**. They were tested on a tiny model on a CPU, where the side-by-side editing matched the original
within normal rounding differences.

## Use

You need an NVIDIA GPU with 24 GB, 32 GB of RAM, Git and about 200 GB of free SSD space.
Python and everything else is installed into this folder.

Windows:

    powershell -ExecutionPolicy Bypass -File .\run.ps1 setup
    powershell -ExecutionPolicy Bypass -File .\run.ps1 download
    powershell -ExecutionPolicy Bypass -File .\run.ps1 search
    powershell -ExecutionPolicy Bypass -File .\run.ps1 merge
    powershell -ExecutionPolicy Bypass -File .\run.ps1 gguf

Linux and macOS: `bash run.sh setup`, and so on (not tested with a GPU yet).

| Step | What it does |
|---|---|
| `setup` | Installs Python packages and llama.cpp |
| `download` | Gets the original weights (114 GB for Qwen4) |
| `search` | Looks for the best edit. Stop it any time; running it again continues |
| `heal` | Optional: wins back quality the edit has cost, see below |
| `merge` | Writes the edit into the weights, keeping the original tensors in `work/` |
| `unmerge` | Restores the original weights |
| `original` | Makes a copy of the finished GGUF with the original layers put back, to compare with. No download needed |
| `vision` | Makes `mmproj-F16.gguf`, the part that reads images. It fits every version, since the edit does not touch it |
| `gguf` | Converts and quantizes to `output/` |
| `all` | Runs everything except `heal`, `unmerge`, `original` and `vision` |

After the search, pick a trial with few refusals **and** a low KL divergence, ideally below about 0.1.

| Option | Meaning |
|---|---|
| `--model` | Hugging Face name of the model (default `Qwen/Qwen4-35B-A3B`) |
| `--trials 50` | Number of trials (default 100) |
| `--fast` | Judge answers by their first 30 tokens instead of 100. Quicker, but misses late refusals |
| `--quant` | llama.cpp type of the result (default `IQ3_XXS`) |
| `--imatrix`, `--config`, `--trial 0` | Own importance matrix, own search config, pick a result without asking |

The search settings are in `config/qwen4-24gb.toml`, and in `config/small-model.toml` for other models.
The original example configs (`config.*.toml`) and all of Heretic's own options still work through the
`the-box` command inside `.venv`.

### Healing

`heal` continues training the edit after the search, with the original model as the teacher. It is still in
memory: it is the same model with the edit switched off. The edited model learns to

- predict **every token** of answers to harmless prompts like the original does, and
- keep starting its answers to refused prompts the way it does now.

This matters because the search only looks at the first token of harmless answers, which
[says little about lost quality](https://arxiv.org/abs/2611.17846). Four checks during training compare
answers to held-out prompts and count refusals. The result is only kept if it is better, and `merge` then
uses it automatically (`--no-heal` prevents that).

| Option | Meaning |
|---|---|
| `--prompts my.txt` | Add your own harmless prompts, one per line. Best way to protect what you use the model for |
| `--steps 200` | Training steps |
| `--micro-batch 4` | Prompts per step. Lower it if you run out of GPU memory |

Not measured on a GPU yet. It was tested on a tiny model on a CPU.

### Mac

A finished GGUF runs on a Mac with llama.cpp. The search only works there for small models, for example
`--model Qwen/Qwen3-4B-Instruct-2507`, because the 4-bit expert loader needs CUDA.

### If something fails

- **Out of GPU memory while loading or evaluating:** close other GPU apps, then lower `batch_size`.
- **Out of GPU memory while modifying the model:** add `batch_modules = 8` under `[modifier.ARA]`.
- A started search keeps its settings. Delete `work/<model>/checkpoints` to start over with new ones.
- **`gguf` complains about the importance matrix:** use `--quant Q3_K_S`, which needs none but is larger.

## Credits and license

- [Heretic](https://github.com/p-e-w/heretic) by Philipp Emanuel Weidmann and contributors. This repository
  contains its full history up to `cd315cb`. It is not affiliated with or endorsed by that project.
- The expert loader and four fixes come from [Heretic-WebUI](https://github.com/sss22213/Heretic-WebUI) by
  sss22213. See the commit messages for details.

License: AGPL-3.0-or-later, see [LICENSE](LICENSE). Model weights are not included and keep their own license.
The Python package is still called `heretic`, so existing Heretic configs and plugins keep working.
