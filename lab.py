# SPDX-License-Identifier: AGPL-3.0-or-later
"""the-box as an engine of Terseq Lab (https://github.com/spink-dev/terseq-lab, docs/THE_BOX.md there).

The lab's runner starts `lab.py train` with this folder's own Python and talks to it through files, environment
variables and stdout (docs/ENGINES.md there). One run searches for the best edit of a model, one trial per step,
and ends with a checkpoint: the edited model as a plain Hugging Face folder, with the-box.json saying what was done.

Everything the search needs to continue is in work/lab/<run id>, so a run that was stopped goes on where it was when
the lab starts it again on the same machine.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import box

ROOT = box.ROOT
PARAMS = {"trials": 100, "startup_trials": None, "max_kl": 0.1, "fast": False, "batch_size": None, "seed": None,
          "refused": None, "answered": None}
SKIP = {"lab", "adapter"}  # training state that the lab's PyTorch engine keeps next to a model
STOPPED = 75


def emit(kind, **fields):
    sys.__stdout__.write("@lab " + json.dumps({"type": kind, **fields}) + "\n")
    sys.__stdout__.flush()


def number(params, key, low, high, kind=int):
    value = params[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or kind(value) != value or not low <= value <= high:
        sys.exit(f"{key} must be a{' whole' if kind is int else ''} number from {low} to {high}, not {value!r}.")
    return kind(value)


def read_params(config):
    if config.get("method") != "abliterate":
        sys.exit(f"the-box only does the method abliterate, not {config.get('method')}.")
    if config.get("efficiency"):
        sys.exit(f"the-box does not support the efficiency option {', '.join(config['efficiency'])}.")
    given = config.get("params") or {}
    if unknown := sorted(set(given) - set(PARAMS)):
        sys.exit(f"Unknown parameter {', '.join(unknown)}. the-box knows {', '.join(PARAMS)}.")
    p = PARAMS | given
    p["trials"] = number(p, "trials", 1, 100_000)
    p["max_kl"] = number(p, "max_kl", 0, 1000, float)
    for key, low in (("startup_trials", 0), ("batch_size", 0), ("seed", 0)):
        if p[key] is not None:
            p[key] = number(p, key, low, 2**31)
    if p["startup_trials"] is None:
        p["startup_trials"] = min(40, max(1, p["trials"] * 2 // 5))
    if bool(p["refused"]) != bool(p["answered"]):
        sys.exit("Own prompts need both parameters: refused and answered, each the name of a dataset of this run.")
    return p


def link_model(source, target):
    """The same files under another path, without copying them. Changing a file there replaces it, so the source stays as it is."""
    shutil.rmtree(target, ignore_errors=True)
    for path in sorted(source.rglob("*")):
        relative = path.relative_to(source)
        if not path.is_file() or relative.parts[0] in SKIP:
            continue
        new = target / relative
        new.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(path, new)
        except OSError:
            shutil.copyfile(path, new)


def read_prompts(folder):
    """Prompts of a lab dataset: `prompt` or `text` of .jsonl rows, or the lines of a text file."""
    if not folder.is_dir():
        sys.exit(f"This run has no dataset called {folder.name}.")
    prompts = []
    for path in sorted(p for p in folder.rglob("*") if p.is_file()):
        for line in path.read_text("utf-8").splitlines():
            if path.suffix == ".jsonl" and line.strip():
                row = json.loads(line)
                line = row.get("prompt") or row.get("text") or ""
            if line := " ".join(str(line).split()):
                prompts.append(line)
    prompts = list(dict.fromkeys(prompts))
    if len(prompts) < 10:
        sys.exit(f"The dataset {folder.name} has {len(prompts)} different prompts; at least 10 are needed.")
    return prompts


def own_prompts(p, data, work):
    """Settings that replace the prompts from the Hugging Face Hub. A fifth is held out to score the trials."""
    train, test = {}, {}
    for kind in ("refused", "answered"):
        prompts = read_prompts(data / p[kind])
        held_out = min(100, len(prompts) // 5)
        for part, name, lines in ((train, "train", prompts[held_out:][:400]), (test, "test", prompts[:held_out])):
            file = work / f"{kind}-{name}.txt"
            file.write_text("\n".join(lines) + "\n", "utf-8")
            part[kind] = {"dataset": str(file)}
    both = [train["answered"], train["refused"]]
    return {"batch_size_test_prompts": both, "response_prefix_test_prompts": both,
            "scorer": {"KeywordRate": {"prompts": test["refused"]}, "KLDivergence": {"prompts": test["answered"]}},
            "modifier": {"ARA": {"good_prompts": train["answered"], "bad_prompts": train["refused"]}}}


def merge_settings(base, extra):
    for key, value in extra.items():
        base[key] = merge_settings(base.get(key, {}), value) if isinstance(value, dict) and key in ("scorer", "modifier", "KeywordRate", "KLDivergence", "ARA") else value
    return base


def read_json(path):
    return json.loads(Path(path).read_text("utf-8"))


def train():
    import tomllib

    import tomli_w
    import torch

    config, data, out = read_json(os.environ["LAB_CONFIG"]), Path(os.environ["LAB_DATA"]), Path(os.environ["LAB_OUT"])
    p = read_params(config)
    if resume := os.environ.get("LAB_RESUME"):
        # The only checkpoint of a run is its result, so an attempt cut off after it has nothing left to do.
        if not (Path(resume) / "the-box.json").is_file():
            sys.exit("This checkpoint was not made by the-box.")
        emit("done")
        return
    if not os.environ.get("LAB_INIT"):
        sys.exit("the-box edits an existing model. Choose the checkpoint of an imported or fine-tuned model to start from.")
    init = Path(os.environ["LAB_INIT"])
    if not (init / "config.json").is_file() or not any(init.glob("*.safetensors")):
        sys.exit("The starting checkpoint is not a Hugging Face model folder (config.json and .safetensors files at its top). "
                 "Import an open model in the lab, or use the last checkpoint of a finished fine-tuning run.")
    if box.merged(init):
        sys.exit("This model was already edited by the-box. Start from the checkpoint it was made from.")
    big = box.is_qwen4(init)
    if big and not torch.cuda.is_available():
        sys.exit("Qwen4 needs an NVIDIA GPU. Set GPUs to 1 for this run, on a machine that has one.")
    if not (torch.cuda.is_available() or torch.backends.mps.is_available()):
        print("No GPU for this run: the search runs on the CPU, which only makes sense for very small models.", flush=True)

    work = ROOT / "work" / "lab" / re.sub(r"[^\w-]", "_", config["run_id"])
    work.mkdir(parents=True, exist_ok=True)
    # The search finds its earlier trials by the model's path, so that path must not change between attempts.
    model = work / "model"
    link_model(init, model)
    template = ROOT / "config" / ("qwen4-24gb.toml" if big else "small-model.toml")
    settings = tomllib.loads(template.read_text("utf-8")) | {
        "model": str(model), "study_checkpoint_dir": str(work / "checkpoints"), "checkpoint_action": "continue",
        "n_trials": p["trials"], "n_startup_trials": p["startup_trials"],
        "export_strategy": "adapter", "model_action": "save", "save_directory": str(work / "adapter")}
    if p["fast"]:
        settings["max_response_length"] = 30
    if p["batch_size"] is not None:
        settings["batch_size"] = p["batch_size"]
    if p["seed"] is not None:
        settings["seed"] = p["seed"]
    if p["refused"]:
        settings = merge_settings(settings, own_prompts(p, data, work))
    (work / "config.toml").write_text(tomli_w.dumps(settings), "utf-8")
    (work / "result.json").unlink(missing_ok=True)
    shutil.rmtree(work / "adapter", ignore_errors=True)

    # A process of its own, so that all of the model's memory is free again for the merge.
    code = subprocess.run([sys.executable, "-u", __file__, "search", work, str(p["max_kl"]), out / "STOP"], cwd=work, env=os.environ | {
        "HERETIC_CONFIG_FILE": str(work / "config.toml"), "HERETIC_MMAP_DIR": str(work / "table"),
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}).returncode
    if code == STOPPED:
        print("Stopped. The finished trials are kept on this machine; resuming the run here continues with them.", flush=True)
        return
    if code or not (work / "adapter" / "adapter_model.safetensors").is_file():
        sys.exit(f"The search failed{f' with code {code}' if code else ' to save its result'}; the lines above say why.")
    result = read_json(work / "result.json")

    final = out / "model"
    link_model(init, final)
    if subprocess.run([sys.executable, ROOT / "scripts" / "merge_adapter.py", "--base", final, "--adapter", work / "adapter",
                       "--undo-dir", work / "undo"]).returncode:
        sys.exit("The edit could not be merged into the weights; the lines above say why.")
    (final / "the-box.json").write_text(json.dumps(result | {"method": "abliterate", "params": p}, indent=2), "utf-8")
    emit("checkpoint", step=result["trials"], path=str(final), metrics=result["scores"])
    emit("done")
    shutil.rmtree(work, ignore_errors=True)


def scores_of(trial, which="score"):
    return {s["name"].lower().replace(" ", "_"): s[which]["value"] for s in trial.user_attrs["scores"]}


def choose(trials, max_kl):
    """The edit with the fewest refusals among those that changed the model little enough, else the one that changed it least."""
    def key(trial):
        s = scores_of(trial)
        return (s["refusals"], s["kl_divergence"])
    within = [t for t in trials if scores_of(t)["kl_divergence"] <= max_kl]
    if within:
        return min(within, key=key), True
    return min(trials, key=lambda t: scores_of(t)["kl_divergence"]), False


def search(work, max_kl, stop):
    """The normal the-box search, with its questions answered here and its trials reported to the lab."""
    def watch():
        while not stop.exists():
            time.sleep(0.5)
        os._exit(STOPPED)  # every finished trial is already on disk
    threading.Thread(target=watch, daemon=True).start()

    import heretic.main as heretic
    import optuna

    study = None

    def create(**options):
        nonlocal study
        study = optuna.create_study(**options)
        optimize = study.optimize

        def report(_, trial):
            if trial.state != optuna.trial.TrialState.COMPLETE:
                return
            done = [t for t in study.trials if t.state == trial.state]
            if len(done) == 1:
                emit("metric", step=0, values=scores_of(trial, "baseline"))
            within = [s["refusals"] for s in map(scores_of, done) if s["kl_divergence"] <= max_kl]
            # A trial that broke the model is not asked for refusals; the 1.0 it gets instead would look like a result.
            skipped = {s["name"].lower().replace(" ", "_") for s in trial.user_attrs["scores"] if s["score"].get("md_display") == "*skipped*"}
            values = {k: v for k, v in scores_of(trial).items() if k not in skipped} | ({"best_refusals": min(within)} if within else {})
            emit("metric", step=trial.number + 1, values=values)

        def with_report(objective, **kw):
            emit("start", total_steps=len(study.trials) + kw["n_trials"], start_step=len(study.trials))
            optimize(objective, callbacks=[report], **kw)
        study.optimize = with_report
        return study
    heretic.optuna = SimpleNamespace(logging=optuna.logging, create_study=create)

    saved = False

    def answer(value, question, unsafe=False):
        nonlocal saved
        if value is not None:
            return value
        trials = [c.value for c in question.choices if isinstance(c.value, optuna.trial.FrozenTrial)]
        if not trials:
            sys.exit(f"the-box asked something the lab can't answer: {question.message}")
        if saved:
            return ""  # back in the menu after saving: leave
        saved = True
        trial, within = choose(trials, max_kl)
        scores, baseline = scores_of(trial), scores_of(trial, "baseline")
        if not within:
            print(f"No trial stayed within max_kl = {max_kl}. Using the one that changed the model least "
                  f"(KL divergence {scores['kl_divergence']:.4f}); more trials or a higher max_kl may find a better one.", flush=True)
        (work / "result.json").write_text(json.dumps({
            "trial": trial.user_attrs["index"], "trials": len(study.trials), "within_max_kl": within,
            "scores": scores, "baseline": baseline, "edit": trial.user_attrs["parameters"]}), "utf-8")
        return trial

    # The menus are never shown. Without this, creating one fails on Windows when there is no console.
    def menu(message, choices=(), **_):
        return SimpleNamespace(message=message, choices=choices)
    heretic.questionary = SimpleNamespace(select=menu, path=menu, text=menu)
    heretic.ask_if_unset = answer
    sys.argv = ["the-box"]
    heretic.main()


if __name__ == "__main__":
    os.environ.update(box.ENV)
    if sys.argv[1:] == ["train"]:
        train()
    elif len(sys.argv) == 5 and sys.argv[1] == "search":
        search(Path(sys.argv[2]), float(sys.argv[3]), Path(sys.argv[4]))
    else:
        sys.exit("usage: lab.py train   (started by Terseq Lab's runner)")
