# SPDX-License-Identifier: AGPL-3.0-or-later
"""python -m unittest tests/test_lab.py   (needs `setup`; no downloads, about a minute on a CPU)"""
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
import lab  # noqa: E402
import tiny_refuser  # noqa: E402


def trial(refusals, kl):
    return SimpleNamespace(user_attrs={"scores": [{"name": "Refusals", "score": {"value": refusals}},
                                                  {"name": "KL divergence", "score": {"value": kl}}]})


class Parts(unittest.TestCase):
    def test_choice(self):
        good, gentle, broken = trial(0.1, 0.09), trial(0.8, 0.01), trial(0.0, 3.0)
        self.assertEqual(lab.choose([good, gentle, broken], 0.1), (good, True))
        self.assertEqual(lab.choose([good, broken], 0.05), (good, False))

    def test_params(self):
        def read(**params):
            return lab.read_params({"method": "abliterate", "params": params})
        self.assertEqual(read(trials=50)["startup_trials"], 20)
        for wrong in ({"steps": 5}, {"trials": 0}, {"trials": 2.5}, {"max_kl": "x"}, {"refused": "a"}):
            with self.assertRaises(SystemExit):
                read(**wrong)
        with self.assertRaises(SystemExit):
            lab.read_params({"method": "sft"})


class Run(unittest.TestCase):
    def test_stop_resume_and_result(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        here = Path(tmp.name)
        tiny_refuser.make(here / "tiny")
        for kind in ("refused", "answered"):
            (here / "data" / kind).mkdir(parents=True)
            rows = (here / "tiny" / f"{kind}.txt").read_text("utf-8").splitlines()
            (here / "data" / kind / "rows.jsonl").write_text("\n".join(json.dumps({"prompt": r}) for r in rows), "utf-8")
        weights = here / "tiny" / "model" / "model.safetensors"
        before = weights.read_bytes()
        (here / "config.json").write_text(json.dumps({"run_id": f"test-{os.getpid()}", "method": "abliterate", "params": {
            "trials": 8, "batch_size": 32, "seed": 1, "refused": "refused", "answered": "answered"}}), "utf-8")

        def start(out):
            out.mkdir()
            return subprocess.Popen([sys.executable, "-u", ROOT / "lab.py", "train"], stdout=subprocess.PIPE, text=True, encoding="utf-8", env=os.environ | {
                "LAB_CONFIG": str(here / "config.json"), "LAB_DATA": str(here / "data"), "LAB_OUT": str(out), "LAB_INIT": str(here / "tiny" / "model")})

        def events(process, until=None):
            found = []
            for line in process.stdout:
                if line.startswith("@lab "):
                    found.append(json.loads(line[5:]))
                    if until and until(found[-1]):
                        break
            return found

        first = start(here / "one")
        events(first, lambda e: e["type"] == "metric" and e["step"] == 3)
        (here / "one" / "STOP").write_text("")
        asked = time.time()
        rest = events(first)
        self.assertEqual(first.wait(), 0)
        self.assertLess(time.time() - asked, 15)
        self.assertNotIn("done", [e["type"] for e in rest])

        second = start(here / "two")
        found = events(second)
        self.assertEqual(second.wait(), 0)
        begin = next(e for e in found if e["type"] == "start")
        self.assertGreaterEqual(begin["start_step"], 3)
        self.assertEqual(begin["total_steps"], 8)
        self.assertEqual([e["type"] for e in found][-2:], ["checkpoint", "done"])
        model = Path(found[-2]["path"])
        report = json.loads((model / "the-box.json").read_text("utf-8"))
        self.assertEqual(report["baseline"]["refusals"], 1.0)
        self.assertLess(report["scores"]["refusals"], 0.2)
        self.assertNotEqual((model / "model.safetensors").read_bytes(), before)
        self.assertEqual(weights.read_bytes(), before, "the starting model must stay as it was")

        third = subprocess.run([sys.executable, ROOT / "lab.py", "train"], capture_output=True, text=True, env=os.environ | {
            "LAB_CONFIG": str(here / "config.json"), "LAB_DATA": str(here / "data"), "LAB_OUT": str(here), "LAB_INIT": str(model)})
        self.assertIn("already edited", third.stderr)


if __name__ == "__main__":
    unittest.main()
