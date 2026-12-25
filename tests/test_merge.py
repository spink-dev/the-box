# SPDX-License-Identifier: AGPL-3.0-or-later
"""python -m unittest discover tests   (needs torch and safetensors only)"""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "merge_adapter.py"


class MergeTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.base, self.adapter, self.undo = (self.dir / n for n in ("base", "adapter", "undo"))
        self.base.mkdir()
        torch.manual_seed(0)
        self.files = {f"m{i}.safetensors": {f"layers.{i}.o_proj.weight": torch.randn(6, 4).to(torch.bfloat16),
                                             f"layers.{i}.other": torch.randn(3)} for i in range(3)}
        for name, tensors in self.files.items():
            save_file(tensors, self.base / name, metadata={"format": "pt"})
        (self.base / "model.safetensors.index.json").write_text(json.dumps(
            {"weight_map": {k: n for n, t in self.files.items() for k in t}}))
        self.write_adapter(1.0)

    def write_adapter(self, size):
        self.adapter.mkdir(exist_ok=True)
        self.lora = {}
        for i in range(2):  # the third file is not targeted
            self.lora[f"base_model.model.layers.{i}.o_proj.lora_A.weight"] = torch.randn(2, 4) * size
            self.lora[f"base_model.model.layers.{i}.o_proj.lora_B.weight"] = torch.randn(6, 2) * size
        save_file(self.lora, self.adapter / "adapter_model.safetensors")
        (self.adapter / "adapter_config.json").write_text(json.dumps({"r": 2, "lora_alpha": 4}))

    def call(self, *extra, ok=True):
        r = subprocess.run([sys.executable, SCRIPT, "--base", self.base, "--undo-dir", self.undo, *extra],
                           capture_output=True, text=True)
        if ok:
            self.assertEqual(r.returncode, 0, r.stderr)
        return r

    def merge(self, **kw):
        return self.call("--adapter", self.adapter, **kw)

    def check_merged(self):
        for i, (name, tensors) in enumerate(self.files.items()):
            got = load_file(self.base / name)
            for k, v in tensors.items():
                if i < 2 and k.endswith("o_proj.weight"):
                    p = f"base_model.model.layers.{i}.o_proj.lora_"
                    v = (v.float() + 2.0 * self.lora[p + "B.weight"] @ self.lora[p + "A.weight"]).to(v.dtype)
                self.assertTrue(torch.equal(got[k], v), k)

    def test_merge_twice_and_undo(self):
        before = {n: (self.base / n).read_bytes() for n in self.files}
        self.merge()
        self.check_merged()
        self.assertIn("already merged", self.merge().stdout)
        self.check_merged()
        self.assertEqual(self.call("--check", ok=False).returncode, 3)
        self.call("--undo")
        self.call("--check")
        self.assertEqual(before, {n: (self.base / n).read_bytes() for n in self.files})

    def test_resume_after_interruption(self):
        first = (self.base / "m0.safetensors").read_bytes()
        self.merge()
        (self.base / "m0.safetensors").write_bytes(first)  # as if the first file was never replaced
        self.merge()
        self.check_merged()

    def test_second_adapter_is_refused(self):
        self.merge()
        self.write_adapter(0.5)
        self.assertNotEqual(self.merge(ok=False).returncode, 0)

    def test_wrong_model_changes_nothing(self):
        before = {n: (self.base / n).read_bytes() for n in self.files}
        self.lora["base_model.model.layers.9.o_proj.lora_A.weight"] = torch.randn(2, 4)
        self.lora["base_model.model.layers.9.o_proj.lora_B.weight"] = torch.randn(6, 2)
        save_file(self.lora, self.adapter / "adapter_model.safetensors")
        self.assertNotEqual(self.merge(ok=False).returncode, 0)
        self.assertEqual(before, {n: (self.base / n).read_bytes() for n in self.files})


if __name__ == "__main__":
    unittest.main()
