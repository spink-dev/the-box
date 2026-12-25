# SPDX-License-Identifier: AGPL-3.0-or-later
"""Experts computed from packed weights: same results and gradients as one by one."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

from heretic import low_vram


class RoutedExpertsTests(unittest.TestCase):
    def test_outputs_and_gradients(self) -> None:
        torch.manual_seed(0)
        experts, hidden, inner, tokens, top_k = 16, 12, 8, 60, 4
        weights = {
            "gate_up_proj": torch.randn(experts, 2 * inner, hidden, dtype=torch.float64),
            "down_proj": torch.randn(experts, hidden, inner, dtype=torch.float64),
        }

        def gate(x: torch.Tensor) -> torch.Tensor:
            a, b = x.chunk(2, dim=-1)
            return F.silu(a) * b

        module = SimpleNamespace(_apply_gate=gate)
        module.__dict__[low_vram.PACKED_ATTRIBUTE] = {
            name: (None, None, tuple(w.shape), w.dtype) for name, w in weights.items()
        }
        x = torch.randn(tokens, hidden, dtype=torch.float64)
        index = torch.rand(tokens, experts).argsort(1)[:, :top_k]
        share = torch.rand(tokens, top_k, dtype=torch.float64)

        def one_by_one(x: torch.Tensor) -> torch.Tensor:
            rows = []
            for t in range(tokens):
                parts = [
                    share[t, k]
                    * (
                        weights["down_proj"][index[t, k]]
                        @ gate(weights["gate_up_proj"][index[t, k]] @ x[t])
                    )
                    for k in range(top_k)
                ]
                rows.append(sum(parts))
            return torch.stack(rows)

        expert_bytes = (2 * inner * hidden + hidden * inner) * 8
        for chunk in (3, experts):
            for padded_rows in (2**15, 40):
                with (
                    self.subTest(chunk=chunk, padded_rows=padded_rows),
                    patch.object(low_vram, "UNPACKED_BYTES", chunk * expert_bytes),
                    patch.object(low_vram, "PADDED_ROWS", padded_rows),
                    patch.object(low_vram, "_unpack", lambda m, name, ids: weights[name][ids]),
                ):
                    a, b = (x.clone().requires_grad_() for _ in range(2))
                    expected, actual = one_by_one(a), low_vram._routed_forward(module, b, index, share)
                    torch.testing.assert_close(actual, expected)
                    (expected**2).sum().backward()
                    (actual**2).sum().backward()
                    torch.testing.assert_close(b.grad, a.grad)


if __name__ == "__main__":
    unittest.main()
