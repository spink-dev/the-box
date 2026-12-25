# SPDX-License-Identifier: AGPL-3.0-or-later
"""The batched L-BFGS has to return what torch.optim.LBFGS returns for each problem."""

import unittest

import torch

from heretic.batched_lbfgs import minimize


class BatchedLBFGSTests(unittest.TestCase):
    def test_matches_torch(self) -> None:
        torch.manual_seed(0)
        count, size = 6, 20
        scale = torch.rand(count, size - 1, dtype=torch.float64) * 5 + 0.5
        start = torch.randn(count, size, dtype=torch.float64)

        def rosenbrock(x: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
            valley = scale[rows] * (x[:, 1:] - x[:, :-1] ** 2) ** 2
            return (valley + (1 - x[:, :-1]) ** 2).sum(1)

        for steps in (1, 3):
            batched = minimize(
                rosenbrock,
                start,
                steps=steps,
                lr=1.0,
                max_iter=20,
                history_size=5,
                tolerance_grad=1e-7,
                tolerance_change=1e-9,
            )
            for row in range(count):
                x = start[row].clone().requires_grad_()
                optimizer = torch.optim.LBFGS(
                    [x],
                    lr=1.0,
                    max_iter=20,
                    history_size=5,
                    line_search_fn="strong_wolfe",
                )

                def closure() -> torch.Tensor:
                    optimizer.zero_grad()
                    loss = rosenbrock(x[None], torch.tensor([row])).sum()
                    loss.backward()
                    return loss

                for _ in range(steps):
                    optimizer.step(closure)

                torch.testing.assert_close(batched[row], x.detach(), rtol=1e-6, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
