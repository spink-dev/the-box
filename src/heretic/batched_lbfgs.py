# SPDX-License-Identifier: AGPL-3.0-or-later
"""
L-BFGS with strong Wolfe line search for many independent problems at once.

Each problem follows the control flow of `torch.optim.LBFGS` on its own, as a Python
generator that only handles numbers. Whenever it needs vectors to be computed, it
yields a request, and the requests of all problems are answered with one batched
computation. A GPU that would otherwise wait for thousands of tiny operations per
problem gets the same number of operations for all of them together.
"""

import math
from collections.abc import Callable, Generator
from typing import Any

import torch
from torch import Tensor

# The gradients a line search can refer to at the same time: the one it started from,
# the previous one, the two ends of the bracket and the newest one.
GRADIENT_SLOTS = 6


def _cubic_interpolate(
    x1: float,
    f1: float,
    g1: float,
    x2: float,
    f2: float,
    g2: float,
    bounds: tuple[float, float] | None = None,
) -> float:
    low, high = bounds if bounds is not None else (min(x1, x2), max(x1, x2))

    try:
        d1 = g1 + g2 - 3 * (f1 - f2) / (x1 - x2)
        d2_square = d1**2 - g1 * g2
        if not d2_square >= 0:
            return (low + high) / 2.0
        d2 = math.sqrt(d2_square)
        if x1 <= x2:
            position = x2 - (x2 - x1) * ((g2 + d2 - d1) / (g2 - g1 + 2 * d2))
        else:
            position = x1 - (x1 - x2) * ((g1 + d2 - d1) / (g1 - g2 + 2 * d2))
    except (ZeroDivisionError, OverflowError):
        return (low + high) / 2.0

    return min(max(position, low), high)


Request = tuple[Any, ...]
Search = Generator[Request, tuple[float, ...], tuple[float, int, float, int]]


def _strong_wolfe(
    t: float,
    d_norm: float,
    f: float,
    g: int,
    gtd: float,
    tolerance_change: float,
    max_ls: int,
    c1: float = 1e-4,
    c2: float = 0.9,
) -> Search:
    """`torch.optim.lbfgs._strong_wolfe`, with gradients referred to by their slot."""

    def free_slot(*used: int) -> int:
        return next(slot for slot in range(GRADIENT_SLOTS) if slot not in used)

    g_new = free_slot(g)
    f_new, gtd_new = yield ("evaluate", t, g_new)
    evaluations = 1

    t_prev, f_prev, g_prev, gtd_prev = 0.0, f, g, gtd
    bracket = [0.0, t]
    bracket_f = [f, f_new]
    bracket_g = [g, g_new]
    bracket_gtd = [gtd, gtd_new]
    done = False
    iteration = 0

    while iteration < max_ls:
        if f_new > (f + c1 * t * gtd) or (iteration > 1 and f_new >= f_prev):
            bracket = [t_prev, t]
            bracket_f = [f_prev, f_new]
            bracket_g = [g_prev, g_new]
            bracket_gtd = [gtd_prev, gtd_new]
            break

        if abs(gtd_new) <= -c2 * gtd:
            bracket = [t]
            bracket_f = [f_new]
            bracket_g = [g_new]
            done = True
            break

        if gtd_new >= 0:
            bracket = [t_prev, t]
            bracket_f = [f_prev, f_new]
            bracket_g = [g_prev, g_new]
            bracket_gtd = [gtd_prev, gtd_new]
            break

        bounds = (t + 0.01 * (t - t_prev), t * 10)
        t_next = _cubic_interpolate(t_prev, f_prev, gtd_prev, t, f_new, gtd_new, bounds)

        t_prev, f_prev, g_prev, gtd_prev = t, f_new, g_new, gtd_new
        t = t_next
        g_new = free_slot(g, g_prev)
        f_new, gtd_new = yield ("evaluate", t, g_new)
        evaluations += 1
        iteration += 1

    if iteration == max_ls:
        bracket = [0.0, t]
        bracket_f = [f, f_new]
        bracket_g = [g, g_new]

    insufficient_progress = False
    low, high = (0, 1) if bracket_f[0] <= bracket_f[-1] else (1, 0)

    while not done and iteration < max_ls:
        if abs(bracket[1] - bracket[0]) * d_norm < tolerance_change:
            break

        t = _cubic_interpolate(
            bracket[0],
            bracket_f[0],
            bracket_gtd[0],
            bracket[1],
            bracket_f[1],
            bracket_gtd[1],
        )

        lower, upper = min(bracket), max(bracket)
        eps = 0.1 * (upper - lower)
        if min(upper - t, t - lower) < eps:
            if insufficient_progress or t >= upper or t <= lower:
                t = upper - eps if abs(t - upper) < abs(t - lower) else lower + eps
                insufficient_progress = False
            else:
                insufficient_progress = True
        else:
            insufficient_progress = False

        g_new = free_slot(g, *bracket_g)
        f_new, gtd_new = yield ("evaluate", t, g_new)
        evaluations += 1
        iteration += 1

        if f_new > (f + c1 * t * gtd) or f_new >= bracket_f[low]:
            bracket[high] = t
            bracket_f[high] = f_new
            bracket_g[high] = g_new
            bracket_gtd[high] = gtd_new
            low, high = (0, 1) if bracket_f[0] <= bracket_f[1] else (1, 0)
        else:
            if abs(gtd_new) <= -c2 * gtd:
                done = True
            elif gtd_new * (bracket[high] - bracket[low]) >= 0:
                bracket[high] = bracket[low]
                bracket_f[high] = bracket_f[low]
                bracket_g[high] = bracket_g[low]
                bracket_gtd[high] = bracket_gtd[low]

            bracket[low] = t
            bracket_f[low] = f_new
            bracket_g[low] = g_new
            bracket_gtd[low] = gtd_new

    return bracket_f[low], bracket_g[low], bracket[low], evaluations


def _optimize(
    steps: int,
    lr: float,
    max_iter: int,
    tolerance_grad: float,
    tolerance_change: float,
) -> Generator[Request, tuple[float, ...], None]:
    """`steps` calls of `torch.optim.LBFGS.step`."""
    max_eval = max_iter * 5 // 4
    gradient = 0
    loss, g_max, g_sum = yield ("start", gradient)
    t = lr
    first = True

    for _ in range(steps):
        # PyTorch evaluates the unchanged point again here, which counts as an
        # evaluation but cannot return anything new.
        evaluations = 1

        if g_max <= tolerance_grad:
            return

        for iteration in range(1, max_iter + 1):
            gtd, d_norm = yield ("direction", t, gradient, first)
            previous_loss = loss
            t = min(1.0, 1.0 / g_sum) * lr if first else lr
            first = False

            if gtd > -tolerance_change:
                break

            loss, gradient, t, count = yield from _strong_wolfe(
                t,
                d_norm,
                loss,
                gradient,
                gtd,
                tolerance_change,
                max_eval - evaluations,
            )
            (g_max,) = yield ("move", t, gradient)
            evaluations += count

            if (
                iteration == max_iter
                or evaluations >= max_eval
                or g_max <= tolerance_grad
                or abs(d_norm * t) <= tolerance_change
                or abs(loss - previous_loss) < tolerance_change
            ):
                break


@torch.no_grad()
def minimize(
    objective: Callable[[Tensor, Tensor], Tensor],
    x: Tensor,
    steps: int,
    lr: float,
    max_iter: int,
    history_size: int,
    tolerance_grad: float,
    tolerance_change: float,
) -> Tensor:
    """
    Minimizes one problem per row of `x` and returns the solutions.

    `objective` is called with some rows and their indices, and returns the loss of
    each. The loss of a row must not depend on any other row.
    """
    x = x.clone()
    count, size = x.shape
    device = x.device
    gradients = x.new_zeros(GRADIENT_SLOTS, count, size)
    previous_gradient = torch.zeros_like(x)
    direction = torch.zeros_like(x)
    # Ring buffers. `order` lists the used rows of each problem, oldest first.
    y_history = x.new_zeros(history_size, count, size)
    s_history = x.new_zeros(history_size, count, size)
    ro = x.new_zeros(history_size, count)
    diagonal = x.new_ones(count)
    order: list[list[int]] = [[] for _ in range(count)]

    def index(values: list[int]) -> Tensor:
        return torch.tensor(values, dtype=torch.long, device=device)

    def column(values: list[float]) -> Tensor:
        return torch.tensor(values, dtype=x.dtype, device=device)

    def evaluate(points: Tensor, rows: Tensor) -> tuple[Tensor, Tensor]:
        with torch.enable_grad():
            points = points.detach().requires_grad_()
            losses = objective(points, rows)
            (gradient,) = torch.autograd.grad(losses.sum(), points)
        return losses.detach(), gradient

    def answer(kind: str, problems: list[int], requests: list[Request]) -> Tensor:
        rows = index(problems)

        if kind == "start":
            losses, gradient = evaluate(x[rows], rows)
            gradients[index([r[1] for r in requests]), rows] = gradient
            size_of = gradient.abs()
            return torch.stack([losses, size_of.amax(1), size_of.sum(1)], dim=1)

        t = column([r[1] for r in requests])
        slots = index([r[2] for r in requests])

        if kind == "evaluate":
            d = direction[rows]
            losses, gradient = evaluate(x[rows] + t.unsqueeze(1) * d, rows)
            gradients[slots, rows] = gradient
            return torch.stack([losses, (gradient * d).sum(1)], dim=1)

        gradient = gradients[slots, rows]

        if kind == "move":
            x[rows] += t.unsqueeze(1) * direction[rows]
            return gradient.abs().amax(1, keepdim=True)

        # kind == "direction"
        if requests[0][3]:
            d = -gradient
        else:
            y = gradient - previous_gradient[rows]
            s = direction[rows] * t.unsqueeze(1)
            ys = (y * s).sum(1)
            yy = (y * y).sum(1)
            useful = (ys > 1e-10).tolist()

            if any(useful):
                chosen = [i for i, ok in enumerate(useful) if ok]
                free = []
                for i in chosen:
                    used = order[problems[i]]
                    if len(used) == history_size:
                        free.append(used.pop(0))
                    else:
                        free.append(len(used))
                    used.append(free[-1])
                chosen_rows, picked, places = rows[index(chosen)], index(chosen), index(free)
                y_history[places, chosen_rows] = y[picked]
                s_history[places, chosen_rows] = s[picked]
                ro[places, chosen_rows] = 1.0 / ys[picked]
                diagonal[chosen_rows] = ys[picked] / yy[picked]

            orders = [order[problem] for problem in problems]
            depth = max(len(used) for used in orders)
            # Newest first. Problems with a shorter history take part with weight 0.
            places = index(
                [
                    used[-1 - age] if age < len(used) else 0
                    for age in range(depth)
                    for used in orders
                ]
            ).view(depth, len(rows))
            weights = ro[places, rows] * column(
                [float(age < len(used)) for age in range(depth) for used in orders]
            ).view(depth, len(rows))

            q = -gradient
            alphas = []
            for age in range(depth):
                alpha = (s_history[places[age], rows] * q).sum(1) * weights[age]
                q = q - alpha.unsqueeze(1) * y_history[places[age], rows]
                alphas.append(alpha)

            d = q * diagonal[rows].unsqueeze(1)
            for age in reversed(range(depth)):
                beta = (y_history[places[age], rows] * d).sum(1) * weights[age]
                d = d + (alphas[age] - beta).unsqueeze(1) * s_history[places[age], rows]

        previous_gradient[rows] = gradient
        direction[rows] = d
        return torch.stack([(gradient * d).sum(1), d.abs().amax(1)], dim=1)

    solvers = [
        _optimize(steps, lr, max_iter, tolerance_grad, tolerance_change)
        for _ in range(count)
    ]
    waiting = {problem: next(solver) for problem, solver in enumerate(solvers)}

    while waiting:
        # Evaluations are by far the most expensive requests, so they wait until every
        # problem has arrived at one.
        kind = next(
            kind
            for kind in ("start", "move", "direction", "evaluate")
            if any(request[0] == kind for request in waiting.values())
        )
        problems = [problem for problem, request in waiting.items() if request[0] == kind]
        if kind == "direction":
            is_first = waiting[problems[0]][3]
            problems = [p for p in problems if waiting[p][3] == is_first]

        results = answer(kind, problems, [waiting[p] for p in problems]).tolist()

        for problem, result in zip(problems, results, strict=True):
            try:
                waiting[problem] = solvers[problem].send(tuple(result))
            except StopIteration:
                del waiting[problem]

    return x
