# SPDX-License-Identifier: AGPL-3.0-or-later
"""Trials that an earlier trial beats may be cut short, but no others."""

import unittest
from types import SimpleNamespace

from optuna.study import StudyDirection

from heretic.evaluator import Evaluator, ScorerEntry
from heretic.scorer import Score
from heretic.scorers.keyword_rate import KeywordRate


class EarlyAbortTests(unittest.TestCase):
    def setUp(self) -> None:
        def entry(name: str, scorer: object) -> ScorerEntry:
            return ScorerEntry(
                scorer=scorer,  # ty:ignore[invalid-argument-type]
                name=name,
                config=SimpleNamespace(optimization="minimize"),  # ty:ignore[invalid-argument-type]
            )

        self.refusals = entry("Refusals", object.__new__(KeywordRate))
        self.evaluator = object.__new__(Evaluator)
        self.evaluator._scorer_entries = [self.refusals, entry("KL divergence", object())]

    def limit(self, kl: float, finished: list[tuple[float, ...]]) -> float | None:
        score = Score(value=kl, rich_display="", md_display="")
        return self.evaluator._beaten_from(self.refusals, {"KL divergence": score}, finished)

    def test_limit(self) -> None:
        self.assertEqual(
            self.evaluator.get_objective_directions(), [StudyDirection.MINIMIZE] * 2
        )
        finished = [(0.06, 0.1), (0.51, 0.09), (0.0, 12.0)]
        self.assertIsNone(self.limit(0.05, finished))  # less damage than all others
        self.assertEqual(self.limit(0.095, finished), 0.51)
        self.assertEqual(self.limit(0.1, finished), 0.06)
        self.assertEqual(self.limit(0.8, finished), 0.06)
        self.assertIsNone(self.limit(0.8, []))


if __name__ == "__main__":
    unittest.main()
