"""Check Eq. (4), including the strict threshold and the filtering order."""
import contextlib
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ProCGR"))
import ProCGR as model


class NeighborTests(unittest.TestCase):
    def test_thresholds(self):
        self.assertEqual([model._minimum_votes(v, .5) for v in (2, 5, 6)], [2, 3, 4])
        self.assertEqual([model._minimum_votes(5, r) for r in (.1, .3, .5, .7, .9)],
                         [1, 2, 3, 4, 5])
        for v in (1, 2, 5, 6, 100):
            for i in range(v):
                self.assertEqual(model._minimum_votes(v, i / v), i + 1)
            self.assertEqual(model._minimum_votes(v, np.nextafter(1., 0.)), v)
        for rho in (-.01, 1, 1.01, np.inf, np.nan):
            with self.assertRaises(ValueError):
                model._minimum_votes(6, rho)

    def test_strict_ties_and_union(self):
        a = np.array([[0.], [1.], [4.], [7.5]])
        b = np.array([[0.], [4.], [1.], [7.5]])
        for v in (2, 6):
            tied = [a, b] * (v // 2)
            self.assertEqual(model._consistent_neighbors(tied, 1, .5)[0], set())
            self.assertEqual(model._consistent_neighbors(tied, 1, 0)[0], {1, 2})
            tied[-1] = a
            self.assertEqual(model._consistent_neighbors(tied, 1, .5)[0], {1})

    def test_duplicate_points_do_not_vote_for_themselves(self):
        x = np.zeros((5, 2))
        for i, js in enumerate(model._consistent_neighbors([x, x], 2, .5)):
            self.assertNotIn(i, js)
            self.assertEqual(len(js), 2)

    def test_filter_first_and_default_compatibility(self):
        raw = [np.array([[0.], [1.], [2.2], [4.]])] * 2
        smooth = [np.array([[0.], [5.], [1.], [3.5]]),
                  np.array([[0.], [5.], [1.], [3.4]])]
        y = np.array([0, 0, 1, 0])
        for options, expected in (({}, .5), ({'rho': 0.}, 0.)):
            with patch.object(model, 'graph_filtering', side_effect=smooth), \
                 patch.object(model, '_consistent_neighbors', wraps=model._consistent_neighbors) as vote, \
                 contextlib.redirect_stdout(io.StringIO()):
                model.run_cmod(raw, y, 2, 4, 1, 10, -4, -1, .5, 2, **options)
            self.assertEqual(vote.call_count, 1)
            actual, k, rho = vote.call_args.args
            np.testing.assert_array_equal(actual, smooth)
            self.assertEqual((k, rho), (1, expected))
