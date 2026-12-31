"""Outlier placement, pairing, label integrity and frozen evaluation batches."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from scipy.io import savemat
from scipy.sparse import csc_matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ProCGR'))
import ProCGR as model
from injection import counts, generate_batch, save_batch, load_batch


class InjectionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.src = Path(tmp.name) / 'clean.mat'
        self.dest = Path(tmp.name) / 'batch.mat'
        self.classes = np.array([0] * 70 + [1] * 20 + [2] * 10)
        self.x = [np.random.RandomState(v).rand(100, v + 3) for v in range(6)]
        self.write(self.x, self.classes)

    def write(self, views, classes):
        cells = np.empty((len(views), 1), dtype=object)
        for i, a in enumerate(views):
            cells[i, 0] = a
        savemat(self.src, {'X': cells, 'Y': classes[:, None]})

    def test_manuscript_counts(self):
        for cfg, hw, cal in [
                ((.02, .05, .08), (40, 100, 160), (29, 74, 118)),
                ((.05, .05, .05), (100, 100, 100), (73, 74, 74)),
                ((.08, .05, .02), (160, 100, 40), (117, 74, 30))]:
            self.assertEqual(counts(2000, cfg), hw)
            self.assertEqual(counts(1474, cfg), cal)
        self.assertEqual(counts(11, (0, .5, .5)), (0, 6, 4))
        self.assertEqual(counts(20, (0, 0, 0)), (0, 0, 0))
        for bad in [(-.1, .2, .2), (.5, .5, .1), (np.nan, .2, .2)]:
            with self.assertRaises(ValueError):
                counts(100, bad)

    def test_exact_placement_and_swaps(self):
        b = generate_batch(self.src, [.1, .2, .2], seed=4)
        raw = [(v - v.min(0)) / np.ptp(v, axis=0) for v in self.x]
        t, y = b['outlier_type'].ravel(), b['Y'].ravel()
        np.testing.assert_array_equal(np.bincount(t), [50, 10, 20, 20])
        np.testing.assert_array_equal(y, t != 0)
        for i, group in enumerate(t):
            j = b['partner'][i, 0] - 1
            swap = b['swap_mask'][i]
            if group >= 2:
                self.assertEqual(i + 1, b['partner'][j, 0])
                self.assertNotEqual(self.classes[i], self.classes[j])
                self.assertEqual(t[j], group)
                self.assertEqual(swap.sum(), 3)
                np.testing.assert_array_equal(b['swap_mask'][j], swap)
            else:
                self.assertEqual(j, -1)
                self.assertFalse(swap.any())
            for v, a in enumerate(b['X'].ravel()):
                if swap[v]:
                    np.testing.assert_array_equal(a[i], raw[v][j])
                elif group in (1, 2):
                    self.assertFalse(np.array_equal(a[i], raw[v][i]))
                    self.assertTrue(((a[i] >= 0) & (a[i] <= 1)).all())
                else:
                    np.testing.assert_array_equal(a[i], raw[v][i])

    def test_frozen_input_and_legacy_order(self):
        b = generate_batch(self.src, [.02, .06, .08], seed=5)
        save_batch(self.dest, b)
        x, y = load_batch(self.dest)
        z, labels = model.generate_multiview_outliers_py(str(self.src), .02, .08, .06, seed=5)
        for a, c in zip(x, z, strict=True):
            np.testing.assert_array_equal(a, c)
        np.testing.assert_array_equal(y, labels)
        self.assertEqual(y.shape, (100,))
        with self.assertRaises(FileExistsError):
            save_batch(self.dest, b)
        with self.assertRaises(ValueError):
            generate_batch(self.dest, [.1, .2, .2])
        with self.assertRaises(ValueError):
            load_batch(self.src)
        b['Y'][0] = 1 - b['Y'][0]
        savemat(self.dest, b)
        with self.assertRaises(ValueError):
            load_batch(self.dest)

    def test_feasibility_and_odd_views(self):
        self.write(self.x[:5], self.classes)
        for seed in range(5):
            b = generate_batch(self.src, [.4, .3, .3], seed=seed)
            self.assertEqual(b['Y'].sum(), 100)
            self.assertEqual((b['swap_mask'].sum(1) == 2).sum(), 60)
        with self.assertRaisesRegex(ValueError, 'partners'):
            generate_batch(self.src, [0, 0, .62], seed=3)
        self.write(self.x[:1], self.classes)
        with self.assertRaisesRegex(ValueError, 'views'):
            generate_batch(self.src, [0, .1, 0], seed=7)

    def test_unchanged_positives_rejected(self):
        self.write([np.ones((100, 4))] * 2, self.classes)
        for ratios in [[0, 0, .2], [.1, 0, 0]]:
            with self.assertRaisesRegex(ValueError, 'unchanged'):
                generate_batch(self.src, ratios, seed=0)

    def test_binary_path(self):
        rng = np.random.RandomState(3)
        self.write([csc_matrix(rng.randint(0, 2, size=(100, 32))) for _ in range(4)],
                   self.classes)
        x, y = model.generate_outliers(str(self.src), .1, .1, .2, seed=3)
        self.assertEqual(y.shape, (100, 1))
        self.assertEqual(y.sum(), 40)
        self.assertTrue(all(np.isin(v, [0, 1]).all() for v in x))


if __name__ == '__main__':
    unittest.main()
