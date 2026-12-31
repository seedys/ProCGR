"""Regression checks for the summed contrastive loss and adaptive view update."""
import contextlib
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
from scipy.special import logsumexp
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ProCGR"))
import ProCGR as model


def row_losses(graph, neighbors):
    """Direct definition of Eq. (5), without sharing code with the optimizer."""
    return np.array([
        sum(logsumexp(np.delete(graph[i], i)) - graph[i, j] for j in js)
        for i, js in enumerate(neighbors)
    ])


def difference(fn, graph, step=1e-5):
    result = np.zeros_like(graph)
    for i, j in np.ndindex(graph.shape):
        if i != j:
            d = np.zeros_like(graph)
            d[i, j] = step
            result[i, j] = (fn(graph + d) - fn(graph - d)) / (2 * step)
    return result


class OptimizationTests(unittest.TestCase):
    def test_contrastive_gradient(self):
        graph = np.random.default_rng(16).normal(size=(5, 5))
        np.fill_diagonal(graph, 0)
        neighbors = [[], [0], [0, 1], [0, 1, 4], [0, 1, 2, 3]]
        counts = np.array(list(map(len, neighbors)))
        rows = np.repeat(np.arange(5), counts)
        cols = np.array([j for js in neighbors for j in js])
        loss, grad = model._contrastive_terms(graph, rows, cols, counts)
        np.testing.assert_allclose(loss, row_losses(graph, neighbors), atol=1e-12)
        fd = difference(lambda g: row_losses(g, neighbors).sum(), graph)
        np.testing.assert_allclose(grad, fd, atol=1e-8)
        np.testing.assert_array_equal(grad[0], 0)
        np.testing.assert_array_equal(np.diag(grad), 0)
        np.testing.assert_allclose(grad.sum(1), 0, atol=1e-14)

    def test_no_positive_pairs(self):
        edges = np.array([], dtype=np.intp)
        loss, grad = model._contrastive_terms(np.zeros((4, 4)), edges, edges, np.zeros(4, int))
        np.testing.assert_array_equal(loss, 0)
        np.testing.assert_array_equal(grad, 0)

    def test_unlikely_positive_is_not_dropped(self):
        graph = np.array([[0., -1000., 1000.], [10., 0., 20.], [0., 0., 0.]])
        loss, grad = model._contrastive_terms(
            graph, np.array([0]), np.array([1]), np.array([1, 0, 0])
        )
        np.testing.assert_allclose(loss, [2000., 0., 0.])
        np.testing.assert_allclose(grad[0], [0., -1., 1.])

    def test_weight_stationarity(self):
        losses = np.array([4., 128.])
        np.testing.assert_allclose(model._view_weights(losses, -4), [1., .5])
        for gamma in (-1., -2., -3., -4., -5.):
            w = model._view_weights(losses, gamma)
            self.assertGreater(w[0], w[1])
            np.testing.assert_allclose(losses + gamma * w**(gamma - 1), 0., atol=1e-11)

    def test_invalid_parameters(self):
        for gamma in (0., 1., 2., np.nan, -np.inf):
            with self.assertRaises(ValueError):
                model._view_weights(np.ones(2), gamma)
        for bad in (0., -1., np.inf, np.nan):
            with self.assertRaises(ValueError):
                model._view_weights(np.array([1., bad]), -4.)

    def test_first_two_updates_and_final_score_match_objective(self):
        # Both views have identical neighbor indices but different reconstruction losses.
        x = np.array([[.1], [.4], [1.2], [3.], [7.]])
        views = [x, 3. * x]
        n = len(x)
        neighbors = [np.argsort(abs(x[:, 0] - a))[1:3] for a in x[:, 0]]
        labels = np.array([0, 1, 0, 0, 1])
        alpha, gamma, beta = 1.7, -4., -.75

        def costs(graph):
            c = alpha * row_losses(graph, neighbors).sum()
            return np.array([np.sum((v.T - v.T @ graph)**2) + c for v in views])

        with patch.object(model, "adam", wraps=model.adam) as adam:
            with contextlib.redirect_stdout(io.StringIO()):
                _, _, scores, graph = model.run_cmod(
                    views, labels, len(views), n, 2, alpha, gamma, beta,
                    s=.5, m=0,
                )
        self.assertEqual(adam.call_count, 50)
        for iteration, call in enumerate(adam.call_args_list[:2]):
            current, observed = call.args[:2]
            weights = np.ones(len(views)) if iteration == 0 else (-costs(current) / gamma)**(1 / (gamma - 1))
            expected = difference(lambda g: weights @ costs(g), current)
            np.testing.assert_allclose(observed, expected, rtol=1e-7, atol=1e-7)

        rec = sum(np.sum((v.T - v.T @ graph)**2, axis=0) for v in views)
        np.testing.assert_allclose(scores, rec + beta * len(views) * row_losses(graph, neighbors))
        np.testing.assert_array_equal(np.diag(graph), 0.)

    def test_only_final_epoch_is_evaluated(self):
        x = [np.array([[.1], [.4], [1.2], [3.], [7.]])]
        y = np.array([0, 1, 0, 0, 1])
        args = (1, 5, 2, 10, -4, -1, .5, 0)
        with contextlib.redirect_stdout(io.StringIO()), \
             patch.object(model, "adam", wraps=model.adam) as updates, \
             patch.object(model, "roc_auc_score", wraps=model.roc_auc_score) as evaluate:
            auc, epoch, scores, graph = model.run_cmod(x, y, *args)
            self.assertEqual(updates.call_count, 50)
            self.assertEqual(epoch, 50)
            self.assertEqual(evaluate.call_count, 1)
            np.testing.assert_array_equal(evaluate.call_args.args[1], scores)
            self.assertEqual(auc, roc_auc_score(y, scores))
            result = model.run_cmod(x, None, *args)
            self.assertEqual(evaluate.call_count, 1)
            self.assertIsNone(result[0])
            np.testing.assert_array_equal(result[2], scores)
            np.testing.assert_array_equal(result[3], graph)

    def test_reject_other_training_lengths(self):
        for n in (0, 1, 20, 49, 51):
            with self.assertRaisesRegex(ValueError, "exactly 50"):
                model.run_cmod([], None, 1, 5, 2, 10, -4, -1, .5, 0, epochs=n)

    def test_reconstruction_uses_columns_of_an_asymmetric_graph(self):
        views = [np.array([[1., 2.], [3., 4.], [1., 5.]]),
                 np.array([[2.], [7.], [1.]])]
        graph = np.array([[0., .6, .1], [.2, 0., .8], [.4, .9, 0.]])
        labels = np.array([0, 1, 0])
        with patch.object(model, "adam", return_value=(graph.copy(), None)), \
             contextlib.redirect_stdout(io.StringIO()):
            _, _, scores, _ = model.run_cmod(
                views, labels, 2, 3, 1, 10, -4, 0, s=.5, m=0)
        expected = [sum(np.linalg.norm(v[i] - v.T @ graph[:, i])**2 for v in views)
                    for i in range(3)]
        wrong = sum(np.sum((v - graph @ v)**2, axis=1) for v in views)
        self.assertFalse(np.allclose(expected, wrong))
        np.testing.assert_allclose(scores, expected, atol=1e-12)
        total_loss = sum(np.linalg.norm(v.T - v.T @ graph, "fro")**2 for v in views)
        self.assertAlmostEqual(scores.sum(), total_loss)


if __name__ == "__main__":
    unittest.main()
